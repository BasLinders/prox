import hashlib
import io
import json
import logging
import math
import os
import re
import threading
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from utility import ai_client
from utility.ai_payload import SECTION_LABELS as AI_PAYLOAD_SECTION_LABELS, build_ai_payload
from utility.bigquery_source import render_bigquery_source
from utility.pdf_builder import render_pdf_builder
from prox.components.process_explorer import render_process_explorer
from prox import (
    load_and_validate_csv,
    refine_activity_labels,
    optimize_dataframe_memory,
    winsorize_series,
    create_analysis_config,
    run_full_analysis,
    format_business_report,
    generate_html_report,
    generate_segment_comparison_report,
    generate_reference_conformance_report,
    compare_segments,
    prune_process_graph,
    analyze_conversion_funnel,
    analyze_funnel_by_segment,
    check_data_quality,
    drop_duplicate_events,
    merge_page_views_into_page_events,
    generate_mock_csv_bytes,
    filter_event_log,
    run_conformance_checking,
    build_structured_reference_model,
    import_reference_model_bpmn,
    diff_reference_model_coverage,
    render_petri_net,
    DISCOVERY_ALGORITHMS,
    CONFORMANCE_METHODS,
    merge_incremental,
    load_cached_dataset,
    list_cached_datasets,
    clear_cached_dataset,
    cache_signature,
    DEFAULT_CACHE_DIR,
    save_run,
    list_saved_runs,
    load_saved_run,
    get_saved_run_manifest,
    load_saved_results,
    load_saved_analyses,
    delete_saved_run,
    DEFAULT_SAVED_RUNS_DIR,
    train_propensity_model,
    analyze_propensity_drivers,
    summarize_propensity_scores,
    analyze_loops,
)
from prox.loops import (
    LOOP_INFERENCE_NOTE, OTHER_GROUP, URL_PARAM_KEYS, detect_url_column, fit_loop_params_to_log,
    format_sections_text, format_url_rules_text, parse_sections_text, parse_url_rules_text,
    resolve_loop_params,
)

from prox.data_manager import find_emptying_step
from prox.explorer_filters import (
    add_step,
    available_actions,
    blocked_actions,
    build_step,
    describe_step,
    split_filter_steps,
)
from prox.presets import (
    DEFAULT_PRESETS_DIR,
    PresetError,
    build_funnel_settings,
    build_preset,
    delete_preset,
    fit_config_to_log,
    fit_funnel_to_log,
    list_presets,
    load_preset,
    preset_from_json,
    preset_to_json,
    save_preset,
)

# Pre-selected as a starting point in the event-filter UI - GA4-style noise
# events that carry no process-mining signal. Only ones actually present in
# the uploaded log are pre-checked; the user can add/remove freely.
KNOWN_NOISE_ACTIVITIES = {
    "experience_impression", "view_cookie_bar", "javascript_error", "scroll",
    "view_item_list_empty", "user_engagement", "page_timestamp",
    "session_start", "first_visit",
}

# Filters that decide which *cases* survive from the whole trace - including
# whether or when it reached an outcome - rather than just dropping events.
# 'activity' only selects cases in its contains/not_contains modes (the
# default is 'contains'); remove_events/keep_events drop events and keep
# every case.
_CASE_SELECTING_FILTERS = {"crop", "endpoints", "case_duration", "top_variants", "directly_follows"}
_EVENT_LEVEL_ACTIVITY_MODES = {"remove_events", "keep_events"}


def _is_case_selecting(f_type: str, params: dict) -> bool:
    if f_type == "activity":
        return params.get("mode", "contains") not in _EVENT_LEVEL_ACTIVITY_MODES
    return f_type in _CASE_SELECTING_FILTERS


# Streamlit reruns the whole script on every widget interaction (and the whole
# results fragment on every tab switch), so anything derived from the event
# log here is cached rather than recomputed per click. These caches are keyed
# on DataFrame *identity*, not content: hashing a multi-million-row frame's
# content every rerun is exactly the cost being avoided, and Streamlit's own
# DataFrame hash only samples 10k rows, so it would miss e.g. a handful of
# winsorized prices. Identity works as a key because the frames passed in come
# from the cache_resource loaders (or earlier identity-cached steps), so they
# are the same object on every rerun until the data actually changes. Each
# cached function also returns its input frame(s), so the cache entry keeps
# them alive - otherwise a freed frame's id() could be reused by a new frame
# and hit a stale entry.
_BY_IDENTITY = {pd.DataFrame: id}


@st.cache_resource(show_spinner=False, max_entries=2, hash_funcs=_BY_IDENTITY)
def _cached_filter_steps(raw_df: pd.DataFrame, filter_steps: list, event_level_only: bool = False):
    """(raw_df, filtered frame, emptied_at). A step that leaves nothing is
    skipped here so the tabs that reuse this still get a frame; emptied_at is
    the index of the first such step (None if there was none) - where a run
    with these steps would abort."""
    df = raw_df
    emptied_at = None
    for i, step_config in enumerate(filter_steps):
        params = step_config.copy()
        f_type = params.pop("type", None)
        if f_type is None:
            continue
        if event_level_only and _is_case_selecting(f_type, params):
            continue
        filtered_df, _ = filter_event_log(df, filter_type=f_type, **params)
        if filtered_df is not None and not filtered_df.empty:
            df = filtered_df
        elif emptied_at is None:
            emptied_at = i
    return raw_df, df, emptied_at


@st.cache_resource(show_spinner=False, max_entries=2, hash_funcs=_BY_IDENTITY)
def _cached_blocked_actions(filtered_df: pd.DataFrame, selection: dict):
    """blocked_actions() for a clicked node/edge, once per (log, selection) -
    the explorer's fragment reruns on every slider move while one is selected."""
    return filtered_df, blocked_actions(filtered_df, selection)


def _apply_filter_steps(raw_df: pd.DataFrame, config: dict, event_level_only: bool = False) -> pd.DataFrame:
    """Applies the main analysis's filter_steps to raw_df, for standalone tabs
    (Funnel, Reference Model) that otherwise operate on the unfiltered log, so
    activities removed as noise (e.g. session_start) don't reappear there.

    event_level_only skips case-selecting steps (see _is_case_selecting), for
    the propensity model: a crop at 'purchase' removes every case that never
    purchased, leaving the classifier no negatives to learn from."""
    return _cached_filter_steps(
        raw_df, (config or {}).get("filter_steps") or [], event_level_only
    )[1]


@st.cache_resource(show_spinner=False, max_entries=2, hash_funcs=_BY_IDENTITY)
def _cached_column_nunique(df: pd.DataFrame):
    """Distinct non-null values per column - what the sampling-strata and
    segment-column pickers filter candidate columns on."""
    return df, df.nunique(dropna=True).to_dict()


def _svg_download_button(png_path: str, label: str = "Download High-Res (SVG)", key: str | None = None) -> None:
    """Offers the SVG sibling of a process-map PNG for download, if it was
    generated alongside it. SVG is vector, so it stays legible at any zoom
    or print size, unlike the fixed-resolution PNG used for on-screen display."""
    svg_path = os.path.splitext(png_path)[0] + ".svg"
    if os.path.exists(svg_path):
        with open(svg_path, "rb") as f:
            st.download_button(
                label,
                data=f.read(),
                file_name=os.path.basename(svg_path),
                mime="image/svg+xml",
                key=key,
            )


def _describe_reference_stages(stages: list) -> str:
    """Renders an assembled reference-model stage list as a plain-English
    caption, e.g. 'a → (b or c) → [optional] d → e (repeatable)'."""
    def _describe(stage):
        acts = stage["activities"]
        t = stage["type"]
        if t == "optional":
            return f"[optional] {acts[0]}"
        if t == "repeatable":
            return f"{acts[0]} (repeatable)"
        if t == "choice":
            return "(" + " or ".join(acts) + ")"
        if t == "parallel":
            return "(" + " + ".join(acts) + ", any order)"
        return acts[0]

    return " → ".join(_describe(s) for s in stages)


# Above this many cases, running conformance checking unsampled (the default -
# see the Sampling step) risks becoming slow, especially with State Equation
# A*. 2,000 is well above PRoX's default sample size (250) - comfortably
# tractable on a laptop for most logs - while still being the point where
# unsampled exact alignments on a noisy/high-variant clickstream log start
# to noticeably drag, per profiling in docs/dev/dev_optimization.md (conformance
# is the single biggest cost share even sampled at 250; discovery/viz already
# scale linearly with event count, so letting conformance scale too compounds
# that at real volume).
LARGE_CASE_COUNT_THRESHOLD = 2000

# Session-state keys holding a run's output: the pipeline results plus each
# tab's own follow-up analyses. Cleared together whenever that output stops
# describing the loaded data (Clear Results, or loading a saved run).
RESULT_STATE_KEYS = (
    "results", "df", "segment_result", "funnel_result",
    "funnel_segment_result", "reference_conformance_result", "loop_result",
    "propensity_model", "propensity_insights", "ai_conclusion", "ai_conclusion_error",
)

# The tab follow-ups kept with a saved run (Save Event Log to Library), so
# loading it brings those tabs back too. Leaves out what's derived from them
# on the fly (propensity_insights) and a failed AI request.
SAVED_ANALYSIS_KEYS = (
    "segment_result", "funnel_result", "funnel_segment_result",
    "reference_conformance_result", "loop_result", "propensity_model", "ai_conclusion",
)


def _predictive_source() -> tuple:
    """What the Predictive Insights tab's log is made from (see
    _predictive_log): the run's raw log and config objects."""
    return st.session_state.get("df"), st.session_state.get("config")


def _insights_match_log(insights: dict) -> bool:
    """Whether cached propensity insights were computed on the current log.
    Scoring in-progress cases is about as slow as training on a large log, so
    they're kept with a saved run too rather than recomputed on load."""
    return all(a is b for a, b in zip(insights["source"], _predictive_source()))

logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")

st.set_page_config(
    page_title="PRoX - Process Excavator",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Shut down: stops the local server process for this session. Runs before
# anything else so the sidebar/results don't render once shutdown starts.
# ---------------------------------------------------------------------------
if st.session_state.get("shutdown_requested"):
    # Renders nothing - the page goes blank immediately, aside from CSS that
    # hides Streamlit's own "CONNECTING" status widget (it would otherwise
    # keep showing and retrying forever once the server dies below). Custom
    # component scripts are sandboxed against touching the top-level window,
    # but st.markdown renders straight into the main document, so a <style>
    # tag here isn't blocked the way <script> injection was. Killing the
    # server process is still what actually matters: once it's dead, this
    # tab can never reconnect to it - only a manually-restarted app produces
    # a live session again, which is the intended behaviour.
    st.markdown(
        "<style>[data-testid='stStatusWidget'] { display: none !important; }</style>",
        unsafe_allow_html=True,
    )
    if not st.session_state.get("_shutdown_timer_started"):
        st.session_state["_shutdown_timer_started"] = True
        threading.Timer(1.5, lambda: os._exit(0)).start()
    st.stop()


def _prepare_df_ready(df: pd.DataFrame, remove_duplicates: bool, merge_page_views: bool) -> pd.DataFrame:
    """Derives the analysis-ready frame from an already-loaded/validated raw
    log: optional duplicate-event removal, category-dtype roundtrip, optional
    merging of page_views into page-specific events, page_view label
    refinement, then memory optimization. Shared by
    _cached_load_and_prepare (fresh upload) and the incremental-merge step
    below (merged-with-cache upload), so both paths produce df_ready the same
    way.

    Duplicates are dropped before label refinement, on the same raw
    (case, activity, timestamp) key the Data Quality Check reports on and
    raw_df is later deduplicated with, so df_ready and raw_df lose exactly
    the same rows.

    Merging page_views removes rows from df_ready only: raw_df keeps them, as
    the Funnel, Segments, and reference-conformance tabs read it. It runs
    before label refinement, so the page_views left to refine are the ones
    with no page-specific event.
    """
    df_ready = df.copy()
    if remove_duplicates:
        df_ready, _ = drop_duplicate_events(df_ready)
    for col in df_ready.select_dtypes(include=["category"]).columns:
        df_ready[col] = df_ready[col].astype("object")

    if merge_page_views:
        df_ready, _ = merge_page_views_into_page_events(df_ready)

    if "page_type" in df_ready.columns:
        df_ready = refine_activity_labels(df_ready, target_activity="page_view", context_column="page_type")

    optimize_dataframe_memory(df_ready)
    return df_ready


# The caches below are capped with max_entries: unbounded, every distinct
# upload / config / on-disk cache state kept its full DataFrames and results in
# memory for the life of the server process, which only grows until restart.
# Each cap keeps the current entry (plus the previous config's results, so
# flipping back to it stays instant); older entries are evicted.
@st.cache_resource(show_spinner=False, max_entries=1)
def _cached_load_and_prepare(file_bytes, chunk_threshold_mb, chunk_size, case_grouping, remove_duplicates, merge_page_views):
    """Loads + validates the CSV and applies label refinement/memory optimization.
    Cached on file content and loader params so re-running with the same
    upload (e.g. only sidebar options changed) skips CSV parsing entirely.

    cache_resource, like the loaders below: cache_data would unpickle a fresh
    copy of both frames on every rerun, and a fresh object each rerun would
    also defeat the identity-keyed caches downstream (see _BY_IDENTITY).
    """
    df, messages, has_category = load_and_validate_csv(
        io.BytesIO(file_bytes),
        chunk_threshold_mb=chunk_threshold_mb,
        chunk_size=chunk_size,
        case_grouping=case_grouping,
    )
    if df is None:
        return None, None, messages, has_category

    df_ready = _prepare_df_ready(df, remove_duplicates, merge_page_views)
    return df, df_ready, messages, has_category


@st.cache_resource(show_spinner=False, max_entries=1)
def _cached_merge_incremental(active_file_bytes, dataset_id, case_grouping, cache_dir, cache_sig, _raw_df):
    """Thin st.cache_resource wrapper around prox.merge_incremental, matching the
    caching convention used by _cached_load_and_prepare/_cached_run_full_analysis
    above/below - so re-running with an unchanged upload doesn't re-read/
    re-write the on-disk cache file on every Streamlit rerun (which reruns
    the whole script on every widget interaction, not just on new uploads).

    Uses cache_resource rather than cache_data: the merged frame can be tens
    of millions of rows, and cache_data pickles its return value (to hand out
    defensive copies), which briefly doubles memory and can raise MemoryError
    at this size. cache_resource stores the object by reference instead - safe
    here because nothing downstream mutates raw_df in place without copying
    first (see the winsorize step, which does raw_df = raw_df.copy() before
    any column assignment).

    Hashed on active_file_bytes (identifies "which upload is this", cheap -
    the same bytes _cached_load_and_prepare is already keyed on) and
    cache_sig (prox.cache_signature: a stat-only, disk-derived value that
    changes whenever the on-disk cache actually changes, from this session
    or any other - including a "Clear cache" action). _raw_df is the
    leading-underscore convention Streamlit uses to mark a large argument as
    NOT hashed: it's the actual data the merge needs, but hashing the full
    (potentially large, ever-growing) accumulated DataFrame on every rerun
    just to check the cache key would defeat the point of caching this at
    all. It's safe to leave unhashed here specifically because
    active_file_bytes already uniquely identifies its content.
    """
    return merge_incremental(_raw_df, dataset_id, case_grouping, cache_dir=cache_dir)


@st.cache_resource(show_spinner=False, max_entries=1)
def _cached_load_cached_dataset(dataset_id, cache_dir, cache_sig, remove_duplicates, merge_page_views):
    """Loads an incremental-cache dataset and derives df_ready from it, once -
    not on every rerun. Streamlit reruns the whole script on every widget
    interaction, so calling load_cached_dataset directly re-read and re-parsed
    the full gzip CSV each time the user touched a setting, while the previous
    rerun's frames were still alive: on a large cache that peak ran the
    process out of memory (ArrowMemoryError mid read_csv) while configuring
    a run.

    cache_sig (prox.cache_signature) makes this reload when the cache on disk
    actually changes (a merge, or a clear). cache_resource rather than
    cache_data for the same reason as _cached_merge_incremental: no pickled
    defensive copy of a potentially very large frame on every hit.
    """
    df, manifest = load_cached_dataset(dataset_id, cache_dir=cache_dir)
    if df is None:
        return None, None, None
    return df, manifest, _prepare_df_ready(df, remove_duplicates, merge_page_views)


@st.cache_resource(show_spinner=False, max_entries=1)
def _cached_load_saved_run(run_id, save_dir, cache_dir, source_sig, remove_duplicates, merge_page_views):
    """Same as _cached_load_cached_dataset, for a saved run. A saved run's own
    files never change once written, so run_id identifies its data - except a
    cache-linked run, which reads through to its cache: source_sig is that
    cache's signature, so the run reloads when the cache changes."""
    df, manifest, error = load_saved_run(run_id, save_dir=save_dir, cache_dir=cache_dir)
    if df is None:
        return None, None, error, None
    return df, manifest, None, _prepare_df_ready(df, remove_duplicates, merge_page_views)


@st.cache_resource(show_spinner=False, max_entries=1, hash_funcs=_BY_IDENTITY)
def _cached_prepare_df_ready(raw_df, remove_duplicates, merge_page_views):
    """_prepare_df_ready for a merged-with-cache upload, once per merge result."""
    return raw_df, _prepare_df_ready(raw_df, remove_duplicates, merge_page_views)


@st.cache_resource(show_spinner=False, max_entries=1, hash_funcs=_BY_IDENTITY)
def _cached_winsorize(raw_df, df_ready, method, param):
    """Caps 'price' in both frames. Returns copies - the inputs are shared,
    cached frames and must not be modified in place."""
    clipped, lower, upper = winsorize_series(raw_df["price"], method=method, param=param)
    n_capped = int(((raw_df["price"] < lower) | (raw_df["price"] > upper)).sum())
    capped_raw_df = raw_df.copy()
    capped_df_ready = df_ready.copy()
    capped_raw_df["price"] = clipped
    capped_df_ready["price"] = df_ready["price"].clip(lower, upper)
    return (raw_df, df_ready), capped_raw_df, capped_df_ready, n_capped, lower, upper


@st.cache_resource(show_spinner=False, max_entries=1, hash_funcs=_BY_IDENTITY)
def _cached_quality_and_dedup(raw_df, remove_duplicates):
    """Data Quality Check on raw_df, then (if enabled) its deduplicated copy."""
    data_quality = check_data_quality(raw_df)
    deduped_df, n_duplicates_removed = drop_duplicate_events(raw_df) if remove_duplicates else (raw_df, 0)
    return raw_df, data_quality, deduped_df, n_duplicates_removed


@st.cache_resource(show_spinner=False, max_entries=2, hash_funcs=_BY_IDENTITY)
def _cached_run_full_analysis(df_ready, config, output_folder="output"):
    """Runs the full pipeline. Cached on the input data + config, so re-running
    with identical settings (e.g. clicking Run Analysis again) is instant
    instead of redoing filtering, discovery, conformance, etc. from scratch.

    Keyed on df_ready's identity (see _BY_IDENTITY) and returns it alongside
    the results, like the other identity-keyed caches. A content hash only
    samples 10k rows, so a log that differs in a few rows - e.g. winsorizing
    that caps a handful of outliers - got the same key and returned the
    previous, uncapped results.

    The progress bar is created *inside* this function - not passed in from
    the caller - because Streamlit's caching machinery records every element
    call made during a cache-missing run so it can replay them on later cache
    hits. A callback driving a bar created outside this function raises
    CacheReplayClosureError on replay, since that bar no longer exists by the
    time the hit happens; a bar whose whole lifecycle (create, update, empty)
    is recorded from inside replays cleanly - just near-instantly on a hit.

    The pipeline's own progress_callback only fires 6 times (once per major
    stage - see pipeline.py's _PROGRESS_STAGES), and one of those stages
    (Conformance, especially State Equation A*) can itself run for a long
    time with no callback in between - the bar would otherwise sit frozen
    for stretches at a time. So run_full_analysis executes on a background
    thread, while *this* (main) thread polls it in a sleep loop and drives
    the percentage itself from elapsed time - independent of the real
    callback, which only supplies the stage label text. That percentage is
    therefore a rough estimate, not a measurement: it climbs smoothly toward
    a 95% cap (via an asymptotic curve, so it visibly slows down rather than
    stalling outright on a longer-than-expected run) and only jumps to 100%
    once the background thread actually finishes. Only the main thread ever
    calls st.* here - the background thread just computes - since Streamlit
    element updates aren't safe to make from arbitrary threads.
    """
    progress_bar = st.progress(0, text="Starting analysis...")

    state = {"label": "Starting analysis...", "stage_num": 0, "total_stages": 0}
    state_lock = threading.Lock()

    def _update_progress(stage_num, total_stages, stage_label):
        with state_lock:
            state["label"] = stage_label
            state["stage_num"] = stage_num
            state["total_stages"] = total_stages

    outcome = {}

    def _run():
        try:
            outcome["results"] = run_full_analysis(
                df_ready, config=config, output_folder=output_folder, progress_callback=_update_progress
            )
        except Exception as e:
            outcome["error"] = e

    # Rough duration estimate to scale the ticking curve by dataset size -
    # not measured, just enough so a tiny log doesn't crawl and a huge one
    # doesn't rocket to the 95% cap in the first second.
    estimated_seconds = max(4.0, min(60.0, len(df_ready) / 3000))

    worker = threading.Thread(target=_run, daemon=True)
    start = time.monotonic()
    worker.start()
    while worker.is_alive():
        elapsed = time.monotonic() - start
        pct = min(1 - math.exp(-elapsed / estimated_seconds), 0.95)
        with state_lock:
            label, stage_num, total_stages = state["label"], state["stage_num"], state["total_stages"]
        stage_note = f" ({stage_num}/{total_stages})" if total_stages else ""
        progress_bar.progress(pct, text=f"{label}{stage_note} - {pct * 100:.0f}%")
        time.sleep(0.15)
    worker.join()

    if "error" in outcome:
        raise outcome["error"]

    progress_bar.progress(1.0, text="Done - 100%")
    progress_bar.empty()
    return df_ready, outcome.get("results")

# ---------------------------------------------------------------------------
# Settings restored from a saved run (Step 1 -> Load saved run), if one is
# selected. Read here, before the sidebar renders, so the config widgets below
# (sidebar, filter, sampling) start from the settings that run was made with
# instead of the app defaults. Those widgets are keyed per _config_scope:
# picking another run - or leaving saved runs - recreates them with the new
# defaults, rather than keeping whatever was last set under the previous run.
# ---------------------------------------------------------------------------
restored_config = {}
restored_funnel = None
_config_scope = "default"
if st.session_state.get("data_source_choice") == "Load saved run" and st.session_state.get("saved_run_choice"):
    _restored_manifest = get_saved_run_manifest(st.session_state["saved_run_choice"], save_dir=DEFAULT_SAVED_RUNS_DIR)
    if _restored_manifest and _restored_manifest.get("config"):
        restored_config = _restored_manifest["config"]
        _config_scope = _restored_manifest["run_id"]
        # The funnel set up when the run was saved, if any - same shape as a
        # preset's (see prox/presets.py).
        restored_funnel = _restored_manifest.get("funnel")
elif st.session_state.get("active_preset"):
    # A config preset (sidebar -> Configuration preset) stands in for a saved
    # run's settings when the data comes from anywhere else. The apply counter
    # is part of the scope so applying the same preset again resets the
    # widgets to it.
    restored_config = st.session_state["active_preset"]["config"]
    restored_funnel = st.session_state["active_preset"].get("funnel")
    _config_scope = f"preset{st.session_state.get('preset_apply_count', 0)}"


def _ck(name: str) -> str:
    """Widget key for a config widget, scoped to the restored run (see above)."""
    return f"cfg_{name}_{_config_scope}"


def _restored(section: str, field: str, default):
    return (restored_config.get(section) or {}).get(field, default)


# The Filter Events form restores only the steps it wrote itself; steps staged
# from the process explorer re-seed that list instead (see below).
_restored_form_steps, _restored_explorer_steps = split_filter_steps(restored_config.get("filter_steps"))


def _restored_filter_step(step_type: str):
    return next((s for s in _restored_form_steps if s.get("type") == step_type), None)


# ---------------------------------------------------------------------------
# Sidebar - configuration
# ---------------------------------------------------------------------------


def _apply_preset():
    preset_id = st.session_state.get("preset_choice")
    try:
        preset = load_preset(preset_id, presets_dir=DEFAULT_PRESETS_DIR)
    except PresetError as e:
        st.session_state["preset_message"] = ("error", str(e))
        return
    st.session_state["active_preset"] = preset
    st.session_state["preset_apply_count"] = st.session_state.get("preset_apply_count", 0) + 1
    st.session_state["preset_message"] = ("success", f"Applied preset '{preset['name']}'.")


def _clear_preset():
    st.session_state.pop("active_preset", None)
    st.session_state["preset_apply_count"] = st.session_state.get("preset_apply_count", 0) + 1


def _delete_preset():
    delete_preset(st.session_state.pop("preset_choice", None), presets_dir=DEFAULT_PRESETS_DIR)


def _import_preset():
    uploaded = st.session_state.get("preset_upload")
    if uploaded is None:
        return
    try:
        preset = preset_from_json(uploaded.getvalue())
        st.session_state["preset_choice"] = save_preset(preset, presets_dir=DEFAULT_PRESETS_DIR)
    except PresetError as e:
        st.session_state["preset_message"] = ("error", f"Couldn't import that file: {e}")
        return
    st.session_state["preset_message"] = ("success", f"Imported preset '{preset['name']}'. Click Apply to use it.")


with st.sidebar:
    st.title("PRoX ⚙️")
    st.caption("Process Excavator")
    st.divider()

    with st.expander("Configuration preset", expanded=bool(st.session_state.get("active_preset"))):
        if st.session_state.get("data_source_choice") == "Load saved run":
            st.caption("A saved run brings its own settings; presets apply to the other data sources.")
        else:
            st.caption(
                "A preset holds the sidebar, filter, sampling and funnel settings and the "
                "loop activity groups, "
                "so a new upload doesn't need reconfiguring. Create one with "
                "**Save settings as preset** below Run Analysis."
            )
            known_presets = dict(list_presets(presets_dir=DEFAULT_PRESETS_DIR))
            if known_presets:
                preset_ids = list(known_presets)
                st.selectbox(
                    "Preset", preset_ids, format_func=lambda pid: known_presets[pid]["name"],
                    key="preset_choice", index=None, placeholder="Choose a preset",
                )
                pc1, pc2 = st.columns(2)
                pc1.button("Apply", on_click=_apply_preset, disabled=not st.session_state.get("preset_choice"),
                           width='stretch')
                pc2.button("Delete", on_click=_delete_preset, disabled=not st.session_state.get("preset_choice"),
                           width='stretch')
            else:
                st.caption("No presets saved yet.")
            st.file_uploader("Import a preset file", type="json", key="preset_upload")
            st.button("Import", on_click=_import_preset, disabled=st.session_state.get("preset_upload") is None)
            if st.session_state.get("active_preset"):
                st.info(f"Active preset: **{st.session_state['active_preset']['name']}**")
                st.button("Back to defaults", on_click=_clear_preset)
            if st.session_state.get("preset_message"):
                kind, text = st.session_state.pop("preset_message")
                getattr(st, kind)(text)
    st.divider()

    st.header("Data")
    remove_duplicates = st.checkbox(
        "Remove Duplicate Events", value=bool(_restored("data_loading", "remove_duplicates", True)),
        key=_ck("remove_duplicates"),
        help=(
            "Drops events whose case, activity, and timestamp exactly match an "
            "earlier event, keeping the first, so repeated rows don't "
            "double-count activity frequencies and transition timings. The "
            "Data Quality Check still reports how many were found."
        ),
    )
    merge_page_views = st.checkbox(
        "Merge page_view into page-specific events",
        value=bool(_restored("data_loading", "merge_page_views", True)),
        key=_ck("merge_page_views"),
        help=(
            "Templated pages fire a page_view and their own event (view_item, "
            "view_item_list, begin_checkout, ...) on the same page load, so the "
            "journey shows the page twice. This drops the page_view when one of "
            "those events fires with it (same case, within 5 seconds, and on the "
            "same URL when the log has a page_location column), leaving page_view "
            "only for pages with no event of their own, such as the homepage or "
            "customer service pages. Applies to the process analysis; the Funnel "
            "and Segments tabs keep the raw events.\n\n"
            "Single-page apps: this assumes those events mark a page load. If one "
            "fires without a page change (view_item_list for a carousel on the "
            "homepage, begin_checkout on a button click), it will absorb the "
            "page_view of the page it sits on. Untick this, or review the event "
            "list in `PAGE_SPECIFIC_EVENTS` (prox/data_manager.py), if your "
            "tracking does that."
        ),
    )

    st.divider()
    st.header("Discovery")
    discovery_keys = list(DISCOVERY_ALGORITHMS.keys())
    restored_discovery = _restored("discovery_params", "algorithm", None)
    discovery_algo = st.selectbox(
        "Algorithm",
        discovery_keys,
        index=discovery_keys.index(restored_discovery) if restored_discovery in discovery_keys else 0,
        key=_ck("discovery_algo"),
        format_func=lambda key: DISCOVERY_ALGORITHMS[key]['label'],
        help="\n\n".join(
            f"**{v['label']}** - {v['help']}" for v in DISCOVERY_ALGORITHMS.values()
        )
    )
    noise_threshold = st.slider(
        "Noise Threshold", 0.0, 0.8, float(_restored("discovery_params", "noise_threshold", 0.2)), 0.05,
        key=_ck("noise_threshold"),
        help="Higher values produce a simpler model by filtering rare paths. Used by Inductive Miner only.",
        disabled=(discovery_algo != "inductive_miner")
    )

    st.divider()
    st.header("Conformance")
    conformance_keys = list(CONFORMANCE_METHODS.keys())
    restored_conformance = _restored("conformance_params", "algorithm", None)
    conformance_algo = st.selectbox(
        "Method",
        conformance_keys,
        index=conformance_keys.index(restored_conformance) if restored_conformance in conformance_keys else 0,
        key=_ck("conformance_algo"),
        format_func=lambda key: CONFORMANCE_METHODS[key]['label'],
        help="\n\n".join(
            f"**{v['label']}** - {v['help']}" for v in CONFORMANCE_METHODS.values()
        )
    )
    calculate_precision = st.checkbox(
        "Calculate Precision", value=bool(_restored("conformance_params", "calculate_precision", True)),
        key=_ck("calculate_precision"),
    )

    cpu_count = os.cpu_count() or 1
    cores = st.number_input(
        "CPU Cores", min_value=0, max_value=cpu_count,
        value=min(max(int(_restored("speed_params", "cores", 1)), 0), cpu_count), step=1,
        key=_ck("cores"),
        help=(
            "Parallel alignment computation. 0 = use all available cores minus one. "
            "1 = sequential (default). Only used by State Equation A\\*, not Token Replay."
        ),
        disabled=(conformance_algo == "token_replay")
    )

    st.divider()
    if st.button("Clear Results", width='stretch'):
        for key in RESULT_STATE_KEYS + ("load_messages", "saved_results_note"):
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    if st.session_state.get("confirm_shutdown"):
        st.warning("Shut down PRoX? This stops the local server and closes this tab.")
        cancel_col, confirm_col = st.columns(2)
        with cancel_col:
            if st.button("Cancel", width='stretch'):
                st.session_state["confirm_shutdown"] = False
                st.rerun()
        with confirm_col:
            if st.button("Confirm", type="primary", width='stretch'):
                st.session_state["shutdown_requested"] = True
                st.rerun()
    else:
        if st.button("Shut Down App", width='stretch'):
            st.session_state["confirm_shutdown"] = True
            st.rerun()

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("Process Excavator")
st.caption("Upload a website event log to discover customer journeys and golden paths.")

with st.expander("What is process mining, and when should I use it?"):
    st.markdown(
        """
Process mining reconstructs the process *as it actually happened*, from an
event log - not the process as it's documented in a flowchart, and not just
an aggregate count of how often each step occurred. It needs three things
per event: which **case** it belongs to (an order, a session, a support
ticket, a claim), which **activity** occurred, and **when**. From that alone
it can reconstruct every individual path a case took, then aggregate those
paths into a process model.

That's the difference from two things people often reach for instead:

- **Process mapping** (whiteboard sessions, documented SOPs) describes the
  *intended* process. Process mining shows the process people and systems
  *actually execute* - which is very often different, and the gap itself is
  usually the interesting finding.
- **BI dashboards** report aggregate metrics (conversion rate, average order
  value) but throw away the *sequence* - they can tell you 30% of sessions
  converted, not that half of the drop-off happens at one specific step, or
  that a specific detour through `search` before `add_to_cart` correlates
  with a longer, less reliable path to purchase.

Process mining is generally framed as three activities, and PRoX covers all
three: **discovery** (what's the real process - Process Maps, Variants),
**conformance** (does reality match the intended process, and where does it
deviate - Conformance tab), and **enhancement** (how to improve it -
Bottlenecks, Funnel, Business Insights).

**Good fit:** you have timestamped events with a clear case concept, cases
typically involve several steps, and you want to see real paths and
bottlenecks rather than just aggregate counts - customer journeys, order
fulfillment, support ticket handling, loan/claims processing, CI/CD
pipelines.

**Poor fit:** single-step "events" with no real sequence, no reliable case
ID to group events by, too few cases to see a repeatable pattern, or a
question a simple funnel/BI report already answers just as well.
        """
    )

with st.expander("How the algorithms work: Miners, Token Replay, and State Equation A*"):
    st.markdown(
        """
PRoX's two pipeline stages - **discovery** (turning the log into a process
model) and **conformance** (measuring how well the log fits that model) -
each offer a choice of algorithm, trading speed against precision.

**Discovery: which "miner" builds the model**

- **Inductive Miner** (default) recursively splits the log into sub-logs by
  detected control-flow patterns (sequence, choice, parallelism, loop),
  building a process tree. It's the only one of the three that *guarantees*
  a sound model - no deadlocks, every case can always reach completion -
  which it achieves even on noisy data via the **Noise Threshold**: raising
  it filters out infrequent, non-representative behaviour before mining, at
  the cost of a simpler model that captures less of the log's real variety.
- **Heuristics Miner** builds a dependency graph from how often one activity
  is directly followed by another, using frequency/dependency thresholds to
  decide which of those direct-follows relationships are real causality
  versus coincidental noise. More tolerant of very large or very messy logs,
  but - unlike Inductive Miner - the resulting model isn't guaranteed sound.
- **DFG** (Directly-Follows Graph) is the simplest option: an edge between
  two activities whenever one is *ever* directly followed by the other,
  weighted by frequency. No AND/XOR split semantics, no soundness
  guarantee - it's a fast first look at the shape of the data, not a model
  precise enough for real conformance checking.

**Conformance: Token Replay vs. State Equation A\\***

- **Token Replay** simulates each trace by "playing tokens" through the
  discovered Petri net, consuming and producing tokens as each event
  occurs. When an event doesn't match a currently-enabled step, a token is
  borrowed and the gap is counted. Fitness is the fraction of tokens
  correctly accounted for. It's fast (near-linear in log size), but the
  diagnostics are approximate - it doesn't necessarily find the
  cheapest/most-likely explanation for a deviation.
- **State Equation A\\*** (alignments) frames conformance as a shortest-path
  search: for each trace, it finds the *provably optimal* alignment against
  the closest fully-compliant path through the model, using the A* search
  algorithm guided by a heuristic derived from the net's state equation (an
  LP relaxation used to estimate remaining cost and prune the search space).
  This gives exact fitness plus a precise list of skipped (the model
  expected it, it didn't happen) and unsolicited (it happened, the model
  didn't expect it) activities per case - the Conformance tab's per-case
  deviation table only exists in this mode. It's also the expensive one:
  every trace needs its own search, which is exactly why PRoX groups
  identical variants before aligning them, and why **Sampling** and
  **CPU Cores** exist as controls.
        """
    )

with st.expander("Data requirements and a SQL template to extract them"):
    st.markdown(
        """
PRoX auto-detects columns by name (English and Dutch aliases both work; see
`COLUMN_MAPPINGS` in `prox/config.py` for the full list), so exact column
naming isn't critical - what matters is that these concepts exist somewhere
in the file:

| Concept | Required? | Common names PRoX recognises |
|---|---|---|
| Case ID | Yes | `session_id`, `case_id`, `ga_session_id`, `trace_id` |
| Activity | Yes | `event_name`, `activity`, `action`, `event` |
| Timestamp | Yes | `timestamp`, `event_timestamp`, `created_at` |
| User ID | Yes (forms the composite case key) | `user_id`, `user_pseudo_id`, `customer_id` |
| Revenue | Optional - unlocks AOV, revenue trend | `price`, `revenue`, `event_value` |
| Purchase / conversion flag | Optional - unlocks repeat-buyer, cart abandonment | `purchase`, `transaction`, `conversion` |
| Category | Optional - unlocks category revenue breakdown | `category`, `product_category` |
| Device, traffic source, traffic medium | Optional - any low-cardinality column (2-20 unique values) is picked up automatically by Segment Comparison | any column name |

If both a user ID and a session ID are present, PRoX groups cases by user by
default, so the same user's several sessions form one case - letting you see
their journey across sessions (e.g. a browsing session followed by a buying
session) in the Session Insights tab. Switch to per-session grouping below
if you want process discovery/conformance scoped to a single session
instead. Either way, session IDs are internally kept unique per user (so the
same session ID re-used by two different users never merges into one case).

**SQL template (GA4 BigQuery export)** - since PRoX's column aliases and the
mock-data generator are both modelled on GA4's event shape, this is the
most direct path from a GA4 property to a PRoX-ready CSV. Adjust the
project/dataset and date range, export the result, and upload it directly -
every output column below already matches a recognised alias.
        """
    )
    st.code(
        """\
-- PRoX-ready event export from a GA4 BigQuery export dataset.
-- Adjust `your_project.analytics_XXXXXX` and the date range below, then
-- export the query result to CSV and upload it directly - every column
-- here already matches a name PRoX auto-detects.

SELECT
  user_pseudo_id,
  (SELECT value.int_value FROM UNNEST(event_params)
   WHERE key = 'ga_session_id')                      AS ga_session_id,
  event_name,
  TIMESTAMP_MICROS(event_timestamp)                   AS event_timestamp,
  ecommerce.purchase_revenue                          AS price,
  (SELECT item_category FROM UNNEST(items) LIMIT 1)   AS category,
  device.category                                     AS device_category,
  COALESCE(session_traffic_source_last_click.manual_campaign.source,
           traffic_source.source)                     AS traffic_source,
  COALESCE(session_traffic_source_last_click.manual_campaign.medium,
           traffic_source.medium)                     AS traffic_medium,
  geo.country                                         AS geo_country,
  (SELECT value.string_value FROM UNNEST(event_params)
   WHERE key = 'page_location')                       AS page_location,
  IF(event_name = 'purchase', 1, 0)                   AS purchase,
  IF(event_name = 'add_to_cart', 1, 0)                AS add_to_cart
FROM
  `your_project.analytics_XXXXXX.events_*`
WHERE
  _TABLE_SUFFIX BETWEEN '20260101' AND '20260131'
  AND user_pseudo_id IS NOT NULL
ORDER BY
  user_pseudo_id, ga_session_id, event_timestamp
""",
        language="sql",
    )

st.divider()
st.header("1. Load Data")
st.caption(
    "Choose your data source: upload a CSV or connect to BigQuery. Alternatively, you can select a cached dataset or a prior completed mining run for further analysis."
)
# Nothing is pre-selected, here or in the cached dataset / saved run pickers
# below: a default would load that data at startup, which on low-memory
# machines fills RAM with a dataset nobody asked for.
data_source = st.radio(
    "Data source", ["Load cached dataset", "Load saved run", "Upload CSV", "Connect to BigQuery"],
    horizontal=True, key="data_source_choice", index=None,
)
if data_source is None:
    st.info("Pick a data source above to load data.")
    st.stop()


def _remembered_index(options, state_key):
    """Index of the option last picked under state_key, or None if there isn't one.

    Streamlit forgets a widget's value once it stops rendering, so switching
    to another data source and back would reset these pickers - kept in
    session state instead, so coming back reloads what was picked before
    rather than nothing (or, with a default, the first entry).
    """
    remembered = st.session_state.get(state_key)
    return options.index(remembered) if remembered in options else None


loaded_from_cache = False
loaded_from_saved_run = False
# Which incremental-cache dataset_id (if any) backs the currently loaded
# raw_df - used to couple a later "Save Event Log" with that cache instead
# of writing a redundant second copy. Reset each rerun; set below by
# whichever branch actually loaded from (or merged into) a cache.
st.session_state["active_source_dataset_id"] = None
# Label of the saved run backing raw_df, if any - pre-fills "Save Event Log",
# so re-saving a loaded run unchanged is recognised as a duplicate.
st.session_state["active_saved_run_label"] = None
if data_source != "Load saved run":
    # Leaving saved runs means re-selecting one later should restore it again.
    st.session_state.pop("restored_run_id", None)

if data_source == "Load cached dataset":
    known_datasets = list_cached_datasets(cache_dir=DEFAULT_CACHE_DIR)
    if not known_datasets:
        st.info(
            "No cached datasets yet. Upload a CSV or connect to BigQuery first, "
            "then enable incremental analysis below with a Dataset ID to start one."
        )
        st.stop()

    dataset_options = {
        f"{m.get('dataset_id')} — {m.get('n_events', 0):,} events, "
        f"{m.get('n_cases', 0):,} cases, grouping={m.get('case_grouping')}, "
        f"last updated {m.get('last_updated', '?')}": m.get("dataset_id")
        for m in known_datasets
    }
    dataset_ids = list(dataset_options.values())
    chosen_dataset_id = st.selectbox(
        "Cached dataset", dataset_ids,
        format_func={v: k for k, v in dataset_options.items()}.get,
        index=_remembered_index(dataset_ids, "chosen_cached_dataset_id"),
        placeholder="Choose a cached dataset",
    )
    st.session_state["chosen_cached_dataset_id"] = chosen_dataset_id
    if chosen_dataset_id is None:
        st.stop()

    with st.spinner("Loading cached dataset..."):
        cached_raw_df, cached_manifest, df_ready = _cached_load_cached_dataset(
            chosen_dataset_id, DEFAULT_CACHE_DIR, cache_signature(chosen_dataset_id, cache_dir=DEFAULT_CACHE_DIR),
            remove_duplicates, merge_page_views,
        )
    if cached_raw_df is None:
        st.error(f"Could not load cached dataset '{chosen_dataset_id}'. It may have just been cleared.")
        st.stop()

    raw_df = cached_raw_df
    case_grouping = cached_manifest.get("case_grouping", "user")
    has_category = "category" in raw_df.columns
    load_messages = [f"Loaded cached dataset '{chosen_dataset_id}' ({len(raw_df):,} events, skipping upload/query)."]
    st.session_state["load_messages"] = load_messages
    loaded_from_cache = True
    st.session_state["active_source_dataset_id"] = chosen_dataset_id
elif data_source == "Load saved run":
    known_runs = list_saved_runs(save_dir=DEFAULT_SAVED_RUNS_DIR)
    if not known_runs:
        st.info(
            "No saved runs yet. Run an analysis, then use **Save Event Log** "
            "next to the results to add one here for later."
        )
        st.stop()

    run_labels = {}
    for m in known_runs:
        link_note = f", linked to cache '{m['source_dataset_id']}'" if m.get("source_dataset_id") else ""
        results_note = ", results saved" if m.get("has_results") else ""
        if m.get("analyses"):
            results_note += " (incl. tab analyses)"
        run_labels[m.get("run_id")] = (
            f"{m.get('label')} — {m.get('n_events', 0):,} events, "
            f"{m.get('n_cases', 0):,} cases, saved {m.get('saved_at', '?')}{link_note}{results_note}"
        )
    run_ids = list(run_labels.keys())
    chosen_run_id = st.selectbox(
        "Saved run", run_ids, format_func=run_labels.get,
        index=_remembered_index(run_ids, "saved_run_choice"),
        placeholder="Choose a saved run",
    )
    st.session_state["saved_run_choice"] = chosen_run_id
    if chosen_run_id is None:
        st.stop()
    # The config widgets (sidebar included) already rendered this run using
    # whatever run was selected before - rerun once so they pick up this
    # run's settings (see _config_scope above).
    chosen_manifest = next(m for m in known_runs if m.get("run_id") == chosen_run_id)
    if (chosen_run_id if chosen_manifest.get("config") else "default") != _config_scope:
        st.rerun()

    linked_dataset_id = chosen_manifest.get("source_dataset_id")
    with st.spinner("Loading saved run..."):
        saved_raw_df, saved_manifest, saved_run_error, saved_df_ready = _cached_load_saved_run(
            chosen_run_id, DEFAULT_SAVED_RUNS_DIR, DEFAULT_CACHE_DIR,
            cache_signature(linked_dataset_id, cache_dir=DEFAULT_CACHE_DIR) if linked_dataset_id else "standalone",
            remove_duplicates, merge_page_views,
        )
    if st.button("Delete this saved run"):
        delete_saved_run(chosen_run_id, save_dir=DEFAULT_SAVED_RUNS_DIR)
        st.rerun()
    if saved_raw_df is None:
        st.error(saved_run_error)
        st.stop()

    raw_df = saved_raw_df
    df_ready = saved_df_ready
    case_grouping = saved_manifest.get("case_grouping", "user")
    has_category = "category" in raw_df.columns
    load_messages = [f"Loaded saved run '{saved_manifest.get('label')}' ({len(raw_df):,} events)."]
    st.session_state["load_messages"] = load_messages
    loaded_from_saved_run = True
    st.session_state["active_source_dataset_id"] = saved_manifest.get("source_dataset_id")
    st.session_state["active_saved_run_label"] = saved_manifest.get("label")

    # Swap in this run's saved results (and the config they were made with)
    # once, when it's first selected - not on every rerun, which would throw
    # away a fresh Run Analysis the user did on top of it. Whatever the
    # previously loaded data produced is dropped either way, since it
    # describes a different event log.
    if st.session_state.get("restored_run_id") != chosen_run_id:
        st.session_state["restored_run_id"] = chosen_run_id
        for key in RESULT_STATE_KEYS:
            st.session_state.pop(key, None)
        if saved_manifest.get("config"):
            st.session_state["config"] = saved_manifest["config"]
        # Compared against, and restored as, the log the run was saved from -
        # deduplicated if the option is on - not raw_df as loaded: a
        # cache-linked run reads through to the cache, which keeps the
        # duplicates, so raw_df's event count never matched the saved one.
        # (raw_df itself is only deduplicated further down, after the Data
        # Quality Check.)
        restored_df = drop_duplicate_events(raw_df)[0] if remove_duplicates else raw_df
        saved_results, saved_results_note = load_saved_results(
            saved_manifest, restored_df, save_dir=DEFAULT_SAVED_RUNS_DIR
        )
        if saved_results is not None:
            st.session_state["results"] = saved_results
            st.session_state["df"] = restored_df
            saved_analyses, saved_analyses_note = load_saved_analyses(saved_manifest, save_dir=DEFAULT_SAVED_RUNS_DIR)
            # The Loops & Switches groups the restored loop_result was made with,
            # which can differ from the config's (they're redefined after a run).
            saved_loop_params = saved_analyses.pop("loop_params", None)
            # Runs saved before the pipeline's own funnel was left out of the
            # analyses (see Save to Library) hold a copy of it: drop that, so the
            # Funnel tab falls back to the results' own object as for a fresh run.
            if saved_analyses.get("funnel_result") == saved_results.get("funnel_analysis"):
                saved_analyses.pop("funnel_result", None)
            if saved_loop_params is not None:
                st.session_state[_ck("loop_params")] = saved_loop_params
            for key in SAVED_ANALYSIS_KEYS:
                if key in saved_analyses:
                    st.session_state[key] = saved_analyses[key]
            # The model's drivers and in-progress scores, as shown when it was saved.
            if saved_analyses.get("propensity_insights") and "propensity_model" in saved_analyses:
                st.session_state["propensity_insights"] = {
                    **saved_analyses["propensity_insights"],
                    "model_bundle": st.session_state["propensity_model"],
                    "source": _predictive_source(),
                }
            saved_results_note = (
                "success",
                "Restored this run's saved results and settings below"
                + (", including the analyses run in its tabs" if saved_analyses else "")
                + " - no need to run the analysis again, unless you change the settings.",
            )
            if saved_analyses_note:
                saved_results_note = ("warning", saved_analyses_note)
        elif saved_results_note:
            saved_results_note = ("warning", saved_results_note)
        # Shown until the next Run Analysis replaces these results.
        st.session_state["saved_results_note"] = saved_results_note
        st.session_state["load_messages"] = [
            f"Loaded saved run '{saved_manifest.get('label')}' ({len(raw_df):,} events)."
        ]
    load_messages = st.session_state.get("load_messages", [])
    if st.session_state.get("saved_results_note"):
        note_kind, note_text = st.session_state["saved_results_note"]
        getattr(st, note_kind)(note_text)
elif data_source == "Connect to BigQuery":
    active_file_bytes = render_bigquery_source()
    if active_file_bytes is None:
        st.stop()
else:
    uploaded_file = st.file_uploader("Upload Event Log (CSV)", type=["csv"])

    with st.expander("No data? Generate a mock event log"):
        st.caption(
            "Creates a synthetic e-commerce clickstream (funnel drop-off, "
            "repeat buyers, categories, revenue, device/traffic segments) "
            "so you can try PRoX without your own data."
        )
        mock_sessions = st.number_input(
            "Sessions", min_value=50, max_value=5000, value=400, step=50, key="mock_sessions"
        )
        mock_seed = st.number_input(
            "Seed", min_value=0, value=42, step=1, key="mock_seed",
            help="Same seed + session count always reproduces the same data."
        )
        if st.button("Generate Mock Data", width='stretch'):
            st.session_state["mock_csv_bytes"] = generate_mock_csv_bytes(
                n_sessions=int(mock_sessions), seed=int(mock_seed)
            )
            st.session_state["mock_csv_label"] = f"mock_event_log_{int(mock_sessions)}s_seed{int(mock_seed)}.csv"

        mock_csv_bytes = st.session_state.get("mock_csv_bytes")
        if mock_csv_bytes:
            st.success(f"Mock data ready: {st.session_state['mock_csv_label']}")
            dl_col, clear_col = st.columns(2)
            with dl_col:
                st.download_button(
                    "Download CSV", data=mock_csv_bytes,
                    file_name=st.session_state["mock_csv_label"], mime="text/csv",
                    width='stretch',
                )
            with clear_col:
                if st.button("Clear", width='stretch'):
                    st.session_state.pop("mock_csv_bytes", None)
                    st.session_state.pop("mock_csv_label", None)
                    st.rerun()
            if uploaded_file is None:
                st.caption("Will be used for analysis (no file uploaded above).")
            else:
                st.caption("Uploaded file takes priority - remove it to use mock data instead.")

    active_file_bytes = uploaded_file.getvalue() if uploaded_file else st.session_state.get("mock_csv_bytes")

    if active_file_bytes is None:
        st.info("Upload a CSV event log above to get started, or generate a mock one.")
        st.stop()

if loaded_from_cache or loaded_from_saved_run:
    source_desc = "this cache" if loaded_from_cache else "this saved run"
    st.caption(
        f"Case grouping is fixed to how {source_desc} was built: "
        f"**{'By user' if case_grouping == 'user' else 'By session'}**. "
        "Load a fresh upload/query to change it."
    )
else:
    case_grouping_label = st.radio(
        "Case grouping",
        ["By user (recommended)", "By session"],
        horizontal=True,
        help=(
            "By user: one case spans everything a user did across all their "
            "sessions - needed to see a user's sequence of sessions (e.g. a "
            "browsing session followed by a buying session) in the Session "
            "Insights tab. By session: one case per session, as before - use "
            "this if you want process discovery/conformance scoped to a single "
            "session instead of a user's full history."
        ),
    )
    case_grouping = "user" if case_grouping_label.startswith("By user") else "session"

    loader_defaults = create_analysis_config()["data_loading"]
    with st.spinner("Loading and validating data..."):
        raw_df, df_ready, load_messages, has_category = _cached_load_and_prepare(
            active_file_bytes,
            loader_defaults["chunk_threshold_mb"],
            loader_defaults["chunk_size"],
            case_grouping,
            remove_duplicates, merge_page_views,
        )

    st.session_state["load_messages"] = load_messages

if raw_df is None:
    st.error("Failed to load data. See messages below.")
    for msg in load_messages:
        if "Critical" in msg or "Error" in msg:
            st.error(msg)
        else:
            st.warning(msg)
    st.stop()

# Needed later if the user clicks "Save Event Log" after a run - saved runs
# record the case grouping they were built with, same as the cache manifest.
st.session_state["case_grouping"] = case_grouping

# ---------------------------------------------------------------------------
# Incremental analysis - opt-in, applied right after a fresh upload is
# loaded/validated but before anything downstream (outlier handling,
# filtering, sampling) touches it, so a merge-with-cache changes what the
# rest of the page sees exactly as if a bigger file had been uploaded
# directly. See docs/dev/dev_roadmap.md's "Incremental analysis" entry and
# prox/incremental.py's module docstring for scope - this merges *data*
# across runs so a recurring export doesn't need re-uploading in full each
# time; it does not make discovery/conformance themselves incremental, and
# it deliberately doesn't touch the ML/Predictive Insights tab (not built
# yet - see prox/incremental.py's docstring for why that's kept out of this
# cache's boundary).
# ---------------------------------------------------------------------------
st.divider()
st.header("2. Incremental Analysis")
if loaded_from_cache:
    st.caption(
        f"Not applicable - '{chosen_dataset_id}' was loaded directly from cache above, "
        "so there's no new upload/query to merge in this run."
    )
elif loaded_from_saved_run:
    st.caption("Not applicable - a saved run was loaded directly above, so there's no new upload/query to merge in this run.")
else:
    st.caption(
        "Optional: merge this upload with previously cached data for the same "
        "recurring export (e.g. this week's GA4 CSV joining last week's), "
        "instead of needing the full history re-uploaded every time. New "
        "events are added; events already seen (same case, activity, and "
        "timestamp) are skipped."
    )
    incremental_enabled = st.checkbox(
        "Merge with cached data for a recurring dataset", value=False,
        key="incremental_enabled",
    )
    if incremental_enabled:
        known_datasets = list_cached_datasets(cache_dir=DEFAULT_CACHE_DIR)
        if known_datasets:
            with st.expander(f"{len(known_datasets)} cached dataset(s)"):
                for m in known_datasets:
                    st.caption(
                        f"**{m.get('dataset_id')}** - {m.get('n_events', 0):,} events, "
                        f"{m.get('n_cases', 0):,} cases, grouping={m.get('case_grouping')}, "
                        f"last updated {m.get('last_updated', '?')}"
                    )

        dataset_id = st.text_input(
            "Dataset ID",
            value=st.session_state.get("incremental_dataset_id", ""),
            help=(
                "A stable label for this recurring export - not the filename, "
                "which usually changes every time (e.g. a trailing date). "
                "Reused across sessions to find the right cache, e.g. "
                "'GA4 checkout funnel'."
            ),
        )
        st.session_state["incremental_dataset_id"] = dataset_id

        if dataset_id.strip():
            raw_df, incremental_stats, incremental_messages = _cached_merge_incremental(
                active_file_bytes, dataset_id.strip(), case_grouping, DEFAULT_CACHE_DIR,
                cache_signature(dataset_id.strip(), cache_dir=DEFAULT_CACHE_DIR),
                raw_df,
            )
            for msg in incremental_messages:
                st.info(msg)
            # Only redo label refinement/memory optimization if the merge actually
            # changed the data - _cached_load_and_prepare already computed df_ready
            # for this exact upload, and that's still correct when nothing merged in
            # (a fresh seed, or a case-grouping mismatch that skipped the merge).
            if incremental_stats.get("merged"):
                df_ready = _cached_prepare_df_ready(raw_df, remove_duplicates, merge_page_views)[1]
            # merge_incremental writes raw_df through to the cache for both the
            # seed and actual-merge cases - only a grouping mismatch skips that
            # write, leaving raw_df un-coupled from this dataset_id.
            if not any("Skipping the merge" in msg for msg in incremental_messages):
                st.session_state["active_source_dataset_id"] = dataset_id.strip()

            if st.button("Clear cache for this Dataset ID"):
                clear_cached_dataset(dataset_id.strip(), cache_dir=DEFAULT_CACHE_DIR)
                st.rerun()
        else:
            st.caption("Enter a Dataset ID above to merge with (or start) its cache.")

# ---------------------------------------------------------------------------
# Winsorize revenue/price outliers - opt-in, applied right after the data is
# cached (both raw_df and df_ready) and before anything downstream reads
# 'price' (business insights' AOV/revenue trend/category breakdown, sampling
# strata, etc.), so a handful of extreme values don't dilute those reports.
# Caps values rather than dropping rows - see prox.winsorize_series.
# ---------------------------------------------------------------------------
st.divider()
st.header("3. Handle Outliers")
if "price" not in raw_df.columns:
    st.caption("No revenue/price column detected - nothing to winsorize.")
else:
    winsorize_enabled = st.checkbox(
        "Winsorize Revenue/Price Outliers", value=False,
        help=(
            "Caps extreme values in the revenue/price column instead of "
            "removing those rows, so a handful of outlier orders don't "
            "dilute Average Order Value, revenue trend, or category "
            "revenue breakdown in Business Insights."
        )
    )
    if winsorize_enabled:
        w_col1, w_col2 = st.columns(2)
        with w_col1:
            winsorize_method_label = st.radio(
                "Method", ["Standard Deviation", "Percentile"], horizontal=True,
                help=(
                    "Standard Deviation: caps at mean +/- N standard deviations. "
                    "Percentile: caps at the Nth/100-Nth percentile band."
                )
            )
        with w_col2:
            if winsorize_method_label == "Standard Deviation":
                winsorize_param = st.slider(
                    "Std deviations", 1.0, 5.0, 3.0, 0.5,
                    help="Values beyond mean +/- this many standard deviations are capped.",
                )
            else:
                winsorize_param = st.slider(
                    "Percentile cutoff", 0.5, 10.0, 1.0, 0.5,
                    help="Caps at this percentile and its mirror (e.g. 1 = 1st/99th percentile).",
                )

        winsorize_method = "std" if winsorize_method_label == "Standard Deviation" else "percentile"
        _, raw_df, df_ready, n_capped, lower, upper = _cached_winsorize(
            raw_df, df_ready, winsorize_method, winsorize_param
        )

        if n_capped > 0:
            st.info(f"Capped {n_capped:,} value(s) to the range [{lower:,.2f}, {upper:,.2f}].")
        else:
            st.caption("No values fell outside the winsorization bounds - nothing was capped.")

# ---------------------------------------------------------------------------
# Data quality check - surfaced before filtering/analysis, so messy data is
# caught here instead of showing up as a confusing downstream result
# ---------------------------------------------------------------------------
st.divider()
st.header("4. Data Quality Check")
_, data_quality, deduped_raw_df, n_duplicates_removed = _cached_quality_and_dedup(raw_df, remove_duplicates)
if data_quality["issues"]:
    with st.expander(f"{len(data_quality['issues'])} data quality issue(s) found", expanded=True):
        for issue in data_quality["issues"]:
            st.warning(issue)
else:
    st.success("No data quality issues detected.")

# Checked above on the un-deduplicated log so the report reflects the source
# data. df_ready was already deduplicated in _prepare_df_ready; raw_df is
# deduplicated here to match, since it's what the Funnel, Segments, and
# reference-conformance tabs and the event log download/save read.
raw_df = deduped_raw_df
if n_duplicates_removed:
    st.info(
        f"Removed {n_duplicates_removed:,} duplicate event(s) before analysis, keeping "
        "the first occurrence of each. Untick **Remove Duplicate Events** in the "
        "sidebar to keep them."
    )

# A preset written for another log may name activities or columns this one
# doesn't have; the widgets below already leave those out, this says so.
if st.session_state.get("active_preset") and not loaded_from_saved_run:
    _, _preset_notes = fit_config_to_log(
        restored_config,
        sorted(raw_df["concept:name"].dropna().astype(str).unique().tolist()),
        list(raw_df.columns),
    )
    if _preset_notes:
        st.warning(
            f"Preset '{st.session_state['active_preset']['name']}' doesn't fully fit this log:\n\n"
            + "\n".join(f"- {n}" for n in _preset_notes)
        )

# ---------------------------------------------------------------------------
# Filters staged from the process explorer (Process Maps tab). They live
# outside the Filter Events form - a click on the map adds one without
# touching the form's widgets - and are appended to the form's steps below.
# Keyed per restored run/preset (_ck), so loading one re-seeds the list from
# its saved steps. Steps naming activities this log doesn't have are dropped.
# ---------------------------------------------------------------------------
_staged_key = _ck("explorer_filters")
if _staged_key not in st.session_state:
    st.session_state[_staged_key] = list(_restored_explorer_steps)
_known_activities = sorted(raw_df["concept:name"].dropna().astype(str).unique().tolist())
_fitted_staged, _staged_notes = fit_config_to_log(
    {"filter_steps": st.session_state[_staged_key]}, _known_activities, []
)
st.session_state[_staged_key] = _fitted_staged["filter_steps"]
staged_explorer_steps = st.session_state[_staged_key]

# Activity groups for switch analysis. Defined in the Loops & Switches tab,
# after a run, so like the explorer filters they live outside the form, keyed
# per restored run/preset (_ck) so loading one re-seeds them from its config.
# They go into every later run's config, and so into presets and saved runs.
_loop_key = _ck("loop_params")
if _loop_key not in st.session_state:
    st.session_state[_loop_key] = fit_loop_params_to_log(
        restored_config.get("loop_params"), _known_activities, list(raw_df.columns)
    )[0]

# ---------------------------------------------------------------------------
# Filter events before analysis
# ---------------------------------------------------------------------------
with st.form("configuration_form"):
    st.divider()
    st.header("5. Filter Events")
    st.caption(
        "Remove noisy or irrelevant events before analysis, or narrow it down to "
        "just the events you care about. Optional - leave the list empty to "
        "analyse every event."
    )

    all_activities = sorted(raw_df["concept:name"].dropna().astype(str).unique().tolist())
    default_noise_selection = [a for a in all_activities if a in KNOWN_NOISE_ACTIVITIES]

    filter_col1, filter_col2 = st.columns([1, 2])
    with filter_col1:
        restored_activity_step = _restored_filter_step("activity")
        filter_mode_label = st.radio(
            "Mode",
            ["Remove selected events", "Keep only selected events"],
            index=1 if restored_activity_step and restored_activity_step.get("mode") == "keep_events" else 0,
            key=_ck("filter_mode"),
            help=(
                "Remove: analyse everything except the events picked on the right. "
                "Keep: analyse only the events picked on the right."
            )
        )
    with filter_col2:
        if restored_config:
            # No activity step saved means the run analysed every event - an
            # empty selection, not the noise pre-selection.
            restored_events = (restored_activity_step or {}).get("activities") or []
            default_events = [a for a in restored_events if a in all_activities]
        else:
            default_events = default_noise_selection
        selected_events = st.multiselect(
            "Events",
            options=all_activities,
            default=default_events,
            key=_ck("selected_events"),
            help=(
                "Pre-checked with common non-process noise events (cookie banners, "
                "scroll, JS errors, etc.) found in this log - add or remove freely."
            )
        )

    filter_steps = []
    if selected_events:
        filter_mode = "remove_events" if filter_mode_label == "Remove selected events" else "keep_events"
        filter_steps.append({"type": "activity", "activities": selected_events, "mode": filter_mode})

    default_purchase_activities = {"purchase", "has_purchase"}
    endpoint_options = ["(no cropping - use full traces)"] + all_activities
    default_endpoint = next(
        (a for a in all_activities if a.lower() in default_purchase_activities),
        endpoint_options[0],
    )
    if restored_config:
        restored_crop = (_restored_filter_step("crop") or {}).get("activity") or [endpoint_options[0]]
        default_endpoint = restored_crop[0] if restored_crop[0] in endpoint_options else endpoint_options[0]
    endpoint_choice = st.selectbox(
        "Process end point",
        endpoint_options,
        index=endpoint_options.index(default_endpoint),
        key=_ck("endpoint"),
        help=(
            "Crops every case's trace at the first occurrence of this activity - "
            "later events in the same case are dropped, and cases that never "
            "reach it are removed entirely. Anchors the analysis to a specific "
            "outcome (e.g. purchase) instead of wherever the log happens to end. "
            "Pick '(no cropping)' to analyse full traces."
        ),
    )
    if endpoint_choice != endpoint_options[0]:
        filter_steps.append({"type": "crop", "activity": [endpoint_choice]})

    filter_steps.extend(staged_explorer_steps)
    _, preview_df, emptied_at = _cached_filter_steps(raw_df, filter_steps)
    # Read by the process explorer (a fragment) to grey out actions that would
    # empty the log; see _render_process_explorer.
    _filtered_preview_df, _filters_empty = preview_df, emptied_at is not None

    # A step that leaves nothing is skipped when building preview_df (the tabs
    # that reuse it need a frame), so say so here: Run Analysis stops there.
    post_cases = 0 if emptied_at is not None else preview_df["case:concept:name"].nunique()
    post_events = 0 if emptied_at is not None else len(preview_df)

    if emptied_at is not None:
        st.error(
            f"These filters remove every case: filter {emptied_at + 1} "
            f"({describe_step(filter_steps[emptied_at])}) leaves nothing, so Run Analysis would "
            "fail. Change or remove it" + (
                " - it is in the list of explorer filters below." if emptied_at >= len(filter_steps) - len(staged_explorer_steps)
                else " in the settings above."
            )
        )
    st.caption(
        f"After filtering: **{post_cases:,} cases**, **{post_events:,} events** "
        f"(from {raw_df['case:concept:name'].nunique():,} cases, {len(raw_df):,} events)."
        + (f" Includes {len(staged_explorer_steps)} filter(s) from the process explorer, listed below."
           if staged_explorer_steps else "")
    )

    # ---------------------------------------------------------------------------
    # Sampling - opt-in, with a warning above a "large" case-count threshold
    # ---------------------------------------------------------------------------
    st.divider()
    st.header("6. Sampling")
    enable_sampling = st.checkbox(
        "Enable Sampling", value=bool(_restored("sampling_config", "enabled", False)),
        key=_ck("enable_sampling"),
        help=(
            "Off by default: conformance checking runs on every case. Turn this "
            "on to check only a representative subset instead, which is much "
            "faster on large logs."
        )
    )
    if enable_sampling:
        sample_size = st.number_input(
            "Sample Size (cases)", min_value=50, max_value=1000,
            value=min(max(int(_restored("sampling_config", "total_sample_size", 250)), 50), 1000), step=50,
            key=_ck("sample_size"),
            help="Cases used for conformance. Higher = more accurate but slower."
        )

        # Stratification candidates: binary flag-style columns (e.g. 'purchase',
        # 'add_to_cart') where sample_log_stratified's priority_value=1 actually
        # means something - a non-binary or all-zero column would silently just
        # degrade to a random sample, so those aren't offered.
        exclude_cols = {"case:concept:name", "concept:name", "time:timestamp", "user_id", "session_id"}

        def _has_priority_value(series: pd.Series) -> bool:
            try:
                return (series == 1).any() or (series.astype(str).str.strip() == "1").any()
            except Exception:
                return False

        raw_nunique = _cached_column_nunique(raw_df)[1]
        strata_candidates = [
            c for c in raw_df.columns
            if c not in exclude_cols and raw_nunique[c] == 2 and _has_priority_value(raw_df[c])
        ]

        strata_col1, strata_col2 = st.columns([2, 1])
        with strata_col1:
            strata_options = ["(none - plain random sample)"] + strata_candidates
            default_strata = next((c for c in strata_candidates if c.lower() in {"purchase", "has_purchase"}), strata_options[0])
            restored_strata = _restored("sampling_config", "strata_col", None)
            if restored_config and _restored("sampling_config", "enabled", False):
                # 'case:concept:name' is the "(none)" sentinel - see strata_col below.
                default_strata = restored_strata if restored_strata in strata_candidates else strata_options[0]
            strata_choice = st.selectbox(
                "Prioritise a column when sampling",
                strata_options,
                index=strata_options.index(default_strata),
                key=_ck("strata"),
                help=(
                    "Stratified sampling: reserves part of the sample for cases where "
                    "this column = 1, so rare-but-important cases (e.g. purchases) "
                    "aren't sampled away, instead of a plain random sample across all "
                    "cases. Only binary (0/1-style) columns are offered here, since "
                    "that's what stratification actually prioritises on."
                ),
            )
        with strata_col2:
            max_priority_ratio = st.slider(
                "Max priority share", 0.1, 1.0,
                min(max(float(_restored("sampling_config", "max_priority_ratio", 0.5)), 0.1), 1.0), 0.05,
                key=_ck("max_priority_ratio"),
                help="Upper bound on how much of the sample can be priority cases.",
                disabled=(strata_choice == strata_options[0]),
            )
        # "(none)" needs an explicit non-purchase sentinel, not None/"" - those
        # are falsy, and run_conformance_checking's own fallback then re-checks
        # for a 'purchase' column regardless, silently reintroducing
        # stratification the user just opted out of. 'case:concept:name' is
        # unique per case, so priority-matching against it never hits - the same
        # sentinel that function already falls back to internally.
        strata_col = "case:concept:name" if strata_choice == strata_options[0] else strata_choice
    else:
        sample_size = max(post_cases, 1)
        strata_col = "case:concept:name"
        max_priority_ratio = 0.5
        if post_cases > LARGE_CASE_COUNT_THRESHOLD:
            st.warning(
                f"{post_cases:,} cases will be analysed without sampling. Conformance "
                f"checking - especially State Equation A* - can get slow above "
                f"~{LARGE_CASE_COUNT_THRESHOLD:,} cases. Consider enabling sampling above, "
                "or switching to Token Replay in the sidebar."
            )

    # Run Analysis is a submit button of this form, not a plain st.button below
    # it: Streamlit only commits form values on submit, so a button outside the
    # form ran with the last *applied* values - e.g. a sample size typed in but
    # not applied silently fell back to the 250 default.
    apply_col, run_col = st.columns(2)
    with apply_col:
        applied = st.form_submit_button("Apply Configuration", type="secondary", width='stretch')
    with run_col:
        run_btn = st.form_submit_button("Run Analysis", type="primary", width='stretch')
if applied:
    st.success("Configuration applied.")


def _remove_staged_filter(index: int) -> None:
    steps = list(st.session_state.get(_staged_key, []))
    if 0 <= index < len(steps):
        steps.pop(index)
    st.session_state[_staged_key] = steps


if staged_explorer_steps or _staged_notes:
    with st.container(border=True):
        st.subheader(
            "Filters from the process explorer",
            help=(
                "Added by clicking a step or a transition in the interactive map (Process Maps "
                "tab). They are applied after the Filter Events settings above, in the order "
                "listed, the next time you click Run Analysis.\n\n"
                "'Directly followed by' means the two activities appear back to back in a case, "
                "with no other event in between. An activity that merely comes later does not "
                "count. It is evaluated on the log as filtered by the settings above, so events "
                "removed there don't sit in between."
            ),
        )
        for note in _staged_notes:
            st.caption(note)
        for i, staged_step in enumerate(staged_explorer_steps):
            row_text, row_remove = st.columns([8, 1], vertical_alignment="center")
            row_text.write(f"{i + 1}. {describe_step(staged_step)}")
            row_remove.button(
                "Remove", key=f"{_staged_key}_remove_{i}", on_click=_remove_staged_filter, args=(i,),
            )

current_config = create_analysis_config(
        discovery_algo=discovery_algo,
        noise_threshold=noise_threshold,
        conformance_algo=conformance_algo,
        calculate_precision=calculate_precision,
        sample_size=int(sample_size),
        cores=int(cores),
        enable_sampling=enable_sampling,
        strata_col=strata_col,
        max_priority_ratio=float(max_priority_ratio),
        filter_steps=filter_steps,
        remove_duplicates=remove_duplicates,
        merge_page_views=merge_page_views,
        loop_params=st.session_state[_loop_key],
    )

# ---------------------------------------------------------------------------
# Save the current settings (plus the funnel, if one is set up) as a preset
# ---------------------------------------------------------------------------
def _current_funnel_settings() -> dict | None:
    """The Funnel tab's widgets as funnel settings (for a preset or a saved
    run), or None before that tab has rendered."""
    mode_label = st.session_state.get(_ck("funnel_mode"))
    if not mode_label:
        return None
    segment = st.session_state.get(_ck("funnel_segment"))
    return build_funnel_settings(
        "auto" if mode_label == "Auto-detect from data" else "manual",
        st.session_state.get(_ck("funnel_steps")),
        segment if segment != "None" else None,
    )


with st.expander("Save settings as preset"):
    st.caption(
        "Keeps the sidebar, filter and sampling settings above, the funnel from the "
        "Funnel tab and the activity groups from the Loops & Switches tab, in a small "
        "file you can apply to any later upload from the "
        "sidebar's **Configuration preset**. Settings are those last applied - click "
        "**Apply Configuration** first after changing the filter or sampling."
    )
    _saved_funnel = _current_funnel_settings()
    if _saved_funnel is None:
        st.caption("No funnel is set up yet, so this preset won't include one.")
    elif _saved_funnel["mode"] == "manual" and _saved_funnel["steps"]:
        st.caption("Funnel: " + " → ".join(_saved_funnel["steps"]))
    _saved_loop_params = current_config.get("loop_params") or {}
    if _saved_loop_params.get("group_by_section"):
        st.caption("Loop groups: site sections from the page URLs.")
    elif _saved_loop_params.get("group_col"):
        st.caption(f"Loop groups: the values of '{_saved_loop_params['group_col']}'.")
    elif _saved_loop_params.get("activity_groups"):
        st.caption("Loop groups: " + ", ".join(_saved_loop_params["activity_groups"]))
    preset_c1, preset_c2 = st.columns([3, 1])
    with preset_c1:
        preset_name = st.text_input(
            "Preset name", key="save_preset_name", label_visibility="collapsed",
            placeholder="Preset name (e.g. Acme checkout)",
            value=(st.session_state.get("active_preset") or {}).get("name", ""),
        )
    with preset_c2:
        if st.button("Save preset", width='stretch'):
            try:
                _preset = build_preset(preset_name, current_config, _saved_funnel)
                _preset_id = save_preset(_preset, presets_dir=DEFAULT_PRESETS_DIR)
                st.session_state["preset_download"] = (_preset_id, preset_to_json(_preset))
                st.success(f"Saved preset '{_preset['name']}'.")
            except PresetError as e:
                st.warning(str(e))
    if st.session_state.get("preset_download"):
        _dl_id, _dl_json = st.session_state["preset_download"]
        st.download_button(
            "Download preset file", data=_dl_json, file_name=f"{_dl_id}.preset.json",
            mime="application/json", on_click="ignore",
        )

# ---------------------------------------------------------------------------
# Run analysis when button is pressed
# ---------------------------------------------------------------------------
if run_btn:
    config = current_config

    _, results = _cached_run_full_analysis(df_ready, config)

    if results is None:
        # Run on the same frame the pipeline filtered, to name the step that
        # left no cases (the usual reason a run fails right away).
        emptying = find_emptying_step(df_ready, config.get("filter_steps"))
        if emptying is not None:
            st.error(
                f"Analysis failed: filter {emptying + 1} "
                f"({describe_step(config['filter_steps'][emptying])}) leaves no cases. "
                "Change or remove it, then run again."
            )
        else:
            st.error("Analysis failed. Check the application logs for details.")
        st.stop()

    st.session_state["results"] = results
    st.session_state["df"] = raw_df
    st.session_state["config"] = config
    st.session_state.pop("saved_results_note", None)
    # This run computed loops with the current groups itself.
    st.session_state.pop("loop_result", None)

# ---------------------------------------------------------------------------
# AI conclusion helpers
# ---------------------------------------------------------------------------
# Friendly headline per ai_client.generate_conclusion() error_kind; the raw
# error goes underneath as a caption.
_AI_ERROR_HEADLINES = {
    "not_configured": "No Gemini API key is configured.",
    "sdk_missing": "The google-genai package isn't installed. Install it with `pip install -e '.[ai]'`.",
    "quota_exhausted": "The Gemini quota for this API key is used up. Try again later, or use a key with more quota.",
    "server_busy": "Gemini is busy right now. Try again in a minute.",
    "empty_response": "Gemini returned an empty answer. Try again.",
    "client_error": "Gemini rejected the request. Check the API key and the model name.",
    "other": "The AI conclusion couldn't be generated.",
}

# Characters Streamlit's markdown would turn into formatting - an activity
# name like view_item_list otherwise renders as italics.
_MARKDOWN_SPECIAL_CHARS = re.compile(r"([\\`*_\[\]<>#|~$])")


def _md_escape(text: str) -> str:
    return _MARKDOWN_SPECIAL_CHARS.sub(r"\\\1", text)


def _predictive_log() -> pd.DataFrame | None:
    """The log the propensity model trains and scores on: the raw log with only
    event-level filter_steps applied, and unsampled. Case-selecting filters
    (e.g. a crop at the outcome) would remove the negatives the classifier
    needs, and the pipeline's stratified sample over-represents purchase cases,
    which would inflate every propensity score. Leakage is not a concern
    without the crop: _build_propensity_features already truncates each
    positive case strictly before its first outcome event.

    Cached per raw log/config object, so _propensity_insights' identity check
    on analysis_df keeps hitting across reruns."""
    raw_df = st.session_state.get("df")
    if raw_df is None:
        return None
    config = st.session_state.get("config", {})
    cached = st.session_state.get("predictive_log")
    if cached and cached["raw_df"] is raw_df and cached["config"] is config:
        return cached["df"]
    df = _apply_filter_steps(raw_df, config, event_level_only=True)
    st.session_state["predictive_log"] = {"raw_df": raw_df, "config": config, "df": df}
    return df


def _propensity_insights(analysis_df: pd.DataFrame, model_bundle: dict) -> tuple:
    """(drivers, score summary) for a trained propensity model, computed once
    per model/dataset and reused on later reruns - scoring every in-progress
    case again on each rerun would slow down every widget in the results
    fragment once the AI payload needs it too. Keyed on the log analysis_df
    is made from (see _predictive_source), so a saved run can hand back the
    ones saved with it before analysis_df has been built."""
    cached = st.session_state.get("propensity_insights")
    if cached and cached["model_bundle"] is model_bundle and _insights_match_log(cached):
        return cached["drivers"], cached["summary"]
    drivers = analyze_propensity_drivers(model_bundle)
    summary = summarize_propensity_scores(analysis_df, model_bundle)
    st.session_state["propensity_insights"] = {
        "model_bundle": model_bundle, "source": _predictive_source(),
        "drivers": drivers, "summary": summary,
    }
    return drivers, summary


def _with_loop_result(results: dict) -> dict:
    """results, with the loop analysis the Loops & Switches tab last computed
    (when groups were redefined there) in place of the pipeline's own."""
    loop_result = st.session_state.get("loop_result")
    return {**results, "loop_analysis": loop_result} if loop_result else results


def _collect_ai_payload(results: dict) -> dict:
    """build_ai_payload() over this run's results and whichever follow-up
    analyses the tabs have in session state."""
    model_bundle = st.session_state.get("propensity_model")
    drivers, score_summary = None, None
    if model_bundle and model_bundle.get("model") is not None:
        # Same dataset the Predictive Insights tab trains and scores on.
        analysis_df = _predictive_log()
        drivers, score_summary = _propensity_insights(analysis_df, model_bundle)

    return build_ai_payload(
        results,
        config=st.session_state.get("config"),
        case_grouping=st.session_state.get("case_grouping"),
        reference_conformance=st.session_state.get("reference_conformance_result"),
        funnel_result=st.session_state.get("funnel_result"),
        funnel_segment_result=st.session_state.get("funnel_segment_result"),
        segment_result=st.session_state.get("segment_result"),
        propensity_model=model_bundle,
        propensity_drivers=drivers,
        propensity_summary=score_summary,
    )


def _ai_payload_fingerprint(payload: dict) -> str:
    """Identifies the data a conclusion was generated from, so it can be
    flagged as out of date once any analysis behind it changes."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _render_ai_conclusion(payload: dict, fingerprint: str) -> None:
    st.caption(
        "Sends a digest of this run's results to Gemini and asks for a plain-language "
        "summary, key findings and next steps. The digest holds the aggregate metrics "
        "shown in the tabs above - never case, user or session IDs. Follow-up analyses "
        "(reference-model conformance, funnel by segment, segment comparison, the "
        "predictive model) are included once you've run them in their tab."
    )
    included = [label for key, label in AI_PAYLOAD_SECTION_LABELS.items() if key in payload]
    not_included = [AI_PAYLOAD_SECTION_LABELS[key] for key in payload.get("not_run", [])]
    st.caption("**Included:** " + (", ".join(included) or "nothing yet"))
    if not_included:
        st.caption("**Not run or not available:** " + ", ".join(not_included))
    st.caption(
        "Exact data that will be sent. Activity, segment and category names go out as "
        "they appear in your event log, so check them if they could contain anything sensitive."
    )
    st.json(payload, expanded=False)

    configured = ai_client.is_configured()
    if not configured:
        st.info("Add a `GEMINI_API_KEY` to `.streamlit/secrets.toml` to generate AI conclusions.")
    st.caption(
        "Uses your own Gemini API key, so Google's Gemini API pricing and quota apply to it. "
        "Each click sends one request. It's only retried, or passed to a fallback model, "
        "when Gemini is busy or out of quota."
    )

    language = st.radio(
        "Language",
        options=list(ai_client.LANGUAGES),
        format_func=ai_client.LANGUAGES.get,
        horizontal=True,
        key="ai_language",
    )
    if st.button("Generate AI Conclusion", type="primary", width='stretch', disabled=not configured):
        progress = st.empty()
        with st.spinner("Asking the AI model..."):
            result = ai_client.generate_conclusion(
                payload, language=language, on_progress=lambda message: progress.caption(message),
            )
        progress.empty()
        if result["ok"]:
            st.session_state["ai_conclusion"] = {
                **ai_client.parse_conclusion(result["text"]),
                "language": language,
                "model": result["model_used"] or result["model_requested"],
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "fingerprint": fingerprint,
            }
            st.session_state.pop("ai_conclusion_error", None)
        else:
            st.session_state["ai_conclusion_error"] = result

    error = st.session_state.get("ai_conclusion_error")
    if error:
        st.error(_AI_ERROR_HEADLINES.get(error["error_kind"], _AI_ERROR_HEADLINES["other"]))
        details = error.get("error") or ""
        if error.get("models_tried"):
            details += f" (tried: {', '.join(error['models_tried'])})"
        st.caption(f"Details: {details}")

    conclusion = st.session_state.get("ai_conclusion")
    if conclusion:
        if conclusion["fingerprint"] != fingerprint:
            st.warning(
                "The results have changed since this conclusion was generated. Generate "
                "it again to match them - until then, it's left out of the PDF and HTML reports."
            )
        st.markdown("**Summary**")
        for paragraph in conclusion["summary"].split("\n\n"):
            if paragraph.strip():
                st.markdown(_md_escape(paragraph.strip()))
        if conclusion["key_findings"]:
            st.markdown("**Key findings**")
            st.markdown("\n".join(f"- {_md_escape(f)}" for f in conclusion["key_findings"]))
        if conclusion["next_steps"]:
            st.markdown("**Next steps**")
            st.markdown("\n".join(f"{i}. {_md_escape(s)}" for i, s in enumerate(conclusion["next_steps"], start=1)))
        st.caption(
            f"Generated by {conclusion['model']} on {conclusion['generated_at']}, in "
            f"{ai_client.LANGUAGES.get(conclusion['language'], conclusion['language'])}. "
            "AI-generated - check it against the tabs above before sharing it."
        )


# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------
def _has_process_graph(results: dict) -> bool:
    graph = results.get("process_graph") or {}
    return any(n["kind"] == "activity" for n in graph.get("nodes", []))


def _render_static_process_maps(results: dict) -> None:
    viz = results.get("visualizations", {})
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Happy Path")
        st.caption("Most frequent variant - the intended customer journey.")
        hp = viz.get("happy_path")
        if hp and os.path.exists(hp):
            st.image(hp, width='stretch')
            _svg_download_button(hp, key="dl_svg_happy_path")
        else:
            st.info("Happy path image not available. Check that Graphviz is installed.")

    with col2:
        st.subheader("Main Process Flow")
        st.caption("Top-K variants combined, showing common deviations.")
        mf = viz.get("bottlenecks")
        if mf and os.path.exists(mf):
            st.image(mf, width='stretch')
            _svg_download_button(mf, key="dl_svg_main_flow")
        else:
            st.info("Main flow image not available.")


def _selection_in_graph(selection: dict | None, graph: dict) -> dict | None:
    """The component keeps its last click across reruns, so a node or edge
    hidden since by the sliders (or by a newer run) must not stay selected."""
    if not selection:
        return None
    if selection.get("type") == "node":
        return selection if any(n["id"] == selection.get("id") for n in graph["nodes"]) else None
    if selection.get("type") == "edge":
        pair = (selection.get("source"), selection.get("target"))
        return selection if any((e["source"], e["target"]) == pair for e in graph["edges"]) else None
    return None


def _describe_selection(selection: dict, graph: dict) -> str:
    n_cases = graph.get("n_cases") or 0
    unit = graph.get("time_unit", "minutes")
    if selection["type"] == "node":
        share = f" ({selection['cases'] / n_cases:.0%} of cases)" if n_cases else ""
        return f"**{selection['label']}** - {selection['cases']:,} cases{share}, {selection['events']:,} events."
    text = (
        f"**{selection['source']} → {selection['target']}** - happened {selection['frequency']:,} times "
        f"in {selection['cases']:,} cases."
    )
    if selection.get("mean_time") is not None:
        text += f" Mean {selection['mean_time']:.1f} {unit}, median {selection['median_time']:.1f} {unit}."
    return text


def _render_process_explorer(results: dict) -> None:
    graph = results["process_graph"]
    n_activities = sum(1 for n in graph["nodes"] if n["kind"] == "activity")

    c_act, c_edge, c_metric = st.columns([1, 1, 1])
    activity_pct = c_act.slider(
        "Activities shown", 10, 100, 40, step=5, format="%d%%", key="explorer_activity_pct",
        help=(
            "Share of activities shown, most frequent first. Raise it to see rarer steps. "
            "The happy path is always shown in full."
        ),
    )
    edge_pct = c_edge.slider(
        "Connections shown", 10, 100, 100, step=5, format="%d%%", key="explorer_edge_pct",
        help=(
            "Share of the connections between the shown activities, most frequent first. "
            "Lower it to declutter a busy map. Happy path connections always stay."
        ),
    )
    metric_label = c_metric.radio(
        "Connections show", ["Frequency", "Mean time"], horizontal=True, key="explorer_metric",
        help="Connection width is always how often it happened. Mean time also colours it, blue (fast) to red (slow).",
    )
    pruned = prune_process_graph(graph, activity_pct, edge_pct)
    shown = sum(1 for n in pruned["nodes"] if n["kind"] == "activity")
    st.caption(
        f"Showing {shown} of {n_activities} activities, for the {graph['n_cases']:,} cases "
        "in this run (after filtering and sampling). The happy path is highlighted."
    )

    result = render_process_explorer(
        pruned, key="process_explorer", height=650,
        metric="time" if metric_label == "Mean time" else "frequency",
    )
    selection = _selection_in_graph(result.selection, pruned)

    if not selection:
        st.caption("Click an activity or a connection to see its details and filter on it.")
        return
    st.markdown(_describe_selection(selection, graph))
    # Actions that would leave no cases (given the filters as they stand) are
    # offered greyed out rather than hidden, with the reason on hover. Skipped
    # when the current filters already leave nothing - the Filter Events
    # section says so, and every action would look blocked.
    blocked = {}
    if not _filters_empty:
        blocked = _cached_blocked_actions(_filtered_preview_df, selection)[1]
    for action_id, label in available_actions(selection):
        if st.button(
            label, key=f"explorer_action_{action_id}", disabled=blocked.get(action_id, False),
            help="Would remove every case, so the run would fail." if blocked.get(action_id) else None,
        ):
            st.session_state[_staged_key] = add_step(
                list(st.session_state.get(_staged_key, [])), build_step(action_id, selection)
            )
            st.toast("Filter added - see 'Filters from the process explorer' above Run Analysis. "
                     "Click Run Analysis to apply it.")
            st.rerun()


@st.fragment
def _render_results_tabs():
    results = st.session_state.get("results")
    if not results:
        st.info("Configure the filter and sampling options above and click **Run Analysis**.")
        st.stop()

    # Load messages expander
    load_messages = st.session_state.get("load_messages", [])
    if load_messages:
        with st.expander("Data loading messages", expanded=False):
            for msg in load_messages:
                st.text(msg)

    # Top-level metrics strip
    report_extras = {}
    summary = results.get("log_summary", {})
    if summary:
        c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.2])
        c1.metric("Cases", f"{summary.get('Number of Cases', 0):,}")
        c2.metric("Events", f"{summary.get('Number of Events', 0):,}")
        c3.metric("Activities", summary.get("Number of Unique Activities", 0))
        c4.metric("Duration (days)", summary.get("Total Duration (Days)", 0))
        # The report is built only when clicked (data=callable), not on every
        # rerun of this fragment, so a tab switch doesn't pay for it.
        # on_click="ignore": downloading doesn't need a rerun either.
        with c5:
            st.download_button(
                "Download Full Report",
                # The AI conclusion is only known further down this run (it can
                # be generated on this very rerun), so it's filled into
                # report_extras there. The callable runs after the run finishes,
                # outside it, which is why it reads a plain dict and not
                # st.session_state.
                data=lambda: generate_html_report(
                    report_extras.get("results", results), ai_conclusion=report_extras.get("ai_conclusion")
                ),
                file_name="prox_report.html",
                mime="text/html",
                width='stretch',
                on_click="ignore",
            )

        event_log_df = st.session_state.get("df")
        active_source_dataset_id = st.session_state.get("active_source_dataset_id")
        if event_log_df is not None:
            with st.expander("Save Event Log to Library"):
                st.caption(
                    "Register this run's event log so you can pick it back up later "
                    "from Step 1 → **Load saved run**, without re-running conformance "
                    "checks or other configurables. Analyses run in the tabs below "
                    "(funnel, segment comparison, predictive model, ...) are kept too - "
                    "save again after running more to add them. Useful when saving "
                    "separate runs for different clients."
                )
                if active_source_dataset_id:
                    st.caption(
                        f"This event log is already cached as '{active_source_dataset_id}' - "
                        "saving will link to that cache instead of storing a second copy."
                    )
                save_c1, save_c2 = st.columns([3, 1])
                with save_c1:
                    save_label = st.text_input(
                        "Label (e.g. client name)",
                        value=st.session_state.get("active_saved_run_label") or active_source_dataset_id or "",
                        key="save_run_label",
                        label_visibility="collapsed",
                        placeholder="Label (e.g. client name)",
                    )
                with save_c2:
                    if st.button("Save to Library", width='stretch'):
                        if not save_label.strip():
                            st.warning("Enter a label first.")
                        else:
                            analyses = {
                                key: st.session_state[key] for key in SAVED_ANALYSIS_KEYS
                                if st.session_state.get(key) is not None
                            }
                            # The pipeline's own funnel (the Funnel tab's default) is
                            # already in the results. A separate copy would no longer be
                            # that same object once loaded, which the AI payload takes
                            # to mean a user-defined funnel (see ai_payload.build_ai_payload).
                            if analyses.get("funnel_result") is results.get("funnel_analysis"):
                                analyses.pop("funnel_result")
                            if "loop_result" in analyses:
                                analyses["loop_params"] = st.session_state.get(_ck("loop_params"))
                            insights = st.session_state.get("propensity_insights")
                            if (insights and insights["model_bundle"] is analyses.get("propensity_model")
                                    and _insights_match_log(insights)):
                                analyses["propensity_insights"] = {
                                    "drivers": insights["drivers"], "summary": insights["summary"],
                                }
                            manifest = save_run(
                                event_log_df,
                                save_label.strip(),
                                st.session_state.get("case_grouping", "user"),
                                source_dataset_id=active_source_dataset_id,
                                save_dir=DEFAULT_SAVED_RUNS_DIR,
                                config=st.session_state.get("config"),
                                results=results,
                                analyses=analyses,
                                funnel=_current_funnel_settings(),
                            )
                            if manifest.get("analyses_updated"):
                                st.success(
                                    f"Updated '{manifest['label']}' ({manifest.get('saved_at', '?')}) with the "
                                    "analyses now in its tabs (funnel, segment comparison, predictive model, ...). "
                                    "Same event log and settings, so no second entry was added."
                                )
                            elif manifest.get("already_saved"):
                                st.info(
                                    f"This exact run (same event log and settings) is already saved as "
                                    f"'{manifest['label']}' ({manifest.get('saved_at', '?')}) - not adding a duplicate."
                                )
                            else:
                                st.success(
                                    f"Saved as '{manifest['label']}', with its settings and results. "
                                    "Load it later from Step 1 → **Load saved run**."
                                )
            # data=callable: the CSV is serialized only on click, not on every
            # fragment rerun (slow on a large log). on_click="ignore": no rerun.
            st.download_button(
                "Save event log as CSV",
                data=lambda: event_log_df.to_csv(index=False).encode("utf-8"),
                file_name="prox_event_log.csv",
                mime="text/csv",
                on_click="ignore",
                help="Download the event log used for this run as a CSV, for a "
                     "one-off copy. To pick it back up in-app later, use "
                     "'Save Event Log to Library' above instead.",
            )

    st.divider()

    (tab_map, tab_variants, tab_loops, tab_bottlenecks, tab_conf, tab_funnel, tab_biz, tab_sessions,
     tab_segments, tab_predictive) = st.tabs(
        [
            "Process Maps",
            "Variants",
            "Loops & Switches",
            "Bottlenecks",
            "Conformance",
            "Funnel",
            "Business Insights",
            "Session Insights",
            "Segment Comparison",
            "Predictive Insights",
        ],
        # on_change="rerun" makes the tabs a stateful widget: the active tab is
        # tracked via `key` and survives reruns triggered by other widgets (e.g.
        # clicking "Run Funnel Analysis" inside the Funnel tab). Without it,
        # tabs default to on_change="ignore", which doesn't track state at all -
        # every rerun snaps back to the first tab, regardless of what the user
        # was looking at. As a side effect, only the currently open tab's block
        # actually executes each rerun (lazy execution) instead of all seven -
        # each tab's content still renders correctly once you click into it.
        key="active_results_tab",
        on_change="rerun",
    )

    # ---------------------------------------------------------------------------
    # Tab 1: Process Maps
    # ---------------------------------------------------------------------------
    with tab_map:
        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Variant**: the exact sequence of activities a case followed. Two cases
  with identical activity sequences are the same variant, regardless of how
  long each step took.
- **Happy Path**: the single most frequent variant in the log - the most
  common way a case actually travels through the process.
- **Main Process Flow**: the top-K most frequent variants merged into one
  diagram, so you can see common deviations from the happy path alongside it
  rather than just the one dominant route.
- **Directly follows**: activity B comes immediately after activity A in a
  case, with nothing in between. Each arrow in the interactive map is one
  such transition; its width is how often it happened.
            """
            )
        has_explorer = _has_process_graph(results)
        view = st.radio(
            "View",
            ["Interactive", "Static (BPMN)"],
            index=0 if has_explorer else 1,
            horizontal=True,
            key="process_map_view",
            help=(
                "Interactive: a clickable flow of the activities and transitions actually seen "
                "in the log, with the happy path highlighted. Static (BPMN): the discovered "
                "process model as an image, also used in the downloadable reports."
            ),
        )
        if view == "Interactive":
            if has_explorer:
                _render_process_explorer(results)
            else:
                st.info(
                    "This run has no interactive map data (it was saved before the explorer "
                    "existed, or the log had no usable timestamps). Showing the static maps."
                )
                _render_static_process_maps(results)
        else:
            _render_static_process_maps(results)

    # ---------------------------------------------------------------------------
    # Tab 2: Variants
    # ---------------------------------------------------------------------------
    with tab_variants:
        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Variant**: the exact sequence of activities a case followed. Cases with
  the same sequence of activities count as one variant, however long each
  case took.
- **Top 5 / Top 10 Coverage**: the share of all cases accounted for by the
  5 or 10 most frequent variants. Low coverage means the process has a long
  tail of one-off paths rather than a few dominant routes.
- **Frequency / Percentage**: how many cases followed a given variant, and
  what share of all cases that is.
- **Num Activities**: the number of steps in that variant's sequence.
- **Route**: a variant cut off at the first purchase, so a visitor who
  bought and one who didn't but took the same steps count as the same
  route. This is what makes a conversion rate per route meaningful; on
  whole-case variants, any variant containing the purchase step would
  trivially convert at 100%.
- **Conversion Rate / Revenue**: per route, the share of its cases that
  purchased, and the revenue those purchases brought in (total, share of
  all revenue, and per case). Purchase and revenue detection follow the
  same settings as Business Insights.
            """
            )
        vp = results.get("performance", {}).get("variant_performance", {})
        if vp:
            total_v = vp.get("total_variants", 0)
            coverage = vp.get("variant_coverage", {})

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Variants", total_v)
            c2.metric("Top 5 Coverage", f"{coverage.get('top_5_coverage', 0):.1f}%")
            c3.metric("Top 10 Coverage", f"{coverage.get('top_10_coverage', 0):.1f}%")

            top = vp.get("top_variants", {})
            if top:
                var_df = pd.DataFrame.from_dict(top, orient="index")
                var_df.index.name = "Variant"
                show_cols = [c for c in ["frequency", "percentage", "num_activities"] if c in var_df.columns]
                st.dataframe(var_df[show_cols], width='stretch')

            variant_outcomes = results.get("variant_outcomes")
            st.subheader("Conversion and revenue per route")
            if variant_outcomes and variant_outcomes.get("routes"):
                vo_summary = variant_outcomes["summary"]
                st.caption(
                    "Each route is a variant cut off at the first purchase, so buyers and "
                    "non-buyers who took the same steps share a route and the conversion rate "
                    "compares routes rather than outcomes. Most frequent routes first; "
                    "click a column header to sort."
                )
                has_revenue = "total_revenue" in vo_summary
                m1, m2, m3 = st.columns(3)
                m1.metric("Overall Conversion", f"{vo_summary['overall_conversion_rate']:.1f}%")
                m2.metric("Routes", f"{vo_summary['total_routes']:,}")
                m3.metric(
                    "Top Routes' Share of Revenue" if has_revenue else "Top Routes' Share of Cases",
                    f"{vo_summary['top_n_revenue_coverage' if has_revenue else 'top_n_case_coverage']:.1f}%",
                )
                vo_df = pd.DataFrame.from_dict(variant_outcomes["routes"], orient="index")
                vo_df.index.name = "Route"
                vo_df = vo_df.rename(columns={
                    "cases": "Cases", "case_share": "Case Share (%)", "conversions": "Conversions",
                    "conversion_rate": "Conversion Rate (%)", "revenue": "Revenue",
                    "revenue_share": "Revenue Share (%)", "revenue_per_case": "Revenue per Case",
                    "revenue_per_conversion": "Revenue per Conversion",
                })
                st.dataframe(vo_df.round(2), width='stretch')
            else:
                st.info(
                    "Conversion and revenue per route need purchase events in the log (an activity "
                    "matching the purchase values, or a purchase flag column)."
                )
        else:
            st.info("No variant data available.")

    # ---------------------------------------------------------------------------
    # Tab: Loops & Switches
    # ---------------------------------------------------------------------------
    with tab_loops:
        st.caption(
            "Repeat and switch behaviour within a case: going back to the previous activity, "
            "visiting the same activity again, and moving between groups of activities you "
            "define. The process map shows these loops as arrows; this tab measures them."
        )
        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Back-navigation**: a return to the previous activity, A -> B -> A with
  A and B different - e.g. a product page, then back to the list.
- **Repeat visit**: an activity seen again later in the same case, however
  many steps later. Includes **immediate repeats** (A -> A).
- **% of Cases**: the share of all cases with at least one such event. For
  a repeated activity, **% of its cases repeating** is the share of the
  cases that have that activity at all.
- **After a loop**: the activity right after the return (or the repeat
  visit), or **(exit)** when the case ends there.
- **Position**: where in its case the loop happens - in the early, middle
  or late third of the case's events.
- **Group switch**: a move from one group of activities to another.
  Activities in no group are skipped - or, if you choose, count as one
  more group, "(other)" - and consecutive events in the same group count
  as one visit.
- **Switch back**: returning to the group just left (G1 -> G2 -> G1) -
  back-navigation at group level.
- **With page URLs** (e.g. GA4's page_location), each back-navigation is
  also split by URL: **to the same URL** (a real step back), **to another
  URL** (the same kind of page, a different one - product A, the list,
  then product B: comparing rather than going back) or **within one page**
  (all three events on one URL: an in-page event, not a page change).
- **Loops between pages**: the same analysis on page visits instead of
  events. Consecutive events on one page are one visit, so it finds the
  loops event names hide - e.g. between content pages that are all
  page_view. Paths are cleaned (no domain, query string or fragment) and
  IDs can be collapsed to {id}, so all product pages read as one.
- **Site section**: the part of the site a page belongs to - by your
  section rules, else the path's first segment.
            """
            )
        st.info(LOOP_INFERENCE_NOTE.replace(" -> ", " → "))

        loop_purchase_values = (
            st.session_state.get("config", {}).get("business_params", {}).get("purchase_values")
        )
        url_log = results.get("processed_log")
        if url_log is not None:
            url_loop = st.session_state.get(_ck("loop_params")) or {}
            url_core_cols = {"case:concept:name", "concept:name", "time:timestamp", "user_id", "session_id"}
            url_col_options = ["(none)"] + [
                c for c in url_log.columns
                if c not in url_core_cols and not str(c).startswith("_")
                and (pd.api.types.is_string_dtype(url_log[c]) or isinstance(url_log[c].dtype, pd.CategoricalDtype))
            ]
            current_url_col = (
                url_loop["url_col"] if "url_col" in url_loop else detect_url_column(url_log.columns)
            )
            with st.expander("Page URLs", expanded=False):
                st.caption(
                    "With a column holding each event's URL, back-navigation is split by URL and "
                    "loops are also measured between pages. Only the path is used - no domain, "
                    "query string or fragment, which can hold personal data."
                )
                url_choice = st.selectbox(
                    "URL column", url_col_options, key=_ck("loop_url_col"),
                    index=url_col_options.index(current_url_col) if current_url_col in url_col_options else 0,
                    help="Detected automatically when the log has page_location, page_url or page_path.",
                )
                url_collapse = st.checkbox(
                    "Collapse IDs in paths to {id}", value=bool(url_loop.get("collapse_ids", True)),
                    key=_ck("loop_collapse_ids"),
                    help=(
                        "Path segments that are numbers, UUIDs, long hex strings or contain 5+ digits in a "
                        "row become {id}, so /p/123 and /p/456 are one page. Off: every product is its "
                        "own page. Doesn't affect the same-URL / another-URL split, which compares exact paths."
                    ),
                )
                url_rules_text = st.text_area(
                    "Path rules (optional)", value=format_url_rules_text(url_loop.get("url_rules")),
                    key=_ck("loop_url_rules"),
                    placeholder="^/(nl|en)(/|$) => /\n^/p/[^/]+$ => /p/{slug}",
                    help=(
                        "One rule per line: regex => replacement, applied in order to each path "
                        "(lower case, starting with /). Use them to drop a language prefix or to "
                        "treat all pages of one template as one page."
                    ),
                )
                url_sections_text = st.text_area(
                    "Site sections (optional)", value=format_sections_text(url_loop.get("sections")),
                    key=_ck("loop_url_sections"),
                    placeholder="Product = ^/p/\nCategory = ^/c/\nCheckout = ^/(cart|checkout)",
                    help=(
                        "One per line: section name = regex, matched against the path after the rules. "
                        "A page matching none gets its path's first segment ('home' for /). Used when "
                        "switches are grouped by site section."
                    ),
                )
                parsed_rules, rule_errors = parse_url_rules_text(url_rules_text)
                parsed_sections, section_errors = parse_sections_text(url_sections_text)
                for err in rule_errors + section_errors:
                    st.warning(err)
                if st.button("Apply URL Settings", width='stretch', disabled=bool(rule_errors or section_errors)):
                    url_params = {
                        "url_col": None if url_choice == "(none)" else url_choice,
                        "collapse_ids": url_collapse,
                        "url_rules": parsed_rules,
                        "sections": parsed_sections,
                    }
                    new_loop_params = {**url_loop, **url_params}
                    if url_params["url_col"] is None:
                        new_loop_params.pop("group_by_section", None)
                    st.session_state[_ck("loop_params")] = new_loop_params
                    st.session_state["loop_result"] = analyze_loops(
                        url_log, purchase_values=loop_purchase_values,
                        **resolve_loop_params(new_loop_params, url_log.columns),
                    )

        loops = st.session_state.get("loop_result") or results.get("loop_analysis")
        if not loops or not loops.get("summary"):
            st.info(
                "This run has no loop data (it was saved before loop analysis existed). "
                "Run the analysis again to add it."
            )
        else:
            loop_summary = loops["summary"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Cases with Back-navigation", f"{loop_summary['back_nav_case_share']:.1f}%")
            c2.metric("Cases with Repeat Visits", f"{loop_summary['repeat_case_share']:.1f}%")
            c3.metric("Back-navigation Events", f"{loop_summary['back_nav_events']:,}")
            c4.metric(
                "Repeat-visit Events", f"{loop_summary['repeat_events']:,}",
                help=f"Of which {loop_summary['self_loop_events']:,} immediate repeats (A -> A).",
            )
            page_loops = loops.get("page_loops") or {}
            if "back_nav_same_url_events" in loop_summary:
                u1, u2, u3 = st.columns(3)
                u1.metric(
                    "Cases Going Back to the Same URL", f"{loop_summary['back_nav_same_url_case_share']:.1f}%",
                    help="A -> B -> A where the second A is on the same URL as the first: a real step back.",
                )
                u2.metric(
                    "Cases Moving to Another URL", f"{loop_summary['back_nav_other_url_case_share']:.1f}%",
                    help="A -> B -> A on different URLs: the same kind of page, another one - e.g. product A, "
                         "the list, then product B. Comparing, not going back.",
                )
                u3.metric(
                    "Cases with It Within One Page", f"{loop_summary['back_nav_in_page_case_share']:.1f}%",
                    help="A, B and A all on one URL: an event on the page, not a page change.",
                )
                st.caption(
                    f"By the URLs in '{page_loops.get('url_col', 'the URL column')}'. "
                    f"{loop_summary['back_nav_unknown_url_events']:,} back-navigation events have no URL to compare."
                )

            st.subheader("Back-navigation (A → B → A)")
            if loops.get("back_navigation"):
                bn_df = pd.DataFrame.from_dict(loops["back_navigation"], orient="index")
                bn_df.index = bn_df.index.str.replace(" -> ", " → ")
                bn_df.index.name = "Pattern"
                st.dataframe(
                    bn_df.rename(columns={
                        "occurrences": "Occurrences", "cases": "Cases", "case_share": "% of Cases",
                        "same_url": "To the Same URL", "other_url": "To Another URL", "in_page": "Within One Page",
                    }).round(1),
                    width='stretch',
                )
            else:
                st.info("No back-navigation in this log.")

            st.subheader("Repeated activities")
            if loops.get("repeats"):
                rep_df = pd.DataFrame.from_dict(loops["repeats"], orient="index")
                rep_df.index.name = "Activity"
                st.dataframe(
                    rep_df.rename(columns={
                        "cases_with_activity": "Cases with Activity", "repeat_cases": "Cases Repeating",
                        "repeat_case_share": "% of Its Cases Repeating", "repeat_events": "Repeat Events",
                        "self_loop_events": "Immediate Repeats", "back_nav_returns": "Back-navigation Returns",
                        "visits_per_case": "Visits per Case", "same_url_repeat_events": "Repeats on the Same URL",
                        "distinct_urls_per_case": "Distinct URLs per Case",
                    }).round(2),
                    width='stretch',
                )
            else:
                st.info("No activity is visited more than once within a case.")

            st.subheader("What happens after a loop")
            loop_kind_labels = {"Back-navigation": "back_navigation", "Any repeat visit": "repeat"}
            if "back_navigation_same_url" in loops.get("after_loop", {}):
                loop_kind_labels["Back to the same URL"] = "back_navigation_same_url"
                loop_kind_labels["To another URL"] = "back_navigation_other_url"
            loop_kind = loop_kind_labels[st.radio(
                "Loop", list(loop_kind_labels), horizontal=True, key="loop_after_kind",
            )]
            after = loops.get("after_loop", {}).get(loop_kind, {})
            if after.get("loops"):
                a1, a2, a3 = st.columns(3)
                a1.metric("Loops", f"{after['loops']:,}")
                a2.metric("Ends the Case", f"{after['exit_share']:.1f}%",
                          help="Share of these loops that are the case's last event.")
                a3.metric("Average Step", f"{after['mean_step']:.1f}",
                          help="The loop event's position in its case, counting from 1.")
                n1, n2 = st.columns(2)
                with n1:
                    st.caption("Next activity")
                    next_df = pd.DataFrame.from_dict(after["next_activity"], orient="index")
                    next_df.index.name = "Next Activity"
                    st.dataframe(
                        next_df.rename(columns={"count": "Count", "share": "Share (%)"}).round(1),
                        width='stretch',
                    )
                with n2:
                    st.caption("Position in the journey (% of loops)")
                    position = after["position"]
                    st.bar_chart(pd.Series(
                        [position["early"], position["middle"], position["late"]],
                        index=pd.Index(["1. Early", "2. Middle", "3. Late"], name="Third of the case"),
                        name="% of loops",
                    ))
            else:
                st.info("No loops of this kind in this log.")

            outcomes = (loops.get("outcomes") or {}).get(loop_kind)
            if outcomes:
                o1, o2 = st.columns(2)
                o1.metric(
                    "Conversion with this loop", f"{outcomes['with']['conversion_rate']:.1f}%",
                    delta=f"{outcomes['with']['conversion_rate'] - outcomes['without']['conversion_rate']:+.1f} pp",
                    help=f"{outcomes['with']['cases']:,} cases.",
                )
                o2.metric(
                    "Conversion without it", f"{outcomes['without']['conversion_rate']:.1f}%",
                    help=f"{outcomes['without']['cases']:,} cases.",
                )
                st.caption(
                    "An association, not a cause: longer journeys have more room for both loops "
                    "and a purchase."
                )

            st.subheader("Loops between pages")
            page_summary = page_loops.get("summary")
            if page_summary:
                st.caption(
                    f"The same analysis on page visits from '{page_loops['url_col']}': consecutive events "
                    "on one page count as one visit"
                    + (", and IDs in paths are collapsed to {id}" if page_loops.get("collapse_ids") else "")
                    + f". {page_summary['page_visits']:,} visits over {page_summary['distinct_pages']:,} pages; "
                    f"{page_summary['events_without_url']:,} events have no URL and are left out."
                )
                p1, p2, p3 = st.columns(3)
                p1.metric("Cases with Page Back-navigation", f"{page_summary['back_nav_case_share']:.1f}%",
                          help="Page A -> page B -> page A.")
                p2.metric("Cases Revisiting a Page", f"{page_summary['repeat_case_share']:.1f}%")
                p_after = (page_loops.get("after_loop") or {}).get("back_navigation") or {}
                if p_after.get("loops"):
                    p3.metric("Page Back-navigations Ending the Case", f"{p_after['exit_share']:.1f}%")
                pb1, pb2 = st.columns(2)
                with pb1:
                    st.caption("Page back-navigation (A → B → A)")
                    if page_loops.get("back_navigation"):
                        pbn_df = pd.DataFrame.from_dict(page_loops["back_navigation"], orient="index")
                        pbn_df.index = pbn_df.index.str.replace(" -> ", " → ")
                        pbn_df.index.name = "Pages"
                        st.dataframe(
                            pbn_df.rename(columns={
                                "occurrences": "Occurrences", "cases": "Cases", "case_share": "% of Cases",
                            }).round(1),
                            width='stretch',
                        )
                    else:
                        st.info("No page back-navigation.")
                with pb2:
                    st.caption("Pages visited again")
                    if page_loops.get("repeats"):
                        prep_df = pd.DataFrame.from_dict(page_loops["repeats"], orient="index")
                        prep_df.index.name = "Page"
                        st.dataframe(
                            prep_df[["repeat_case_share", "repeat_events", "visits_per_case"]].rename(columns={
                                "repeat_case_share": "% of Its Cases Revisiting", "repeat_events": "Repeat Visits",
                                "visits_per_case": "Visits per Case",
                            }).round(2),
                            width='stretch',
                        )
                    else:
                        st.info("No page is visited twice within a case.")
                if p_after.get("loops"):
                    st.caption("Next page after a page back-navigation")
                    pnext_df = pd.DataFrame.from_dict(p_after["next_activity"], orient="index")
                    pnext_df.index.name = "Next Page"
                    st.dataframe(
                        pnext_df.rename(columns={"count": "Count", "share": "Share (%)"}).round(1),
                        width='stretch',
                    )
                p_outcomes = (page_loops.get("outcomes") or {}).get("back_navigation")
                if p_outcomes:
                    st.caption(
                        f"Conversion with page back-navigation: {p_outcomes['with']['conversion_rate']:.1f}% "
                        f"({p_outcomes['with']['cases']:,} cases), without: "
                        f"{p_outcomes['without']['conversion_rate']:.1f}% ({p_outcomes['without']['cases']:,} cases)."
                    )
            else:
                st.info(
                    "No page URLs in this analysis. Pick the column with each event's URL under "
                    "**Page URLs** at the top of this tab."
                )

            st.subheader("Switches between groups")
            st.caption(
                "Group activities the way your site is organised (e.g. menu navigation vs. "
                "search), or use a column's values (e.g. category), then see how often cases "
                "move between them. To compare segments, use **Segment Comparison**: it includes "
                "these shares per segment, with the groups defined here."
            )
            processed_log = results.get("processed_log")
            if processed_log is None:
                st.info("This run has no stored event log to analyse switches on. Run the analysis again.")
            else:
                # The widgets start from the groups the next run will use - those
                # last analysed here, or restored from a preset or saved run.
                current_loop = st.session_state.get(_ck("loop_params")) or {}
                loop_activities = sorted(processed_log["concept:name"].dropna().astype(str).unique().tolist())
                loop_nunique = _cached_column_nunique(processed_log)[1]
                loop_exclude_cols = {"case:concept:name", "concept:name", "time:timestamp", "user_id", "session_id"}
                loop_group_cols = [
                    c for c in processed_log.columns
                    if c not in loop_exclude_cols and 2 <= loop_nunique.get(c, 0) <= 50
                ]

                loop_url_col = resolve_loop_params(current_loop, processed_log.columns)["url_col"]
                group_modes = ["Activity groups", "A column's values", "Site sections (from URLs)"]
                group_mode = st.radio(
                    "Groups from", group_modes, horizontal=True, key=_ck("loop_group_mode"),
                    index=(
                        2 if current_loop.get("group_by_section")
                        else 1 if current_loop.get("group_col") in loop_group_cols else 0
                    ),
                    help=(
                        "Activity groups: name each group and pick its activities. A column's "
                        "values: each value of the column (e.g. each category) is a group. Site "
                        "sections: the part of the site each event's URL is in - set the URL "
                        "column and section rules under Page URLs."
                    ),
                )

                loop_params = None
                if group_mode == group_modes[0]:
                    current_groups = list((current_loop.get("activity_groups") or {}).items())
                    n_groups = st.number_input(
                        "Number of groups", min_value=1, max_value=8,
                        value=max(2, len(current_groups)), key=_ck("loop_group_count"),
                    )
                    groups = {}
                    for i in range(int(n_groups)):
                        default_name, default_acts = current_groups[i] if i < len(current_groups) else (f"Group {i + 1}", [])
                        g1, g2 = st.columns([1, 3])
                        name = g1.text_input(f"Group {i + 1} name", value=default_name, key=_ck(f"loop_group_name_{i}"))
                        acts = g2.multiselect(
                            f"Group {i + 1} activities", loop_activities,
                            default=[a for a in default_acts if a in loop_activities],
                            key=_ck(f"loop_group_acts_{i}"),
                        )
                        if name.strip() in groups:
                            st.warning(f"Group name '{name.strip()}' is used twice - give each group its own name.")
                        groups[name.strip()] = acts
                    loop_params = {"activity_groups": groups, "group_col": None}
                elif group_mode == group_modes[2]:
                    if loop_url_col:
                        st.caption(
                            f"Sections from the URLs in '{loop_url_col}': by your section rules under "
                            "**Page URLs**, else each path's first segment."
                        )
                        loop_params = {"activity_groups": {}, "group_col": None, "group_by_section": True}
                    else:
                        st.info("No URL column - pick one under **Page URLs** at the top of this tab.")
                elif loop_group_cols:
                    group_col = st.selectbox(
                        "Column", loop_group_cols, key=_ck("loop_group_col"),
                        index=(
                            loop_group_cols.index(current_loop["group_col"])
                            if current_loop.get("group_col") in loop_group_cols else 0
                        ),
                        help="Columns with 2-50 distinct values.",
                    )
                    loop_params = {"activity_groups": {}, "group_col": group_col}
                else:
                    st.info("No suitable column: a group column needs 2-50 distinct values.")

                if loop_params:
                    loop_params["include_ungrouped"] = st.checkbox(
                        f"Count everything else as an '{OTHER_GROUP}' group",
                        value=bool(current_loop.get("include_ungrouped")),
                        key=_ck("loop_include_ungrouped"),
                        help=(
                            "Off: activities in no group (or events with no value in the column) are "
                            "skipped, so a switch is a move straight from one of your groups to "
                            "another, whatever happens in between. On: they form a group of their "
                            f"own, so moves into and out of them count too, and G1 -> {OTHER_GROUP} -> G1 "
                            "counts as a switch back - the loops that run outside your groups. "
                            "With this on, one group is enough."
                        ),
                    )

                if loop_params and st.button("Analyse Switches", width='stretch'):
                    # Keep the URL settings from Page URLs; the group settings are the ones above.
                    loop_params = {
                        **{k: current_loop[k] for k in URL_PARAM_KEYS if k in current_loop and k != "group_by_section"},
                        **loop_params,
                    }
                    st.session_state[_ck("loop_params")] = loop_params
                    st.session_state["loop_result"] = analyze_loops(
                        processed_log, purchase_values=loop_purchase_values,
                        **resolve_loop_params(loop_params, processed_log.columns),
                    )
                    loops = st.session_state["loop_result"]

                for err in loops.get("errors", []):
                    st.warning(err)

                switches = loops.get("group_switches")
                if switches:
                    sw = switches["summary"]
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Cases Switching Group", f"{sw['switch_case_share']:.1f}%")
                    s2.metric("Cases Switching Back", f"{sw['return_case_share']:.1f}%",
                              help="Returning to the group just left: G1 -> G2 -> G1.")
                    s3.metric("Switches", f"{sw['switch_events']:,}")
                    if switches["transitions"]:
                        sw_df = pd.DataFrame.from_dict(switches["transitions"], orient="index")
                        sw_df.index = sw_df.index.str.replace(" -> ", " → ")
                        sw_df.index.name = "Switch"
                        st.dataframe(
                            sw_df.drop(columns=["from", "to"]).rename(columns={
                                "occurrences": "Occurrences", "cases": "Cases", "case_share": "% of Cases",
                            }).round(1),
                            width='stretch',
                        )
                    else:
                        st.info("No case moves between these groups.")
                    st.caption(
                        f"{sw['grouped_events']:,} events fall in a group; {sw['ungrouped_events']:,} "
                        + (f"are in none and count as '{OTHER_GROUP}'." if switches.get("include_ungrouped")
                           else "are in none and are skipped.")
                    )
                elif not loops.get("errors"):
                    st.info("Define the groups above and click **Analyse Switches**.")

    # ---------------------------------------------------------------------------
    # Tab 3: Bottlenecks
    # ---------------------------------------------------------------------------
    with tab_bottlenecks:
        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Health Score**: a single 0-100 summary of the process's overall
  performance, combining variant diversity, bottleneck severity, and lead
  time consistency.
- **Lead Time**: the total duration of a case, from its first to its last
  event. Mean and median are given separately because a few very slow
  outlier cases can pull the mean well above the median.
- **Activity Bottlenecks**: individual activities where cases tend to spend
  a long time before the next step. **Impact Score** combines how long the
  step takes with how often it occurs, so a slow-but-rare step doesn't
  outrank a moderately slow step that affects most cases. **Severity** is a
  qualitative bucket (e.g. low/medium/high) derived from the impact score.
- **Slowest Transitions**: the same idea applied to a specific step-to-step
  handoff (activity A -> activity B) rather than a single activity.
- **Resource Performance**: metrics per resource (person, team, or system)
  that handled a step, detected from a resource/operator column. Processing
  time is measured as time elapsed since the previous event in the case, not
  a stopwatch on the resource itself.
            """
            )
        perf = results.get("performance", {})
        stats = perf.get("summary_statistics", {})
        case_stats = perf.get("case_performance", {}).get("duration_stats", {})
        time_unit = case_stats.get("unit", "")

        if stats:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Health Score", f"{stats.get('process_health_score', 0):.0f} / 100")
            c2.metric(f"Avg Lead Time ({time_unit})", f"{case_stats.get('mean', 0):.1f}")
            c3.metric(f"Median Lead Time ({time_unit})", f"{case_stats.get('median', 0):.1f}")
            c4.metric("Unique Variants", perf.get("variant_performance", {}).get("total_variants", 0))

        bns = perf.get("bottlenecks", {}).get("activity_bottlenecks", {})
        if bns:
            st.subheader("Activity Bottlenecks")
            bn_df = pd.DataFrame.from_dict(bns, orient="index")
            display_cols = [c for c in ["mean_duration", "frequency", "impact_score", "severity"] if c in bn_df.columns]
            st.dataframe(
                bn_df[display_cols].sort_values("impact_score", ascending=False),
                width='stretch'
            )
        else:
            st.info("No significant activity bottlenecks found.")

        max_bottleneck_edges = (
            st.session_state.get("config", {})
            .get("visualisation_params", {})
            .get("max_bottleneck_edges", 2)
        )
        tbns = perf.get("bottlenecks", {}).get("transition_bottlenecks", {})
        if tbns:
            st.subheader("Slowest Transitions")
            st.caption(f"Top {max_bottleneck_edges} step-to-step transitions by impact score.")
            tbn_df = pd.DataFrame.from_dict(tbns, orient="index")
            display_cols = [c for c in ["mean_duration", "frequency", "impact_score", "severity"] if c in tbn_df.columns]
            tbn_df.index.name = "Transition"
            st.dataframe(
                tbn_df[display_cols].sort_values("impact_score", ascending=False).head(max_bottleneck_edges),
                width='stretch'
            )

        res_metrics = perf.get("resource_performance", {}).get("resource_metrics", {})
        if res_metrics:
            st.subheader("Resource Performance")
            st.caption(
                "Who or what handled each step - detected from a 'resource', "
                "'org:resource', 'user', or 'operator' column. Processing time is "
                f"time since the previous event in the case ({time_unit})."
            )
            res_df = pd.DataFrame.from_dict(res_metrics, orient="index")
            res_df.index.name = "Resource"
            display_cols = [
                c for c in ["total_events", "unique_cases", "mean_proc_time", "median_proc_time"]
                if c in res_df.columns
            ]
            st.dataframe(
                res_df[display_cols].sort_values("total_events", ascending=False),
                width='stretch'
            )

        recs = stats.get("recommendations", [])
        if recs:
            st.subheader("Recommendations")
            for r in recs:
                st.write(f"- {r}")

    # ---------------------------------------------------------------------------
    # Tab 4: Conformance
    # ---------------------------------------------------------------------------
    with tab_conf:
        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Fitness**: what fraction of the log's real behaviour the model can
  reproduce. Low fitness means cases deviated from the discovered model.
- **Precision**: how much extra behaviour the model *allows* that never
  actually occurs in the log. A model can have perfect fitness but poor
  precision if it's so permissive it also allows paths nobody ever took.
- **Quality**: a qualitative label combining fitness and precision into one
  assessment (e.g. good/fair/poor fit).
- **Deviant case**: a case whose fitness is below 100% - it didn't perfectly
  match the model.
- **Skipped / Unsolicited**: per-case deviation detail available only in
  State Equation A* mode. Skipped = the model expected this activity but it
  didn't happen. Unsolicited = this activity happened but the model didn't
  expect it at that point.
- **Reference model**: unlike the fitness/precision above (which measure
  self-consistency against a model discovered from this same log), this
  section checks real behaviour against a model *you* define - the process
  as it's supposed to work.
            """
            )
        conf = results.get("conformance", {})
        overall = conf.get("overall_summary", {})

        if overall:
            c1, c2, c3 = st.columns(3)
            c1.metric("Fitness", f"{overall.get('fitness_score', 0):.1%}")
            c2.metric("Precision", f"{overall.get('precision_score', 0):.1%}")
            c3.metric("Quality", overall.get("quality_assessment", "N/A"))
            prec_cap = conf.get("precision", {}).get("truncated_to")
            if prec_cap:
                st.caption(
                    f"Precision is computed on the first {prec_cap} events of each case: "
                    "on cases this long, the full calculation needs more memory than is safe."
                )

        cases = conf.get("case_analysis", {}).get("cases", [])
        imperfect = sorted(
            [c for c in cases if c.get("fitness", 1.0) < 1.0],
            key=lambda x: x["fitness"]
        )

        timed_out = conf.get("alignments", {}).get("timed_out", 0)
        if timed_out:
            st.warning(
                f"{timed_out} trace(s) took too long to align and are left out of fitness "
                "and the deviation table. Try Token Replay, a higher noise threshold, or a smaller sample."
            )

        if cases:
            st.caption(f"{len(imperfect)} deviant case(s) out of {len(cases)} sampled.")
            if imperfect:
                dev_rows = [
                    {
                        "Case ID": c["case_id"],
                        "Fitness": f"{c['fitness']:.2%}",
                        "Skipped": ", ".join(c.get("deviations", {}).get("skipped", [])) or "-",
                        "Unsolicited": ", ".join(c.get("deviations", {}).get("unsolicited", [])) or "-"
                    }
                    for c in imperfect[:100]
                ]
                st.dataframe(pd.DataFrame(dev_rows), width='stretch')
            else:
                st.success("All sampled cases follow the model perfectly.")
        else:
            st.info(
                "No per-trace deviation data. "
                "Token Replay mode does not produce trace-level details - "
                "switch to State Equation A* for per-case deviations."
            )

        st.divider()
        st.subheader("Conformance vs. a Reference Model")
        st.caption(
            "The fitness/precision above measure self-consistency: how well a model "
            "*discovered from this same log* fits the log it came from. This checks "
            "something different - real behaviour against a model **you** define: "
            "the process as it's supposed to work, not the pattern PRoX found in "
            "what already happened."
        )

        ref_raw_df = st.session_state.get("df")
        if ref_raw_df is None or "concept:name" not in ref_raw_df.columns:
            st.info("Run an analysis first to enable reference-model conformance checking.")
        else:
            # Filtered once here so the activity choices, the conformance run and
            # the coverage diff all describe the same log the main analysis used.
            ref_df = _apply_filter_steps(ref_raw_df, st.session_state.get("config", {}))
            with st.form("reference_model_form"):
                ref_mode = st.radio(
                    "Reference model source",
                    ["Define expected path", "Import a BPMN file"],
                    horizontal=True,
                    key="ref_mode",
                )

                ref_stages = []
                ref_uploaded_bpmn = None

                if ref_mode == "Define expected path":
                    ref_activities = sorted(ref_df["concept:name"].dropna().astype(str).unique().tolist())
                    ref_selected_activities = st.multiselect(
                        "Expected activities, in order",
                        options=ref_activities,
                        key="ref_selected_activities",
                        help="Activities are added to the reference path in the order you select them."
                    )

                    if ref_selected_activities:
                        st.caption("Configure each step:")
                        skip_next = False
                        for i, act in enumerate(ref_selected_activities):
                            if skip_next:
                                skip_next = False
                                continue

                            has_next = i + 1 < len(ref_selected_activities)
                            cols = st.columns([2, 2, 2, 2])
                            with cols[0]:
                                st.write(f"**{act}**")
                            with cols[1]:
                                step_type = st.selectbox(
                                    "Type", ["Required", "Optional", "Repeatable"],
                                    key=f"ref_type_{act}", label_visibility="collapsed"
                                )
                            with cols[2]:
                                combine_choice = st.checkbox(
                                    "Choice with next", key=f"ref_choice_{act}", disabled=not has_next
                                )
                            with cols[3]:
                                combine_parallel = st.checkbox(
                                    "Parallel with next", key=f"ref_parallel_{act}",
                                    disabled=not has_next or combine_choice
                                )

                            if has_next and (combine_choice or combine_parallel):
                                next_act = ref_selected_activities[i + 1]
                                stage_type = "choice" if combine_choice else "parallel"
                                ref_stages.append({"activities": [act, next_act], "type": stage_type})
                                skip_next = True
                            else:
                                ref_stages.append({"activities": [act], "type": step_type.lower()})

                        st.caption("Reference path: " + _describe_reference_stages(ref_stages))
                else:
                    ref_uploaded_bpmn = st.file_uploader("BPMN file", type=["bpmn", "xml"], key="ref_bpmn_upload")

                run_ref_btn = st.form_submit_button("Check Conformance Against Reference Model", type="secondary", width='stretch')

            if run_ref_btn:
                ref_model = None
                ref_build_errors = []
                ref_description = None

                if ref_mode == "Define expected path":
                    if len(ref_stages) < 2:
                        st.warning("Select at least two activities to define a reference path.")
                    else:
                        with st.spinner("Building reference model..."):
                            ref_model, ref_build_errors = build_structured_reference_model(ref_stages)
                        ref_description = _describe_reference_stages(ref_stages)
                else:
                    if not ref_uploaded_bpmn:
                        st.warning("Upload a BPMN file first.")
                    else:
                        with st.spinner("Importing BPMN reference model..."):
                            ref_model, ref_build_errors = import_reference_model_bpmn(ref_uploaded_bpmn.getvalue())
                        ref_description = f"Imported BPMN model ({ref_uploaded_bpmn.name})"

                for err in ref_build_errors:
                    st.error(err)

                if ref_model:
                    ref_net, ref_im, ref_fm = ref_model
                    ref_config = st.session_state.get("config", {})
                    ref_speed = ref_config.get("speed_params", {})
                    ref_conf_cfg = ref_config.get("conformance_params", {})
                    ref_sampling_cfg = ref_config.get("sampling_config", {})

                    with st.spinner("Checking conformance against the reference model..."):
                        ref_conf_result = run_conformance_checking(
                            ref_df, ref_net, ref_im, ref_fm,
                            max_align=ref_speed.get("max_align", 250),
                            max_prec_cases=ref_speed.get("max_prec_traces", 250),
                            cores=ref_speed.get("cores", 1),
                            alignment_variant=ref_conf_cfg.get("algorithm", "state_equation_a_star"),
                            enable_detailed_analysis=ref_conf_cfg.get("calculate_precision", True),
                            optimize_variants=ref_conf_cfg.get("optimize_variants", True),
                            perform_sampling=ref_sampling_cfg.get("enabled", True),
                            strata_col=ref_sampling_cfg.get("strata_col", "purchase"),
                            max_priority_ratio=ref_sampling_cfg.get("max_priority_ratio", 0.5),
                        )

                    ref_img_path = render_petri_net(
                        ref_net, ref_im, ref_fm, os.path.join("output", "reference_model.png")
                    )
                    discovered_img_path = results.get("visualizations", {}).get("happy_path")
                    coverage_diff = diff_reference_model_coverage(ref_net, ref_df)

                    st.session_state["reference_conformance_result"] = {
                        "conformance_result": ref_conf_result,
                        "discovered_img": discovered_img_path,
                        "reference_img": ref_img_path,
                        "coverage_diff": coverage_diff,
                        "description": ref_description,
                    }

            ref_state = st.session_state.get("reference_conformance_result")
            if ref_state:
                ref_conf_result = ref_state["conformance_result"]
                for err in ref_conf_result.get("errors", []):
                    st.error(err)

                ref_overall = ref_conf_result.get("overall_summary", {})
                rc1, rc2, rc3 = st.columns(3)
                rc1.metric("Fitness (vs. Reference)", f"{ref_overall.get('fitness_score', 0):.1%}")
                rc2.metric("Precision (vs. Reference)", f"{ref_overall.get('precision_score', 0):.1%}")
                rc3.metric("Quality", ref_overall.get("quality_assessment", "N/A"))

                ref_cases = ref_conf_result.get("case_analysis", {}).get("cases", [])
                ref_imperfect = sorted(
                    [c for c in ref_cases if c.get("fitness", 1.0) < 1.0],
                    key=lambda x: x["fitness"]
                )
                if ref_cases:
                    st.caption(f"{len(ref_imperfect)} deviant case(s) out of {len(ref_cases)} sampled.")
                    if ref_imperfect:
                        ref_dev_rows = [
                            {
                                "Case ID": c["case_id"],
                                "Fitness": f"{c['fitness']:.2%}",
                                "Skipped": ", ".join(c.get("deviations", {}).get("skipped", [])) or "-",
                                "Unsolicited": ", ".join(c.get("deviations", {}).get("unsolicited", [])) or "-"
                            }
                            for c in ref_imperfect[:100]
                        ]
                        st.dataframe(pd.DataFrame(ref_dev_rows), width='stretch')

                img_c1, img_c2 = st.columns(2)
                with img_c1:
                    st.caption("Discovered from your data")
                    if ref_state["discovered_img"] and os.path.exists(ref_state["discovered_img"]):
                        st.image(ref_state["discovered_img"], width='stretch')
                        _svg_download_button(ref_state["discovered_img"], key="dl_svg_discovered")
                    else:
                        st.info("Not available.")
                with img_c2:
                    st.caption("Reference model")
                    if ref_state["reference_img"] and os.path.exists(ref_state["reference_img"]):
                        st.image(ref_state["reference_img"], width='stretch')
                        _svg_download_button(ref_state["reference_img"], key="dl_svg_reference")
                    else:
                        st.info("Not available.")

                coverage_diff = ref_state["coverage_diff"]
                cov_c1, cov_c2 = st.columns(2)
                with cov_c1:
                    st.markdown("**Happening in your data but not in the reference model**")
                    if coverage_diff["unexpected_in_data"]:
                        for a in coverage_diff["unexpected_in_data"]:
                            st.write(f"- {a}")
                    else:
                        st.write("None.")
                with cov_c2:
                    st.markdown("**Expected by the reference model but never observed**")
                    if coverage_diff["never_observed"]:
                        for a in coverage_diff["never_observed"]:
                            st.write(f"- {a}")
                    else:
                        st.write("None.")

                st.download_button(
                    "Download Reference Conformance Report",
                    data=generate_reference_conformance_report(
                        ref_conf_result,
                        discovered_model_img=ref_state["discovered_img"],
                        reference_model_img=ref_state["reference_img"],
                        coverage_diff=coverage_diff,
                    ),
                    file_name="prox_reference_conformance_report.html",
                    mime="text/html",
                )
            else:
                st.info("Configure a reference model above and click **Check Conformance Against Reference Model**.")

    # ---------------------------------------------------------------------------
    # Tab: Funnel
    # ---------------------------------------------------------------------------
    with tab_funnel:
        st.caption(
            "Define the funnel that matters for your process, in any industry - not just "
            "e-commerce. Pick the activities in the order they should occur, and PRoX shows "
            "how many cases reach each stage and where the biggest drop-off is."
        )

        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Funnel stage**: one activity in the ordered sequence you define as the
  intended path (e.g. view -> add_to_cart -> purchase).
- **Cases Reached**: how many cases reached at least that stage.
- **% of Total**: cases that reached this stage as a share of all cases that
  entered the funnel at the first stage.
- **% of Previous Stage**: cases that reached this stage as a share of only
  those that reached the *previous* stage - this isolates that specific
  step's conversion rate.
- **Drop-off %**: the inverse of "% of Previous Stage" - the share of cases
  that reached the previous stage but never reached this one.
- **Biggest drop-off**: the single stage transition with the highest
  drop-off %, i.e. where the process leaks the most cases.
- **Auto-detect**: an inferred stage order based on each activity's typical
  position within a case - a rough starting point, not a substitute for
  defining the funnel yourself.
            """
            )

        raw_df = st.session_state.get("df")
        if raw_df is None or "concept:name" not in raw_df.columns:
            st.info("Run an analysis first to enable funnel analysis.")
        else:
            if "funnel_result" not in st.session_state:
                st.session_state["funnel_result"] = results.get("funnel_analysis")

            # Filtered so the activity choices and the funnel itself describe the
            # same log the main analysis used, not the raw one with noise events.
            funnel_df = _apply_filter_steps(raw_df, st.session_state.get("config", {}))
            activities = sorted(funnel_df["concept:name"].dropna().astype(str).unique().tolist())

            funnel_nunique = _cached_column_nunique(funnel_df)[1]
            funnel_exclude_cols = {"case:concept:name", "concept:name", "time:timestamp", "user_id"}
            funnel_segment_candidates = [
                c for c in funnel_df.columns
                if c not in funnel_exclude_cols and 2 <= funnel_nunique[c] <= 20
            ]

            # A funnel from a preset (or, later, a saved run) may name steps or
            # a segment column this log doesn't offer: those are left out and
            # said so, and the rest becomes the widgets' starting point.
            fitted_funnel, funnel_notes = fit_funnel_to_log(restored_funnel, activities, funnel_segment_candidates)
            for note in funnel_notes:
                st.warning(note)

            funnel_modes = ["Define manually", "Auto-detect from data"]
            mode = st.radio(
                "Funnel definition",
                funnel_modes,
                index=1 if fitted_funnel and fitted_funnel["mode"] == "auto" else 0,
                key=_ck("funnel_mode"),
                horizontal=True,
                help=(
                    "Manual: pick activities in the order they should occur - full control, "
                    "works for any process. Auto-detect: PRoX infers a likely order from each "
                    "activity's typical position within a case; a rough starting point, not a "
                    "substitute for defining the funnel yourself."
                )
            )

            funnel_steps = None
            if mode == "Define manually":
                funnel_steps = st.multiselect(
                    "Funnel steps",
                    options=activities,
                    default=fitted_funnel["steps"] if fitted_funnel else [],
                    key=_ck("funnel_steps"),
                    help="Activities are added to the funnel in the order you select them."
                )
                if funnel_steps:
                    st.caption("Funnel order: " + " → ".join(funnel_steps))

            funnel_segment_col = None
            if funnel_segment_candidates:
                funnel_segment_choice = st.selectbox(
                    "Split by segment (optional)",
                    options=["None"] + funnel_segment_candidates,
                    index=(
                        funnel_segment_candidates.index(fitted_funnel["segment_col"]) + 1
                        if fitted_funnel and fitted_funnel["segment_col"] else 0
                    ),
                    key=_ck("funnel_segment"),
                    help=(
                        "Compare drop-off across segment values instead of just the "
                        "overall funnel - e.g. 'does mobile drop off earlier than "
                        "desktop?' Uses the same stage order as the overall funnel "
                        "above, so segments are directly comparable."
                    )
                )
                if funnel_segment_choice != "None":
                    funnel_segment_col = funnel_segment_choice

            run_funnel_btn = st.button("Run Funnel Analysis", width='stretch')

            if run_funnel_btn:
                if mode == "Define manually" and not funnel_steps:
                    st.warning("Select at least one activity to define a funnel.")
                else:
                    with st.spinner("Computing funnel..."):
                        if funnel_segment_col:
                            combined = analyze_funnel_by_segment(
                                funnel_df, segment_col=funnel_segment_col, funnel_steps=funnel_steps
                            )
                            st.session_state["funnel_result"] = combined["overall"]
                            st.session_state["funnel_segment_result"] = {**combined, "segment_col": funnel_segment_col}
                        else:
                            st.session_state["funnel_result"] = analyze_conversion_funnel(
                                funnel_df, funnel_steps=funnel_steps
                            )
                            st.session_state.pop("funnel_segment_result", None)

            funnel_result = st.session_state.get("funnel_result")
            if funnel_result:
                for err in funnel_result.get("errors", []):
                    st.error(err)

                stages = funnel_result.get("stages", {})
                if stages:
                    funnel_df = pd.DataFrame.from_dict(stages, orient="index")
                    funnel_df.index.name = "Stage"
                    st.bar_chart(funnel_df["cases_reached"])
                    st.dataframe(
                        funnel_df.style.format({
                            "pct_of_total": "{:.1f}%", "pct_of_previous_stage": "{:.1f}%", "drop_off_pct": "{:.1f}%"
                        }),
                        width='stretch'
                    )
                    if funnel_result.get("biggest_drop_off"):
                        st.caption(f"Biggest drop-off: **{funnel_result['biggest_drop_off']}**")
                else:
                    st.info("No funnel stages could be computed from the selected steps.")

                funnel_segment_result = st.session_state.get("funnel_segment_result")
                if funnel_segment_result and funnel_segment_result.get("segments"):
                    st.divider()
                    st.subheader("Drop-off by segment")

                    for err in funnel_segment_result.get("errors", []):
                        st.error(err)

                    segments = funnel_segment_result["segments"]
                    pct_table = {
                        str(seg): {stage: info["pct_of_total"] for stage, info in seg_res["stages"].items()}
                        for seg, seg_res in segments.items()
                    }
                    pct_df = pd.DataFrame(pct_table)
                    pct_df.index.name = "Stage"
                    st.caption("% of each segment's cases that reached each stage")
                    st.bar_chart(pct_df)

                    drop_off_table = {
                        str(seg): {stage: info["drop_off_pct"] for stage, info in seg_res["stages"].items()}
                        for seg, seg_res in segments.items()
                    }
                    drop_off_df = pd.DataFrame(drop_off_table)
                    drop_off_df.index.name = "Stage"
                    st.caption("Drop-off % from the previous stage, per segment")
                    st.dataframe(drop_off_df.style.format("{:.1f}%", na_rep="-"), width='stretch')
            else:
                st.info("Configure the funnel above and click **Run Funnel Analysis**.")

    # ---------------------------------------------------------------------------
    # Tab 5: Business Insights
    # ---------------------------------------------------------------------------
    with tab_biz:
        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Repeat Rate**: the share of buyers who purchased more than once.
- **Median Days Between**: the median time between a buyer's consecutive
  purchases - the typical gap before someone comes back.
- **Value Multiplier**: average revenue from repeat buyers divided by
  average revenue from one-time buyers - how much more a returning
  customer tends to be worth.
- **Average Order Value**: mean revenue per order, from a detected price /
  revenue column.
- **Cart Abandonment Rate**: the share of sessions that added an item to
  cart but never went on to purchase.
            """
            )
        biz = results.get("repeat_purchase_analysis")
        if biz:
            metrics = biz.get("metrics", {})
            rev = metrics.get("revenue_stats", {})
            cart = metrics.get("cart_abandonment")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Buyers", f"{metrics.get('total_buyers', 0):,}")
            c2.metric("Repeat Rate", f"{metrics.get('repeat_rate', 0):.1f}%")
            c3.metric("Median Days Between", f"{metrics.get('median_days_between', 0):.1f}")
            c4.metric(
                "Value Multiplier",
                f"{rev.get('multiplier', 0):.1f}x" if rev else "N/A",
                help="Average revenue: repeat buyers vs. one-time buyers."
            )

            c5, c6 = st.columns(2)
            c5.metric("Average Order Value", f"{metrics.get('average_order_value', 0):,.2f}")
            c6.metric(
                "Cart Abandonment Rate",
                f"{cart['abandonment_rate']:.1f}%" if cart else "N/A",
                help="Share of add-to-cart sessions that didn't go on to purchase."
            )

            charts = {k: v for k, v in biz.get("charts", {}).items() if v and os.path.exists(v)}
            if charts:
                chart_items = list(charts.items())
                for i in range(0, len(chart_items), 3):
                    row = chart_items[i:i + 3]
                    for col, (name, path) in zip(st.columns(len(row)), row):
                        with col:
                            st.image(path, caption=name.replace("_", " ").title(), width='stretch')

            with st.expander("Full Report"):
                st.text(format_business_report(biz))
        else:
            st.info(
                "No business insight data. "
                "Ensure the log contains purchase activity labels or a revenue column."
            )

    # ---------------------------------------------------------------------------
    # Tab: Session Insights
    # ---------------------------------------------------------------------------
    with tab_sessions:
        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Session**: a group of events sharing a session ID - typically one
  visit or one continuous burst of activity by a user.
- **Session label**: each session is classified as one of four categories
  by a priority-ordered rule over its activities, not a machine-learning
  model - purchase evidence beats cart evidence beats research-activity
  count:
    - **Buying**: the session includes a purchase.
    - **Cart Abandonment**: items were added to cart but no purchase
      followed.
    - **Researching**: no cart activity, but several research-type actions
      (e.g. product views, searches).
    - **Browsing**: none of the above - light, undirected activity.
- **Per-user session journey**: one row per user, showing their sessions'
  labels in chronological order (e.g. "Browsing -> Buying") - most
  meaningful when Case grouping is set to "By user", so each row's sessions
  all belong to one case.
            """
            )
        session_insights = results.get("session_insights")
        if session_insights:
            sessions_df = session_insights.get("sessions")
            journeys_df = session_insights.get("journeys")

            st.caption(
                "Each session is labelled Browsing, Researching, Cart Abandonment, "
                "or Buying from a priority-ordered rule over its activities "
                "(purchase evidence beats cart evidence beats research-activity "
                "count) - not a machine-learning model, so the label for any "
                "session is always traceable back to what happened in it."
            )

            label_counts = sessions_df["label"].value_counts()
            c1, c2 = st.columns([1, 2])
            with c1:
                for label, count in label_counts.items():
                    st.metric(label, f"{count:,}")
            with c2:
                st.bar_chart(label_counts)

            st.subheader("Per-user session journeys")
            st.caption(
                "One row per user, sessions in chronological order - e.g. a user "
                "whose first session only browsed and second session bought "
                "shows as 'Browsing -> Buying'. Most useful with Case grouping "
                "set to 'By user' above, so each row's sessions all belong to "
                "one case."
            )
            if journeys_df is not None and not journeys_df.empty:
                st.dataframe(journeys_df, width='stretch', hide_index=True)
            else:
                st.info("No multi-session user journeys to show.")

            with st.expander("All session labels"):
                st.dataframe(sessions_df, width='stretch', hide_index=True)
        else:
            st.info(
                "No session insight data. Ensure the log has a session ID and a "
                "user ID (both required columns already used elsewhere in PRoX)."
            )

    # ---------------------------------------------------------------------------
    # Tab: Segment Comparison
    # ---------------------------------------------------------------------------
    with tab_segments:
        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Segment**: a group of cases sharing the same value in a chosen column
  (e.g. device type, traffic source, category). Each segment gets its own
  full analysis run, independent of the others.
- **Segment column**: candidate columns are limited to ones with 2-20
  unique values, so segments stay meaningful rather than splitting into
  hundreds of near-empty groups.
- **Health Score / Fitness / Precision / Repeat Rate**: the same metrics as
  the Bottlenecks, Conformance, and Business Insights tabs, computed
  separately per segment so they can be compared side by side.
- **back_nav_case_share / repeat_case_share / group_switch_case_share**:
  the share of each segment's cases with a back-navigation (A -> B -> A),
  a repeated activity, or a switch between the groups defined in the
  Loops & Switches tab (only when groups are defined there).
- **same_url_back_nav_case_share**: the share of cases with a
  back-navigation that returns to the same URL (only when the log has page
  URLs).
- **Happy Path per Segment**: each segment's single most frequent variant,
  shown side by side to spot structural differences between segments.
            """
            )
        raw_df = st.session_state.get("df")
        saved_config = st.session_state.get("config", {})

        exclude_cols = {"case:concept:name", "concept:name", "time:timestamp", "user_id", "session_id"}
        segment_nunique = _cached_column_nunique(raw_df)[1] if raw_df is not None else {}
        segment_candidates = [
            c for c in raw_df.columns
            if c not in exclude_cols and 2 <= segment_nunique[c] <= 20
        ] if raw_df is not None else []

        if not segment_candidates:
            st.info(
                "No suitable segment columns found. A segment column needs 2-20 unique "
                "values (e.g. device type, traffic source, category)."
            )
        else:
            # Start from the comparison shown below (e.g. one restored with a
            # saved run), so the widgets match it.
            shown_segments = st.session_state.get("segment_result") or {}
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                segment_col = st.selectbox(
                    "Segment by column", segment_candidates,
                    index=(
                        segment_candidates.index(shown_segments["segment_col"])
                        if shown_segments.get("segment_col") in segment_candidates else 0
                    ),
                )
            with c2:
                top_n_segments = st.number_input(
                    "Max segments", min_value=2, max_value=10, value=shown_segments.get("top_n_segments", 5)
                )
            with c3:
                st.write("")
                st.write("")
                compare_btn = st.button("Compare Segments", width='stretch')

            run_parallel = st.checkbox(
                "Run segments in parallel", value=True,
                help=(
                    "Runs one segment's analysis per CPU core at once instead of one "
                    "after another. Recommended for local runs (this app is not "
                    "intended for shared/hosted deployment). Each parallel segment "
                    "run is pinned to a single core internally to avoid "
                    "oversubscribing the machine."
                )
            )

            if compare_btn:
                with st.spinner(f"Running analysis per segment of '{segment_col}'..."):
                    # Groups defined in the Loops & Switches tab after the run
                    # apply per segment too.
                    segment_config = {**saved_config, "loop_params": st.session_state.get(_ck("loop_params"))}
                    segment_result = compare_segments(
                        raw_df, segment_col=segment_col, config=segment_config,
                        top_n_segments=int(top_n_segments), parallel=run_parallel
                    )
                st.session_state["segment_result"] = {
                    **segment_result, "segment_col": segment_col, "top_n_segments": int(top_n_segments),
                }

            segment_result = st.session_state.get("segment_result")
            if segment_result:
                for err in segment_result.get("errors", []):
                    st.warning(err)

                comparison_table = segment_result.get("comparison_table", {})
                if comparison_table:
                    comp_df = pd.DataFrame.from_dict(comparison_table, orient="index")
                    comp_df.index.name = "Segment"
                    comp_formats = {
                        "health_score": "{:.0f}", "fitness_score": "{:.1%}",
                        "precision_score": "{:.1%}", "repeat_rate": "{:.1f}%",
                        "back_nav_case_share": "{:.1f}%", "repeat_case_share": "{:.1f}%",
                        "group_switch_case_share": "{:.1f}%", "same_url_back_nav_case_share": "{:.1f}%",
                    }
                    st.dataframe(
                        comp_df.style.format(
                            {col: fmt for col, fmt in comp_formats.items() if col in comp_df.columns},
                            na_rep="-",
                        ),
                        width='stretch'
                    )

                    st.download_button(
                        "Download Segment Comparison Report",
                        data=generate_segment_comparison_report(segment_result),
                        file_name="prox_segment_comparison_report.html",
                        mime="text/html",
                    )

                    st.subheader("Happy Path per Segment")
                    segments = segment_result.get("segments", {})
                    img_cols = st.columns(len(segments)) if segments else []
                    for col, (seg_value, seg_results) in zip(img_cols, segments.items()):
                        with col:
                            st.caption(str(seg_value))
                            hp = seg_results.get("visualizations", {}).get("happy_path")
                            if hp and os.path.exists(hp):
                                st.image(hp, width='stretch')
                                _svg_download_button(hp, key=f"dl_svg_segment_{seg_value}")
                            else:
                                st.info("Not available.")
                else:
                    st.info("Comparison produced no results.")
            else:
                st.info("Choose a column and click **Compare Segments**.")

    # ---------------------------------------------------------------------------
    # Tab: Predictive Insights
    # ---------------------------------------------------------------------------
    with tab_predictive:
        st.caption(
            "Trains a model that predicts whether an in-progress case will reach "
            "a chosen outcome, and explains which earlier activities are "
            "associated with reaching it. Unlike every other tab, this is a "
            "**prediction**, not a measurement - check the validation metrics "
            "below before trusting it. Scoring only ever appears as an aggregate "
            "summary, never a named-case list: by the time an analysis like this "
            "is reviewed, any individual in-progress case has likely already "
            "resolved one way or another in reality."
        )

        with st.expander("Terminology used in this tab"):
            st.markdown(
                """
- **Propensity model**: a model trained to predict whether an in-progress
  case will reach a chosen outcome activity, based on the activities and
  case attributes seen so far.
- **Outcome activity**: the activity (or activities) that mark a case as
  having succeeded, e.g. "purchase". A case is labelled positive if it
  reaches any one of the selected activities.
- **Validation metrics** (Accuracy, Precision, Recall, ROC AUC): computed
  via stratified k-fold cross-validation on completed cases only, describing
  the *typical* performance of this kind of model on this data - not a
  measurement of the specific refit model used to score in-progress cases
  below.
    - **Accuracy**: overall share of cases correctly classified.
    - **Precision**: of cases predicted to reach the outcome, how many
      actually did.
    - **Recall**: of cases that actually reached the outcome, how many were
      correctly predicted to.
    - **ROC AUC**: the model's ability to rank positive cases above negative
      ones, independent of any particular decision threshold (0.5 = no
      better than chance, 1.0 = perfect ranking).
- **Top Drivers**: activities/attributes associated with reaching the
  outcome - associative, not causal. It shows what tends to go together
  with success, not what causes it.
- **Propensity score / risk tier**: the model's estimated probability that
  an in-progress case will reach the outcome, bucketed into tiers for the
  aggregate summary. Individual cases are never listed by name.
            """
            )

        # Deliberately not the filtered+sampled log the other tabs use - see
        # _predictive_log() for why.
        saved_config = st.session_state.get("config", {})
        analysis_df = _predictive_log()

        if analysis_df is None or "concept:name" not in analysis_df.columns:
            st.info("Run an analysis first to enable predictive insights.")
        else:
            st.caption(
                "Unlike the other tabs, this model trains on every case in the log: "
                "only event filters (e.g. noise removal) are applied, not the process "
                "end point or other filters that drop whole cases, and no sampling. "
                "A crop at 'purchase' would otherwise leave only cases that purchased, "
                "with nothing to contrast them against."
            )
            activities = sorted(analysis_df["concept:name"].dropna().astype(str).unique().tolist())
            crop_targets = [
                a
                for step in saved_config.get("filter_steps") or []
                if step.get("type") == "crop"
                for a in ([step.get("activity")] if isinstance(step.get("activity"), str) else step.get("activity") or [])
            ]
            raw_activities = set(st.session_state["df"]["concept:name"].dropna().astype(str).unique())
            removed_outcomes = [a for a in crop_targets if a in raw_activities and a not in activities]
            if removed_outcomes:
                st.warning(
                    f"{', '.join(removed_outcomes)} is the process end point but was removed by "
                    "the event filter, so it can't be picked as an outcome here. Remove it from "
                    "the event filter and re-run the analysis to predict it."
                )
            # Start from the settings of the model shown below (e.g. one
            # restored with a saved run), so the widgets match it.
            shown_training = (st.session_state.get("propensity_model") or {}).get("training_config") or {}
            shown_outcome = shown_training.get("outcome_activity") or []
            shown_outcome = [shown_outcome] if isinstance(shown_outcome, str) else list(shown_outcome)
            outcome_activities = st.multiselect(
                "Outcome activity (what counts as success)",
                options=activities,
                default=[a for a in shown_outcome if a in activities],
                help=(
                    "The activity/activities that mark a case as having succeeded, "
                    "e.g. 'purchase'. A case is labelled positive if it reaches any "
                    "one of the selected activities."
                )
            )

            predictive_exclude_cols = {
                "case:concept:name", "concept:name", "time:timestamp", "user_id", "session_id",
            }
            attribute_candidates = [
                c for c in analysis_df.columns
                if c not in predictive_exclude_cols and 2 <= analysis_df[c].nunique(dropna=True) <= 20
            ]
            case_attribute_cols = st.multiselect(
                "Case attributes to include (optional)",
                options=attribute_candidates,
                default=[c for c in shown_training.get("case_attribute_cols") or [] if c in attribute_candidates],
                help=(
                    "Static or slowly-changing columns (e.g. device, category) added "
                    "as features alongside the activities visited so far."
                )
            )

            revenue_candidates = [c for c in ["price", "event_value", "revenue", "amount"] if c in analysis_df.columns]
            revenue_col = None
            if revenue_candidates:
                revenue_choice = st.selectbox(
                    "Revenue column (optional)", options=["None"] + revenue_candidates,
                    index=(
                        revenue_candidates.index(shown_training["revenue_col"]) + 1
                        if shown_training.get("revenue_col") in revenue_candidates else 0
                    ),
                )
                if revenue_choice != "None":
                    revenue_col = revenue_choice

            with st.expander("Advanced settings"):
                a1, a2 = st.columns(2)
                with a1:
                    min_cases_per_class = st.number_input(
                        "Minimum completed cases per class", min_value=5, max_value=500, value=30,
                        help=(
                            "Training is refused below this many positive AND negative "
                            "completed cases - fewer than that makes every reported "
                            "metric dominated by sampling noise rather than signal."
                        )
                    )
                with a2:
                    cv_folds = st.number_input(
                        "Cross-validation folds", min_value=2, max_value=10, value=5,
                        help=(
                            "More folds = more stable metrics, at the cost of smaller "
                            "held-out sets per fold."
                        )
                    )

            train_btn = st.button("Train Propensity Model", width='stretch')

            if train_btn:
                if not outcome_activities:
                    st.warning("Select at least one outcome activity.")
                else:
                    with st.spinner("Training model..."):
                        st.session_state["propensity_model"] = train_propensity_model(
                            analysis_df, outcome_activities,
                            case_attribute_cols=case_attribute_cols,
                            revenue_col=revenue_col,
                            min_cases_per_class=int(min_cases_per_class),
                            cv_folds=int(cv_folds),
                        )

            model_bundle = st.session_state.get("propensity_model")
            if model_bundle:
                for err in model_bundle.get("errors", []):
                    st.error(err)

                if model_bundle.get("model") is not None:
                    metrics = model_bundle["metrics"]

                    st.subheader("Validation")
                    st.caption(
                        f"{metrics['n_completed']:,} completed cases "
                        f"({metrics['n_positive']:,} reached the outcome, "
                        f"{metrics['n_negative']:,} didn't), evaluated with stratified "
                        "k-fold cross-validation. The model scoring in-progress cases "
                        "below is refit on all completed cases afterward, so these "
                        "metrics describe the cross-validation process's typical "
                        "performance, not literally that exact refit model."
                    )
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Accuracy", f"{metrics['accuracy_mean']:.1%}", help=f"± {metrics['accuracy_std']:.1%}")
                    m2.metric("Precision", f"{metrics['precision_mean']:.1%}", help=f"± {metrics['precision_std']:.1%}")
                    m3.metric("Recall", f"{metrics['recall_mean']:.1%}", help=f"± {metrics['recall_std']:.1%}")
                    m4.metric("ROC AUC", f"{metrics['roc_auc_mean']:.2f}", help=f"± {metrics['roc_auc_std']:.2f}")

                    st.subheader("Top Drivers")
                    st.caption("Associative, not causal - what tends to go together with reaching the outcome.")
                    drivers, summary = _propensity_insights(analysis_df, model_bundle)
                    if drivers:
                        for sentence in drivers:
                            st.markdown(f"- {sentence}")
                    else:
                        st.info("No drivers to report.")

                    st.subheader("In-Progress Cases")
                    if summary["n_scored"]:
                        s1, s2, s3 = st.columns(3)
                        s1.metric("In-Progress Cases Scored", f"{summary['n_scored']:,}")
                        s2.metric("Average Propensity", f"{summary['mean_score']:.1%}")
                        hist_rate = summary.get("historical_positive_rate")
                        s3.metric(
                            "Historical Conversion Rate",
                            f"{hist_rate:.1%}" if hist_rate is not None else "N/A"
                        )
                        st.bar_chart(pd.Series(summary["risk_tiers"], name="Cases"))
                        for sentence in summary["narrative"]:
                            st.markdown(f"- {sentence}")
                    else:
                        st.info(
                            "No in-progress cases to score - every case in the log has "
                            "either reached the outcome or aged out."
                        )
            else:
                st.info("Choose an outcome activity above and click **Train Propensity Model**.")

    # ---------------------------------------------------------------------------
    # AI conclusion + PDF export
    # ---------------------------------------------------------------------------
    st.divider()
    report_results = _with_loop_result(results)
    report_extras["results"] = report_results
    ai_payload = _collect_ai_payload(report_results)
    ai_fingerprint = _ai_payload_fingerprint(ai_payload)

    with st.expander("AI Conclusion"):
        _render_ai_conclusion(ai_payload, ai_fingerprint)

    # Read after the AI expander, so a conclusion generated on this very
    # rerun is offered in the PDF straight away.
    ai_conclusion = st.session_state.get("ai_conclusion")
    fresh_ai_conclusion = ai_conclusion if ai_conclusion and ai_conclusion["fingerprint"] == ai_fingerprint else None
    report_extras["ai_conclusion"] = fresh_ai_conclusion

    # Same dataset the Predictive Insights tab trains and scores on, and the
    # same cached drivers/summary it shows.
    model_bundle = st.session_state.get("propensity_model")
    predictive = None
    if model_bundle and model_bundle.get("model") is not None:
        drivers, score_summary = _propensity_insights(_predictive_log(), model_bundle)
        predictive = {"model_bundle": model_bundle, "drivers": drivers, "summary": score_summary}

    with st.expander("Build a Custom PDF Report"):
        if not predictive:
            st.caption(
                "Train a model under **Predictive Insights** to include it in the report."
            )
        if ai_conclusion and not fresh_ai_conclusion:
            st.caption(
                "The AI conclusion is out of date, so it isn't offered below. Generate it "
                "again under **AI Conclusion** to include it."
            )
        elif not ai_conclusion:
            st.caption(
                "Generate a conclusion under **AI Conclusion** to open the report with an "
                "AI summary and next steps."
            )
        render_pdf_builder(
            report_results,
            segment_result=st.session_state.get("segment_result"),
            ai_conclusion=fresh_ai_conclusion,
            predictive=predictive,
        )


_render_results_tabs()
