"""Streamlit caches around the engine: loading and preparing the event log,
applying filter steps, and running the pipeline.

Moved out of main.py unchanged. Streamlit reruns the script on every widget
interaction, so anything derived from the event log is cached here rather
than recomputed per click.
"""
import io
import math
import threading
import time

import pandas as pd
import streamlit as st

from prox import (
    check_data_quality,
    drop_duplicate_events,
    filter_event_log,
    load_and_validate_csv,
    load_cached_dataset,
    load_saved_run,
    merge_incremental,
    merge_page_views_into_page_events,
    optimize_dataframe_memory,
    refine_activity_labels,
    run_full_analysis,
    winsorize_series,
)
from prox.explorer_filters import blocked_actions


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
def cached_filter_steps(raw_df: pd.DataFrame, filter_steps: list, event_level_only: bool = False):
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
def cached_blocked_actions(filtered_df: pd.DataFrame, selection: dict):
    """blocked_actions() for a clicked node/edge, once per (log, selection) -
    the explorer's fragment reruns on every slider move while one is selected."""
    return filtered_df, blocked_actions(filtered_df, selection)


def apply_filter_steps(raw_df: pd.DataFrame, config: dict, event_level_only: bool = False) -> pd.DataFrame:
    """Applies the main analysis's filter_steps to raw_df, for standalone tabs
    (Funnel, Reference Model) that otherwise operate on the unfiltered log, so
    activities removed as noise (e.g. session_start) don't reappear there.

    event_level_only skips case-selecting steps (see _is_case_selecting), for
    the propensity model: a crop at 'purchase' removes every case that never
    purchased, leaving the classifier no negatives to learn from."""
    return cached_filter_steps(
        raw_df, (config or {}).get("filter_steps") or [], event_level_only
    )[1]


@st.cache_resource(show_spinner=False, max_entries=2, hash_funcs=_BY_IDENTITY)
def cached_column_nunique(df: pd.DataFrame):
    """Distinct non-null values per column - what the sampling-strata and
    segment-column pickers filter candidate columns on."""
    return df, df.nunique(dropna=True).to_dict()


def _prepare_df_ready(df: pd.DataFrame, remove_duplicates: bool, merge_page_views: bool) -> pd.DataFrame:
    """Derives the analysis-ready frame from an already-loaded/validated raw
    log: optional duplicate-event removal, category-dtype roundtrip, optional
    merging of page_views into page-specific events, page_view label
    refinement, then memory optimization. Shared by
    cached_load_and_prepare (fresh upload) and the incremental-merge step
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
def cached_load_and_prepare(file_bytes, chunk_threshold_mb, chunk_size, case_grouping, remove_duplicates, merge_page_views):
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
def cached_merge_incremental(active_file_bytes, dataset_id, case_grouping, cache_dir, cache_sig, _raw_df):
    """Thin st.cache_resource wrapper around prox.merge_incremental, matching the
    caching convention used by cached_load_and_prepare/cached_run_full_analysis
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
    the same bytes cached_load_and_prepare is already keyed on) and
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
def cached_load_cached_dataset(dataset_id, cache_dir, cache_sig, remove_duplicates, merge_page_views):
    """Loads an incremental-cache dataset and derives df_ready from it, once -
    not on every rerun. Streamlit reruns the whole script on every widget
    interaction, so calling load_cached_dataset directly re-read and re-parsed
    the full gzip CSV each time the user touched a setting, while the previous
    rerun's frames were still alive: on a large cache that peak ran the
    process out of memory (ArrowMemoryError mid read_csv) while configuring
    a run.

    cache_sig (prox.cache_signature) makes this reload when the cache on disk
    actually changes (a merge, or a clear). cache_resource rather than
    cache_data for the same reason as cached_merge_incremental: no pickled
    defensive copy of a potentially very large frame on every hit.
    """
    df, manifest = load_cached_dataset(dataset_id, cache_dir=cache_dir)
    if df is None:
        return None, None, None
    return df, manifest, _prepare_df_ready(df, remove_duplicates, merge_page_views)


@st.cache_resource(show_spinner=False, max_entries=1)
def cached_load_saved_run(run_id, save_dir, cache_dir, source_sig, remove_duplicates, merge_page_views):
    """Same as cached_load_cached_dataset, for a saved run. A saved run's own
    files never change once written, so run_id identifies its data - except a
    cache-linked run, which reads through to its cache: source_sig is that
    cache's signature, so the run reloads when the cache changes."""
    df, manifest, error = load_saved_run(run_id, save_dir=save_dir, cache_dir=cache_dir)
    if df is None:
        return None, None, error, None
    return df, manifest, None, _prepare_df_ready(df, remove_duplicates, merge_page_views)


@st.cache_resource(show_spinner=False, max_entries=1, hash_funcs=_BY_IDENTITY)
def cached_prepare_df_ready(raw_df, remove_duplicates, merge_page_views):
    """_prepare_df_ready for a merged-with-cache upload, once per merge result."""
    return raw_df, _prepare_df_ready(raw_df, remove_duplicates, merge_page_views)


@st.cache_resource(show_spinner=False, max_entries=1, hash_funcs=_BY_IDENTITY)
def cached_winsorize(raw_df, df_ready, method, param):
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
def cached_quality_and_dedup(raw_df, remove_duplicates):
    """Data Quality Check on raw_df, then (if enabled) its deduplicated copy."""
    data_quality = check_data_quality(raw_df)
    deduped_df, n_duplicates_removed = drop_duplicate_events(raw_df) if remove_duplicates else (raw_df, 0)
    return raw_df, data_quality, deduped_df, n_duplicates_removed


@st.cache_resource(show_spinner=False, max_entries=2, hash_funcs=_BY_IDENTITY)
def cached_run_full_analysis(df_ready, config, output_folder="output"):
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
