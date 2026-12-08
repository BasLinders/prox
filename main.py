import logging
import os
import threading

import pandas as pd
import streamlit as st

from utility.bigquery_source import render_bigquery_source
from prox import (
    create_analysis_config,
    drop_duplicate_events,
    generate_mock_csv_bytes,
    DISCOVERY_ALGORITHMS,
    CONFORMANCE_METHODS,
    list_cached_datasets,
    clear_cached_dataset,
    cache_signature,
    DEFAULT_CACHE_DIR,
    list_saved_runs,
    load_saved_results,
    load_saved_analyses,
    delete_saved_run,
    DEFAULT_SAVED_RUNS_DIR,
)
from prox.loops import fit_loop_params_to_log
from prox.data_manager import find_emptying_step
from prox.explorer_filters import describe_step, split_filter_steps
from prox.presets import (
    DEFAULT_PRESETS_DIR,
    PresetError,
    build_preset,
    delete_preset,
    fit_config_to_log,
    list_presets,
    load_preset,
    preset_from_json,
    preset_to_json,
    save_preset,
)

from app.caching import (
    cached_column_nunique,
    cached_filter_steps,
    cached_load_and_prepare,
    cached_load_cached_dataset,
    cached_load_saved_run,
    cached_merge_incremental,
    cached_prepare_df_ready,
    cached_quality_and_dedup,
    cached_run_full_analysis,
    cached_winsorize,
)
from app.propensity import predictive_source
from app.results import render_results
from app.state import (
    RESULT_STATE_KEYS,
    SAVED_ANALYSIS_KEYS,
    ck,
    current_funnel_settings,
    load_restored_settings,
    restored,
    restored_settings,
)
from app.tabs.process_maps import ExplorerFilters

# Pre-selected as a starting point in the event-filter UI - GA4-style noise
# events that carry no process-mining signal. Only ones actually present in
# the uploaded log are pre-checked; the user can add/remove freely.
KNOWN_NOISE_ACTIVITIES = {
    "experience_impression", "view_cookie_bar", "javascript_error", "scroll",
    "view_item_list_empty", "user_engagement", "page_timestamp",
    "session_start", "first_visit",
}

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


# ---------------------------------------------------------------------------
# Settings restored from a saved run (Step 1 -> Load saved run) or a preset, if
# any. Read here, before the sidebar renders, so the config widgets below
# (sidebar, filter, sampling) start from those settings instead of the app
# defaults. See app/state.py's load_restored_settings for how the widgets are
# keyed per restored run (ck).
# ---------------------------------------------------------------------------
restored_config = load_restored_settings()["config"]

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
        "Remove Duplicate Events", value=bool(restored("data_loading", "remove_duplicates", True)),
        key=ck("remove_duplicates"),
        help=(
            "Drops events whose case, activity, and timestamp exactly match an "
            "earlier event, keeping the first, so repeated rows don't "
            "double-count activity frequencies and transition timings. The "
            "Data Quality Check still reports how many were found."
        ),
    )
    merge_page_views = st.checkbox(
        "Merge page_view into page-specific events",
        value=bool(restored("data_loading", "merge_page_views", True)),
        key=ck("merge_page_views"),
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
    restored_discovery = restored("discovery_params", "algorithm", None)
    discovery_algo = st.selectbox(
        "Algorithm",
        discovery_keys,
        index=discovery_keys.index(restored_discovery) if restored_discovery in discovery_keys else 0,
        key=ck("discovery_algo"),
        format_func=lambda key: DISCOVERY_ALGORITHMS[key]['label'],
        help="\n\n".join(
            f"**{v['label']}** - {v['help']}" for v in DISCOVERY_ALGORITHMS.values()
        )
    )
    noise_threshold = st.slider(
        "Noise Threshold", 0.0, 0.8, float(restored("discovery_params", "noise_threshold", 0.2)), 0.05,
        key=ck("noise_threshold"),
        help="Higher values produce a simpler model by filtering rare paths. Used by Inductive Miner only.",
        disabled=(discovery_algo != "inductive_miner")
    )

    st.divider()
    st.header("Conformance")
    conformance_keys = list(CONFORMANCE_METHODS.keys())
    restored_conformance = restored("conformance_params", "algorithm", None)
    conformance_algo = st.selectbox(
        "Method",
        conformance_keys,
        index=conformance_keys.index(restored_conformance) if restored_conformance in conformance_keys else 0,
        key=ck("conformance_algo"),
        format_func=lambda key: CONFORMANCE_METHODS[key]['label'],
        help="\n\n".join(
            f"**{v['label']}** - {v['help']}" for v in CONFORMANCE_METHODS.values()
        )
    )
    calculate_precision = st.checkbox(
        "Calculate Precision", value=bool(restored("conformance_params", "calculate_precision", True)),
        key=ck("calculate_precision"),
    )

    cpu_count = os.cpu_count() or 1
    cores = st.number_input(
        "CPU Cores", min_value=0, max_value=cpu_count,
        value=min(max(int(restored("speed_params", "cores", 1)), 0), cpu_count), step=1,
        key=ck("cores"),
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
        cached_raw_df, cached_manifest, df_ready = cached_load_cached_dataset(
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
    # run's settings (see app/state.py's load_restored_settings).
    chosen_manifest = next(m for m in known_runs if m.get("run_id") == chosen_run_id)
    if (chosen_run_id if chosen_manifest.get("config") else "default") != restored_settings()["scope"]:
        st.rerun()

    linked_dataset_id = chosen_manifest.get("source_dataset_id")
    with st.spinner("Loading saved run..."):
        saved_raw_df, saved_manifest, saved_run_error, saved_df_ready = cached_load_saved_run(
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
                st.session_state[ck("loop_params")] = saved_loop_params
            for key in SAVED_ANALYSIS_KEYS:
                if key in saved_analyses:
                    st.session_state[key] = saved_analyses[key]
            # The model's drivers and in-progress scores, as shown when it was saved.
            if saved_analyses.get("propensity_insights") and "propensity_model" in saved_analyses:
                st.session_state["propensity_insights"] = {
                    **saved_analyses["propensity_insights"],
                    "model_bundle": st.session_state["propensity_model"],
                    "source": predictive_source(),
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
        raw_df, df_ready, load_messages, has_category = cached_load_and_prepare(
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
            raw_df, incremental_stats, incremental_messages = cached_merge_incremental(
                active_file_bytes, dataset_id.strip(), case_grouping, DEFAULT_CACHE_DIR,
                cache_signature(dataset_id.strip(), cache_dir=DEFAULT_CACHE_DIR),
                raw_df,
            )
            for msg in incremental_messages:
                st.info(msg)
            # Only redo label refinement/memory optimization if the merge actually
            # changed the data - cached_load_and_prepare already computed df_ready
            # for this exact upload, and that's still correct when nothing merged in
            # (a fresh seed, or a case-grouping mismatch that skipped the merge).
            if incremental_stats.get("merged"):
                df_ready = cached_prepare_df_ready(raw_df, remove_duplicates, merge_page_views)[1]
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
        _, raw_df, df_ready, n_capped, lower, upper = cached_winsorize(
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
_, data_quality, deduped_raw_df, n_duplicates_removed = cached_quality_and_dedup(raw_df, remove_duplicates)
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
# Keyed per restored run/preset (ck), so loading one re-seeds the list from
# its saved steps. Steps naming activities this log doesn't have are dropped.
# ---------------------------------------------------------------------------
_staged_key = ck("explorer_filters")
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
# per restored run/preset (ck) so loading one re-seeds them from its config.
# They go into every later run's config, and so into presets and saved runs.
_loop_key = ck("loop_params")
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
            key=ck("filter_mode"),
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
            key=ck("selected_events"),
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
        key=ck("endpoint"),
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
    _, preview_df, emptied_at = cached_filter_steps(raw_df, filter_steps)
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
        "Enable Sampling", value=bool(restored("sampling_config", "enabled", False)),
        key=ck("enable_sampling"),
        help=(
            "Off by default: conformance checking runs on every case. Turn this "
            "on to check only a representative subset instead, which is much "
            "faster on large logs."
        )
    )
    if enable_sampling:
        sample_size = st.number_input(
            "Sample Size (cases)", min_value=50, max_value=1000,
            value=min(max(int(restored("sampling_config", "total_sample_size", 250)), 50), 1000), step=50,
            key=ck("sample_size"),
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

        raw_nunique = cached_column_nunique(raw_df)[1]
        strata_candidates = [
            c for c in raw_df.columns
            if c not in exclude_cols and raw_nunique[c] == 2 and _has_priority_value(raw_df[c])
        ]

        strata_col1, strata_col2 = st.columns([2, 1])
        with strata_col1:
            strata_options = ["(none - plain random sample)"] + strata_candidates
            default_strata = next((c for c in strata_candidates if c.lower() in {"purchase", "has_purchase"}), strata_options[0])
            restored_strata = restored("sampling_config", "strata_col", None)
            if restored_config and restored("sampling_config", "enabled", False):
                # 'case:concept:name' is the "(none)" sentinel - see strata_col below.
                default_strata = restored_strata if restored_strata in strata_candidates else strata_options[0]
            strata_choice = st.selectbox(
                "Prioritise a column when sampling",
                strata_options,
                index=strata_options.index(default_strata),
                key=ck("strata"),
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
                min(max(float(restored("sampling_config", "max_priority_ratio", 0.5)), 0.1), 1.0), 0.05,
                key=ck("max_priority_ratio"),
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

with st.expander("Save settings as preset"):
    st.caption(
        "Keeps the sidebar, filter and sampling settings above, the funnel from the "
        "Funnel tab and the activity groups from the Loops & Switches tab, in a small "
        "file you can apply to any later upload from the "
        "sidebar's **Configuration preset**. Settings are those last applied - click "
        "**Apply Configuration** first after changing the filter or sampling."
    )
    _saved_funnel = current_funnel_settings()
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

    _, results = cached_run_full_analysis(df_ready, config)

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
# Display results
# ---------------------------------------------------------------------------
render_results(ExplorerFilters(
    staged_key=_staged_key, preview_df=_filtered_preview_df, filters_empty=_filters_empty,
))
