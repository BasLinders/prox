# ProX - Process eXcavator

A modular process mining tool for analysing customer journeys from any event log. Upload an event log, and ProX automatically discovers the paths users take, identifies where they drop off or deviate, and surfaces business intelligence like repeat purchase rates, revenue lift, and funnel conversion. Built on [PM4Py](https://pm4py.fit.fraunhofer.de/), designed to run locally on a standard laptop.

---

## Contents

- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Input Data Format](#input-data-format)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Metrics Reference](#metrics-reference)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [License](#license)

---

## Features

- **Golden Path Discovery** - Inductive Miner (sound, robust) and Heuristics Miner (noisy/large logs) produce Petri net models; DFG (Directly-Follows Graph) gives a fast first look. The most frequent variant is rendered as a "Happy Path" BPMN diagram, and an interactive process map lets you explore the flow and click an activity or transition to filter on it.
- **Conformance Checking** - Token Replay for fast fitness and precision scores; State Equation A\* for exact per-trace deviations (skipped and unsolicited activities), optionally parallelized across CPU cores.
- **Bottleneck Analysis** - Activity and transition durations ranked by impact score; overall process health score.
- **Variant Analysis** - Top-20 variants with frequency, coverage, and duration statistics. A second table shows conversion rate and revenue per *route* (a variant cut off at the first purchase, so buyers and non-buyers who took the same steps share a route), with each route's share of cases and revenue.
- **Loops & Switches** - Measures the repeat and switch behaviour the process map only shows as arrows: back-navigation (A → B → A, inferred, since a browser back isn't an event), repeat visits to the same activity within a case, what follows a loop (next activity or exit) and where in the journey it happens, and conversion with vs. without loops. Define your own activity groups (e.g. menu navigation vs. search), use a column such as category, or use site sections from the page URLs, to measure switches between them. With a page URL column (e.g. GA4's `page_location`, detected automatically), each back-navigation is split into a return to the same URL, a move to another page of the same kind (product A → list → product B) or an event within one page, and loops are also measured between pages. The shares are also compared per segment in Segment Comparison.
- **Business Insights** - Repeat buyer detection, inter-purchase timing, revenue multiplier (repeat vs. one-time buyers), average order value, cart abandonment rate, category-level revenue breakdown, and revenue-over-time trend.
- **Funnel Analysis** - Conversion/drop-off rate across any sequence of activities you define, for any process in any industry — or let ProX auto-derive a likely order from the data as a starting point.
- **Segment Comparison** - Split the log by any low-cardinality column (e.g. device, traffic source) and compare health score, fitness, precision, repeat rate, and happy path side by side, optionally run in parallel across CPU cores.
- **Predictive Insights** - Train a conversion-propensity classifier (logistic regression, k-fold cross-validated) on in-progress cases to estimate their likelihood of reaching a chosen "success" activity, and surface the activities most associated with converting vs. not. Aggregate/driver-level only — no per-case scoring. Optional extra: `pip install -e ".[ml]"`.
- **Incremental Analysis** - Merge a freshly-loaded export into a named, on-disk cached dataset instead of reprocessing a recurring log from scratch each time; pick up a previously cached dataset on a later run.
- **Outlier Handling** - Opt-in winsorization of revenue/price outliers, capping by standard deviation or percentile, before discovery and analysis run.
- **BigQuery Live Data Source** - Connect directly to BigQuery and extract a GA4-style event log instead of uploading a CSV. Optional extra: `pip install --upgrade --force-reinstall "foe[bigquery] @ git+https://github.com/BasLinders/first-order-engine.git"` (the `--upgrade --force-reinstall` matters for reinstalls too - `foe`'s version string never bumps, so a plain `pip install` of the same URL won't pick up upstream changes), plus a `.streamlit/secrets.toml`.
- **Mock Data Generator** - Generate a realistic mock e-commerce event log in-app to try the full workflow without any real data.
- **Self-Contained HTML Reports** - Download a standalone report (no external dependencies, images embedded) for the full analysis or a segment comparison. Opens with a plain-language Executive Summary — health verdict, translated fitness/precision, biggest bottleneck, business/funnel highlights — for non-technical stakeholders, ahead of the detailed technical tables. Process-map diagrams are click-to-zoom.
- **Custom PDF Reports** - Build a scoped PDF report by opting into just the result sections you want, via `reportlab` (no system PDF dependencies).
- **Fast, Cached, and Local** - Chunked CSV loading for files up to 500 MB, categorical downcasting to reduce RAM usage, and Streamlit-layer caching (with capped cache sizes and background-threaded analysis) so re-running with unchanged inputs is near-instant and long runs don't disconnect the session. No cloud dependency and no GPU required — everything runs on your machine.
- **Streamlit UI** - All results presented across ten tabs; no notebook required.

---

## Installation

### Prerequisites

- Python 3.9+
- [Graphviz](https://graphviz.org/download/) - required for BPMN and Petri net visualisations
  - **Windows:** run the installer and add Graphviz to your system PATH
  - **macOS:** `brew install graphviz`

### Install dependencies

```bash
pip install -r requirements.txt
```

No compilation step is needed. The Cython conformance module from earlier versions has been replaced with pure Python.

All dependencies are declared in `pyproject.toml`. `requirements.txt` installs ProX from it with the `[ml]` extra (Predictive Insights tab) and the BigQuery client libraries. For development, `pip install -r requirements-dev.txt` adds pytest and pyflakes.

Two optional extras unlock features that most users won't need:

```bash
# BigQuery live data source (also requires a filled-in .streamlit/secrets.toml)
pip install -e ".[bigquery]"

# AI conclusion (Gemini summary; also requires GEMINI_API_KEY in .streamlit/secrets.toml)
pip install -e ".[ai]"
```

These, and the Predictive Insights tab on a bare `pip install -e .`, degrade gracefully to an on-screen message rather than crashing when their extra isn't installed.

---

## Usage

```bash
streamlit run main.py
```

This opens the app in your browser. From there:

1. **Load data** — upload a CSV, connect to BigQuery, load a previously cached incremental dataset, or generate a mock event log to try the app without any real data.
2. **Merge into an incremental cache** (optional) if you're re-running a recurring export, so already-seen rows aren't reprocessed from scratch.
3. **Handle outliers** (optional) by winsorizing revenue/price columns.
4. **Configure** the discovery algorithm, noise threshold, conformance method, precision, CPU cores, event filters, and sampling (including stratification) inside the configuration form. **Apply Configuration** updates the filtered case and event counts without running anything.
5. Click **Run Analysis**. It applies the form's current settings itself, so clicking Apply first is optional.
6. Explore results across ten tabs: Process Maps, Variants, Loops & Switches, Bottlenecks, Conformance, Funnel, Business Insights, Session Insights, Segment Comparison, and Predictive Insights.
7. **Download** a self-contained HTML report from the top of the page, a segment comparison report from the Segment Comparison tab, or build a scoped custom PDF report from the results page.

### Using the engine directly

The `ProX` package is fully importable for scripting or notebook use:

```python
from prox import load_and_validate_csv, create_analysis_config, run_full_analysis

df, messages, has_category = load_and_validate_csv(open("my_log.csv", "rb"))

config = create_analysis_config(
    discovery_algo="inductive_miner",
    noise_threshold=0.2,
    conformance_algo="token_replay",
    sample_size=250,
)

results = run_full_analysis(df, config)
```

`results` is a plain dict with keys: `log_summary`, `model`, `conformance`, `performance`, `visualizations`, `repeat_purchase_analysis`, `funnel_analysis`, `loop_analysis`, and `variant_outcomes` (only when the log has purchase events).

---

## Input Data Format

ProX expects a CSV file with at least three columns:

| Column | Description | Accepted names |
|---|---|---|
| Case ID | Unique session or journey identifier | `session_id`, `case_id`, `trace_id`, `ga_session_id`, … |
| Activity | Event or action name | `event_name`, `activity`, `action`, `event`, … |
| Timestamp | When the event occurred | `timestamp`, `event_timestamp`, `created_at`, `datetime`, … |
| User ID | Customer identifier (for composite key) | `user_id`, `user_pseudo_id`, `customer_id`, … |

Column names are auto-detected, including Dutch aliases (`gebruikers id`, `tijdstempel`, etc.) — see `COLUMN_MAPPINGS` in `prox/config.py` for the full list. If both a user ID and a session ID are present, ProX creates a composite case key (`user_id + session_id`) to correctly scope sessions per user.

Optional columns that unlock additional analytics:

| Column | Unlocks |
|---|---|
| `price` / `revenue` / `event_value` | Revenue metrics in Business Insights (AOV, revenue trend, value multiplier) |
| `purchase` / `transaction` | Repeat buyer detection, crop filter, cart-abandonment outcome |
| `add_to_cart` | Cart abandonment rate |
| `page_type` / `screen_class` | Automatic `page_view` label refinement |
| `page_location` / `page_url` | Optional; tightens page-view merging to events from the same URL |
| `category` | Category-level filters and revenue breakdown |

None of the above is e-commerce-only by requirement — the Funnel tab works on any sequence of activities in your log, whether or not any of these columns are present.

---

## Configuration

`create_analysis_config()` builds the config dict `run_full_analysis()` expects. Parameters are grouped below by the pipeline stage they affect; see `prox/config.py` for the full defaults.

### Discovery

| Parameter | Default | Description |
|---|---|---|
| `discovery_algo` | `"inductive_miner"` | `"inductive_miner"`, `"heuristics_miner"`, or `"dfg"` |
| `noise_threshold` | `0.2` | Inductive Miner noise filter (0.0-0.8). Higher = simpler model. |
| `dependency_threshold` | `0.9` | Heuristics Miner dependency strength threshold. |
| `activity_threshold` | `0` | Heuristics Miner: minimum activity occurrences for inclusion. |

### Conformance & sampling

| Parameter | Default | Description |
|---|---|---|
| `conformance_algo` | `"token_replay"` | `"token_replay"` (fast) or `"state_equation_a_star"` (per-trace deviations) |
| `calculate_precision` | `True` | Include precision score in conformance output |
| `cores` | `1` | CPU cores for alignment computation (State Equation A\* only). `0` = all available minus one. |
| `sample_size` | `250` | Cases used for conformance checking |
| `enable_sampling` | `True` | Stratified sampling to preserve rare events (e.g. purchases) |
| `strata_col` | `"purchase"` | Column used to prioritise rare cases when sampling |
| `max_priority_ratio` | `0.5` | Max share of the sample reserved for priority (strata) cases |

### Performance analysis

| Parameter | Default | Description |
|---|---|---|
| `time_unit` | `"minutes"` | Duration unit: `"seconds"`, `"minutes"`, `"hours"`, `"days"` |
| `bottleneck_threshold_percentile` | `75` | Percentile above which an activity/transition counts as a bottleneck |
| `bottleneck_top_k` | `50` | Max activities considered for the bottleneck visualisation |
| `max_bottleneck_edges` | `2` | Max bottleneck transitions highlighted per activity in the diagram |

### Business insights & funnel

| Parameter | Default | Description |
|---|---|---|
| `business_params` | see below | Dict override: `user_col`, `revenue_col`, `purchase_values`, plus optional `cart_values` and `funnel_steps` |
| `filter_steps` | see below | List of filter dicts applied before discovery |

Default `business_params`: `{"user_col": "user_id", "revenue_col": "event_value", "purchase_values": ["purchase", "has_purchase"]}`. Set `cart_values` (default `["add_to_cart", "add_to_basket"]`) to change cart-abandonment detection, or `funnel_steps` (default `None`, auto-derived from the data) to define an explicit, ordered funnel — the same option exposed interactively in the Funnel tab.

### Loops & switches

| Parameter | Default | Description |
|---|---|---|
| `loop_params` | `{"activity_groups": {}, "group_col": None, "include_ungrouped": False}` | Groups to measure switches between: `activity_groups` maps a group name to its activities (e.g. `{"Navigation": ["view_item_list"], "Search": ["search"]}`), or `group_col` names a column whose values are the groups (e.g. `"category"`). `include_ungrouped` puts everything outside the groups in one more group, `(other)`, instead of skipping it |
| `loop_params["url_col"]` | detected | The column with each event's URL. Without the key, the first of `page_location`, `page_url` or `page_path` in the log is used; `None` turns the URL analysis off |
| `loop_params["url_rules"]` | `[]` | `[[regex, replacement], ...]` applied in order to each page path, e.g. `[["^/(nl\|en)(/\|$)", "/"], ["^/p/[^/]+$", "/p/{slug}"]]` to drop a language prefix and treat all product pages as one |
| `loop_params["collapse_ids"]` | `True` | Replace ID-like path segments (digits, UUIDs, long hex, runs of 5+ digits) with `{id}` |
| `loop_params["sections"]` | `{}` | `{section: [regex, ...]}` matched against each page path; a page matching none gets its path's first segment (`home` for `/`) |
| `loop_params["group_by_section"]` | `False` | Use the site sections as the groups for switches |

Back-navigation and repeat visits are always measured, over every activity; switches only when groups are set. By default, activities in no group are skipped, so a switch is a move straight from one group to another. With `include_ungrouped`, moves into and out of the other activities count too, and G1 → (other) → G1 counts as a switch back. Consecutive events in the same group count as one visit. In the app, groups are defined in the Loops & Switches tab and carried into later runs, Segment Comparison, presets and saved runs. `analyze_loops()` runs the same analysis on any event log.

URLs are reduced to their path - no domain, query string or fragment, which can carry personal data - before anything is reported, shown or sent to the AI conclusion. The same-URL / another-URL split compares exact paths; the page-level analysis and sections use the paths after `url_rules` and `collapse_ids`. In the page-level analysis, consecutive events on one page (within one session) are one visit and events without a URL are left out, so it finds loops that event names hide, such as between content pages that are all `page_view`.

### Outlier handling (winsorization)

Winsorization of the `price`/revenue column is opt-in and UI-only (not part of `CONFIG`/`business_params`) — off by default. Two methods are available: capping at mean ± N standard deviations (N between 1 and 5, default 3.0), or capping at the [P, 100−P] percentile range (P between 0.5 and 10, default 1.0). To use it from the engine directly, call `winsorize_series()` from the `prox` package before running the pipeline.

### Data loading

| Parameter | Default | Description |
|---|---|---|
| `max_file_size_mb` | `500` | Reject uploads larger than this |
| `chunk_threshold_mb` | `50` | Files above this size are loaded in chunks |
| `chunk_size` | `50000` | Rows per chunk when chunked loading is used |

### Filter steps

Filters are applied in order before the discovery stage. Each step is a dict with a `type` key:

```python
filter_steps=[
    # Remove noise events at the row level
    {"type": "activity", "activities": ["scroll", "session_start"], "mode": "remove_events"},

    # Keep only traces that reached a purchase, then take the top 10 variants
    {"type": "crop", "activity": ["purchase", "has_purchase"], "top_n": 10},
]
```

Available filter types: `activity`, `crop`, `case_duration`, `endpoints`, `attribute`, `top_variants`, `directly_follows`.

`directly_follows` keeps (or, with `"mode": "not_contains"`, removes) cases where one activity is immediately followed by another:

```python
{"type": "directly_follows", "source": "view_item", "target": "add_to_cart", "mode": "contains"}
```

---

## Project Structure

```
prox/               Engine package — import this from any Python script
├── __init__.py     Public API
├── config.py       Column mappings and default configuration
├── data_manager.py CSV loading, cleaning, filtering, sampling, winsorization
├── discovery.py    Process discovery (Inductive, Heuristics Miners, DFG)
├── conformance.py  Fitness, precision, alignment-based trace deviations
├── analytics.py    Performance metrics, bottlenecks, business insights, funnel analysis
├── visualizer.py   BPMN and Petri net diagram generation
├── process_graph.py Directly-follows graph data for the interactive process map
├── loops.py        Back-navigation, repeat-visit and group-switch analysis
├── explorer_filters.py Turns clicks on that map into filter steps
├── components/     Interactive process map (Cytoscape.js, vendored, runs offline)
├── report.py       Self-contained HTML report export
├── segments.py     Segment comparison — runs the pipeline per segment, optionally in parallel
├── incremental.py  On-disk cache for merging recurring exports across runs
├── predictive.py   Conversion-propensity model (Predictive Insights tab, optional: prox[ml])
├── mock_data.py    Mock GA4-style event log generator
└── pipeline.py     Orchestrator — runs all stages in sequence

main.py             Streamlit app entry point: page setup, data loading, sidebar
                    and filters, then the results
app/                The app's UI modules main.py uses
├── state.py        Session-state keys and settings restored from a saved run/preset
├── caching.py      Streamlit caches around loading, filtering and the pipeline
├── results.py      The results area (one fragment): summary, tabs, AI, PDF
├── tabs/           One module per results tab, each with render(results)
├── ai_conclusion.py, propensity.py, widgets.py
utility/            Standalone UI-layer tools main.py wires in - BigQuery live
                    data source (utility/bigquery_source.py, optional:
                    prox[bigquery] + .streamlit/secrets.toml) and the modular,
                    opt-in-sections PDF report builder (utility/pdf_builder.py)
tests/              pytest suite covering the prox/engine and utility/pdf_builder.py
scripts/            Dev tooling (e.g. pipeline profiling), not part of the installable package
docs/               Reference docs (see Documentation below) and development status
output/             Generated PNGs and CSVs (created on first run)
```

---

## Metrics Reference

| Metric | What it means |
|---|---|
| **Fitness** | How much of the log the model can replay (0-1). Low fitness means many cases deviate. |
| **Precision** | How much the model allows behaviour not seen in the log (0-1). Low precision means an overly permissive model. |
| **Health Score** | Composite score (0-100) penalising high duration variability and a large bottleneck ratio. |
| **Repeat Rate** | Percentage of identified buyers who made more than one purchase. |
| **Value Multiplier** | Average lifetime revenue: repeat buyers ÷ one-time buyers. |
| **Average Order Value** | Mean revenue per completed purchase. |
| **Cart Abandonment Rate** | Percentage of add-to-cart sessions that didn't go on to purchase. |
| **Back-navigation** | Percentage of cases that return to the activity they just left (A → B → A). |
| **Repeat Visits** | Percentage of cases that visit the same activity more than once. |
| **Group Switches** | Percentage of cases that move between two of your activity groups (or column values) at least once. |
| **Funnel Drop-off** | Percentage of cases that reached a funnel stage but didn't continue to the next one. |

---

## Limitations

- Precision calculation uses ETC Conformance Token (fast approximation). Full alignment-based precision is disabled due to memory cost on standard hardware.
- Visualisations require Graphviz to be installed and on the system PATH.
- Very large logs (>10 000 events after filtering) will trigger a warning; enabling sampling is recommended.
- Back-navigation is inferred from an A → B → A pattern, because a browser back isn't recorded as an event. Following a link back to A looks exactly the same. Page URLs narrow this down (same URL, another URL, within one page) but can't tell a back button from a link either.
- Funnel auto-derivation is a heuristic aimed at typical, roughly-linear processes — pass an explicit funnel definition (via the Funnel tab, or `funnel_steps` in `business_params`) for a guaranteed-correct funnel, especially on logs with a lot of optional/noise activity.

---

## Documentation

- [`docs/user/getting_started.md`](docs/user/getting_started.md) - setup, running the app, troubleshooting.
- [`docs/user/concepts.md`](docs/user/concepts.md) - process mining concepts (fitness, precision, alignment) explained for non-technical readers.
- [`docs/dev/dev_roadmap.md`](docs/dev/dev_roadmap.md) - current development status and roadmap, for anyone tracking or contributing to ProX.
- [`docs/dev/cleanup.md`](docs/dev/cleanup.md) - the staged plan for restructuring the repo.

---

## License
This repository is not licensed for use, modification, or distribution.
All rights reserved.
