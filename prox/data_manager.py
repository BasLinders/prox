import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple

from .config import COLUMN_MAPPINGS

logger = logging.getLogger(__name__)

# Activity-name values that mark a 'purchase' or 'add_to_cart' event, used to
# derive those flag columns when the source data doesn't already have one --
# e.g. a live BigQuery extract or a plain event-name CSV, where "purchase" is
# only a *value* inside concept:name, not its own 0/1 column. Mirrors
# prox.analytics's purchase_values/cart_values defaults and the 'purchase'/
# 'add_to_cart' columns prox/mock_data.py bakes into every mock row, so real
# and mock logs present the same schema to steps (e.g. main.py's sampling
# stratify-column picker) that expect a literal binary column.
_ACTIVITY_FLAG_COLUMNS = {
    'purchase': ['purchase', 'has_purchase'],
    'add_to_cart': ['add_to_cart', 'add_to_basket'],
}

# Near-duplicate settings (module-level so the function signature stays unchanged)
NEAR_DUPLICATE_WINDOW_SECONDS: float = 5.0
# Extra columns that must match for two events to count as duplicates.
# Columns not present in the log are ignored; NaN matches NaN.
NEAR_DUPLICATE_ATTRIBUTE_COLS: Tuple[str, ...] = ('page_path', 'item_name')
# Activities where fast repeats are real behaviour and should never be merged.
NEAR_DUPLICATE_EXCLUDED_ACTIVITIES: Tuple[str, ...] = ('add_to_cart', 'remove_from_cart')


def load_and_validate_csv(
    uploaded_file,
    chunk_threshold_mb: int = 50,
    chunk_size: int = 50000,
    case_grouping: str = "user"
) -> Tuple[pd.DataFrame | None, list, bool]:
    """
    Loads, validates, and cleans an event log CSV into a PM4Py-compatible DataFrame.

    Handles file size checks, auto-mapping of column names to XES standards,
    case key creation, and timestamp parsing.

    A user-scoped `session_id` (user_id + raw session id, so the same session
    id re-used by two different users doesn't collide) is always created. Which
    of the two becomes the PM4Py case (`case:concept:name`) is controlled by
    `case_grouping`:
      - "user"    (default) - one case per user, spanning all of their sessions.
                    Needed to see a user's sequence of sessions (e.g. "browsing
                    session, then a buying session") rather than just one
                    session in isolation.
      - "session" - one case per session (the previous default behaviour),
                    i.e. case:concept:name == session_id.

    Returns
    -------
    df : pd.DataFrame or None
    messages : list of str
    has_category : bool
    """
    if case_grouping not in ("user", "session"):
        case_grouping = "user"
    errors = []
    notes = []

    try:
        if hasattr(uploaded_file, 'seek'):
            uploaded_file.seek(0, 2)
            file_size_mb = uploaded_file.tell() / (1024 * 1024)
            uploaded_file.seek(0)
        else:
            file_size_mb = 0

        if file_size_mb > chunk_threshold_mb:
            notes.append(f"Large file ({file_size_mb:.1f} MB). Using chunked loading.")
            try:
                df = _load_csv_chunked(uploaded_file, chunk_size=chunk_size)
            except Exception as e:
                errors.append(f"Chunk loading failed: {e}")
                return None, errors, False
        else:
            df = pd.read_csv(uploaded_file)
            df.columns = df.columns.str.strip().str.lower()

        if 'item_category' in df.columns:
            df['item_category'] = df['item_category'].fillna('General')
        if 'item_list_name' in df.columns:
            df['item_list_name'] = df['item_list_name'].fillna('General')

    except Exception as e:
        errors.append(f"Error loading file: {e}")
        return None, errors, False

    if df.empty:
        errors.append("The uploaded file is empty.")
        return None, errors, False

    # --- Column Mapping ---
    df_columns = set(df.columns)
    rename_mapping = {}
    mapped_standards = set()

    for standard_name, keywords in COLUMN_MAPPINGS.items():
        if standard_name in mapped_standards:
            continue
        exact_matches = keywords & df_columns
        if exact_matches:
            original_col = next(iter(exact_matches))
            if original_col not in rename_mapping:
                rename_mapping[original_col] = standard_name
                mapped_standards.add(standard_name)
                if len(exact_matches) > 1:
                    notes.append(f"Multiple columns matched '{standard_name}'. Using '{original_col}'.")

    for standard_name, keywords in COLUMN_MAPPINGS.items():
        if standard_name not in mapped_standards:
            for col_name in df_columns:
                if col_name not in rename_mapping:
                    if any(keyword in col_name for keyword in keywords):
                        rename_mapping[col_name] = standard_name
                        mapped_standards.add(standard_name)
                        notes.append(f"Auto-mapped '{col_name}' -> '{standard_name}'")
                        break

    if rename_mapping:
        df.rename(columns=rename_mapping, inplace=True)

    # --- Critical Validation ---
    CRITICAL_COLS = {'case:concept:name', 'concept:name', 'time:timestamp', 'user_id'}
    missing_cols = CRITICAL_COLS - set(df.columns)

    if missing_cols:
        details = []
        for col in missing_cols:
            keywords = COLUMN_MAPPINGS.get(col, {col})
            details.append(f"'{col}' (look for: {', '.join(list(keywords)[:3])})")
        errors.append(f"Missing required columns: {', '.join(details)}.")
        return None, errors + notes, False

    # --- Cleaning & Key Creation ---
    initial_rows = len(df)
    subset_cols = [c for c in ['case:concept:name', 'user_id', 'concept:name'] if c in df.columns]
    df.dropna(subset=subset_cols, inplace=True)

    dropped = initial_rows - len(df)
    if dropped > 0:
        notes.append(f"Removed {dropped} rows with missing ID or Activity.")

    if df.empty:
        errors.append("Critical Error: All rows contained missing IDs. Check data quality.")
        return None, errors + notes, False

    try:
        df['user_id'] = df['user_id'].astype(str)
        df['case:concept:name'] = df['case:concept:name'].astype(str)
        df['session_id'] = df['user_id'] + '_' + df['case:concept:name']
        if case_grouping == "user":
            df['case:concept:name'] = df['user_id']
            notes.append("Case ID set to User (case:concept:name = user_id). Session IDs kept in 'session_id' for session-level insights.")
        else:
            df['case:concept:name'] = df['session_id']
            notes.append("Composite Case ID created (user_id + session_id).")
    except Exception as e:
        errors.append(f"Error creating composite key: {e}")
        return None, errors + notes, False

    try:
        df['time:timestamp'] = pd.to_datetime(df['time:timestamp'], errors='coerce')
        invalid_count = df['time:timestamp'].isna().sum()
        if invalid_count > 0:
            df = df[df['time:timestamp'].notna()]
            notes.append(f"Removed {invalid_count} rows with invalid timestamps.")
    except Exception as e:
        errors.append(f"Critical error parsing timestamps: {e}")
        return None, errors + notes, False

    # --- Derive purchase / add_to_cart flags from activity names, if missing ---
    for flag_col, activity_values in _ACTIVITY_FLAG_COLUMNS.items():
        if flag_col in df.columns:
            continue
        pattern = '|'.join(activity_values)
        matched = df['concept:name'].astype(str).str.lower().str.contains(pattern, na=False)
        if matched.any():
            df[flag_col] = matched
            notes.append(f"Derived '{flag_col}' column from activity names matching {activity_values}.")

    has_category = 'category' in df.columns
    if not has_category:
        notes.append("No 'category' column found. Category filters disabled.")
    if 'price' not in df.columns:
        notes.append("No 'price' column found. Revenue analysis disabled.")
    if 'purchase' not in df.columns and 'add_to_cart' not in df.columns:
        notes.append("E-commerce columns missing. Some metrics may be unavailable.")

    if df.empty:
        errors.append("Critical Error: No valid data remaining after cleaning.")
        return None, errors + notes, False

    logger.info("CSV loaded: %d events, %d cases.", len(df), df['case:concept:name'].nunique())
    return df, errors + notes, has_category


def _load_csv_chunked(uploaded_file, chunk_size: int = 50000) -> pd.DataFrame:
    chunks = []
    if hasattr(uploaded_file, 'seek'):
        uploaded_file.seek(0)
    with pd.read_csv(uploaded_file, chunksize=chunk_size) as reader:
        for chunk in reader:
            chunk.columns = chunk.columns.str.strip().str.lower()
            chunk.dropna(how='all', inplace=True)
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)



# pm4py.convert_to_event_log() requires case:concept:name and concept:name to be
# plain string dtype, not category — both are structurally low-cardinality
# (every case has multiple events, activities repeat by nature), so they'd
# otherwise get swept up by the category-downcasting below and break discovery.
_PM4PY_REQUIRED_STRING_COLUMNS = frozenset(['case:concept:name', 'concept:name'])


def optimize_dataframe_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Converts low-cardinality string columns to category dtype to reduce RAM usage.

    Uses is_string_dtype rather than a bare `== 'object'` check, since pandas 2.x+
    infers plain string columns as a dedicated 'str' dtype rather than 'object'.
    """
    for col in df.columns:
        if col in _PM4PY_REQUIRED_STRING_COLUMNS:
            continue
        if pd.api.types.is_string_dtype(df[col].dtype):
            if len(df[col].unique()) / len(df[col]) < 0.5:
                df[col] = df[col].astype('category')
    return df


_PM4PY_CORE_COLUMNS = ['case:concept:name', 'concept:name', 'time:timestamp']


def to_pm4py_frame(event_log_df: pd.DataFrame) -> pd.DataFrame:
    """Slim, time-ordered copy of the log for handing straight to PM4Py.

    Discovery and visualisation pass DataFrames to PM4Py rather than
    converting to an EventLog first: pm4py.convert_to_event_log() builds a
    Python object per event (measured ~18x the DataFrame's memory, roughly
    1KB/event), and it was being done twice per run on the full post-filter
    log. Only the three columns PM4Py reads are kept.

    Events are stably sorted by case, then timestamp. convert_to_event_log()
    kept file row order, which isn't time order once a case spans overlapping
    sessions (case_grouping="user"), while PM4Py's DataFrame path orders by
    timestamp - sorting here makes both paths agree (verified identical nets
    and trees for every discovery algorithm) and matches the ordering
    analytics.py already uses. Stable, so tied timestamps keep row order.
    """
    slim = event_log_df[_PM4PY_CORE_COLUMNS].copy()
    slim['concept:name'] = slim['concept:name'].astype(str)
    return slim.sort_values(['case:concept:name', 'time:timestamp'], kind='stable')


def check_trace_length(df: pd.DataFrame) -> Dict[str, Any]:
    """Returns descriptive statistics for trace lengths (events per case)."""
    case_lengths = df.groupby('case:concept:name').size()
    stats = case_lengths.describe().to_dict()
    stats['p95'] = int(case_lengths.quantile(0.95))
    stats['p99'] = int(case_lengths.quantile(0.99))
    return stats


def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Lightweight, objective diagnostics on an already-loaded event log,
    meant to be surfaced before analysis runs so messy data is caught early
    instead of producing a confusing downstream result (a health score or
    process map that looks wrong for reasons that aren't obvious from the
    result alone).

    Complements load_and_validate_csv()'s own checks - missing case/user IDs,
    missing activities, and unparseable timestamps are already dropped
    there - by looking at what's left in a clean-by-that-definition log:
    exact duplicate events, cases with no transitions to analyse, and events
    logged out of chronological order within a case.

    NOTE: Reports only exact duplicates, while drop_duplicate_events() also
    drops near-duplicates. The number reported by this function is lower than
    the actual count of rows to be removed.

    Returns
    -------
    dict with keys:
        'duplicate_events'    : count of exact (case, activity, timestamp)
                                 duplicates
        'single_event_cases'  : count of cases with only one event
        'out_of_order_events' : count of events that occur earlier than the
                                 previous event in the same case, as logged
        'issues'              : list of human-readable strings, one per check
                                 that found something (empty if the log is
                                 clean by all three checks)
    """
    result = {
        'duplicate_events': 0,
        'single_event_cases': 0,
        'out_of_order_events': 0,
        'issues': [],
    }

    if df is None or df.empty:
        return result

    n_cases = df['case:concept:name'].nunique()

    dup_mask = df.duplicated(subset=['case:concept:name', 'concept:name', 'time:timestamp'], keep=False)
    n_dup = int(dup_mask.sum())
    result['duplicate_events'] = n_dup
    if n_dup:
        result['issues'].append(
            f"{n_dup} duplicate event(s) - the same case, activity, and timestamp appear more "
            "than once. This can double-count activity frequencies and transition timings."
        )

    case_sizes = df.groupby('case:concept:name').size()
    n_single = int((case_sizes == 1).sum())
    result['single_event_cases'] = n_single
    if n_single:
        pct = n_single / n_cases * 100 if n_cases else 0.0
        result['issues'].append(
            f"{n_single} case(s) ({pct:.1f}%) have only one event - there's no transition to "
            "analyse for process discovery or bottleneck detection in those cases."
        )

    time_diff = df.groupby('case:concept:name')['time:timestamp'].diff()
    n_out_of_order = int((time_diff < pd.Timedelta(0)).sum())
    result['out_of_order_events'] = n_out_of_order
    if n_out_of_order:
        result['issues'].append(
            f"{n_out_of_order} event(s) occur earlier than the previous event in the same case. "
            "PRoX sorts events by timestamp before analysis, so this won't break the pipeline, "
            "but out-of-order source data often signals a data export or timezone issue worth checking."
        )

    return result


def drop_duplicate_events(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Removes duplicate events, keeping the first occurrence of each, so repeated
    rows don't double-count activity frequencies and transition timings.

    Two kinds of duplicates are removed:

    1. Exact duplicates - the same (case, activity, timestamp) triple
       check_data_quality() flags (unchanged behaviour).
    2. Near-duplicates - the same activity in the same case, with the same
       values in NEAR_DUPLICATE_ATTRIBUTE_COLS, within
       NEAR_DUPLICATE_WINDOW_SECONDS of the previous identical event. This
       catches double tagging (e.g. a site tag plus a Shopify web pixel firing
       the same event a second or two apart), where timestamps differ.
       The two events need not be adjacent, and different pages/items that
       share an activity label are never merged. Activities in
       NEAR_DUPLICATE_EXCLUDED_ACTIVITIES are skipped.

    Each event is compared to the previous identical event, whether or not that
    one was removed, so a burst of identical events less than the window apart
    collapses to the first event.

    Deterministic for a given row order (stable sort on case, timestamp,
    original position), so applying it separately to two frames with the same
    rows in the same order (e.g. the raw log and its analysis-ready copy)
    removes the same events from both.

    Returns
    -------
    (deduplicated DataFrame, number of rows removed)
    """
    if df is None or df.empty:
        return df, 0

    case_col, act_col, ts_col = 'case:concept:name', 'concept:name', 'time:timestamp'

    # 1. Exact duplicates
    exact = df.duplicated(subset=[case_col, act_col, ts_col], keep='first').to_numpy()

    # 2. Near-duplicates
    attrs = [c for c in NEAR_DUPLICATE_ATTRIBUTE_COLS if c in df.columns]
    if not attrs:
        # Without page/item attributes we can't tell a double-tagged hit from a
        # real repeat of the same activity, so fall back to exact duplicates only.
        dup_mask = exact
        n_removed = int(dup_mask.sum())
        return (df[~dup_mask], n_removed) if n_removed else (df, 0)
    keys = [case_col, act_col] + attrs

    # Sorted working copy; '_pos' keeps each row's original position in df
    work = df[keys].copy()
    work['_ts'] = pd.to_datetime(df[ts_col])
    work['_pos'] = np.arange(len(df))
    work = work.sort_values([case_col, '_ts', '_pos'], kind='mergesort')

    gap = (
        work.groupby(keys, dropna=False, sort=False)['_ts']
        .diff()
        .dt.total_seconds()
    )
    near_sorted = (
        (gap <= NEAR_DUPLICATE_WINDOW_SECONDS).fillna(False)
        & ~work[act_col].isin(NEAR_DUPLICATE_EXCLUDED_ACTIVITIES)
    )
    near = np.zeros(len(df), dtype=bool)
    near[work.loc[near_sorted, '_pos'].to_numpy()] = True

    dup_mask = exact | near
    n_removed = int(dup_mask.sum())
    if not n_removed:
        return df, 0
    return df[~dup_mask], n_removed


# Events that, in a conventional GA4 setup, fire once per page load of a
# templated page and so already say which page the user is on. A page_view
# fired alongside one of them is the same page load counted twice.
# add_to_cart / select_item / add_shipping_info / add_payment_info are left out:
# they are interactions, not page loads.
PAGE_SPECIFIC_EVENTS = (
    'view_item', 'view_item_list', 'view_cart', 'begin_checkout',
    'view_search_results', 'purchase',
)

# page_view and its page-specific event are fired by the same page load, so
# they land within moments of each other; the page-specific one can lag by the
# time its product/list data takes to resolve.
PAGE_VIEW_MERGE_WINDOW_SECONDS = 5.0

# Columns that, when present, identify the page an event fired on and so
# tighten the match (a page_view only merges with an event from the same URL).
# The query string and fragment are ignored: tracking parameters such as gclid
# can sit on the page_view's URL and not on the page-specific event's.
_PAGE_KEY_COLUMNS = ('page_location', 'page_url')


def merge_page_views_into_page_events(
    df: pd.DataFrame,
    page_view_activity: str = 'page_view',
    page_events=PAGE_SPECIFIC_EVENTS,
    window_seconds: float = PAGE_VIEW_MERGE_WINDOW_SECONDS,
) -> Tuple[pd.DataFrame, int]:
    """
    Drops each page_view that a page-specific event (view_item, view_item_list,
    ...) already accounts for, so a templated page is one step in the journey
    instead of page_view followed by view_item. The page_views that remain are
    the pages with no event of their own - CMS pages such as the homepage or
    customer service - which refine_activity_labels can then name from
    page_type, when that column exists. This step needs no page_type.

    A page_view is merged when a page-specific event in the same case occurs
    at the same time or up to window_seconds after it (and, if the log has a
    page_location / page_url column, on the same URL, ignoring the query string
    and fragment). The page-specific event
    is never strictly *before* its own page_view, so an event that fired
    earlier belongs to the previous page and does not absorb the page_view of
    the next one. Because equal timestamps count as a match, the result does
    not depend on how tied events happen to be ordered. Each page-specific
    event merges only the nearest page_view before it, so a fast click-through
    from a CMS page does not lose the CMS page's page_view.

    Single-page apps: this assumes a page-specific event marks a page load.
    In a SPA, a route change usually fires page_view too, so it merges as
    intended; but an event can also fire without a page load - view_item_list
    for a product carousel on the homepage, begin_checkout on a button click -
    and then absorbs the page_view of the page it sits on, hiding that page.
    Drop such events from page_events when your tracking does that.

    Returns
    -------
    (DataFrame without the merged page_views, number of page_views removed)
    """
    required = ('case:concept:name', 'concept:name', 'time:timestamp')
    if df is None or df.empty or any(c not in df.columns for c in required):
        return df, 0

    names = df['concept:name']
    is_page_view = (names == page_view_activity).to_numpy()
    is_specific = names.isin(list(page_events)).to_numpy()
    if not is_page_view.any() or not is_specific.any():
        return df, 0

    key_col = next((c for c in _PAGE_KEY_COLUMNS if c in df.columns), None)
    by = ['case:concept:name']
    cols = ['case:concept:name', 'time:timestamp']
    if key_col:
        by.append('_page_key')
        cols.append(key_col)

    def _frame(mask):
        out = df.loc[mask, cols].copy()
        out['_row'] = np.flatnonzero(mask)  # position, so a non-unique index is safe
        if key_col:
            out['_page_key'] = (
                out.pop(key_col).fillna('').astype(str).str.replace(r'[?#].*', '', regex=True)
            )
        return out.sort_values('time:timestamp', kind='stable')

    right = _frame(is_page_view)
    left = _frame(is_specific).drop(columns='_row')

    # Latest page_view at or before each page-specific event, inside the window.
    matched = pd.merge_asof(
        left, right, on='time:timestamp', by=by,
        direction='backward', allow_exact_matches=True,
        tolerance=pd.Timedelta(seconds=window_seconds),
    )['_row'].dropna().unique().astype(int)

    if not len(matched):
        return df, 0
    keep = np.ones(len(df), dtype=bool)
    keep[matched] = False
    return df[keep], len(matched)


def get_trace_signature(trace) -> tuple:
    """Returns a hashable tuple of activity names representing a trace variant."""
    return tuple(str(e['concept:name']) for e in trace)


def refine_activity_labels(
    df: pd.DataFrame,
    target_activity: str = 'page_view',
    context_column: str = None
) -> pd.DataFrame:
    """
    Refines generic activity labels by appending context from another column.

    For example, 'page_view' + page_type='CHECKOUT' becomes 'page_view_CHECKOUT'.
    URL paths are cleaned: query params stripped, only the last path segment kept.
    """
    if context_column is None or context_column not in df.columns:
        if context_column:
            logger.warning("Context column '%s' not found. Skipping label refinement.", context_column)
        return df

    mask = df['concept:name'] == target_activity
    if not mask.any():
        return df

    logger.info("Refining %d '%s' events using '%s'.", mask.sum(), target_activity, context_column)

    context_values = df.loc[mask, context_column].fillna('unknown').astype(str)

    # URL-cleaning applied per row, not gated on whether the column "looks
    # like" a URL overall - a single whole-column decision (previously based
    # on just the first matched row's value) missed URL-like values in any
    # later row once the first row happened to be plain text, and vice
    # versa. These steps are no-ops for genuinely plain values (no '?' to
    # split on, no leading/trailing '/' to strip, no '/' to take the last
    # segment of), so applying them unconditionally is safe either way.
    context_values = context_values.str.split('?').str[0]
    context_values = context_values.str.strip('/')
    context_values = context_values.apply(lambda x: x.split('/')[-1] if '/' in x else x)

    df.loc[mask, 'concept:name'] = target_activity + '_' + context_values.str.upper()
    return df


def _filter_case_duration(filtered_df, min_duration=0, max_duration=np.inf, time_unit='hours', **_ignored):
    messages = []
    divisor = {'seconds': 1, 'minutes': 60, 'hours': 3600, 'days': 86400}.get(time_unit, 3600)

    case_durations = filtered_df.groupby('case:concept:name')['time:timestamp'].agg(['min', 'max'])
    case_durations['duration'] = (
        case_durations['max'] - case_durations['min']
    ).dt.total_seconds() / divisor
    keep = case_durations[(case_durations['duration'] >= min_duration) & (case_durations['duration'] <= max_duration)].index
    filtered_df = filtered_df[filtered_df['case:concept:name'].isin(keep)]
    messages.append(f"Filtered by duration ({min_duration}–{max_duration} {time_unit}).")
    return filtered_df, messages


def _filter_activity(filtered_df, activities=None, mode='contains', **_ignored):
    messages = []
    activities = activities or []

    if not isinstance(activities, list) or not activities:
        messages.append("Error: 'activities' must be a non-empty list.")
        return None, messages

    if mode == 'contains':
        cases = filtered_df[filtered_df['concept:name'].isin(activities)]['case:concept:name'].unique()
        filtered_df = filtered_df[filtered_df['case:concept:name'].isin(cases)]
        messages.append(f"Kept cases containing activities: {activities}.")
    elif mode == 'not_contains':
        cases = filtered_df[filtered_df['concept:name'].isin(activities)]['case:concept:name'].unique()
        filtered_df = filtered_df[~filtered_df['case:concept:name'].isin(cases)]
        messages.append(f"Removed cases containing activities: {activities}.")
    elif mode == 'remove_events':
        filtered_df = filtered_df[~filtered_df['concept:name'].isin(activities)]
        messages.append(f"Removed events matching: {activities}.")
    elif mode == 'keep_events':
        filtered_df = filtered_df[filtered_df['concept:name'].isin(activities)]
        messages.append(f"Kept only events matching: {activities}.")
    else:
        messages.append(f"Error: Invalid mode '{mode}' for activity filter.")
        return None, messages

    return filtered_df, messages


def _filter_crop(filtered_df, activity=None, top_n=None, **_ignored):
    messages = []
    target_input = activity
    if not target_input:
        messages.append("Error: 'activity' must be specified for crop filter.")
        return None, messages

    targets = [target_input] if isinstance(target_input, str) else target_input
    target_hits = pd.DataFrame()
    used_target = ""

    for target in targets:
        if target in filtered_df['concept:name'].values:
            target_hits = filtered_df[filtered_df['concept:name'] == target]
            used_target = target
            messages.append(f"Crop target found as activity name '{target}'.")
            break
        elif target in filtered_df.columns:
            try:
                vals = pd.to_numeric(filtered_df[target], errors='coerce').fillna(0)
                temp_hits = filtered_df[vals > 0]
                if not temp_hits.empty:
                    target_hits = temp_hits
                    used_target = target
                    filtered_df.loc[target_hits.index, 'concept:name'] = target
                    messages.append(f"Injected activity '{target}' from column values > 0.")
                    break
            except Exception:
                pass

    if target_hits.empty:
        messages.append(f"Warning: None of {targets} found as activity or active column. Skipping crop.")
        return filtered_df, messages

    final_hits = filtered_df[filtered_df['concept:name'] == used_target]
    cutoff_times = (
        final_hits.groupby('case:concept:name')['time:timestamp']
        .min()
        .reset_index()
        .rename(columns={'time:timestamp': 'cutoff_time'})
    )
    merged = filtered_df.merge(cutoff_times, on='case:concept:name', how='inner')
    filtered_df = merged[merged['time:timestamp'] <= merged['cutoff_time']].drop(columns=['cutoff_time'])
    messages.append(f"Cropped traces at '{used_target}'. Cases without it were removed.")

    if top_n:
        variants = (
            filtered_df.sort_values('time:timestamp')
            .groupby('case:concept:name')['concept:name']
            .apply(lambda x: ' -> '.join(x))
        )
        top_seqs = variants.value_counts().nlargest(top_n).index
        keep_cases = variants[variants.isin(top_seqs)].index
        filtered_df = filtered_df[filtered_df['case:concept:name'].isin(keep_cases)]
        messages.append(f"Kept top {top_n} most frequent variants after crop.")

    return filtered_df, messages


def _filter_endpoints(filtered_df, start_activities=None, end_activities=None, **_ignored):
    messages = []
    start_acts = start_activities or []
    end_acts = end_activities or []

    if start_acts:
        starts = filtered_df.sort_values('time:timestamp').groupby('case:concept:name').first()['concept:name']
        keep = starts[starts.isin(start_acts)].index
        filtered_df = filtered_df[filtered_df['case:concept:name'].isin(keep)]
        messages.append(f"Kept cases starting with: {start_acts}.")
    if end_acts:
        ends = filtered_df.sort_values('time:timestamp').groupby('case:concept:name').last()['concept:name']
        keep = ends[ends.isin(end_acts)].index
        filtered_df = filtered_df[filtered_df['case:concept:name'].isin(keep)]
        messages.append(f"Kept cases ending with: {end_acts}.")

    return filtered_df, messages


def _filter_attribute(filtered_df, attribute_col=None, attribute_values=None, **_ignored):
    messages = []
    attr_vals = attribute_values or []

    if not attribute_col or attribute_col not in filtered_df.columns:
        messages.append(f"Error: Attribute column '{attribute_col}' not found.")
        return None, messages
    if not isinstance(attr_vals, list) or not attr_vals:
        messages.append("Error: 'attribute_values' must be a non-empty list.")
        return None, messages

    filtered_df = filtered_df[filtered_df[attribute_col].isin(attr_vals)]
    messages.append(f"Kept events where '{attribute_col}' in {attr_vals}.")
    return filtered_df, messages


def _filter_top_variants(filtered_df, top_n=10, **_ignored):
    messages = []
    variants = (
        filtered_df.sort_values('time:timestamp')
        .groupby('case:concept:name')['concept:name']
        .apply(lambda x: ' -> '.join(x))
    )
    top_seqs = variants.value_counts().nlargest(top_n).index
    keep_cases = variants[variants.isin(top_seqs)].index
    filtered_df = filtered_df[filtered_df['case:concept:name'].isin(keep_cases)]
    messages.append(f"Kept top {top_n} most frequent variants.")
    return filtered_df, messages


def _filter_directly_follows(filtered_df, source=None, target=None, mode='contains', **_ignored):
    messages = []
    if not source or not target:
        messages.append("Error: 'source' and 'target' must both be specified for directly_follows filter.")
        return None, messages
    if mode not in ('contains', 'not_contains'):
        messages.append(f"Error: Invalid mode '{mode}' for directly_follows filter.")
        return None, messages

    # Stable sort so events sharing a timestamp keep their original order -
    # the same ordering the process explorer's graph is built from.
    ordered = filtered_df.sort_values(['case:concept:name', 'time:timestamp'], kind='stable')
    activity = ordered['concept:name'].astype(str)
    next_activity = activity.groupby(ordered['case:concept:name'], sort=False).shift(-1)
    hit_cases = ordered.loc[(activity == str(source)) & (next_activity == str(target)), 'case:concept:name'].unique()

    if mode == 'contains':
        filtered_df = filtered_df[filtered_df['case:concept:name'].isin(hit_cases)]
        messages.append(f"Kept cases where '{source}' is directly followed by '{target}'.")
    else:
        filtered_df = filtered_df[~filtered_df['case:concept:name'].isin(hit_cases)]
        messages.append(f"Removed cases where '{source}' is directly followed by '{target}'.")
    return filtered_df, messages


# Single source of truth for available filter types: filter_event_log dispatches
# on this dict, and pipeline.py validates filter_steps config against it upfront,
# so a new filter type only needs an entry here.
FILTER_HANDLERS = {
    'activity': _filter_activity,
    'case_duration': _filter_case_duration,
    'crop': _filter_crop,
    'endpoints': _filter_endpoints,
    'attribute': _filter_attribute,
    'top_variants': _filter_top_variants,
    'directly_follows': _filter_directly_follows,
}


def find_emptying_step(event_log_df: pd.DataFrame, filter_steps: list) -> int | None:
    """
    Index of the first step in `filter_steps` that leaves no events (or fails),
    or None if the whole chain leaves something. Mirrors how the pipeline runs
    the chain - each step on the previous step's output - and aborts at the
    first step that produces nothing, so this names the step a run would stop at.
    """
    df = event_log_df
    for i, step_config in enumerate(filter_steps or []):
        params = dict(step_config)
        f_type = params.pop('type', None)
        df, _ = filter_event_log(df, filter_type=f_type, **params)
        if df is None or df.empty:
            return i
    return None


def filter_event_log(
    event_log_df: pd.DataFrame,
    filter_type: str,
    **kwargs
) -> Tuple[pd.DataFrame | None, list]:
    """
    Applies a named filter to an event log DataFrame. See FILTER_HANDLERS for
    available filter_type keys.

    filter_type options
    -------------------
    'activity'      : keep/remove cases or events by activity name
                      kwargs: activities (list), mode ('contains'|'not_contains'|'remove_events'|'keep_events')
    'case_duration' : filter cases by throughput time
                      kwargs: min_duration, max_duration, time_unit
    'crop'          : trim traces to stop at a target activity or flag column
                      kwargs: activity (str|list), top_n (int, optional)
    'endpoints'     : filter by first/last activity
                      kwargs: start_activities (list), end_activities (list)
    'attribute'     : keep events where a column matches given values
                      kwargs: attribute_col (str), attribute_values (list)
    'top_variants'  : retain only the top N most frequent variants
                      kwargs: top_n (int)
    'directly_follows' : keep/remove cases where one activity is immediately
                      followed by another
                      kwargs: source (str), target (str), mode ('contains'|'not_contains')
    """
    messages = []

    if event_log_df is None or event_log_df.empty:
        messages.append("Error: Input event log is empty.")
        return None, messages

    filtered_df = event_log_df.copy()
    original_events = len(filtered_df)
    original_cases = filtered_df['case:concept:name'].nunique()

    handler = FILTER_HANDLERS.get(filter_type)
    if handler is None:
        valid = ', '.join(FILTER_HANDLERS)
        messages.append(f"Error: Unknown filter type '{filter_type}'. Valid options: {valid}.")
        return None, messages

    try:
        filtered_df, handler_messages = handler(filtered_df, **kwargs)
        messages.extend(handler_messages)

        if filtered_df is None:
            return None, messages

        final_events = len(filtered_df)
        final_cases = filtered_df['case:concept:name'].nunique()

        if final_events == 0:
            messages.append("Warning: Filter produced an empty event log.")
        else:
            messages.append(
                f"Filter complete: {original_cases} cases → {final_cases} cases "
                f"({original_events} → {final_events} events)."
            )

        return filtered_df.reset_index(drop=True), messages

    except Exception as e:
        import traceback
        messages.append(f"Unexpected error during filtering: {e}")
        messages.append(traceback.format_exc())
        return None, messages


def _take_units_until(units: pd.Index, cases_per_unit: pd.Series, case_budget: int) -> list:
    """Random units, taken in turn until their cases fill case_budget.

    The unit that reaches the budget is kept whole, so the result can overshoot
    by up to that unit's case count minus one. Skipping it instead would bias
    the sample against units with many cases (e.g. returning users).
    """
    if case_budget <= 0 or len(units) == 0:
        return []
    shuffled = units.to_series().sample(frac=1, replace=False)
    sizes = cases_per_unit.loc[shuffled].to_numpy()
    cases_before = sizes.cumsum() - sizes
    return shuffled[cases_before < case_budget].tolist()


def sample_log_stratified(
    event_log_df: pd.DataFrame,
    strata_col: str,
    priority_value=1,
    total_sample_size: int = 500,
    max_priority_ratio: float = 0.5,
    unit_col: str | None = None,
) -> Tuple[pd.DataFrame, list]:
    """
    Stratified sampling that preserves rare high-priority events (e.g. purchases).

    Selects priority units up to total_sample_size * max_priority_ratio cases,
    then fills the remaining case budget with random standard units. Falls back
    to random sampling if strata_col is missing or raises an error.

    unit_col sets what is drawn: by default each case on its own; with e.g.
    'user_id', whole users, keeping every case of each drawn user. Per-user
    metrics (repeat purchases, user journeys) need that when a case is a
    session: drawing sessions independently splits a user's sessions across
    sampled and unsampled, and a repeat buyer whose second purchase session
    wasn't drawn reads as a one-time buyer. total_sample_size is still counted
    in cases; see _take_units_until for how far it can overshoot.
    """
    messages = []

    unit = unit_col if (unit_col and unit_col in event_log_df.columns) else 'case:concept:name'
    by_unit = event_log_df.groupby(unit, observed=True)
    cases_per_unit = by_unit['case:concept:name'].nunique()
    units_are_cases = bool((cases_per_unit == 1).all())

    def _sampled(ids):
        sampled_df = event_log_df[event_log_df[unit].isin(ids)].copy()
        n_cases = sampled_df['case:concept:name'].nunique()
        if units_are_cases:
            return sampled_df, f"{n_cases} cases"
        return sampled_df, f"{n_cases} cases (whole '{unit}' units: {len(ids)}, all of their cases kept)"

    if strata_col and strata_col in event_log_df.columns:
        try:
            unit_strata = by_unit[strata_col].max()
            priority_units = unit_strata[unit_strata == priority_value].index
            other_units = unit_strata[unit_strata != priority_value].index

            max_priority = int(total_sample_size * max_priority_ratio)
            priority_ids = _take_units_until(priority_units, cases_per_unit, max_priority)
            n_priority = int(cases_per_unit.loc[priority_ids].sum())
            other_ids = _take_units_until(other_units, cases_per_unit, total_sample_size - n_priority)
            n_other = int(cases_per_unit.loc[other_ids].sum())
            # The ratio only caps priority cases while there are other cases to
            # fill the rest of the sample. When there aren't (e.g. a crop at
            # 'purchase' makes every case a priority case), top up with more
            # priority cases instead of returning a sample smaller than asked.
            shortfall = total_sample_size - n_priority - n_other
            if shortfall > 0:
                remaining = priority_units.difference(priority_ids)
                priority_ids += _take_units_until(remaining, cases_per_unit, shortfall)

            sampled_df, desc = _sampled(priority_ids + other_ids)
            messages.append(f"Stratified sample: {desc}.")
            messages.append(f"  {len(priority_ids)} priority ('{strata_col}'={priority_value}), {len(other_ids)} other.")
            return sampled_df, messages

        except Exception as e:
            messages.append(f"Stratified sampling failed: {e}. Falling back to random sample.")
    else:
        if strata_col:
            messages.append(f"Column '{strata_col}' not found. Using random sample.")

    if len(cases_per_unit) == 0:
        return event_log_df.copy(), messages

    sampled_df, desc = _sampled(_take_units_until(cases_per_unit.index, cases_per_unit, total_sample_size))
    messages.append(f"Random sample: {desc}.")
    return sampled_df, messages


def winsorize_series(
    series: pd.Series, method: str = "std", param: float = 3.0
) -> Tuple[pd.Series, float, float]:
    """
    Caps outliers in a numeric Series without dropping rows, so a handful of
    extreme values (e.g. one enormous order) don't dilute downstream stats
    like Average Order Value or a revenue trend. Same technique as
    first-order-engine's ContinuousMetricEngine.winsorize_series, adapted to
    return a Series (PRoX's DataFrame-in/DataFrame-out convention) instead of
    a JSON-serializable list.

    method: "std" caps at mean +/- param standard deviations.
            "percentile" caps at the [param, 100 - param] percentile band
            (e.g. param=1 -> 1st/99th percentile).

    Returns (clipped_series, lower_bound, upper_bound). An empty or all-NaN
    series is returned unchanged with bounds of (0.0, 0.0) - nothing to
    winsorize against.
    """
    series_clean = series.dropna()
    if series_clean.empty:
        return series.copy(), 0.0, 0.0

    if method == "std":
        mean_val = series_clean.mean()
        std_val = series_clean.std()
        lower = mean_val - (param * std_val)
        upper = mean_val + (param * std_val)
    else:  # percentile
        lower, upper = np.percentile(series_clean, [param, 100.0 - param])

    return series.clip(lower, upper), float(lower), float(upper)
