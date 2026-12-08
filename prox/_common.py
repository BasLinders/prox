"""Small helpers shared by several engine modules (analytics, loops, predictive).

They live here rather than in analytics.py so that loops.py and predictive.py
don't reach into another module's private functions. The module name is
private: these are internal to the prox package, not part of its public API.
"""
import pandas as pd


def contains_any(series: pd.Series, values: list) -> pd.Series:
    """Case-insensitive substring match against any of `values`.

    An empty `values` list returns an all-False mask - '|'.join([]) would
    otherwise produce the empty-string pattern '', and str.contains('')
    matches every row, silently classifying everything as a match instead
    of nothing.
    """
    if not values:
        return pd.Series(False, index=series.index)
    pattern = '|'.join(str(v).lower() for v in values)
    return series.astype(str).str.lower().str.contains(pattern, na=False)


def normalize_values(values, default: list) -> list:
    """None -> default list, a bare string -> one-item list, otherwise unchanged."""
    if values is None:
        return default
    if isinstance(values, str):
        return [values]
    return values


def purchase_row_mask(df: pd.DataFrame, activity_col: str, purchase_values: list) -> pd.Series:
    """Rows that are purchase evidence: an activity name matching purchase_values,
    or a positive value in any purchase/conversion flag column.

    Revenue/price values alone are deliberately NOT treated as purchase evidence:
    GA4-style logs commonly attach event_value/price to browsing events too
    (view_item, add_to_cart), not just completed transactions, so "revenue > 0
    somewhere in this case" previously misclassified cart-abandoners as buyers.
    """
    mask_text = contains_any(df[activity_col], purchase_values)

    mask_col = pd.Series(False, index=df.index)
    for flag_col in [c for c in df.columns if 'purchase' in c.lower() or 'conversion' in c.lower()]:
        if flag_col == activity_col:
            continue
        try:
            hits = pd.to_numeric(df[flag_col], errors='coerce').fillna(0) > 0
            if hits.sum() > 0:
                mask_col = mask_col | hits
        except Exception:
            pass

    return mask_text | mask_col
