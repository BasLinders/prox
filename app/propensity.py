"""The propensity model's log and insights, as kept in session state. Shared by
the Predictive Insights tab, the AI conclusion, the PDF report and saving a run.
"""
import pandas as pd
import streamlit as st

from prox import analyze_propensity_drivers, summarize_propensity_scores

from app.caching import apply_filter_steps


def predictive_source() -> tuple:
    """What the Predictive Insights tab's log is made from (see
    predictive_log): the run's raw log and config objects."""
    return st.session_state.get("df"), st.session_state.get("config")


def insights_match_log(insights: dict) -> bool:
    """Whether cached propensity insights were computed on the current log.
    Scoring in-progress cases is about as slow as training on a large log, so
    they're kept with a saved run too rather than recomputed on load."""
    return all(a is b for a, b in zip(insights["source"], predictive_source()))


def predictive_log() -> pd.DataFrame | None:
    """The log the propensity model trains and scores on: the raw log with only
    event-level filter_steps applied, and unsampled. Case-selecting filters
    (e.g. a crop at the outcome) would remove the negatives the classifier
    needs, and the pipeline's stratified sample over-represents purchase cases,
    which would inflate every propensity score. Leakage is not a concern
    without the crop: _build_propensity_features already truncates each
    positive case strictly before its first outcome event.

    Cached per raw log/config object, so propensity_insights' identity check
    on analysis_df keeps hitting across reruns."""
    raw_df = st.session_state.get("df")
    if raw_df is None:
        return None
    config = st.session_state.get("config", {})
    cached = st.session_state.get("predictive_log")
    if cached and cached["raw_df"] is raw_df and cached["config"] is config:
        return cached["df"]
    df = apply_filter_steps(raw_df, config, event_level_only=True)
    st.session_state["predictive_log"] = {"raw_df": raw_df, "config": config, "df": df}
    return df


def propensity_insights(analysis_df: pd.DataFrame, model_bundle: dict) -> tuple:
    """(drivers, score summary) for a trained propensity model, computed once
    per model/dataset and reused on later reruns - scoring every in-progress
    case again on each rerun would slow down every widget in the results
    fragment once the AI payload needs it too. Keyed on the log analysis_df
    is made from (see predictive_source), so a saved run can hand back the
    ones saved with it before analysis_df has been built."""
    cached = st.session_state.get("propensity_insights")
    if cached and cached["model_bundle"] is model_bundle and insights_match_log(cached):
        return cached["drivers"], cached["summary"]
    drivers = analyze_propensity_drivers(model_bundle)
    summary = summarize_propensity_scores(analysis_df, model_bundle)
    st.session_state["propensity_insights"] = {
        "model_bundle": model_bundle, "source": predictive_source(),
        "drivers": drivers, "summary": summary,
    }
    return drivers, summary
