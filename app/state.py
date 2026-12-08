"""Session state shared across the app: which keys hold a run's output, and
the settings restored from a saved run or a configuration preset.
"""
import streamlit as st

from prox import DEFAULT_SAVED_RUNS_DIR, get_saved_run_manifest
from prox.presets import build_funnel_settings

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


# Where load_restored_settings() keeps this run's restored settings. They live
# in session state rather than in module globals: this module is imported once
# per server process and shared by every session, while each session restores
# its own saved run or preset.
_RESTORED_KEY = "_restored_settings"
_NOTHING_RESTORED = {"config": {}, "funnel": None, "scope": "default"}


def load_restored_settings() -> dict:
    """Settings restored from a saved run (Step 1 -> Load saved run), if one
    is selected, else from the applied configuration preset, if any.

    main.py calls this once per run, before the sidebar renders, so the config
    widgets (sidebar, filter, sampling) start from the settings that run was
    made with instead of the app defaults. Those widgets are keyed per
    scope (see ck): picking another run - or leaving saved runs - recreates
    them with the new defaults, rather than keeping whatever was last set
    under the previous run.

    Returns {"config", "funnel", "scope"}: the restored config (empty if
    none), the funnel set up with it (same shape as a preset's, see
    prox/presets.py, or None) and the widget-key scope.
    """
    settings = dict(_NOTHING_RESTORED)
    if st.session_state.get("data_source_choice") == "Load saved run" and st.session_state.get("saved_run_choice"):
        manifest = get_saved_run_manifest(st.session_state["saved_run_choice"], save_dir=DEFAULT_SAVED_RUNS_DIR)
        if manifest and manifest.get("config"):
            settings = {
                "config": manifest["config"],
                "funnel": manifest.get("funnel"),
                "scope": manifest["run_id"],
            }
    elif st.session_state.get("active_preset"):
        # A config preset (sidebar -> Configuration preset) stands in for a saved
        # run's settings when the data comes from anywhere else. The apply counter
        # is part of the scope so applying the same preset again resets the
        # widgets to it.
        preset = st.session_state["active_preset"]
        settings = {
            "config": preset["config"],
            "funnel": preset.get("funnel"),
            "scope": f"preset{st.session_state.get('preset_apply_count', 0)}",
        }
    st.session_state[_RESTORED_KEY] = settings
    return settings


def restored_settings() -> dict:
    """This run's restored settings, as load_restored_settings() last set them."""
    return st.session_state.get(_RESTORED_KEY) or _NOTHING_RESTORED


def ck(name: str) -> str:
    """Widget key for a config widget, scoped to the restored run (see load_restored_settings)."""
    return f"cfg_{name}_{restored_settings()['scope']}"


def restored(section: str, field: str, default):
    return (restored_settings()["config"].get(section) or {}).get(field, default)


def current_funnel_settings() -> dict | None:
    """The Funnel tab's widgets as funnel settings (for a preset or a saved
    run), or None before that tab has rendered."""
    mode_label = st.session_state.get(ck("funnel_mode"))
    if not mode_label:
        return None
    segment = st.session_state.get(ck("funnel_segment"))
    return build_funnel_settings(
        "auto" if mode_label == "Auto-detect from data" else "manual",
        st.session_state.get(ck("funnel_steps")),
        segment if segment != "None" else None,
    )
