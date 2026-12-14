import io
import os

import pytest
from streamlit.testing.v1 import AppTest

from prox import generate_mock_csv_bytes, load_and_validate_csv
from prox.config import create_analysis_config
from prox.incremental import DEFAULT_CACHE_DIR, save_cached_dataset
from prox.presets import (
    DEFAULT_PRESETS_DIR, build_funnel_settings, build_preset, list_presets, save_preset,
)
from prox.saved_runs import DEFAULT_SAVED_RUNS_DIR, list_saved_runs, save_run

MAIN_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    # The cache and saved-run dirs are relative to the working directory, so
    # run from an empty one - the app sees no cached datasets or saved runs
    # beyond what a test adds, and never touches the real ones.
    monkeypatch.chdir(tmp_path)
    return AppTest.from_file(MAIN_PY, default_timeout=180)


def _headers(at):
    return [h.value for h in at.header]


def _data_loaded(at):
    return "2. Incremental Analysis" in _headers(at)


def _mock_event_log():
    df, _, _ = load_and_validate_csv(io.BytesIO(generate_mock_csv_bytes(n_sessions=50, seed=1)))
    return df


def _cache_mock_dataset(dataset_id):
    save_cached_dataset(_mock_event_log(), dataset_id, "user", cache_dir=DEFAULT_CACHE_DIR)


def test_app_starts_without_loading_data(app):
    app.run()

    assert not app.exception
    assert app.radio(key="data_source_choice").value is None
    assert not _data_loaded(app)


def test_chosen_upload_source_survives_reruns(app):
    app.run()
    app.radio(key="data_source_choice").set_value("Upload CSV").run()
    assert not app.exception

    # Generating mock data reruns the script - the chosen source has to carry
    # over for the data to load.
    app.number_input(key="mock_sessions").set_value(50)
    next(b for b in app.button if b.label == "Generate Mock Data").click().run()
    assert not app.exception
    assert _data_loaded(app)

    app.run()
    assert not app.exception
    assert _data_loaded(app)


def test_cached_dataset_is_only_loaded_once_picked(app):
    _cache_mock_dataset("first")
    _cache_mock_dataset("second")
    app.run()

    app.radio(key="data_source_choice").set_value("Load cached dataset").run()
    assert not app.exception
    assert app.selectbox[0].value is None
    assert not _data_loaded(app)

    app.selectbox[0].set_value("second").run()
    assert not app.exception
    assert _data_loaded(app)
    assert any("'second'" in c.value for c in app.caption)

    # Switching to another source and back brings back the picked dataset,
    # not the first one in the list.
    app.radio(key="data_source_choice").set_value("Upload CSV").run()
    app.radio(key="data_source_choice").set_value("Load cached dataset").run()
    assert not app.exception
    assert app.selectbox[0].value == "second"
    assert _data_loaded(app)


def test_saved_run_is_only_loaded_once_picked(app):
    save_run(_mock_event_log(), "Plain run", "user", save_dir=DEFAULT_SAVED_RUNS_DIR)
    # A run saved with its config makes the app rerun once to rebuild the
    # config widgets under that run's settings.
    configured = save_run(
        _mock_event_log(), "Configured run", "user",
        save_dir=DEFAULT_SAVED_RUNS_DIR, config=create_analysis_config(),
    )
    app.run()

    app.radio(key="data_source_choice").set_value("Load saved run").run()
    assert not app.exception
    assert app.selectbox[0].value is None
    assert not _data_loaded(app)

    app.selectbox[0].set_value(configured["run_id"]).run()
    assert not app.exception
    assert _data_loaded(app)
    assert app.selectbox[0].value == configured["run_id"]
    assert app.session_state["restored_run_id"] == configured["run_id"]


def _run_mock_analysis(app):
    app.run()
    app.radio(key="data_source_choice").set_value("Upload CSV").run()
    app.number_input(key="mock_sessions").set_value(50)
    next(b for b in app.button if b.label == "Generate Mock Data").click().run()
    next(b for b in app.button if b.label == "Run Analysis").click().run()
    assert not app.exception


def test_ai_conclusion_and_pdf_expanders_follow_the_results(app):
    _run_mock_analysis(app)

    expander_labels = [e.label for e in app.expander]
    assert "AI Conclusion" in expander_labels
    assert "Build a Custom PDF Report" in expander_labels
    # No GEMINI_API_KEY in this empty working directory's secrets.
    generate = next(b for b in app.button if b.label == "Generate AI Conclusion")
    assert generate.disabled
    # The exact payload is shown before anything is sent, with a cost note.
    assert app.json and '"log_summary"' in app.json[0].proto.body
    assert any("Gemini API pricing" in c.value for c in app.caption)


def test_generated_ai_conclusion_is_shown_and_offered_in_the_pdf(app, monkeypatch):
    from utility import ai_client

    sent = {}

    def fake_generate_conclusion(data, language, on_progress=None, **kwargs):
        sent["data"], sent["language"] = data, language
        return {
            "ok": True, "error": None, "error_kind": None, "model_used": None,
            "model_requested": "fake-model", "models_tried": ["fake-model"],
            "text": '{"summary": "All good.", "key_findings": ["F1"], "next_steps": ["Fix view_item_list"]}',
        }

    monkeypatch.setattr(ai_client, "is_configured", lambda: True)
    monkeypatch.setattr(ai_client, "generate_conclusion", fake_generate_conclusion)
    _run_mock_analysis(app)

    next(b for b in app.button if b.label == "Generate AI Conclusion").click().run()
    assert not app.exception

    assert sent["language"] == ai_client.DEFAULT_LANGUAGE
    assert sent["data"]["log_summary"]["cases"] > 0
    assert app.session_state["ai_conclusion"]["next_steps"] == ["Fix view_item_list"]
    # Underscores escaped, so activity names don't render as italics.
    assert any("view\\_item\\_list" in m.value for m in app.markdown)
    assert any(c.label == "AI Summary & Next Steps" for c in app.checkbox)

    # A follow-up analysis changes the payload: the conclusion is flagged as
    # out of date and no longer offered in the PDF.
    app.session_state["segment_result"] = {
        "segment_col": "device", "segments": {}, "errors": [],
        "comparison_table": {"mobile": {"cases": 5, "health_score": 50.0, "fitness_score": 0.9,
                                        "precision_score": 0.8, "repeat_rate": 0.0, "top_variant": "a"}},
    }
    app.run()
    assert not app.exception
    assert any("changed since this conclusion" in w.value for w in app.warning)
    assert not any(c.label == "AI Summary & Next Steps" for c in app.checkbox)


def _generate_mock_upload(app):
    app.run()
    app.radio(key="data_source_choice").set_value("Upload CSV").run()
    app.number_input(key="mock_sessions").set_value(50)
    next(b for b in app.button if b.label == "Generate Mock Data").click().run()
    assert not app.exception


def test_run_analysis_uses_unapplied_sampling_settings(app):
    # Sampling settings changed in the form but not applied: Run Analysis
    # must still run with them, not the last applied (default 250) values.
    _generate_mock_upload(app)
    app.checkbox(key="cfg_enable_sampling_default").check()
    next(b for b in app.button if b.label == "Apply Configuration").click().run()
    app.number_input(key="cfg_sample_size_default").set_value(600)
    app.slider(key="cfg_max_priority_ratio_default").set_value(0.4)

    next(b for b in app.button if b.label == "Run Analysis").click().run()

    assert not app.exception
    sampling = app.session_state["config"]["sampling_config"]
    assert sampling["total_sample_size"] == 600
    assert sampling["max_priority_ratio"] == 0.4


def _save_test_preset(name="Repeat analyst", funnel=None):
    config = create_analysis_config(
        discovery_algo="heuristics_miner", noise_threshold=0.4, conformance_algo="token_replay",
        filter_steps=[{"type": "activity", "activities": ["no_such_activity"], "mode": "remove_events"}],
    )
    return save_preset(build_preset(name, config, funnel), presets_dir=DEFAULT_PRESETS_DIR)


def test_applying_a_preset_sets_the_settings_and_funnel(app):
    activities = sorted(_mock_event_log()["concept:name"].astype(str).unique())[:2]
    preset_id = _save_test_preset(funnel=build_funnel_settings("manual", activities + ["missing_step"]))
    _generate_mock_upload(app)
    assert app.selectbox(key="cfg_discovery_algo_default").value != "heuristics_miner"

    app.selectbox(key="preset_choice").set_value(preset_id).run()
    next(b for b in app.button if b.label == "Apply").click().run()

    assert not app.exception
    assert app.session_state["active_preset"]["name"] == "Repeat analyst"
    assert app.selectbox(key="cfg_discovery_algo_preset1").value == "heuristics_miner"
    # The preset names an activity this log doesn't have: said so, not crashed.
    assert any("no_such_activity" in w.value for w in app.warning)

    next(b for b in app.button if b.label == "Run Analysis").click().run()
    assert not app.exception
    assert app.multiselect(key="cfg_funnel_steps_preset1").value == activities
    assert any("missing_step" in w.value for w in app.warning)


def test_saving_a_preset_from_the_current_settings(app):
    _generate_mock_upload(app)

    app.text_input(key="save_preset_name").set_value("From the app").run()
    next(b for b in app.button if b.label == "Save preset").click().run()

    assert not app.exception
    assert [p["name"] for _, p in list_presets(presets_dir=DEFAULT_PRESETS_DIR)] == ["From the app"]


def test_preset_is_not_applied_to_a_saved_run(app):
    _save_test_preset()
    run = save_run(_mock_event_log(), "Configured", "user", save_dir=DEFAULT_SAVED_RUNS_DIR,
                   config=create_analysis_config())
    app.run()
    app.selectbox(key="preset_choice").set_value("Repeat_analyst").run()
    next(b for b in app.button if b.label == "Apply").click().run()

    app.radio(key="data_source_choice").set_value("Load saved run").run()
    next(sb for sb in app.selectbox if sb.label == "Saved run").set_value(run["run_id"]).run()

    assert not app.exception
    assert app.selectbox(key=f"cfg_discovery_algo_{run['run_id']}").value != "heuristics_miner"


_STAGED_STEP = {"type": "directly_follows", "source": "view_item_list", "target": "view_item", "mode": "contains"}


def test_filters_staged_from_the_process_explorer_are_applied_on_run(app):
    _generate_mock_upload(app)
    app.session_state["cfg_explorer_filters_default"] = [_STAGED_STEP]
    app.run()

    assert not app.exception
    assert any(s.value == "Filters from the process explorer" for s in app.subheader)

    next(b for b in app.button if b.label == "Run Analysis").click().run()
    assert not app.exception
    assert app.session_state["config"]["filter_steps"][-1] == _STAGED_STEP
    assert app.session_state["results"]["process_graph"]["nodes"]


def test_staged_explorer_filter_can_be_removed(app):
    _generate_mock_upload(app)
    app.session_state["cfg_explorer_filters_default"] = [_STAGED_STEP]
    app.run()

    next(b for b in app.button if b.label == "Remove").click().run()

    assert not app.exception
    assert app.session_state["cfg_explorer_filters_default"] == []
    assert not any(s.value == "Filters from the process explorer" for s in app.subheader)


def test_staged_filter_naming_a_missing_activity_is_dropped_with_a_note(app):
    _generate_mock_upload(app)
    app.session_state["cfg_explorer_filters_default"] = [{**_STAGED_STEP, "target": "not_in_this_log"}]
    app.run()

    assert not app.exception
    assert app.session_state["cfg_explorer_filters_default"] == []
    assert any("not_in_this_log" in c.value for c in app.caption)


def test_preset_explorer_filters_restore_into_the_staged_list(app):
    config = create_analysis_config(filter_steps=[_STAGED_STEP])
    preset_id = save_preset(build_preset("With explorer filter", config), presets_dir=DEFAULT_PRESETS_DIR)
    _generate_mock_upload(app)

    app.selectbox(key="preset_choice").set_value(preset_id).run()
    next(b for b in app.button if b.label == "Apply").click().run()

    assert not app.exception
    assert app.session_state["cfg_explorer_filters_preset1"] == [_STAGED_STEP]
    # The form didn't claim it as one of its own steps.
    assert app.multiselect(key="cfg_selected_events_preset1").value == []


_EMPTYING_STEP = {"type": "activity", "activities": ["add_to_cart"], "mode": "not_contains"}


def test_preview_warns_when_staged_filters_remove_every_case(app):
    _generate_mock_upload(app)
    app.session_state["cfg_explorer_filters_default"] = [_EMPTYING_STEP]
    app.run()

    assert not app.exception
    message = next(e.value for e in app.error if "remove every case" in e.value)
    assert "Remove cases containing 'add_to_cart'" in message
    assert "explorer filters" in message
    assert any("0 cases" in c.value and "0 events" in c.value for c in app.caption)


def test_failed_run_names_the_filter_that_left_no_cases(app):
    _generate_mock_upload(app)
    app.session_state["cfg_explorer_filters_default"] = [_EMPTYING_STEP]
    app.run()

    next(b for b in app.button if b.label == "Run Analysis").click().run()

    assert not app.exception
    assert any(
        "Analysis failed: filter 3" in e.value and "Remove cases containing 'add_to_cart'" in e.value
        for e in app.error
    )
    assert "results" not in app.session_state or not app.session_state["results"]


def test_loops_tab_measures_back_navigation_and_group_switches(app):
    _run_mock_analysis(app)
    app.session_state["active_results_tab"] = "Loops & Switches"
    app.run()

    assert not app.exception
    assert any(m.label == "Cases with Back-navigation" for m in app.metric)
    assert any("browser back isn't recorded" in i.value for i in app.info)

    app.radio(key="cfg_loop_group_mode_default").set_value("A column's values").run()
    app.selectbox(key="cfg_loop_group_col_default").set_value("category").run()
    next(b for b in app.button if b.label == "Analyse Switches").click().run()

    assert not app.exception
    expected = {"activity_groups": {}, "group_col": "category", "include_ungrouped": False}
    assert app.session_state["cfg_loop_params_default"] == expected
    assert app.session_state["loop_result"]["group_switches"]["group_col"] == "category"
    assert any(m.label == "Cases Switching Group" for m in app.metric)

    # The next run computes switches with the same groups itself.
    next(b for b in app.button if b.label == "Run Analysis").click().run()
    assert not app.exception
    assert app.session_state["config"]["loop_params"] == expected
    assert app.session_state["results"]["loop_analysis"]["group_switches"] is not None
    assert "loop_result" not in app.session_state


def test_loop_groups_are_saved_in_and_restored_from_a_preset(app):
    _run_mock_analysis(app)
    app.session_state["active_results_tab"] = "Loops & Switches"
    app.run()
    app.multiselect(key="cfg_loop_group_acts_0_default").set_value(["view_item_list"])
    app.text_input(key="cfg_loop_group_name_0_default").set_value("Lists")
    app.number_input(key="cfg_loop_group_count_default").set_value(1)
    app.checkbox(key="cfg_loop_include_ungrouped_default").check().run()
    next(b for b in app.button if b.label == "Analyse Switches").click().run()
    assert not app.exception
    assert "(other)" in app.session_state["loop_result"]["group_switches"]["group_stats"]

    app.text_input(key="save_preset_name").set_value("With loops").run()
    next(b for b in app.button if b.label == "Save preset").click().run()
    assert not app.exception
    (preset_id, preset), = list_presets(presets_dir=DEFAULT_PRESETS_DIR)
    app.run()  # the sidebar lists presets before the save button runs
    saved_loops = {"activity_groups": {"Lists": ["view_item_list"]}, "group_col": None, "include_ungrouped": True}
    assert preset["config"]["loop_params"] == saved_loops

    app.selectbox(key="preset_choice").set_value(preset_id).run()
    next(b for b in app.button if b.label == "Apply").click().run()
    assert not app.exception
    assert app.session_state["cfg_loop_params_preset1"] == saved_loops
    next(b for b in app.button if b.label == "Run Analysis").click().run()
    assert not app.exception
    assert app.session_state["config"]["loop_params"] == saved_loops


def test_saved_run_restores_its_loop_groups(app):
    loop_params = {"activity_groups": {}, "group_col": "category", "include_ungrouped": False}
    run = save_run(
        _mock_event_log(), "With loops", "user", save_dir=DEFAULT_SAVED_RUNS_DIR,
        config=create_analysis_config(loop_params=loop_params),
    )
    app.run()
    app.radio(key="data_source_choice").set_value("Load saved run").run()
    app.selectbox[0].set_value(run["run_id"]).run()

    assert not app.exception
    assert app.session_state[f"cfg_loop_params_{run['run_id']}"] == loop_params


def test_saved_run_keeps_the_analyses_run_in_its_tabs(app):
    _run_mock_analysis(app)
    app.radio(key="cfg_funnel_mode_default").set_value("Define manually").run()
    steps = app.multiselect(key="cfg_funnel_steps_default").options[:2]
    app.multiselect(key="cfg_funnel_steps_default").set_value(steps).run()
    next(b for b in app.button if b.label == "Run Funnel Analysis").click().run()
    funnel_result = app.session_state["funnel_result"]
    assert list(funnel_result["stages"]) == steps

    app.text_input(key="save_run_label").set_value("Acme").run()
    next(b for b in app.button if b.label == "Save to Library").click().run()
    assert not app.exception
    [saved] = list_saved_runs(save_dir=DEFAULT_SAVED_RUNS_DIR)
    assert saved["analyses"] and saved["funnel"]["steps"] == steps
    run_id = saved["run_id"]

    app.radio(key="data_source_choice").set_value("Load saved run").run()
    app.selectbox[0].set_value(run_id).run()

    assert not app.exception
    assert app.session_state["funnel_result"]["stages"] == funnel_result["stages"]
    assert app.multiselect(key=f"cfg_funnel_steps_{run_id}").value == steps
    assert app.radio(key=f"cfg_funnel_mode_{run_id}").value == "Define manually"


def _train_model_and_generate_ai_conclusion(app, monkeypatch):
    from utility import ai_client

    monkeypatch.setattr(ai_client, "is_configured", lambda: True)
    monkeypatch.setattr(ai_client, "generate_conclusion", lambda data, language, on_progress=None, **kwargs: {
        "ok": True, "error": None, "error_kind": None, "model_used": None,
        "model_requested": "fake-model", "models_tried": ["fake-model"],
        "text": '{"summary": "All good.", "key_findings": ["F1"], "next_steps": ["N1"]}',
    })
    _run_mock_analysis(app)
    next(m for m in app.multiselect if m.label.startswith("Outcome activity")).set_value(["purchase"]).run()
    next(n for n in app.number_input if n.label.startswith("Minimum completed")).set_value(5).run()
    next(b for b in app.button if b.label == "Train Propensity Model").click().run()
    next(b for b in app.button if b.label == "Generate AI Conclusion").click().run()
    assert not app.exception
    assert any(c.label == "AI Summary & Next Steps" for c in app.checkbox)


def _load_saved_run(app, run_id):
    app.radio(key="data_source_choice").set_value("Load saved run").run()
    app.selectbox[0].set_value(run_id).run()
    assert not app.exception


def _assert_ai_conclusion_still_current(app):
    assert app.session_state["ai_conclusion"]["next_steps"] == ["N1"]
    assert not any("changed since this conclusion" in w.value for w in app.warning)
    assert any(c.label == "AI Summary & Next Steps" for c in app.checkbox)
    assert any(c.label == "Predictive Insights" for c in app.checkbox)


def test_saved_run_keeps_its_ai_conclusion_current(app, monkeypatch):
    """The pipeline's own (auto-detected) funnel must come back as that, not as
    a user-defined one - otherwise the AI payload changes and the restored
    conclusion is flagged out of date and left out of the reports."""
    _train_model_and_generate_ai_conclusion(app, monkeypatch)
    app.text_input(key="save_run_label").set_value("Acme").run()
    next(b for b in app.button if b.label == "Save to Library").click().run()
    [saved] = list_saved_runs(save_dir=DEFAULT_SAVED_RUNS_DIR)
    assert "funnel_result" not in saved["analyses"]

    _load_saved_run(app, saved["run_id"])

    _assert_ai_conclusion_still_current(app)


def test_run_saved_with_a_copy_of_the_pipeline_funnel_keeps_its_ai_conclusion_current(app, monkeypatch):
    """Runs saved before the pipeline's funnel was left out of the analyses."""
    import copy

    _train_model_and_generate_ai_conclusion(app, monkeypatch)
    results = app.session_state["results"]
    saved = save_run(
        app.session_state["df"], "Acme", "user", save_dir=DEFAULT_SAVED_RUNS_DIR,
        config=app.session_state["config"], results=results,
        analyses={
            "funnel_result": copy.deepcopy(results["funnel_analysis"]),
            "propensity_model": app.session_state["propensity_model"],
            "ai_conclusion": app.session_state["ai_conclusion"],
        },
    )

    _load_saved_run(app, saved["run_id"])

    _assert_ai_conclusion_still_current(app)


def test_saved_run_shows_its_predictive_insights_without_rescoring(app, monkeypatch):
    """Scoring every in-progress case again is about as slow as training on a
    large log - a loaded run shows the drivers and scores it was saved with."""
    import prox

    _run_mock_analysis(app)
    next(m for m in app.multiselect if m.label.startswith("Outcome activity")).set_value(["purchase"]).run()
    next(n for n in app.number_input if n.label.startswith("Minimum completed")).set_value(5).run()
    next(b for b in app.button if b.label == "Train Propensity Model").click().run()
    shown = [m.value for m in app.metric if m.label in ("In-Progress Cases Scored", "Average Propensity")]
    app.text_input(key="save_run_label").set_value("Acme").run()
    next(b for b in app.button if b.label == "Save to Library").click().run()
    [saved] = list_saved_runs(save_dir=DEFAULT_SAVED_RUNS_DIR)
    assert "propensity_insights" in saved["analyses"]

    def no_rescoring(*args, **kwargs):
        raise AssertionError("in-progress cases were scored again")

    monkeypatch.setattr(prox, "summarize_propensity_scores", no_rescoring)
    fresh = AppTest.from_file(MAIN_PY, default_timeout=180)
    fresh.run()
    _load_saved_run(fresh, saved["run_id"])

    assert {"Top Drivers", "In-Progress Cases"} <= {s.value for s in fresh.subheader}
    assert [m.value for m in fresh.metric if m.label in ("In-Progress Cases Scored", "Average Propensity")] == shown


def test_loops_tab_uses_page_urls_and_site_sections(app):
    _run_mock_analysis(app)
    app.session_state["active_results_tab"] = "Loops & Switches"
    app.run()

    # The mock log's page_location is picked up by the run itself.
    assert not app.exception
    assert app.session_state["results"]["loop_analysis"]["page_loops"]["url_col"] == "page_location"
    assert any(m.label == "Cases Going Back to the Same URL" for m in app.metric)
    assert any(m.label == "Cases with Page Back-navigation" for m in app.metric)
    assert app.selectbox(key="cfg_loop_url_col_default").value == "page_location"

    app.text_area(key="cfg_loop_url_rules_default").set_value("^/p/[^/]+$ => /p/{slug}")
    app.text_area(key="cfg_loop_url_sections_default").set_value("Product = ^/p/\nCategory = ^/c/")
    next(b for b in app.button if b.label == "Apply URL Settings").click().run()
    assert not app.exception
    params = app.session_state["cfg_loop_params_default"]
    assert params["url_rules"] == [["^/p/[^/]+$", "/p/{slug}"]]
    assert params["sections"] == {"Product": ["^/p/"], "Category": ["^/c/"]}
    page = app.session_state["loop_result"]["page_loops"]
    assert any("/p/{slug}" in p for p in page["back_navigation"])

    app.radio(key="cfg_loop_group_mode_default").set_value("Site sections (from URLs)").run()
    next(b for b in app.button if b.label == "Analyse Switches").click().run()
    assert not app.exception
    params = app.session_state["cfg_loop_params_default"]
    assert params["group_by_section"] is True
    assert params["sections"] == {"Product": ["^/p/"], "Category": ["^/c/"]}  # kept from Page URLs
    switches = app.session_state["loop_result"]["group_switches"]
    assert switches["source"] == "section"
    assert {"Product", "Category"} <= set(switches["group_stats"])

    # The next run uses the same URL settings.
    next(b for b in app.button if b.label == "Run Analysis").click().run()
    assert not app.exception
    assert app.session_state["results"]["loop_analysis"]["group_switches"]["source"] == "section"


def test_page_urls_can_be_turned_off(app):
    _run_mock_analysis(app)
    app.session_state["active_results_tab"] = "Loops & Switches"
    app.run()
    app.selectbox(key="cfg_loop_url_col_default").set_value("(none)")
    next(b for b in app.button if b.label == "Apply URL Settings").click().run()

    assert not app.exception
    assert app.session_state["cfg_loop_params_default"]["url_col"] is None
    assert app.session_state["loop_result"]["page_loops"] is None
    assert any("No page URLs in this analysis" in i.value for i in app.info)


# Opens every results tab after a run - and clicks its main button where it
# has one - and checks that nothing raised. The other tests mostly stay on the
# first tab, so a tab's own actions could otherwise break unnoticed.
@pytest.mark.parametrize("tab, button", [
    ("Process Maps", None),
    ("Variants", None),
    ("Loops & Switches", None),
    ("Bottlenecks", None),
    ("Conformance", None),
    ("Funnel", "Run Funnel Analysis"),
    ("Business Insights", None),
    ("Session Insights", None),
    ("Segment Comparison", "Compare Segments"),
    ("Predictive Insights", "Train Propensity Model"),
])
def test_every_results_tab_renders(app, tab, button):
    _run_mock_analysis(app)
    app.session_state["active_results_tab"] = tab
    app.run()
    assert not app.exception

    if button:
        next(b for b in app.button if b.label == button).click().run()
        assert not app.exception
