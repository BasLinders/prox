"""The results area: run summary, saving the run, the ten result tabs, the AI
conclusion and the PDF report. Rendered as one fragment, so interacting with
it reruns only this area, not the whole page."""
import streamlit as st

from prox import DEFAULT_SAVED_RUNS_DIR, generate_html_report, save_run
from utility.pdf_builder import render_pdf_builder

from app.ai_conclusion import ai_payload_fingerprint, collect_ai_payload, render_ai_conclusion
from app.propensity import insights_match_log, predictive_log, propensity_insights
from app.state import SAVED_ANALYSIS_KEYS, ck, current_funnel_settings
from app import tabs
from app.tabs.process_maps import ExplorerFilters


def with_loop_result(results: dict) -> dict:
    """results, with the loop analysis the Loops & Switches tab last computed
    (when groups were redefined there) in place of the pipeline's own."""
    loop_result = st.session_state.get("loop_result")
    return {**results, "loop_analysis": loop_result} if loop_result else results



@st.fragment
def render_results(explorer: ExplorerFilters) -> None:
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
                                analyses["loop_params"] = st.session_state.get(ck("loop_params"))
                            insights = st.session_state.get("propensity_insights")
                            if (insights and insights["model_bundle"] is analyses.get("propensity_model")
                                    and insights_match_log(insights)):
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
                                funnel=current_funnel_settings(),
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
        # was looking at. Every tab's render() still runs on each rerun: Streamlit
        # only skips a hidden tab's code if it checks the tab's `.open`, which
        # this doesn't (see docs/dev/cleanup.md).
        key="active_results_tab",
        on_change="rerun",
    )

    with tab_map:
        tabs.process_maps.render(results, explorer)

    with tab_variants:
        tabs.variants.render(results)

    with tab_loops:
        tabs.loops.render(results)

    with tab_bottlenecks:
        tabs.bottlenecks.render(results)

    with tab_conf:
        tabs.conformance.render(results)

    with tab_funnel:
        tabs.funnel.render(results)

    with tab_biz:
        tabs.business.render(results)

    with tab_sessions:
        tabs.sessions.render(results)

    with tab_segments:
        tabs.segments.render(results)

    with tab_predictive:
        tabs.predictive.render(results)

    # ---------------------------------------------------------------------------
    # AI conclusion + PDF export
    # ---------------------------------------------------------------------------
    st.divider()
    report_results = with_loop_result(results)
    report_extras["results"] = report_results
    ai_payload = collect_ai_payload(report_results)
    ai_fingerprint = ai_payload_fingerprint(ai_payload)

    with st.expander("AI Conclusion"):
        render_ai_conclusion(ai_payload, ai_fingerprint)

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
        drivers, score_summary = propensity_insights(predictive_log(), model_bundle)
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
