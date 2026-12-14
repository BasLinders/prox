"""The Segment Comparison tab."""
import os

import pandas as pd
import streamlit as st

from prox import compare_segments, generate_segment_comparison_report

from app.caching import cached_column_nunique
from app.state import ck
from app.widgets import svg_download_button


def render(results: dict) -> None:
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
    segment_nunique = cached_column_nunique(raw_df)[1] if raw_df is not None else {}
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
                segment_config = {**saved_config, "loop_params": st.session_state.get(ck("loop_params"))}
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
                            svg_download_button(hp, key=f"dl_svg_segment_{seg_value}")
                        else:
                            st.info("Not available.")
            else:
                st.info("Comparison produced no results.")
        else:
            st.info("Choose a column and click **Compare Segments**.")
