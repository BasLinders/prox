"""The Funnel tab."""
import pandas as pd
import streamlit as st

from prox import analyze_conversion_funnel, analyze_funnel_by_segment
from prox.presets import fit_funnel_to_log

from app.caching import apply_filter_steps, cached_column_nunique
from app.state import ck, restored_settings


def render(results: dict) -> None:
    restored_funnel = restored_settings()["funnel"]
    st.caption(
        "Define the funnel that matters for your process, in any industry - not just "
        "e-commerce. Pick the activities in the order they should occur, and PRoX shows "
        "how many cases reach each stage and where the biggest drop-off is."
    )

    with st.expander("Terminology used in this tab"):
        st.markdown(
            """
- **Funnel stage**: one activity in the ordered sequence you define as the
  intended path (e.g. view -> add_to_cart -> purchase).
- **Cases Reached**: how many cases reached at least that stage.
- **% of Total**: cases that reached this stage as a share of all cases that
  entered the funnel at the first stage.
- **% of Previous Stage**: cases that reached this stage as a share of only
  those that reached the *previous* stage - this isolates that specific
  step's conversion rate.
- **Drop-off %**: the inverse of "% of Previous Stage" - the share of cases
  that reached the previous stage but never reached this one.
- **Biggest drop-off**: the single stage transition with the highest
  drop-off %, i.e. where the process leaks the most cases.
- **Auto-detect**: an inferred stage order based on each activity's typical
  position within a case - a rough starting point, not a substitute for
  defining the funnel yourself.
            """
        )

    raw_df = st.session_state.get("df")
    if raw_df is None or "concept:name" not in raw_df.columns:
        st.info("Run an analysis first to enable funnel analysis.")
    else:
        if "funnel_result" not in st.session_state:
            st.session_state["funnel_result"] = results.get("funnel_analysis")

        # Filtered so the activity choices and the funnel itself describe the
        # same log the main analysis used, not the raw one with noise events.
        funnel_df = apply_filter_steps(raw_df, st.session_state.get("config", {}))
        activities = sorted(funnel_df["concept:name"].dropna().astype(str).unique().tolist())

        funnel_nunique = cached_column_nunique(funnel_df)[1]
        funnel_exclude_cols = {"case:concept:name", "concept:name", "time:timestamp", "user_id"}
        funnel_segment_candidates = [
            c for c in funnel_df.columns
            if c not in funnel_exclude_cols and 2 <= funnel_nunique[c] <= 20
        ]

        # A funnel from a preset (or, later, a saved run) may name steps or
        # a segment column this log doesn't offer: those are left out and
        # said so, and the rest becomes the widgets' starting point.
        fitted_funnel, funnel_notes = fit_funnel_to_log(restored_funnel, activities, funnel_segment_candidates)
        for note in funnel_notes:
            st.warning(note)

        funnel_modes = ["Define manually", "Auto-detect from data"]
        mode = st.radio(
            "Funnel definition",
            funnel_modes,
            index=1 if fitted_funnel and fitted_funnel["mode"] == "auto" else 0,
            key=ck("funnel_mode"),
            horizontal=True,
            help=(
                "Manual: pick activities in the order they should occur - full control, "
                "works for any process. Auto-detect: PRoX infers a likely order from each "
                "activity's typical position within a case; a rough starting point, not a "
                "substitute for defining the funnel yourself."
            )
        )

        funnel_steps = None
        if mode == "Define manually":
            funnel_steps = st.multiselect(
                "Funnel steps",
                options=activities,
                default=fitted_funnel["steps"] if fitted_funnel else [],
                key=ck("funnel_steps"),
                help="Activities are added to the funnel in the order you select them."
            )
            if funnel_steps:
                st.caption("Funnel order: " + " → ".join(funnel_steps))

        funnel_segment_col = None
        if funnel_segment_candidates:
            funnel_segment_choice = st.selectbox(
                "Split by segment (optional)",
                options=["None"] + funnel_segment_candidates,
                index=(
                    funnel_segment_candidates.index(fitted_funnel["segment_col"]) + 1
                    if fitted_funnel and fitted_funnel["segment_col"] else 0
                ),
                key=ck("funnel_segment"),
                help=(
                    "Compare drop-off across segment values instead of just the "
                    "overall funnel - e.g. 'does mobile drop off earlier than "
                    "desktop?' Uses the same stage order as the overall funnel "
                    "above, so segments are directly comparable."
                )
            )
            if funnel_segment_choice != "None":
                funnel_segment_col = funnel_segment_choice

        run_funnel_btn = st.button("Run Funnel Analysis", width='stretch')

        if run_funnel_btn:
            if mode == "Define manually" and not funnel_steps:
                st.warning("Select at least one activity to define a funnel.")
            else:
                with st.spinner("Computing funnel..."):
                    if funnel_segment_col:
                        combined = analyze_funnel_by_segment(
                            funnel_df, segment_col=funnel_segment_col, funnel_steps=funnel_steps
                        )
                        st.session_state["funnel_result"] = combined["overall"]
                        st.session_state["funnel_segment_result"] = {**combined, "segment_col": funnel_segment_col}
                    else:
                        st.session_state["funnel_result"] = analyze_conversion_funnel(
                            funnel_df, funnel_steps=funnel_steps
                        )
                        st.session_state.pop("funnel_segment_result", None)

        funnel_result = st.session_state.get("funnel_result")
        if funnel_result:
            for err in funnel_result.get("errors", []):
                st.error(err)

            stages = funnel_result.get("stages", {})
            if stages:
                funnel_df = pd.DataFrame.from_dict(stages, orient="index")
                funnel_df.index.name = "Stage"
                st.bar_chart(funnel_df["cases_reached"])
                st.dataframe(
                    funnel_df.style.format({
                        "pct_of_total": "{:.1f}%", "pct_of_previous_stage": "{:.1f}%", "drop_off_pct": "{:.1f}%"
                    }),
                    width='stretch'
                )
                if funnel_result.get("biggest_drop_off"):
                    st.caption(f"Biggest drop-off: **{funnel_result['biggest_drop_off']}**")
            else:
                st.info("No funnel stages could be computed from the selected steps.")

            funnel_segment_result = st.session_state.get("funnel_segment_result")
            if funnel_segment_result and funnel_segment_result.get("segments"):
                st.divider()
                st.subheader("Drop-off by segment")

                for err in funnel_segment_result.get("errors", []):
                    st.error(err)

                segments = funnel_segment_result["segments"]
                pct_table = {
                    str(seg): {stage: info["pct_of_total"] for stage, info in seg_res["stages"].items()}
                    for seg, seg_res in segments.items()
                }
                pct_df = pd.DataFrame(pct_table)
                pct_df.index.name = "Stage"
                st.caption("% of each segment's cases that reached each stage")
                st.bar_chart(pct_df)

                drop_off_table = {
                    str(seg): {stage: info["drop_off_pct"] for stage, info in seg_res["stages"].items()}
                    for seg, seg_res in segments.items()
                }
                drop_off_df = pd.DataFrame(drop_off_table)
                drop_off_df.index.name = "Stage"
                st.caption("Drop-off % from the previous stage, per segment")
                st.dataframe(drop_off_df.style.format("{:.1f}%", na_rep="-"), width='stretch')
        else:
            st.info("Configure the funnel above and click **Run Funnel Analysis**.")
