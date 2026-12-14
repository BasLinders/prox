"""The Bottlenecks tab."""
import pandas as pd
import streamlit as st


def render(results: dict) -> None:
    with st.expander("Terminology used in this tab"):
        st.markdown(
            """
- **Health Score**: a single 0-100 summary of the process's overall
  performance, combining variant diversity, bottleneck severity, and lead
  time consistency.
- **Lead Time**: the total duration of a case, from its first to its last
  event. Mean and median are given separately because a few very slow
  outlier cases can pull the mean well above the median.
- **Activity Bottlenecks**: individual activities where cases tend to spend
  a long time before the next step. **Impact Score** combines how long the
  step takes with how often it occurs, so a slow-but-rare step doesn't
  outrank a moderately slow step that affects most cases. **Severity** is a
  qualitative bucket (e.g. low/medium/high) derived from the impact score.
- **Slowest Transitions**: the same idea applied to a specific step-to-step
  handoff (activity A -> activity B) rather than a single activity.
- **Resource Performance**: metrics per resource (person, team, or system)
  that handled a step, detected from a resource/operator column. Processing
  time is measured as time elapsed since the previous event in the case, not
  a stopwatch on the resource itself.
            """
        )
    perf = results.get("performance", {})
    stats = perf.get("summary_statistics", {})
    case_stats = perf.get("case_performance", {}).get("duration_stats", {})
    time_unit = case_stats.get("unit", "")

    if stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Health Score", f"{stats.get('process_health_score', 0):.0f} / 100")
        c2.metric(f"Avg Lead Time ({time_unit})", f"{case_stats.get('mean', 0):.1f}")
        c3.metric(f"Median Lead Time ({time_unit})", f"{case_stats.get('median', 0):.1f}")
        c4.metric("Unique Variants", perf.get("variant_performance", {}).get("total_variants", 0))

    bns = perf.get("bottlenecks", {}).get("activity_bottlenecks", {})
    if bns:
        st.subheader("Activity Bottlenecks")
        bn_df = pd.DataFrame.from_dict(bns, orient="index")
        display_cols = [c for c in ["mean_duration", "frequency", "impact_score", "severity"] if c in bn_df.columns]
        st.dataframe(
            bn_df[display_cols].sort_values("impact_score", ascending=False),
            width='stretch'
        )
    else:
        st.info("No significant activity bottlenecks found.")

    max_bottleneck_edges = (
        st.session_state.get("config", {})
        .get("visualisation_params", {})
        .get("max_bottleneck_edges", 2)
    )
    tbns = perf.get("bottlenecks", {}).get("transition_bottlenecks", {})
    if tbns:
        st.subheader("Slowest Transitions")
        st.caption(f"Top {max_bottleneck_edges} step-to-step transitions by impact score.")
        tbn_df = pd.DataFrame.from_dict(tbns, orient="index")
        display_cols = [c for c in ["mean_duration", "frequency", "impact_score", "severity"] if c in tbn_df.columns]
        tbn_df.index.name = "Transition"
        st.dataframe(
            tbn_df[display_cols].sort_values("impact_score", ascending=False).head(max_bottleneck_edges),
            width='stretch'
        )

    res_metrics = perf.get("resource_performance", {}).get("resource_metrics", {})
    if res_metrics:
        st.subheader("Resource Performance")
        st.caption(
            "Who or what handled each step - detected from a 'resource', "
            "'org:resource', 'user', or 'operator' column. Processing time is "
            f"time since the previous event in the case ({time_unit})."
        )
        res_df = pd.DataFrame.from_dict(res_metrics, orient="index")
        res_df.index.name = "Resource"
        display_cols = [
            c for c in ["total_events", "unique_cases", "mean_proc_time", "median_proc_time"]
            if c in res_df.columns
        ]
        st.dataframe(
            res_df[display_cols].sort_values("total_events", ascending=False),
            width='stretch'
        )

    recs = stats.get("recommendations", [])
    if recs:
        st.subheader("Recommendations")
        for r in recs:
            st.write(f"- {r}")
