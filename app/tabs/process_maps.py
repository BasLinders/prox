"""The Process Maps tab: the static process maps and the interactive process explorer."""
import os
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from prox import prune_process_graph
from prox.components.process_explorer import render_process_explorer
from prox.explorer_filters import add_step, available_actions, build_step

from app.caching import cached_blocked_actions
from app.widgets import svg_download_button


@dataclass(frozen=True)
class ExplorerFilters:
    """What the process explorer needs from the filter step in main.py: the
    session-state key of the filters staged from the explorer, the log as the
    current filters leave it, and whether those filters leave no cases (its
    actions are then not checked for emptying the log)."""
    staged_key: str
    preview_df: pd.DataFrame
    filters_empty: bool


def _has_process_graph(results: dict) -> bool:
    graph = results.get("process_graph") or {}
    return any(n["kind"] == "activity" for n in graph.get("nodes", []))


def _render_static_process_maps(results: dict) -> None:
    viz = results.get("visualizations", {})
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Happy Path")
        st.caption("Most frequent variant - the intended customer journey.")
        hp = viz.get("happy_path")
        if hp and os.path.exists(hp):
            st.image(hp, width='stretch')
            svg_download_button(hp, key="dl_svg_happy_path")
        else:
            st.info("Happy path image not available. Check that Graphviz is installed.")

    with col2:
        st.subheader("Main Process Flow")
        st.caption("Top-K variants combined, showing common deviations.")
        mf = viz.get("bottlenecks")
        if mf and os.path.exists(mf):
            st.image(mf, width='stretch')
            svg_download_button(mf, key="dl_svg_main_flow")
        else:
            st.info("Main flow image not available.")


def _selection_in_graph(selection: dict | None, graph: dict) -> dict | None:
    """The component keeps its last click across reruns, so a node or edge
    hidden since by the sliders (or by a newer run) must not stay selected."""
    if not selection:
        return None
    if selection.get("type") == "node":
        return selection if any(n["id"] == selection.get("id") for n in graph["nodes"]) else None
    if selection.get("type") == "edge":
        pair = (selection.get("source"), selection.get("target"))
        return selection if any((e["source"], e["target"]) == pair for e in graph["edges"]) else None
    return None


def _describe_selection(selection: dict, graph: dict) -> str:
    n_cases = graph.get("n_cases") or 0
    unit = graph.get("time_unit", "minutes")
    if selection["type"] == "node":
        share = f" ({selection['cases'] / n_cases:.0%} of cases)" if n_cases else ""
        return f"**{selection['label']}** - {selection['cases']:,} cases{share}, {selection['events']:,} events."
    text = (
        f"**{selection['source']} → {selection['target']}** - happened {selection['frequency']:,} times "
        f"in {selection['cases']:,} cases."
    )
    if selection.get("mean_time") is not None:
        text += f" Mean {selection['mean_time']:.1f} {unit}, median {selection['median_time']:.1f} {unit}."
    return text


def _render_process_explorer(results: dict, explorer: ExplorerFilters) -> None:
    graph = results["process_graph"]
    n_activities = sum(1 for n in graph["nodes"] if n["kind"] == "activity")

    c_act, c_edge, c_metric = st.columns([1, 1, 1])
    activity_pct = c_act.slider(
        "Activities shown", 10, 100, 40, step=5, format="%d%%", key="explorer_activity_pct",
        help=(
            "Share of activities shown, most frequent first. Raise it to see rarer steps. "
            "The happy path is always shown in full."
        ),
    )
    edge_pct = c_edge.slider(
        "Connections shown", 10, 100, 100, step=5, format="%d%%", key="explorer_edge_pct",
        help=(
            "Share of the connections between the shown activities, most frequent first. "
            "Lower it to declutter a busy map. Happy path connections always stay."
        ),
    )
    metric_label = c_metric.radio(
        "Connections show", ["Frequency", "Mean time"], horizontal=True, key="explorer_metric",
        help="Connection width is always how often it happened. Mean time also colours it, blue (fast) to red (slow).",
    )
    pruned = prune_process_graph(graph, activity_pct, edge_pct)
    shown = sum(1 for n in pruned["nodes"] if n["kind"] == "activity")
    st.caption(
        f"Showing {shown} of {n_activities} activities, for the {graph['n_cases']:,} cases "
        "in this run (after filtering and sampling). The happy path is highlighted."
    )

    result = render_process_explorer(
        pruned, key="process_explorer", height=650,
        metric="time" if metric_label == "Mean time" else "frequency",
    )
    selection = _selection_in_graph(result.selection, pruned)

    if not selection:
        st.caption("Click an activity or a connection to see its details and filter on it.")
        return
    st.markdown(_describe_selection(selection, graph))
    # Actions that would leave no cases (given the filters as they stand) are
    # offered greyed out rather than hidden, with the reason on hover. Skipped
    # when the current filters already leave nothing - the Filter Events
    # section says so, and every action would look blocked.
    blocked = {}
    if not explorer.filters_empty:
        blocked = cached_blocked_actions(explorer.preview_df, selection)[1]
    for action_id, label in available_actions(selection):
        if st.button(
            label, key=f"explorer_action_{action_id}", disabled=blocked.get(action_id, False),
            help="Would remove every case, so the run would fail." if blocked.get(action_id) else None,
        ):
            st.session_state[explorer.staged_key] = add_step(
                list(st.session_state.get(explorer.staged_key, [])), build_step(action_id, selection)
            )
            st.toast("Filter added - see 'Filters from the process explorer' above Run Analysis. "
                     "Click Run Analysis to apply it.")
            st.rerun()


def render(results: dict, explorer: ExplorerFilters) -> None:
    with st.expander("Terminology used in this tab"):
        st.markdown(
            """
- **Variant**: the exact sequence of activities a case followed. Two cases
  with identical activity sequences are the same variant, regardless of how
  long each step took.
- **Happy Path**: the single most frequent variant in the log - the most
  common way a case actually travels through the process.
- **Main Process Flow**: the top-K most frequent variants merged into one
  diagram, so you can see common deviations from the happy path alongside it
  rather than just the one dominant route.
- **Directly follows**: activity B comes immediately after activity A in a
  case, with nothing in between. Each arrow in the interactive map is one
  such transition; its width is how often it happened.
            """
        )
    has_explorer = _has_process_graph(results)
    view = st.radio(
        "View",
        ["Interactive", "Static (BPMN)"],
        index=0 if has_explorer else 1,
        horizontal=True,
        key="process_map_view",
        help=(
            "Interactive: a clickable flow of the activities and transitions actually seen "
            "in the log, with the happy path highlighted. Static (BPMN): the discovered "
            "process model as an image, also used in the downloadable reports."
        ),
    )
    if view == "Interactive":
        if has_explorer:
            _render_process_explorer(results, explorer)
        else:
            st.info(
                "This run has no interactive map data (it was saved before the explorer "
                "existed, or the log had no usable timestamps). Showing the static maps."
            )
            _render_static_process_maps(results)
    else:
        _render_static_process_maps(results)
