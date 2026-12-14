"""The Session Insights tab."""
import streamlit as st


def render(results: dict) -> None:
    with st.expander("Terminology used in this tab"):
        st.markdown(
            """
- **Session**: a group of events sharing a session ID - typically one
  visit or one continuous burst of activity by a user.
- **Session label**: each session is classified as one of four categories
  by a priority-ordered rule over its activities, not a machine-learning
  model - purchase evidence beats cart evidence beats research-activity
  count:
    - **Buying**: the session includes a purchase.
    - **Cart Abandonment**: items were added to cart but no purchase
      followed.
    - **Researching**: no cart activity, but several research-type actions
      (e.g. product views, searches).
    - **Browsing**: none of the above - light, undirected activity.
- **Per-user session journey**: one row per user, showing their sessions'
  labels in chronological order (e.g. "Browsing -> Buying") - most
  meaningful when Case grouping is set to "By user", so each row's sessions
  all belong to one case.
            """
        )
    session_insights = results.get("session_insights")
    if session_insights:
        sessions_df = session_insights.get("sessions")
        journeys_df = session_insights.get("journeys")

        st.caption(
            "Each session is labelled Browsing, Researching, Cart Abandonment, "
            "or Buying from a priority-ordered rule over its activities "
            "(purchase evidence beats cart evidence beats research-activity "
            "count) - not a machine-learning model, so the label for any "
            "session is always traceable back to what happened in it."
        )

        label_counts = sessions_df["label"].value_counts()
        c1, c2 = st.columns([1, 2])
        with c1:
            for label, count in label_counts.items():
                st.metric(label, f"{count:,}")
        with c2:
            st.bar_chart(label_counts)

        st.subheader("Per-user session journeys")
        st.caption(
            "One row per user, sessions in chronological order - e.g. a user "
            "whose first session only browsed and second session bought "
            "shows as 'Browsing -> Buying'. Most useful with Case grouping "
            "set to 'By user' above, so each row's sessions all belong to "
            "one case."
        )
        if journeys_df is not None and not journeys_df.empty:
            st.dataframe(journeys_df, width='stretch', hide_index=True)
        else:
            st.info("No multi-session user journeys to show.")

        with st.expander("All session labels"):
            st.dataframe(sessions_df, width='stretch', hide_index=True)
    else:
        st.info(
            "No session insight data. Ensure the log has a session ID and a "
            "user ID (both required columns already used elsewhere in PRoX)."
        )
