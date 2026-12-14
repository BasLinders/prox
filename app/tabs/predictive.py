"""The Predictive Insights tab."""
import pandas as pd
import streamlit as st

from prox import train_propensity_model

from app.propensity import predictive_log, propensity_insights


def render(results: dict) -> None:
    st.caption(
        "Trains a model that predicts whether an in-progress case will reach "
        "a chosen outcome, and explains which earlier activities are "
        "associated with reaching it. Unlike every other tab, this is a "
        "**prediction**, not a measurement - check the validation metrics "
        "below before trusting it. Scoring only ever appears as an aggregate "
        "summary, never a named-case list: by the time an analysis like this "
        "is reviewed, any individual in-progress case has likely already "
        "resolved one way or another in reality."
    )

    with st.expander("Terminology used in this tab"):
        st.markdown(
            """
- **Propensity model**: a model trained to predict whether an in-progress
  case will reach a chosen outcome activity, based on the activities and
  case attributes seen so far.
- **Outcome activity**: the activity (or activities) that mark a case as
  having succeeded, e.g. "purchase". A case is labelled positive if it
  reaches any one of the selected activities.
- **Validation metrics** (Accuracy, Precision, Recall, ROC AUC): computed
  via stratified k-fold cross-validation on completed cases only, describing
  the *typical* performance of this kind of model on this data - not a
  measurement of the specific refit model used to score in-progress cases
  below.
    - **Accuracy**: overall share of cases correctly classified.
    - **Precision**: of cases predicted to reach the outcome, how many
      actually did.
    - **Recall**: of cases that actually reached the outcome, how many were
      correctly predicted to.
    - **ROC AUC**: the model's ability to rank positive cases above negative
      ones, independent of any particular decision threshold (0.5 = no
      better than chance, 1.0 = perfect ranking).
- **Top Drivers**: activities/attributes associated with reaching the
  outcome - associative, not causal. It shows what tends to go together
  with success, not what causes it.
- **Propensity score / risk tier**: the model's estimated probability that
  an in-progress case will reach the outcome, bucketed into tiers for the
  aggregate summary. Individual cases are never listed by name.
            """
        )

    # Deliberately not the filtered+sampled log the other tabs use - see
    # predictive_log() for why.
    saved_config = st.session_state.get("config", {})
    analysis_df = predictive_log()

    if analysis_df is None or "concept:name" not in analysis_df.columns:
        st.info("Run an analysis first to enable predictive insights.")
    else:
        st.caption(
            "Unlike the other tabs, this model trains on every case in the log: "
            "only event filters (e.g. noise removal) are applied, not the process "
            "end point or other filters that drop whole cases, and no sampling. "
            "A crop at 'purchase' would otherwise leave only cases that purchased, "
            "with nothing to contrast them against."
        )
        activities = sorted(analysis_df["concept:name"].dropna().astype(str).unique().tolist())
        crop_targets = [
            a
            for step in saved_config.get("filter_steps") or []
            if step.get("type") == "crop"
            for a in ([step.get("activity")] if isinstance(step.get("activity"), str) else step.get("activity") or [])
        ]
        raw_activities = set(st.session_state["df"]["concept:name"].dropna().astype(str).unique())
        removed_outcomes = [a for a in crop_targets if a in raw_activities and a not in activities]
        if removed_outcomes:
            st.warning(
                f"{', '.join(removed_outcomes)} is the process end point but was removed by "
                "the event filter, so it can't be picked as an outcome here. Remove it from "
                "the event filter and re-run the analysis to predict it."
            )
        # Start from the settings of the model shown below (e.g. one
        # restored with a saved run), so the widgets match it.
        shown_training = (st.session_state.get("propensity_model") or {}).get("training_config") or {}
        shown_outcome = shown_training.get("outcome_activity") or []
        shown_outcome = [shown_outcome] if isinstance(shown_outcome, str) else list(shown_outcome)
        outcome_activities = st.multiselect(
            "Outcome activity (what counts as success)",
            options=activities,
            default=[a for a in shown_outcome if a in activities],
            help=(
                "The activity/activities that mark a case as having succeeded, "
                "e.g. 'purchase'. A case is labelled positive if it reaches any "
                "one of the selected activities."
            )
        )

        predictive_exclude_cols = {
            "case:concept:name", "concept:name", "time:timestamp", "user_id", "session_id",
        }
        attribute_candidates = [
            c for c in analysis_df.columns
            if c not in predictive_exclude_cols and 2 <= analysis_df[c].nunique(dropna=True) <= 20
        ]
        case_attribute_cols = st.multiselect(
            "Case attributes to include (optional)",
            options=attribute_candidates,
            default=[c for c in shown_training.get("case_attribute_cols") or [] if c in attribute_candidates],
            help=(
                "Static or slowly-changing columns (e.g. device, category) added "
                "as features alongside the activities visited so far."
            )
        )

        revenue_candidates = [c for c in ["price", "event_value", "revenue", "amount"] if c in analysis_df.columns]
        revenue_col = None
        if revenue_candidates:
            revenue_choice = st.selectbox(
                "Revenue column (optional)", options=["None"] + revenue_candidates,
                index=(
                    revenue_candidates.index(shown_training["revenue_col"]) + 1
                    if shown_training.get("revenue_col") in revenue_candidates else 0
                ),
            )
            if revenue_choice != "None":
                revenue_col = revenue_choice

        with st.expander("Advanced settings"):
            a1, a2 = st.columns(2)
            with a1:
                min_cases_per_class = st.number_input(
                    "Minimum completed cases per class", min_value=5, max_value=500, value=30,
                    help=(
                        "Training is refused below this many positive AND negative "
                        "completed cases - fewer than that makes every reported "
                        "metric dominated by sampling noise rather than signal."
                    )
                )
            with a2:
                cv_folds = st.number_input(
                    "Cross-validation folds", min_value=2, max_value=10, value=5,
                    help=(
                        "More folds = more stable metrics, at the cost of smaller "
                        "held-out sets per fold."
                    )
                )

        train_btn = st.button("Train Propensity Model", width='stretch')

        if train_btn:
            if not outcome_activities:
                st.warning("Select at least one outcome activity.")
            else:
                with st.spinner("Training model..."):
                    st.session_state["propensity_model"] = train_propensity_model(
                        analysis_df, outcome_activities,
                        case_attribute_cols=case_attribute_cols,
                        revenue_col=revenue_col,
                        min_cases_per_class=int(min_cases_per_class),
                        cv_folds=int(cv_folds),
                    )

        model_bundle = st.session_state.get("propensity_model")
        if model_bundle:
            for err in model_bundle.get("errors", []):
                st.error(err)

            if model_bundle.get("model") is not None:
                metrics = model_bundle["metrics"]

                st.subheader("Validation")
                st.caption(
                    f"{metrics['n_completed']:,} completed cases "
                    f"({metrics['n_positive']:,} reached the outcome, "
                    f"{metrics['n_negative']:,} didn't), evaluated with stratified "
                    "k-fold cross-validation. The model scoring in-progress cases "
                    "below is refit on all completed cases afterward, so these "
                    "metrics describe the cross-validation process's typical "
                    "performance, not literally that exact refit model."
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Accuracy", f"{metrics['accuracy_mean']:.1%}", help=f"± {metrics['accuracy_std']:.1%}")
                m2.metric("Precision", f"{metrics['precision_mean']:.1%}", help=f"± {metrics['precision_std']:.1%}")
                m3.metric("Recall", f"{metrics['recall_mean']:.1%}", help=f"± {metrics['recall_std']:.1%}")
                m4.metric("ROC AUC", f"{metrics['roc_auc_mean']:.2f}", help=f"± {metrics['roc_auc_std']:.2f}")

                st.subheader("Top Drivers")
                st.caption("Associative, not causal - what tends to go together with reaching the outcome.")
                drivers, summary = propensity_insights(analysis_df, model_bundle)
                if drivers:
                    for sentence in drivers:
                        st.markdown(f"- {sentence}")
                else:
                    st.info("No drivers to report.")

                st.subheader("In-Progress Cases")
                if summary["n_scored"]:
                    s1, s2, s3 = st.columns(3)
                    s1.metric("In-Progress Cases Scored", f"{summary['n_scored']:,}")
                    s2.metric("Average Propensity", f"{summary['mean_score']:.1%}")
                    hist_rate = summary.get("historical_positive_rate")
                    s3.metric(
                        "Historical Conversion Rate",
                        f"{hist_rate:.1%}" if hist_rate is not None else "N/A"
                    )
                    st.bar_chart(pd.Series(summary["risk_tiers"], name="Cases"))
                    for sentence in summary["narrative"]:
                        st.markdown(f"- {sentence}")
                else:
                    st.info(
                        "No in-progress cases to score - every case in the log has "
                        "either reached the outcome or aged out."
                    )
        else:
            st.info("Choose an outcome activity above and click **Train Propensity Model**.")
