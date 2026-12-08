"""The AI Conclusion expander: the payload sent to Gemini, and the conclusion it returns."""
import hashlib
import json
import re
from datetime import datetime

import streamlit as st

from utility import ai_client
from utility.ai_payload import SECTION_LABELS as AI_PAYLOAD_SECTION_LABELS, build_ai_payload

from app.propensity import predictive_log, propensity_insights


# Friendly headline per ai_client.generate_conclusion() error_kind; the raw
# error goes underneath as a caption.
_AI_ERROR_HEADLINES = {
    "not_configured": "No Gemini API key is configured.",
    "sdk_missing": "The google-genai package isn't installed. Install it with `pip install -e '.[ai]'`.",
    "quota_exhausted": "The Gemini quota for this API key is used up. Try again later, or use a key with more quota.",
    "server_busy": "Gemini is busy right now. Try again in a minute.",
    "empty_response": "Gemini returned an empty answer. Try again.",
    "client_error": "Gemini rejected the request. Check the API key and the model name.",
    "other": "The AI conclusion couldn't be generated.",
}

# Characters Streamlit's markdown would turn into formatting - an activity
# name like view_item_list otherwise renders as italics.
_MARKDOWN_SPECIAL_CHARS = re.compile(r"([\\`*_\[\]<>#|~$])")


def _md_escape(text: str) -> str:
    return _MARKDOWN_SPECIAL_CHARS.sub(r"\\\1", text)


def collect_ai_payload(results: dict) -> dict:
    """build_ai_payload() over this run's results and whichever follow-up
    analyses the tabs have in session state."""
    model_bundle = st.session_state.get("propensity_model")
    drivers, score_summary = None, None
    if model_bundle and model_bundle.get("model") is not None:
        # Same dataset the Predictive Insights tab trains and scores on.
        analysis_df = predictive_log()
        drivers, score_summary = propensity_insights(analysis_df, model_bundle)

    return build_ai_payload(
        results,
        config=st.session_state.get("config"),
        case_grouping=st.session_state.get("case_grouping"),
        reference_conformance=st.session_state.get("reference_conformance_result"),
        funnel_result=st.session_state.get("funnel_result"),
        funnel_segment_result=st.session_state.get("funnel_segment_result"),
        segment_result=st.session_state.get("segment_result"),
        propensity_model=model_bundle,
        propensity_drivers=drivers,
        propensity_summary=score_summary,
    )


def ai_payload_fingerprint(payload: dict) -> str:
    """Identifies the data a conclusion was generated from, so it can be
    flagged as out of date once any analysis behind it changes."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def render_ai_conclusion(payload: dict, fingerprint: str) -> None:
    st.caption(
        "Sends a digest of this run's results to Gemini and asks for a plain-language "
        "summary, key findings and next steps. The digest holds the aggregate metrics "
        "shown in the tabs above - never case, user or session IDs. Follow-up analyses "
        "(reference-model conformance, funnel by segment, segment comparison, the "
        "predictive model) are included once you've run them in their tab."
    )
    included = [label for key, label in AI_PAYLOAD_SECTION_LABELS.items() if key in payload]
    not_included = [AI_PAYLOAD_SECTION_LABELS[key] for key in payload.get("not_run", [])]
    st.caption("**Included:** " + (", ".join(included) or "nothing yet"))
    if not_included:
        st.caption("**Not run or not available:** " + ", ".join(not_included))
    st.caption(
        "Exact data that will be sent. Activity, segment and category names go out as "
        "they appear in your event log, so check them if they could contain anything sensitive."
    )
    st.json(payload, expanded=False)

    configured = ai_client.is_configured()
    if not configured:
        st.info("Add a `GEMINI_API_KEY` to `.streamlit/secrets.toml` to generate AI conclusions.")
    st.caption(
        "Uses your own Gemini API key, so Google's Gemini API pricing and quota apply to it. "
        "Each click sends one request. It's only retried, or passed to a fallback model, "
        "when Gemini is busy or out of quota."
    )

    language = st.radio(
        "Language",
        options=list(ai_client.LANGUAGES),
        format_func=ai_client.LANGUAGES.get,
        horizontal=True,
        key="ai_language",
    )
    if st.button("Generate AI Conclusion", type="primary", width='stretch', disabled=not configured):
        progress = st.empty()
        with st.spinner("Asking the AI model..."):
            result = ai_client.generate_conclusion(
                payload, language=language, on_progress=lambda message: progress.caption(message),
            )
        progress.empty()
        if result["ok"]:
            st.session_state["ai_conclusion"] = {
                **ai_client.parse_conclusion(result["text"]),
                "language": language,
                "model": result["model_used"] or result["model_requested"],
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "fingerprint": fingerprint,
            }
            st.session_state.pop("ai_conclusion_error", None)
        else:
            st.session_state["ai_conclusion_error"] = result

    error = st.session_state.get("ai_conclusion_error")
    if error:
        st.error(_AI_ERROR_HEADLINES.get(error["error_kind"], _AI_ERROR_HEADLINES["other"]))
        details = error.get("error") or ""
        if error.get("models_tried"):
            details += f" (tried: {', '.join(error['models_tried'])})"
        st.caption(f"Details: {details}")

    conclusion = st.session_state.get("ai_conclusion")
    if conclusion:
        if conclusion["fingerprint"] != fingerprint:
            st.warning(
                "The results have changed since this conclusion was generated. Generate "
                "it again to match them - until then, it's left out of the PDF and HTML reports."
            )
        st.markdown("**Summary**")
        for paragraph in conclusion["summary"].split("\n\n"):
            if paragraph.strip():
                st.markdown(_md_escape(paragraph.strip()))
        if conclusion["key_findings"]:
            st.markdown("**Key findings**")
            st.markdown("\n".join(f"- {_md_escape(f)}" for f in conclusion["key_findings"]))
        if conclusion["next_steps"]:
            st.markdown("**Next steps**")
            st.markdown("\n".join(f"{i}. {_md_escape(s)}" for i, s in enumerate(conclusion["next_steps"], start=1)))
        st.caption(
            f"Generated by {conclusion['model']} on {conclusion['generated_at']}, in "
            f"{ai_client.LANGUAGES.get(conclusion['language'], conclusion['language'])}. "
            "AI-generated - check it against the tabs above before sharing it."
        )
