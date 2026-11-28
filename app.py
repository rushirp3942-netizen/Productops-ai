"""ProductOps AI — Feature 1: AI Meeting Action-Item Extractor."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from src.config import get_available_providers, load_llm_config
from src.exporters import (
    action_items_to_dataframe,
    apply_table_edits,
    build_export_filename,
    to_csv_bytes,
    to_json_bytes,
)
from src.llm_client import (
    ConfigurationError,
    LLMAPIError,
    MalformedResponseError,
    extract_meeting_insights,
)
from src.models import PRIORITY_OPTIONS, STATUS_OPTIONS, MeetingExtractionResult
from src.prompts import SAMPLE_MEETING

st.set_page_config(
    page_title="ProductOps AI | Meeting Action-Item Extractor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_saas_styles() -> None:
    """Apply subtle, clean SaaS styling on top of Streamlit's theme."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2rem;
                padding-bottom: 3rem;
                max-width: 1180px;
            }
            .hero-badge {
                display: inline-block;
                padding: 0.25rem 0.7rem;
                border-radius: 999px;
                background-color: #DBEAFE;
                color: #1D4ED8;
                font-size: 0.78rem;
                font-weight: 600;
                letter-spacing: 0.02em;
                margin-bottom: 0.5rem;
            }
            .hero-title {
                font-size: 2rem;
                font-weight: 700;
                color: #0F172A;
                margin: 0 0 0.25rem 0;
                line-height: 1.2;
            }
            .hero-subtitle {
                color: #475569;
                font-size: 1rem;
                margin-bottom: 1.5rem;
            }
            .saas-card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                padding: 1.15rem 1.25rem;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
                height: 100%;
            }
            .saas-card h4 {
                margin: 0 0 0.6rem 0;
                font-size: 0.95rem;
                font-weight: 600;
                color: #0F172A;
            }
            .saas-muted {
                color: #64748B;
                font-size: 0.9rem;
                font-style: italic;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize all session state keys used by the app."""
    defaults = {
        "meeting_title": "",
        "meeting_date": date.today(),
        "transcript": "",
        "extraction_result": None,
        "raw_error_details": None,
        "table_version": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_sample_transcript() -> None:
    """Populate the form with a realistic sample transcript for testing."""
    st.session_state["meeting_title"] = SAMPLE_MEETING["title"]
    st.session_state["meeting_date"] = SAMPLE_MEETING["date"]
    st.session_state["transcript"] = SAMPLE_MEETING["transcript"]
    st.session_state["extraction_result"] = None
    st.session_state["raw_error_details"] = None


def _clear_workspace() -> None:
    """Reset inputs and any previous extraction results."""
    st.session_state["meeting_title"] = ""
    st.session_state["meeting_date"] = date.today()
    st.session_state["transcript"] = ""
    st.session_state["extraction_result"] = None
    st.session_state["raw_error_details"] = None
    st.session_state["table_version"] += 1


def _render_sidebar() -> str | None:
    """Render sidebar with workspace info, provider selection, and API setup status."""
    with st.sidebar:
        st.markdown("### ⚡ ProductOps AI")
        st.caption("Feature 1: AI Meeting Action-Item Extractor")
        st.divider()

        available = get_available_providers()
        selected_provider: str | None = None

        st.markdown("#### LLM Connection")
        if available:
            if len(available) > 1:
                selected_provider = st.selectbox(
                    "Active LLM Provider",
                    options=available,
                    format_func=lambda p: "OpenAI" if p == "openai" else "Google Gemini",
                )
            else:
                selected_provider = available[0]

            config = load_llm_config(selected_provider)
            if config:
                label = "OpenAI" if config.provider == "openai" else "Google Gemini"
                st.success(f"Connected: **{label}** (`{config.model}`)")
        else:
            st.warning("No API key detected yet.")
            with st.expander("How to add your API key", expanded=True):
                st.markdown(
                    """
                    1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`
                       (or copy `.env.example` to `.env`).
                    2. Paste your `OPENAI_API_KEY` or `GEMINI_API_KEY`.
                    3. Restart or rerun the app.
                    """
                )

        st.divider()
        st.markdown("#### Grounding Rules")
        st.info(
            "ProductOps AI extracts **only** what is stated in the transcript. "
            "Missing **owner**, **deadline**, or **priority** fields are marked "
            "`Not specified`."
        )
        return selected_provider


def _render_list_card(title: str, items: list[str], empty_message: str) -> None:
    """Render a clean SaaS card for blockers, key decisions, or follow-ups."""
    if items:
        bullet_html = "".join(f"<li>{_escape_html(entry)}</li>" for entry in items)
        body_html = f"<ul style='margin:0; padding-left:1.2rem; color:#334155;'>{bullet_html}</ul>"
    else:
        body_html = f"<p class='saas-muted'>{_escape_html(empty_message)}</p>"

    st.markdown(
        f"""
        <div class="saas-card">
            <h4>{_escape_html(title)}</h4>
            {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _escape_html(text: str) -> str:
    """Escape HTML special characters before embedding user/LLM text in HTML cards."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _render_results(result: MeetingExtractionResult) -> None:
    """Render KPI metrics, summary, editable action-items table, insights, and exports."""
    st.divider()
    st.subheader(f"Extracted Insights — {result.meeting_title}")
    st.caption(f"Meeting Date: {result.meeting_date}")

    # Convert current action items to DataFrame and let user review/edit inline.
    base_df = action_items_to_dataframe(result.action_items)

    st.markdown("#### Meeting Summary")
    st.info(result.meeting_summary)

    st.markdown("#### Action Items (Review & Edit)")
    st.caption("Edit any cell directly, update Priority or Status from the dropdowns, or add/remove rows.")

    edited_df: pd.DataFrame = st.data_editor(
        base_df,
        key=f"action_items_editor_{st.session_state['table_version']}",
        width="stretch",
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "action_item": st.column_config.TextColumn(
                "Action Item",
                width="large",
                required=True,
                help="Task or deliverable stated in the transcript.",
            ),
            "owner": st.column_config.TextColumn(
                "Owner",
                width="medium",
                default="Not specified",
            ),
            "deadline": st.column_config.TextColumn(
                "Deadline",
                width="medium",
                default="Not specified",
            ),
            "priority": st.column_config.SelectboxColumn(
                "Priority",
                options=PRIORITY_OPTIONS,
                default="Not specified",
                required=True,
            ),
            "status": st.column_config.SelectboxColumn(
                "Status",
                options=STATUS_OPTIONS,
                default="Not specified",
                required=True,
            ),
        },
    )

    # Sync any table edits immediately into the exportable result.
    updated_result = apply_table_edits(result, edited_df)

    # KPI metric strip reflecting live edited action-item count.
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Action Items", len(updated_result.action_items))
    m2.metric("Blockers", len(updated_result.blockers))
    m3.metric("Key Decisions", len(updated_result.key_decisions))
    m4.metric("Follow-Ups", len(updated_result.follow_ups))

    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        _render_list_card(
            "🚧 Blockers",
            updated_result.blockers,
            "No blockers mentioned in the transcript.",
        )
    with c2:
        _render_list_card(
            "✅ Key Decisions",
            updated_result.key_decisions,
            "No key decisions mentioned in the transcript.",
        )
    with c3:
        _render_list_card(
            "🔁 Follow-Ups",
            updated_result.follow_ups,
            "No follow-ups mentioned in the transcript.",
        )

    st.write("")
    st.markdown("#### Export Results")
    dl_col1, dl_col2, _ = st.columns([1, 1, 2])
    with dl_col1:
        st.download_button(
            label="⬇️ Download JSON",
            data=to_json_bytes(updated_result),
            file_name=build_export_filename(updated_result.meeting_title, updated_result.meeting_date, "json"),
            mime="application/json",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="⬇️ Download CSV",
            data=to_csv_bytes(updated_result),
            file_name=build_export_filename(updated_result.meeting_title, updated_result.meeting_date, "csv"),
            mime="text/csv",
            width="stretch",
        )

    with st.expander("Preview Validated JSON Output"):
        st.json(updated_result.model_dump())


def main() -> None:
    """Main Streamlit entry point."""
    _inject_saas_styles()
    _init_session_state()

    selected_provider = _render_sidebar()

    st.markdown('<span class="hero-badge">PRODUCTOPS AI • WORKSPACE</span>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">AI Meeting Action-Item Extractor</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Turn raw meeting transcripts into structured, reviewable action items, '
        "blockers, decisions, and follow-ups.</p>",
        unsafe_allow_html=True,
    )

    col_title, col_date = st.columns([2, 1])
    with col_title:
        st.text_input(
            "Meeting Title",
            key="meeting_title",
            placeholder="e.g., Weekly Product & Engineering Sync",
        )
    with col_date:
        st.date_input(
            "Meeting Date",
            key="meeting_date",
        )

    st.text_area(
        "Meeting Transcript",
        key="transcript",
        height=230,
        placeholder=(
            "Paste your meeting transcript here...\n"
            "Example:\n"
            "Maya (PM): I'll finalize the onboarding copy by Friday.\n"
            "Priya (Backend): We're blocked on sandbox API keys from Finance."
        ),
    )

    btn_extract, btn_sample, btn_clear, _ = st.columns([1.4, 1.5, 0.9, 2.2])
    with btn_extract:
        extract_clicked = st.button("⚡ Extract Action Items", type="primary", width="stretch")
    with btn_sample:
        st.button("📄 Load Sample Transcript", on_click=_load_sample_transcript, width="stretch")
    with btn_clear:
        st.button("🗑️ Clear", on_click=_clear_workspace, width="stretch")

    if extract_clicked:
        st.session_state["raw_error_details"] = None
        title = st.session_state["meeting_title"].strip()
        transcript = st.session_state["transcript"].strip()
        meeting_date_str = st.session_state["meeting_date"].isoformat()

        if not title:
            st.warning("Please enter a **Meeting Title** before clicking Extract.")
        elif not transcript:
            st.warning("Please paste a **Meeting Transcript** or click **Load Sample Transcript** to test.")
        elif len(transcript) < 20:
            st.warning("The transcript looks too short. Please paste a full meeting transcript.")
        else:
            config = load_llm_config(selected_provider)
            with st.spinner("Analyzing transcript and validating structured output..."):
                try:
                    result = extract_meeting_insights(
                        config=config,
                        meeting_title=title,
                        meeting_date=meeting_date_str,
                        transcript=transcript,
                    )
                    st.session_state["extraction_result"] = result
                    st.session_state["table_version"] += 1
                except ConfigurationError as exc:
                    st.error(f"Configuration error: {exc}")
                except LLMAPIError as exc:
                    st.error(f"API error: {exc}")
                except MalformedResponseError as exc:
                    st.error(f"Validation error: {exc}")
                    st.session_state["raw_error_details"] = exc.raw_response

    if st.session_state.get("raw_error_details"):
        with st.expander("Inspect malformed model output"):
            st.code(st.session_state["raw_error_details"], language="json")

    if st.session_state.get("extraction_result") is not None:
        _render_results(st.session_state["extraction_result"])


if __name__ == "__main__":
    main()
