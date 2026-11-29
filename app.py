"""ProductOps AI — Feature 1: Meeting Extractor & Feature 2: Automated Task Tracker."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from src.config import get_available_providers, load_llm_config, load_sheets_config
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
from src.models import PRIORITY_OPTIONS, STATUS_OPTIONS, MeetingExtractionResult, TrackedTask
from src.prompts import SAMPLE_MEETING
from src.sheets_client import GoogleSheetsTaskStore, SheetsAPIError, SheetsConfigurationError
from src.task_tracker import (
    apply_tracker_edits,
    build_tasks_from_extraction,
    compute_task_metrics,
    filter_tasks,
    tasks_to_csv_bytes,
    tasks_to_dataframe,
)

st.set_page_config(
    page_title="ProductOps AI | Operations Workspace",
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
                max-width: 1220px;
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
                margin-bottom: 1.25rem;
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
    """Initialize all session state keys used across both features."""
    defaults: dict[str, object] = {
        "meeting_title": "",
        "meeting_date": date.today(),
        "transcript": "",
        "extraction_result": None,
        "raw_error_details": None,
        "table_version": 0,
        "tracker_tasks": [],
        "tracker_loaded": False,
        "tracker_error": None,
        "tracker_table_version": 0,
        "tracker_save_message": None,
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
    """Reset extractor inputs and any previous extraction results."""
    st.session_state["meeting_title"] = ""
    st.session_state["meeting_date"] = date.today()
    st.session_state["transcript"] = ""
    st.session_state["extraction_result"] = None
    st.session_state["raw_error_details"] = None
    st.session_state["table_version"] += 1


def _escape_html(text: str) -> str:
    """Escape HTML special characters before embedding user/LLM text in HTML cards."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _render_sidebar() -> str | None:
    """Render sidebar with LLM connection status and Google Sheets tracker status."""
    with st.sidebar:
        st.markdown("### ⚡ ProductOps AI")
        st.caption("Meeting Intelligence & Task Ops")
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
            with st.expander("How to add your LLM key", expanded=False):
                st.markdown(
                    """
                    1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`
                       (or `.env.example` to `.env`).
                    2. Paste your `OPENAI_API_KEY` or `GEMINI_API_KEY`.
                    3. Refresh the app.
                    """
                )

        st.markdown("#### Google Sheets Tracker")
        sheets_config = load_sheets_config()
        if sheets_config:
            st.success(f"Connected: **Google Sheets** (`{sheets_config.worksheet_name}`)")
            st.link_button("🔗 Open Google Sheet", sheets_config.sheet_url, width="stretch")
        else:
            st.info("Google Sheets not configured yet.")
            with st.expander("How to connect Google Sheets", expanded=False):
                st.markdown(
                    """
                    1. Enable **Google Sheets API** in Google Cloud Console.
                    2. Create a **Service Account** and JSON key.
                    3. Share your Google Sheet with the service account email as **Editor**.
                    4. Add `GOOGLE_SHEET_ID` and `[gcp_service_account]` to `.streamlit/secrets.toml`.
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


def _save_extracted_to_sheets(result: MeetingExtractionResult) -> None:
    """Save extracted action items directly into Google Sheets without duplicates."""
    if not result.action_items:
        st.warning("There are no action items to save.")
        return

    store = GoogleSheetsTaskStore(load_sheets_config())
    try:
        with st.spinner("Checking for duplicates and saving tasks to Google Sheets..."):
            existing_tasks = store.load_tasks()
            new_tasks, skipped = build_tasks_from_extraction(result, existing_tasks)
            if new_tasks:
                store.append_tasks(new_tasks)
            all_tasks = [*existing_tasks, *new_tasks]
            st.session_state["tracker_tasks"] = all_tasks
            st.session_state["tracker_loaded"] = True
            st.session_state["tracker_error"] = None
            st.session_state["tracker_table_version"] += 1

        if new_tasks and skipped == 0:
            st.success(f"Saved **{len(new_tasks)}** task(s) to Google Sheets Task Tracker!")
        elif new_tasks and skipped > 0:
            st.success(
                f"Saved **{len(new_tasks)}** new task(s) to Google Sheets. "
                f"Skipped **{skipped}** duplicate task(s) already in the tracker."
            )
        else:
            st.info(
                f"All **{skipped}** task(s) from this meeting are already saved in the "
                "Task Tracker (0 duplicates added)."
            )
    except (SheetsConfigurationError, SheetsAPIError) as exc:
        st.error(f"Google Sheets error: {exc}")


def _render_extractor_results(result: MeetingExtractionResult) -> None:
    """Render KPI metrics, summary, editable table, insights, exports, and tracker sync."""
    st.divider()
    st.subheader(f"Extracted Insights — {result.meeting_title}")
    st.caption(f"Meeting Date: {result.meeting_date}")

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

    updated_result = apply_table_edits(result, edited_df)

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
    st.markdown("#### Export & Save to Task Tracker")
    dl_col1, dl_col2, dl_col3, _ = st.columns([1, 1, 1.5, 1.2])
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
    with dl_col3:
        save_to_tracker = st.button(
            "💾 Save to Task Tracker",
            key="save_extracted_to_tracker_btn",
            type="secondary",
            width="stretch",
        )

    if save_to_tracker:
        _save_extracted_to_sheets(updated_result)

    with st.expander("Preview Validated JSON Output"):
        st.json(updated_result.model_dump())


def _render_extractor_tab(selected_provider: str | None) -> None:
    """Render Feature 1: AI Meeting Action-Item Extractor."""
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
        _render_extractor_results(st.session_state["extraction_result"])


def _sync_tracker_from_sheets() -> None:
    """Load all tracked tasks from Google Sheets into session state."""
    store = GoogleSheetsTaskStore(load_sheets_config())
    try:
        tasks = store.load_tasks()
        st.session_state["tracker_tasks"] = tasks
        st.session_state["tracker_loaded"] = True
        st.session_state["tracker_error"] = None
        st.session_state["tracker_table_version"] += 1
    except (SheetsConfigurationError, SheetsAPIError) as exc:
        st.session_state["tracker_error"] = str(exc)
        st.session_state["tracker_loaded"] = True


def _render_tracker_tab() -> None:
    """Render Feature 2: Automated Task Tracker backed by Google Sheets."""
    sheets_config = load_sheets_config()

    header_col, sync_col, link_col = st.columns([2.6, 1.1, 1.1])
    with header_col:
        st.subheader("Automated Task Tracker")
        st.caption(
            "Persistent task board synced with Google Sheets. Filter tasks, edit owner, "
            "deadline, priority, or status, and monitor overdue items."
        )
    with sync_col:
        st.write("")
        if st.button("🔄 Refresh from Sheets", key="refresh_sheets_btn", width="stretch"):
            with st.spinner("Syncing tasks from Google Sheets..."):
                _sync_tracker_from_sheets()
    with link_col:
        st.write("")
        if sheets_config is not None:
            st.link_button("🔗 Open Google Sheet", sheets_config.sheet_url, width="stretch")

    if sheets_config is None:
        st.warning("Google Sheets credentials are not configured yet.")
        with st.expander("Setup Guide: Connect Google Sheets in 4 Steps", expanded=True):
            st.markdown(
                """
                1. Open [Google Cloud Console](https://console.cloud.google.com/), create or select a project, and enable the **Google Sheets API**.
                2. Create a **Service Account** → go to **Keys** → **Add Key → Create new key (JSON)** and download the JSON file.
                3. Create a blank **Google Sheet**, copy its URL or Spreadsheet ID, and click **Share** to invite the service account's `client_email` as **Editor**.
                4. Open `.streamlit/secrets.toml` and add `GOOGLE_SHEET_ID` and `[gcp_service_account]` (see `.streamlit/secrets.toml.example` for the exact format), then click **🔄 Refresh from Sheets**.
                """
            )
        return

    if not st.session_state["tracker_loaded"]:
        with st.spinner("Loading tasks from Google Sheets..."):
            _sync_tracker_from_sheets()

    if st.session_state.get("tracker_error"):
        st.error(f"Google Sheets error: {st.session_state['tracker_error']}")
        return

    if st.session_state.get("tracker_save_message"):
        st.success(st.session_state["tracker_save_message"])
        st.session_state["tracker_save_message"] = None

    all_tasks: list[TrackedTask] = st.session_state.get("tracker_tasks", [])
    today = date.today()
    metrics = compute_task_metrics(all_tasks, reference_date=today)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Tasks", metrics["total"])
    m2.metric("Completed", metrics["completed"])
    m3.metric("Pending", metrics["pending"])
    m4.metric("Blocked", metrics["blocked"])
    m5.metric("Overdue", metrics["overdue"])

    if metrics["overdue"] > 0:
        st.warning(
            f"⚠️ **{metrics['overdue']}** task(s) are overdue as of **{today.isoformat()}** "
            "(excluding completed tasks). Use YYYY-MM-DD deadlines to track due dates accurately."
        )

    if not all_tasks:
        st.info(
            "Your Google Sheets Task Tracker is empty. Extract action items in the "
            "**📝 Meeting Action-Item Extractor** tab and click **💾 Save to Task Tracker**."
        )
        return

    st.markdown("#### Filter Tasks")
    owner_options = sorted({t.owner for t in all_tasks})
    status_options = sorted({t.status for t in all_tasks})
    priority_options = sorted({t.priority for t in all_tasks})

    f1, f2, f3, f4 = st.columns([1.3, 1.1, 1.1, 0.9])
    with f1:
        selected_owners = st.multiselect("Owner", options=owner_options, key="tracker_filter_owner")
    with f2:
        selected_statuses = st.multiselect("Status", options=status_options, key="tracker_filter_status")
    with f3:
        selected_priorities = st.multiselect("Priority", options=priority_options, key="tracker_filter_priority")
    with f4:
        st.write("")
        st.write("")
        overdue_only = st.checkbox("Overdue only", key="tracker_filter_overdue")

    filtered_tasks = filter_tasks(
        all_tasks,
        owners=selected_owners,
        statuses=selected_statuses,
        priorities=selected_priorities,
        overdue_only=overdue_only,
        reference_date=today,
    )

    if not filtered_tasks:
        st.info("No tasks match the selected filters. Adjust or clear filters above to view tasks.")
        return

    st.markdown("#### Task Board (Edit Owner, Deadline, Priority, or Status)")
    st.caption(
        "Tip: Enter deadlines in `YYYY-MM-DD` format (e.g., `2026-12-03`) for automatic overdue detection."
    )

    filtered_df = tasks_to_dataframe(filtered_tasks, reference_date=today)
    edited_df: pd.DataFrame = st.data_editor(
        filtered_df,
        key=f"tracker_editor_{st.session_state['tracker_table_version']}",
        width="stretch",
        hide_index=True,
        num_rows="fixed",
        disabled=["task_id", "meeting_title", "task_description", "blocker", "created_date", "overdue"],
        column_config={
            "task_id": st.column_config.TextColumn("Task ID", width="small"),
            "meeting_title": st.column_config.TextColumn("Meeting Title", width="medium"),
            "task_description": st.column_config.TextColumn("Task Description", width="large"),
            "owner": st.column_config.TextColumn("Owner", width="small"),
            "deadline": st.column_config.TextColumn(
                "Deadline",
                width="small",
                help="Use YYYY-MM-DD (e.g., 2026-12-03) for automatic overdue tracking.",
            ),
            "priority": st.column_config.SelectboxColumn(
                "Priority",
                options=PRIORITY_OPTIONS,
                required=True,
            ),
            "status": st.column_config.SelectboxColumn(
                "Status",
                options=STATUS_OPTIONS,
                required=True,
            ),
            "blocker": st.column_config.TextColumn("Blocker", width="medium"),
            "created_date": st.column_config.TextColumn("Created Date", width="small"),
            "overdue": st.column_config.TextColumn("Schedule Status", width="small"),
        },
    )

    updated_all_tasks, changed_count = apply_tracker_edits(all_tasks, edited_df)
    updated_filtered_tasks = filter_tasks(
        updated_all_tasks,
        owners=selected_owners,
        statuses=selected_statuses,
        priorities=selected_priorities,
        overdue_only=overdue_only,
        reference_date=today,
    )

    st.write("")
    action_col1, action_col2, _ = st.columns([1.4, 1.2, 2.4])
    with action_col1:
        save_edits_clicked = st.button(
            "💾 Save Changes to Google Sheets",
            key="save_tracker_edits_btn",
            type="primary",
            width="stretch",
        )
    with action_col2:
        st.download_button(
            label="⬇️ Export Tasks (CSV)",
            data=tasks_to_csv_bytes(updated_filtered_tasks, reference_date=today),
            file_name=f"productops-tasks-{today.isoformat()}.csv",
            mime="text/csv",
            width="stretch",
        )

    if save_edits_clicked:
        if changed_count == 0:
            st.info("No edits detected. Edit Owner, Deadline, Priority, or Status in the table first.")
        else:
            store = GoogleSheetsTaskStore(sheets_config)
            try:
                with st.spinner("Saving updated tasks to Google Sheets..."):
                    store.save_all_tasks(updated_all_tasks)
                st.session_state["tracker_tasks"] = updated_all_tasks
                st.session_state["tracker_table_version"] += 1
                st.session_state["tracker_save_message"] = (
                    f"Saved **{changed_count}** updated task(s) to Google Sheets!"
                )
                st.rerun()
            except (SheetsConfigurationError, SheetsAPIError) as exc:
                st.error(f"Google Sheets error: {exc}")


def main() -> None:
    """Main Streamlit entry point."""
    _inject_saas_styles()
    _init_session_state()

    selected_provider = _render_sidebar()

    st.markdown('<span class="hero-badge">PRODUCTOPS AI • WORKSPACE</span>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">ProductOps AI</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Extract structured action items from meeting transcripts and '
        "track execution in Google Sheets.</p>",
        unsafe_allow_html=True,
    )

    tab_extractor, tab_tracker = st.tabs(
        ["📝 Meeting Action-Item Extractor", "📋 Automated Task Tracker"]
    )
    with tab_extractor:
        _render_extractor_tab(selected_provider)
    with tab_tracker:
        _render_tracker_tab()


if __name__ == "__main__":
    main()
