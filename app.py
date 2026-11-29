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
    answer_status_question,
    extract_meeting_insights,
    generate_sprint_health_report,
)
from src.models import (
    NOT_SPECIFIED,
    PRIORITY_OPTIONS,
    SCOPE_OPTIONS,
    SPILLOVER_OPTIONS,
    STATUS_OPTIONS,
    MeetingExtractionResult,
    MeetingRecord,
    SprintHealthReportAI,
    TrackedTask,
)
from src.prompts import SAMPLE_MEETING
from src.sheets_client import GoogleSheetsTaskStore, SheetsAPIError, SheetsConfigurationError
from src.sprint_report import (
    analyze_sprint,
    build_scope_completion_chart,
    build_status_chart,
    build_workload_chart,
    get_sample_sprint_tasks,
    list_available_sprints,
    sprint_report_to_csv_bytes,
    sprint_report_to_pdf_bytes,
)
from src.status_assistant import (
    SUGGESTED_QUESTIONS,
    StatusAssistantResult,
    get_sample_meeting_records,
    retrieve_and_compute_context,
)
from src.task_tracker import (
    apply_tracker_edits,
    build_tasks_from_extraction,
    bulk_assign_sprint,
    compute_task_metrics,
    filter_tasks,
    merge_sprint_metadata_for_duplicates,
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
        "sprint_use_sample": False,
        "sprint_ai_reports": {},
        "sprint_ai_raw_error": None,
        "meeting_records": [],
        "meetings_loaded": False,
        "assistant_messages": [],
        "assistant_use_sample": False,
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


def _upsert_session_meeting_record(
    result: MeetingExtractionResult,
    saved_record: MeetingRecord | None = None,
) -> None:
    """Store or update an extracted meeting summary in session state."""
    records: list[MeetingRecord] = list(st.session_state.get("meeting_records", []))
    target_key = (result.meeting_title.strip().lower(), result.meeting_date.strip())

    record = saved_record or MeetingRecord(
        meeting_id=f"SES-{len(records) + 1:04d}",
        meeting_title=result.meeting_title.strip(),
        meeting_date=result.meeting_date.strip(),
        meeting_summary=result.meeting_summary,
        key_decisions=result.key_decisions,
        follow_ups=result.follow_ups,
        blockers=result.blockers,
        action_item_count=len(result.action_items),
    )

    replaced = False
    for idx, existing in enumerate(records):
        if (existing.meeting_title.strip().lower(), existing.meeting_date.strip()) == target_key:
            records[idx] = record
            replaced = True
            break
    if not replaced:
        records.append(record)
    st.session_state["meeting_records"] = records


def _save_extracted_to_sheets(
    result: MeetingExtractionResult,
    sprint_id: str = NOT_SPECIFIED,
    sprint_name: str = NOT_SPECIFIED,
    sprint_scope: str = NOT_SPECIFIED,
) -> None:
    """Save extracted action items directly into Google Sheets without duplicates."""
    if not result.action_items:
        st.warning("There are no action items to save.")
        return

    store = GoogleSheetsTaskStore(load_sheets_config())
    try:
        with st.spinner("Checking for duplicates and saving tasks to Google Sheets..."):
            existing_tasks = store.load_tasks()
            updated_existing, updated_count = merge_sprint_metadata_for_duplicates(
                existing_tasks,
                result,
                sprint_id=sprint_id,
                sprint_name=sprint_name,
                sprint_scope=sprint_scope,
            )
            new_tasks, skipped = build_tasks_from_extraction(
                result,
                updated_existing,
                sprint_id=sprint_id,
                sprint_name=sprint_name,
                sprint_scope=sprint_scope,
            )
            all_tasks = [*updated_existing, *new_tasks]
            if updated_count > 0:
                store.save_all_tasks(all_tasks)
            elif new_tasks:
                store.append_tasks(new_tasks)

            saved_meeting = store.save_meeting(result)
            _upsert_session_meeting_record(result, saved_record=saved_meeting)
            st.session_state["meetings_loaded"] = True
            st.session_state["tracker_tasks"] = all_tasks
            st.session_state["tracker_loaded"] = True
            st.session_state["tracker_error"] = None
            st.session_state["tracker_table_version"] += 1
            st.session_state["sprint_ai_reports"] = {}

        if new_tasks and updated_count == 0 and skipped == 0:
            st.success(f"Saved **{len(new_tasks)}** task(s) to Google Sheets Task Tracker!")
        elif new_tasks or updated_count > 0:
            parts: list[str] = []
            if new_tasks:
                parts.append(f"saved **{len(new_tasks)}** new task(s)")
            if updated_count > 0:
                parts.append(f"updated Sprint metadata on **{updated_count}** existing task(s)")
            unchanged_dups = max(skipped - updated_count, 0)
            if unchanged_dups > 0:
                parts.append(f"skipped **{unchanged_dups}** unchanged duplicate(s)")
            st.success("Google Sheets synced: " + ", ".join(parts) + ".")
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
    with st.expander("Optional: Assign Sprint metadata when saving to Task Tracker", expanded=False):
        sp_col1, sp_col2, sp_col3 = st.columns(3)
        with sp_col1:
            save_sprint_id = st.text_input("Sprint ID", placeholder="e.g., SPR-12", key="extract_save_sprint_id")
        with sp_col2:
            save_sprint_name = st.text_input(
                "Sprint Name", placeholder="e.g., Sprint 12 - Onboarding", key="extract_save_sprint_name"
            )
        with sp_col3:
            save_sprint_scope = st.selectbox(
                "Sprint Scope",
                options=SCOPE_OPTIONS,
                index=2,
                key="extract_save_sprint_scope",
                help="Mark 'Added Mid-Sprint' if these tasks were added after sprint kickoff.",
            )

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
        _save_extracted_to_sheets(
            updated_result,
            sprint_id=save_sprint_id or NOT_SPECIFIED,
            sprint_name=save_sprint_name or NOT_SPECIFIED,
            sprint_scope=save_sprint_scope,
        )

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
                    _upsert_session_meeting_record(result)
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
    """Load all tracked tasks and meeting records from Google Sheets into session state."""
    store = GoogleSheetsTaskStore(load_sheets_config())
    try:
        tasks = store.load_tasks()
        st.session_state["tracker_tasks"] = tasks
        st.session_state["tracker_loaded"] = True
        st.session_state["tracker_error"] = None
        st.session_state["tracker_table_version"] += 1
        try:
            meetings = store.load_meetings()
            st.session_state["meeting_records"] = meetings
            st.session_state["meetings_loaded"] = True
        except (SheetsConfigurationError, SheetsAPIError):
            # Keep session meeting records if the Meetings tab cannot be synced yet.
            pass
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

    unassigned_tasks_count = sum(1 for t in all_tasks if t.sprint_id == NOT_SPECIFIED)
    if unassigned_tasks_count > 0:
        with st.expander(
            f"⚡ Quick Action: Assign a Sprint to {unassigned_tasks_count} unassigned task(s) at once",
            expanded=False,
        ):
            b1, b2, b3, b4 = st.columns([1, 1.3, 1, 1])
            with b1:
                bulk_sid = st.text_input("Sprint ID", placeholder="e.g., SPR-11", key="bulk_sprint_id")
            with b2:
                bulk_sname = st.text_input(
                    "Sprint Name", placeholder="e.g., Sprint-11 Onboarding", key="bulk_sprint_name"
                )
            with b3:
                bulk_scope = st.selectbox("Sprint Scope", options=SCOPE_OPTIONS[:2], key="bulk_sprint_scope")
            with b4:
                st.write("")
                st.write("")
                if st.button("Apply & Save", key="bulk_assign_sprint_btn", width="stretch"):
                    if not bulk_sid.strip():
                        st.warning("Enter a Sprint ID first.")
                    else:
                        bulk_updated, bulk_changed = bulk_assign_sprint(
                            all_tasks,
                            sprint_id=bulk_sid,
                            sprint_name=bulk_sname or NOT_SPECIFIED,
                            sprint_scope=bulk_scope,
                            only_unassigned=True,
                        )
                        if bulk_changed > 0:
                            store = GoogleSheetsTaskStore(sheets_config)
                            try:
                                with st.spinner("Updating unassigned tasks in Google Sheets..."):
                                    store.save_all_tasks(bulk_updated)
                                st.session_state["tracker_tasks"] = bulk_updated
                                st.session_state["tracker_table_version"] += 1
                                st.session_state["sprint_ai_reports"] = {}
                                st.session_state["tracker_save_message"] = (
                                    f"Assigned **{bulk_changed}** unassigned task(s) to **{bulk_sid.strip()}**!"
                                )
                                st.rerun()
                            except (SheetsConfigurationError, SheetsAPIError) as exc:
                                st.error(f"Google Sheets error: {exc}")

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

    st.markdown("#### Task Board (Edit Owner, Deadline, Priority, Status & Sprint Fields)")
    st.caption(
        "Tip: Enter dates in `YYYY-MM-DD` format (e.g., `2026-12-03`) and assign `Sprint ID` / `Story Points` "
        "to include tasks in the **📊 Sprint Health Report**."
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
            "sprint_id": st.column_config.TextColumn("Sprint ID", width="small", default=NOT_SPECIFIED),
            "sprint_name": st.column_config.TextColumn("Sprint Name", width="medium", default=NOT_SPECIFIED),
            "story_points": st.column_config.NumberColumn("Story Pts", min_value=0, step=1, format="%d"),
            "completion_date": st.column_config.TextColumn(
                "Completion Date",
                width="small",
                help="Use YYYY-MM-DD. Auto-filled when status changes to Done.",
            ),
            "sprint_scope": st.column_config.SelectboxColumn(
                "Sprint Scope",
                options=SCOPE_OPTIONS,
                required=True,
            ),
            "spillover": st.column_config.SelectboxColumn(
                "Spillover",
                options=SPILLOVER_OPTIONS,
                required=True,
            ),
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


def _render_sprint_report_tab(selected_provider: str | None) -> None:
    """Render Feature 3: AI-Powered Sprint Health Report Generator."""
    today = date.today()
    sheets_config = load_sheets_config()

    head_col, sample_btn_col, live_btn_col = st.columns([2.6, 1.2, 1.2])
    with head_col:
        st.subheader("AI-Powered Sprint Health Report")
        st.caption(
            "Analyze actual sprint delivery, scope changes, spillover, story-point velocity, "
            "team workload, and generate a grounded AI health summary."
        )
    with sample_btn_col:
        st.write("")
        if st.button("🧪 Use Sample Sprint Data", key="sprint_load_sample_btn", width="stretch"):
            st.session_state["sprint_use_sample"] = True
            st.session_state["sprint_ai_raw_error"] = None
    with live_btn_col:
        st.write("")
        if st.button("🔄 Use Live Sheets Data", key="sprint_use_live_btn", width="stretch"):
            st.session_state["sprint_use_sample"] = False
            st.session_state["sprint_ai_raw_error"] = None
            if sheets_config is not None:
                with st.spinner("Syncing tasks from Google Sheets..."):
                    _sync_tracker_from_sheets()

    using_sample = bool(st.session_state.get("sprint_use_sample"))
    if using_sample:
        source_tasks = get_sample_sprint_tasks(reference_date=today)
        data_source_label = "Sample Sprint Dataset (Preview)"
        source_key = "sample"
        st.info(
            "Viewing the **Sample Sprint Dataset** (`SPR-12` and `SPR-13`) for testing. "
            "These sample tasks are not saved to your Google Sheet."
        )
    else:
        if sheets_config is not None and not st.session_state["tracker_loaded"]:
            with st.spinner("Loading sprint tasks from Google Sheets..."):
                _sync_tracker_from_sheets()

        if st.session_state.get("tracker_error"):
            st.error(f"Google Sheets error: {st.session_state['tracker_error']}")
            st.caption("Tip: Click **🧪 Use Sample Sprint Data** above to test Sprint Health Reports right away.")
            return

        source_tasks = list(st.session_state.get("tracker_tasks", []))
        data_source_label = "Live Google Sheets"
        source_key = "live"

        if sheets_config is None and not source_tasks:
            st.warning(
                "Google Sheets is not connected yet, and no live tasks are loaded. "
                "Click **🧪 Use Sample Sprint Data** above to test Feature 3 with sample sprints."
            )
            return

    sprints = list_available_sprints(source_tasks)
    unassigned_count = sum(1 for t in source_tasks if not t.sprint_id or t.sprint_id == NOT_SPECIFIED)

    if not sprints:
        st.info(
            "No sprints found in your current task list yet. Assign a **Sprint ID** (e.g., `SPR-12`) "
            "to tasks in the **📋 Automated Task Tracker** tab, or click **🧪 Use Sample Sprint Data** above."
        )
        return

    if unassigned_count > 0:
        st.caption(
            f"Note: **{unassigned_count}** task(s) without a `Sprint ID` (`Not specified`) are excluded "
            "from sprint-level analytics."
        )

    sprint_labels = [s.label for s in sprints]
    selected_idx = st.selectbox(
        "Select Sprint to Analyze",
        options=range(len(sprints)),
        format_func=lambda idx: sprint_labels[idx],
        key=f"sprint_selector_{source_key}",
    )
    selected_sprint = sprints[selected_idx]

    metrics, sprint_tasks = analyze_sprint(
        source_tasks,
        sprint_id=selected_sprint.sprint_id,
        sprint_name=selected_sprint.sprint_name,
        reference_date=today,
    )

    if metrics.total_tasks == 0:
        st.info(f"Sprint `{selected_sprint.sprint_id}` has no tasks yet.")
        return

    # --- SECTION A: ACTUAL CALCULATED METRICS ---
    st.divider()
    st.markdown("### 📊 Actual Sprint Metrics (Calculated from Task Records)")
    st.caption(f"Data Source: **{data_source_label}** • Report Date: **{metrics.report_date}**")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Tasks", metrics.total_tasks)
    c2.metric("Completed Tasks", metrics.completed_tasks)
    c3.metric("Pending Tasks", metrics.pending_tasks)
    c4.metric("Blocked Tasks", metrics.blocked_tasks)
    c5.metric("Overdue Tasks", metrics.overdue_tasks, help="Excludes completed tasks.")

    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Completion Rate", f"{metrics.completion_rate}%")
    r2.metric("Pending Rate", f"{metrics.pending_rate}%")
    r3.metric("Blocked Rate", f"{metrics.blocked_rate}%")
    r4.metric(
        "Sprint Spillover",
        f"{metrics.spillover_tasks} ({metrics.spillover_rate}%)",
        help="Tasks explicitly marked as Moved to Next Sprint.",
    )
    on_time_display = (
        f"{metrics.on_time_completion_rate}%"
        if metrics.on_time_completion_rate is not None
        else "N/A"
    )
    on_time_help = (
        f"{metrics.on_time_count} of {metrics.on_time_evaluable_count} completed task(s) with both "
        "a calendar deadline and completion date finished on or before deadline."
        if metrics.on_time_evaluable_count > 0
        else "No completed tasks have both a calendar deadline and completion date."
    )
    r5.metric("On-Time Completion", on_time_display, help=on_time_help)

    st.write("")
    scope_col, velocity_col = st.columns(2)
    with scope_col:
        planned_rate_txt = (
            f"{metrics.planned_completion_rate}% ({metrics.planned_completed_tasks}/{metrics.planned_tasks})"
            if metrics.planned_completion_rate is not None
            else "N/A"
        )
        creep_txt = f"{metrics.scope_creep_rate}%" if metrics.scope_creep_rate is not None else "N/A"
        st.markdown(
            f"""
            <div class="saas-card">
                <h4>🎯 Sprint Scope Integrity (Planned vs Added)</h4>
                <ul style="margin:0; padding-left:1.2rem; color:#334155;">
                    <li><strong>Originally Planned Tasks:</strong> {metrics.planned_tasks} (Completed: {planned_rate_txt})</li>
                    <li><strong>Added Mid-Sprint Tasks:</strong> {metrics.added_mid_sprint_tasks} (Completed: {metrics.added_completed_tasks})</li>
                    <li><strong>Mid-Sprint Scope Change:</strong> {creep_txt}</li>
                    <li><strong>Unspecified Scope Tasks:</strong> {metrics.unspecified_scope_tasks}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with velocity_col:
        if metrics.has_story_points:
            sp_body = (
                f"<li><strong>Completed Velocity:</strong> {metrics.completed_story_points} / "
                f"{metrics.total_story_points} pts ({metrics.story_point_completion_rate}%)</li>"
                f"<li><strong>Planned vs Added Story Points:</strong> {metrics.planned_story_points} planned / "
                f"{metrics.added_story_points} added mid-sprint</li>"
                f"<li><strong>Tasks Missing Story Points:</strong> {metrics.story_points_missing_count}</li>"
            )
        else:
            sp_body = (
                "<li><strong>Story Points & Velocity:</strong> <em>Not available</em> — no story points "
                "have been assigned to tasks in this sprint.</li>"
                f"<li><strong>Tasks Missing Story Points:</strong> {metrics.story_points_missing_count} of {metrics.total_tasks}</li>"
            )
        st.markdown(
            f"""
            <div class="saas-card">
                <h4>⚡ Story Points & Velocity</h4>
                <ul style="margin:0; padding-left:1.2rem; color:#334155;">
                    {sp_body}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- SECTION B: CHARTS ---
    st.write("")
    st.markdown("#### Sprint Analytics Charts")
    ch1, ch2 = st.columns(2)
    with ch1:
        st.altair_chart(build_status_chart(metrics), width="stretch")
    with ch2:
        st.altair_chart(build_scope_completion_chart(metrics), width="stretch")

    st.altair_chart(build_workload_chart(metrics.workload_rows), width="stretch")

    with st.expander("View Team-Member Workload & Sprint Task Table"):
        workload_df = pd.DataFrame(metrics.workload_rows)
        st.dataframe(workload_df, width="stretch", hide_index=True)
        st.dataframe(tasks_to_dataframe(sprint_tasks, reference_date=today), width="stretch", hide_index=True)

    # --- SECTION C: AI-POWERED SPRINT HEALTH SUMMARY ---
    st.divider()
    st.markdown("### 🤖 AI-Powered Sprint Health Summary & Recommendations")
    st.caption(
        "AI-generated narrative grounded strictly in the actual calculated metrics and task records above."
    )

    report_cache_key = f"{source_key}:{selected_sprint.sprint_id}"
    ai_reports_cache: dict[str, SprintHealthReportAI] = st.session_state["sprint_ai_reports"]

    gen_col, _ = st.columns([1.6, 3.4])
    with gen_col:
        gen_clicked = st.button(
            "⚡ Generate AI Sprint Summary",
            key="generate_sprint_ai_btn",
            type="primary",
            width="stretch",
        )

    if gen_clicked:
        st.session_state["sprint_ai_raw_error"] = None
        llm_config = load_llm_config(selected_provider)
        with st.spinner("Generating grounded AI sprint health report..."):
            try:
                ai_report = generate_sprint_health_report(
                    config=llm_config,
                    metrics_payload=metrics.to_prompt_dict(),
                    sprint_tasks=sprint_tasks,
                )
                ai_reports_cache[report_cache_key] = ai_report
            except ConfigurationError as exc:
                st.error(f"Configuration error: {exc}")
            except LLMAPIError as exc:
                st.error(f"API error: {exc}")
            except MalformedResponseError as exc:
                st.error(f"Validation error: {exc}")
                st.session_state["sprint_ai_raw_error"] = exc.raw_response

    if st.session_state.get("sprint_ai_raw_error"):
        with st.expander("Inspect malformed AI sprint output"):
            st.code(st.session_state["sprint_ai_raw_error"], language="json")

    current_ai_report = ai_reports_cache.get(report_cache_key)
    if current_ai_report is not None:
        st.markdown("#### Overall Performance (AI-Generated)")
        st.info(current_ai_report.overall_performance)

        row_a1, row_a2 = st.columns(2)
        with row_a1:
            _render_list_card(
                "🔍 Key Observations",
                current_ai_report.key_observations,
                "No observations returned.",
            )
        with row_a2:
            _render_list_card(
                "🎯 Recommended Next Actions",
                current_ai_report.recommended_next_actions,
                "No recommended actions returned.",
            )

        st.write("")
        row_b1, row_b2 = st.columns(2)
        with row_b1:
            _render_list_card(
                "⚠️ Risks",
                current_ai_report.risks,
                "No sprint risks identified from current records.",
            )
        with row_b2:
            _render_list_card(
                "🚧 Blockers",
                current_ai_report.blockers,
                "No active blockers reported in sprint tasks.",
            )

    # --- SECTION D: EXPORT ---
    st.divider()
    st.markdown("#### Export Sprint Report")
    exp_col1, exp_col2, _ = st.columns([1.2, 1.2, 2.6])
    safe_sprint_slug = selected_sprint.sprint_id.lower().replace(" ", "-")
    with exp_col1:
        st.download_button(
            label="⬇️ Download Sprint Report (PDF)",
            data=sprint_report_to_pdf_bytes(
                metrics,
                sprint_tasks,
                ai_report=current_ai_report,
                data_source_label=data_source_label,
                reference_date=today,
            ),
            file_name=f"productops-{safe_sprint_slug}-health-report-{today.isoformat()}.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with exp_col2:
        st.download_button(
            label="⬇️ Download Sprint Report (CSV)",
            data=sprint_report_to_csv_bytes(
                metrics,
                sprint_tasks,
                ai_report=current_ai_report,
                reference_date=today,
            ),
            file_name=f"productops-{safe_sprint_slug}-health-report-{today.isoformat()}.csv",
            mime="text/csv",
            width="stretch",
        )


def _render_supporting_evidence(msg: dict[str, object]) -> None:
    """Render structured supporting Task IDs, Owners, Deadlines, Sprints, and Meetings."""
    sources_used = msg.get("sources_used") or []
    cited_sprints = msg.get("cited_sprints") or []
    supporting_tasks: list[TrackedTask] = msg.get("supporting_tasks") or []  # type: ignore[assignment]
    supporting_meetings: list[MeetingRecord] = msg.get("supporting_meetings") or []  # type: ignore[assignment]

    meta_parts: list[str] = []
    if sources_used:
        meta_parts.append(f"**Data Sources:** {', '.join(str(s) for s in sources_used)}")
    if cited_sprints:
        meta_parts.append(f"**Sprints:** {', '.join(str(s) for s in cited_sprints)}")
    if meta_parts:
        st.caption(" • ".join(meta_parts))

    if supporting_tasks or supporting_meetings:
        with st.expander("📎 View Supporting Records", expanded=False):
            if supporting_tasks:
                st.markdown("**Referenced Tasks**")
                task_rows = [
                    {
                        "Task ID": t.task_id,
                        "Task Description": t.task_description,
                        "Owner": t.owner,
                        "Deadline": t.deadline,
                        "Status": t.status,
                        "Priority": t.priority,
                        "Sprint": f"{t.sprint_id} ({t.sprint_name})" if t.sprint_id != NOT_SPECIFIED else NOT_SPECIFIED,
                        "Meeting Title": t.meeting_title,
                    }
                    for t in supporting_tasks
                ]
                st.dataframe(pd.DataFrame(task_rows), width="stretch", hide_index=True)

            if supporting_meetings:
                st.markdown("**Referenced Meetings**")
                for mtg in supporting_meetings:
                    st.markdown(
                        f"- **{mtg.meeting_title}** (`{mtg.meeting_date}`, ID: `{mtg.meeting_id}`): "
                        f"{mtg.meeting_summary}"
                    )


def _handle_assistant_question(
    *,
    question: str,
    selected_provider: str | None,
    tasks: list[TrackedTask],
    meetings: list[MeetingRecord],
    today: date,
) -> None:
    """Run retrieval + Python calculations + LLM generation and append to chat history."""
    cleaned_q = question.strip()
    if not cleaned_q:
        return

    chat_history: list[dict[str, object]] = st.session_state["assistant_messages"]
    recent_turns = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in chat_history[-6:]
    ]
    chat_history.append({"role": "user", "content": cleaned_q})

    retrieved = retrieve_and_compute_context(
        question=cleaned_q,
        tasks=tasks,
        meetings=meetings,
        reference_date=today,
    )
    llm_config = load_llm_config(selected_provider)

    try:
        result: StatusAssistantResult = answer_status_question(
            config=llm_config,
            retrieved=retrieved,
            recent_history=recent_turns,
        )
        chat_history.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources_used": result.sources_used,
                "cited_sprints": result.cited_sprints,
                "supporting_tasks": result.supporting_tasks,
                "supporting_meetings": result.supporting_meetings,
                "information_found": result.information_found,
            }
        )
    except (ConfigurationError, LLMAPIError, MalformedResponseError) as exc:
        chat_history.append(
            {
                "role": "assistant",
                "content": f"⚠️ Unable to generate AI response: {exc}",
                "sources_used": retrieved.sources_selected,
                "cited_sprints": [],
                "supporting_tasks": retrieved.matched_tasks[:5],
                "supporting_meetings": retrieved.matched_meetings[:3],
                "information_found": False,
            }
        )


def _render_status_assistant_tab(selected_provider: str | None) -> None:
    """Render Feature 4: AI Product Status Assistant conversational interface."""
    today = date.today()
    sheets_config = load_sheets_config()

    h_col, sample_col, live_col, clear_col = st.columns([2.2, 1.1, 1.1, 0.8])
    with h_col:
        st.subheader("AI Product Status Assistant")
        st.caption(
            "Ask questions about tasks, deadlines, owners, blockers, meetings, and sprint performance. "
            "All numbers are calculated in Python from your actual records."
        )
    with sample_col:
        st.write("")
        if st.button("🧪 Use Sample Data", key="assistant_use_sample_btn", width="stretch"):
            st.session_state["assistant_use_sample"] = True
    with live_col:
        st.write("")
        if st.button("🔄 Use Live Data", key="assistant_use_live_btn", width="stretch"):
            st.session_state["assistant_use_sample"] = False
            if sheets_config is not None:
                with st.spinner("Syncing live tasks and meetings..."):
                    _sync_tracker_from_sheets()
    with clear_col:
        st.write("")
        if st.button("🗑️ Clear Chat", key="assistant_clear_chat_btn", width="stretch"):
            st.session_state["assistant_messages"] = []

    using_sample = bool(st.session_state.get("assistant_use_sample"))
    if using_sample:
        active_tasks = get_sample_sprint_tasks(reference_date=today)
        active_meetings = get_sample_meeting_records(reference_date=today)
        source_badge = "Sample Dataset (`SPR-12`, `SPR-13`, and 4 sample meetings)"
    else:
        if sheets_config is not None and not st.session_state["tracker_loaded"]:
            with st.spinner("Loading live tasks and meetings from Google Sheets..."):
                _sync_tracker_from_sheets()

        active_tasks = list(st.session_state.get("tracker_tasks", []))
        active_meetings = list(st.session_state.get("meeting_records", []))
        source_badge = "Live Google Sheets & Session Records"

        if st.session_state.get("tracker_error"):
            st.error(f"Google Sheets error: {st.session_state['tracker_error']}")
            st.caption("Tip: Click **🧪 Use Sample Data** above to test the assistant right away.")

    sprints_count = len(list_available_sprints(active_tasks))
    st.info(
        f"**Active Data Source:** {source_badge} • "
        f"**{len(active_tasks)}** task(s) • **{sprints_count}** sprint(s) • **{len(active_meetings)}** meeting record(s)"
    )

    if not active_tasks and not active_meetings:
        st.warning(
            "No task or meeting records are loaded yet. Extract a meeting, connect Google Sheets, "
            "or click **🧪 Use Sample Data** above."
        )

    with st.expander("💡 Suggested Questions for First-Time Users", expanded=len(st.session_state["assistant_messages"]) == 0):
        q_cols = st.columns(2)
        for idx, suggestion in enumerate(SUGGESTED_QUESTIONS):
            with q_cols[idx % 2]:
                if st.button(suggestion, key=f"suggested_q_{idx}", width="stretch"):
                    with st.spinner("Retrieving records and calculating answer..."):
                        _handle_assistant_question(
                            question=suggestion,
                            selected_provider=selected_provider,
                            tasks=active_tasks,
                            meetings=active_meetings,
                            today=today,
                        )
                    st.rerun()

    # Render session chat history
    for msg in st.session_state["assistant_messages"]:
        role = str(msg["role"])
        with st.chat_message(role):
            st.markdown(str(msg["content"]))
            if role == "assistant":
                _render_supporting_evidence(msg)

    # Chat input form kept scoped neatly inside this tab
    with st.form("status_assistant_input_form", clear_on_submit=True):
        in_col, send_col = st.columns([5, 1])
        with in_col:
            user_question = st.text_input(
                "Ask a product status question",
                placeholder="e.g., Which tasks are overdue, what blocked Priya, or what was decided in Sprint 12?",
                label_visibility="collapsed",
                key="assistant_question_input",
            )
        with send_col:
            send_clicked = st.form_submit_button("Ask ⚡", type="primary", width="stretch")

    if send_clicked:
        if not user_question.strip():
            st.warning("Please enter a question or click one of the suggested questions above.")
        else:
            with st.spinner("Retrieving records and calculating answer..."):
                _handle_assistant_question(
                    question=user_question,
                    selected_provider=selected_provider,
                    tasks=active_tasks,
                    meetings=active_meetings,
                    today=today,
                )
            st.rerun()


def main() -> None:
    """Main Streamlit entry point."""
    _inject_saas_styles()
    _init_session_state()

    selected_provider = _render_sidebar()

    st.markdown('<span class="hero-badge">PRODUCTOPS AI • WORKSPACE</span>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">ProductOps AI</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Extract action items from meetings, track tasks in Google Sheets, '
        "generate Sprint Health Reports, and ask your AI Status Assistant.</p>",
        unsafe_allow_html=True,
    )

    tab_extractor, tab_tracker, tab_sprint, tab_assistant = st.tabs(
        [
            "📝 Meeting Action-Item Extractor",
            "📋 Automated Task Tracker",
            "📊 Sprint Health Report",
            "💬 AI Status Assistant",
        ]
    )
    with tab_extractor:
        _render_extractor_tab(selected_provider)
    with tab_tracker:
        _render_tracker_tab()
    with tab_sprint:
        _render_sprint_report_tab(selected_provider)
    with tab_assistant:
        _render_status_assistant_tab(selected_provider)


if __name__ == "__main__":
    main()
