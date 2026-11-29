"""Unit tests for Feature 2: Automated Task Tracker and Google Sheets store."""

from __future__ import annotations

import csv
import io
from datetime import date
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.config import SheetsConfig, extract_sheet_id
from src.models import NOT_SPECIFIED, ActionItem, MeetingExtractionResult, TrackedTask
from src.sheets_client import (
    GoogleSheetsTaskStore,
    SheetsConfigurationError,
    _row_to_task,
    _task_to_row,
)
from src.task_tracker import (
    TRACKER_HEADERS,
    apply_tracker_edits,
    build_tasks_from_extraction,
    bulk_assign_sprint,
    compute_task_metrics,
    filter_tasks,
    is_task_overdue,
    merge_sprint_metadata_for_duplicates,
    parse_deadline_date,
    tasks_to_csv_bytes,
    tasks_to_dataframe,
)


def _sample_extraction() -> MeetingExtractionResult:
    return MeetingExtractionResult(
        meeting_title="Q4 Onboarding Sync",
        meeting_date="2026-11-29",
        meeting_summary="Reviewed onboarding tasks and Stripe sandbox blocker.",
        action_items=[
            ActionItem(
                action_item="Update Figma prototype",
                owner="Liam",
                deadline="2026-11-20",
                priority="High",
                status="Pending",
            ),
            ActionItem(
                action_item="Follow up on Stripe sandbox keys",
                owner="Priya",
                deadline="Not specified",
                priority="High",
                status="Blocked",
            ),
            ActionItem(
                action_item="Audit password reset errors",
                owner="",
                deadline="",
                priority="",
                status="",
            ),
        ],
        blockers=["Waiting on Finance for Stripe sandbox keys"],
        key_decisions=["Delay upsell modal"],
        follow_ups=["QA walkthrough"],
    )


def test_extract_sheet_id_from_url_or_raw() -> None:
    url = "https://docs.google.com/spreadsheets/d/1AbCDefGhiJkLMNOPqrsTUvwxyz12345/edit#gid=0"
    assert extract_sheet_id(url) == "1AbCDefGhiJkLMNOPqrsTUvwxyz12345"
    assert extract_sheet_id("1AbCDefGhiJkLMNOPqrsTUvwxyz12345") == "1AbCDefGhiJkLMNOPqrsTUvwxyz12345"


def test_load_sheets_config_from_service_account_file(tmp_path, monkeypatch) -> None:
    import json
    import os
    import src.config as cfg_mod

    key_file = tmp_path / "service_account.json"
    key_file.write_text(
        json.dumps(
            {
                "client_email": "bot@my-proj.iam.gserviceaccount.com",
                "private_key": "-----BEGIN PRIVATE KEY-----\nTESTKEY\n-----END PRIVATE KEY-----\n",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg_mod, "_read_setting", lambda key: os.getenv(key))
    monkeypatch.setattr(cfg_mod, "_read_service_account_info", cfg_mod._read_service_account_info)
    monkeypatch.setenv("GOOGLE_SHEET_ID", "https://docs.google.com/spreadsheets/d/sheet123/edit")
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_FILE", str(key_file))
    monkeypatch.delenv("GOOGLE_WORKSHEET_NAME", raising=False)

    # Ensure st.secrets does not shadow env vars during isolated unit tests.
    import streamlit as st

    monkeypatch.setattr(st, "secrets", {})

    cfg = cfg_mod.load_sheets_config()
    assert cfg is not None
    assert cfg.sheet_id == "sheet123"
    assert cfg.worksheet_name == "Tasks"
    assert cfg.service_account_info["client_email"] == "bot@my-proj.iam.gserviceaccount.com"


def test_build_tasks_unique_ids_and_deduplication() -> None:
    extraction = _sample_extraction()
    existing = [
        TrackedTask(
            task_id="TSK-0004",
            meeting_title="Q4 Onboarding Sync",
            task_description="Update Figma prototype",
            owner="Liam",
            deadline="2026-11-20",
            priority="High",
            status="Pending",
            blocker="None",
            created_date="2026-11-28",
        )
    ]

    new_tasks, skipped = build_tasks_from_extraction(
        extraction,
        existing_tasks=existing,
        created_date=date(2026, 11, 29),
    )

    assert skipped == 1
    assert len(new_tasks) == 2
    assert new_tasks[0].task_id == "TSK-0005"
    assert new_tasks[0].blocker == "Waiting on Finance for Stripe sandbox keys"
    assert new_tasks[1].task_id == "TSK-0006"
    assert new_tasks[1].owner == NOT_SPECIFIED
    assert new_tasks[1].deadline == NOT_SPECIFIED
    assert new_tasks[1].priority == NOT_SPECIFIED
    assert new_tasks[1].status == NOT_SPECIFIED
    assert new_tasks[1].blocker == "None"
    assert new_tasks[1].created_date == "2026-11-29"


def test_deadline_parsing_and_overdue_excludes_completed() -> None:
    today = date(2026, 11, 29)
    assert parse_deadline_date("2026-11-20", today) == date(2026, 11, 20)
    assert parse_deadline_date("Wednesday, Dec 3", today) == date(2026, 12, 3)
    assert parse_deadline_date("Friday", today) is None
    assert parse_deadline_date("Not specified", today) is None

    overdue_pending = TrackedTask(
        task_id="TSK-0001",
        meeting_title="Sync",
        task_description="Overdue pending task",
        deadline="2026-11-25",
        status="Pending",
        created_date="2026-11-20",
    )
    overdue_done = TrackedTask(
        task_id="TSK-0002",
        meeting_title="Sync",
        task_description="Completed past-due task",
        deadline="2026-11-25",
        status="Done",
        created_date="2026-11-20",
    )
    future_task = TrackedTask(
        task_id="TSK-0003",
        meeting_title="Sync",
        task_description="Future task",
        deadline="2026-12-05",
        status="Blocked",
        created_date="2026-11-20",
    )

    assert is_task_overdue(overdue_pending, today) is True
    assert is_task_overdue(overdue_done, today) is False
    assert is_task_overdue(future_task, today) is False

    metrics = compute_task_metrics([overdue_pending, overdue_done, future_task], today)
    assert metrics == {
        "total": 3,
        "completed": 1,
        "pending": 1,
        "blocked": 1,
        "overdue": 1,
    }


def test_filters_edits_and_csv_export_preserve_hidden_rows() -> None:
    today = date(2026, 11, 29)
    tasks = [
        TrackedTask(
            task_id="TSK-0001",
            meeting_title="Sync A",
            task_description="Task 1",
            owner="Maya",
            deadline="2026-11-25",
            priority="High",
            status="Pending",
            blocker="None",
            created_date="2026-11-20",
        ),
        TrackedTask(
            task_id="TSK-0002",
            meeting_title="Sync B",
            task_description="Task 2",
            owner="Liam",
            deadline="2026-12-10",
            priority="Low",
            status="Blocked",
            blocker="Vendor delay",
            created_date="2026-11-21",
        ),
    ]

    filtered = filter_tasks(tasks, owners=["Maya"], statuses=["Pending"], priorities=["High"], reference_date=today)
    assert len(filtered) == 1
    assert filtered[0].task_id == "TSK-0001"

    df = tasks_to_dataframe(filtered, reference_date=today)
    assert df.loc[0, "overdue"] == "Overdue"

    # Simulate user marking Maya's task Done and clearing owner to empty string.
    df.loc[0, "status"] = "Done"
    df.loc[0, "owner"] = ""
    updated_all, changed = apply_tracker_edits(tasks, df)

    assert changed == 1
    assert len(updated_all) == 2
    assert updated_all[0].status == "Done"
    assert updated_all[0].owner == NOT_SPECIFIED
    # Hidden task from filter remains untouched.
    assert updated_all[1] == tasks[1]

    csv_text = tasks_to_csv_bytes(updated_all, reference_date=today).decode("utf-8")
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert rows[0] == [*TRACKER_HEADERS, "Overdue"]
    assert rows[1][rows[0].index("Status")] == "Done"
    assert rows[1][rows[0].index("Overdue")] == "No"


def test_sheets_store_missing_config_and_row_roundtrip() -> None:
    store = GoogleSheetsTaskStore(config=None)
    with pytest.raises(SheetsConfigurationError):
        store.load_tasks()

    task = TrackedTask(
        task_id="TSK-0001",
        meeting_title="Weekly Sync",
        task_description="Prepare Q4 roadmap",
        owner="Maya",
        deadline="2026-12-01",
        priority="High",
        status="In Progress",
        blocker="None",
        created_date="2026-11-29",
    )
    row = _task_to_row(task)
    col_index = {h.lower(): i for i, h in enumerate(TRACKER_HEADERS)}
    parsed = _row_to_task(row, col_index)
    assert parsed == task
    assert _row_to_task(["", ""], col_index) is None


def test_sheets_store_load_and_append_with_mock_worksheet() -> None:
    cfg = SheetsConfig(
        sheet_id="abc123",
        worksheet_name="Tasks",
        service_account_info={
            "client_email": "bot@proj.iam.gserviceaccount.com",
            "private_key": "-----BEGIN PRIVATE KEY-----\nFAKE\n-----END PRIVATE KEY-----\n",
        },
    )
    store = GoogleSheetsTaskStore(cfg)
    mock_ws = MagicMock()
    mock_ws.get_all_values.return_value = [
        TRACKER_HEADERS,
        ["TSK-0001", "Sync", "Check logs", "", "", ""],
    ]
    store._connect_worksheet = MagicMock(return_value=mock_ws)  # type: ignore[method-assign]

    loaded = store.load_tasks()
    assert len(loaded) == 1
    assert loaded[0].owner == NOT_SPECIFIED
    assert loaded[0].blocker == "None"

    store.append_tasks(loaded)
    mock_ws.append_rows.assert_called_once()


def test_merge_sprint_metadata_on_duplicate_save_and_bulk_assign() -> None:
    extraction = _sample_extraction()
    existing = [
        TrackedTask(
            task_id="TSK-0001",
            meeting_title="Q4 Onboarding Sync",
            task_description="Update Figma prototype",
            owner="Liam",
            deadline="2026-11-20",
            priority="High",
            status="Pending",
            blocker="None",
            created_date="2026-11-28",
        ),
        TrackedTask(
            task_id="TSK-0002",
            meeting_title="Other Meeting",
            task_description="Keep untouched",
            owner="Maya",
            deadline="2026-12-01",
            priority="Low",
            status="Done",
            blocker="None",
            created_date="2026-11-28",
            sprint_id="SPR-10",
            sprint_name="Sprint 10",
            sprint_scope="Planned",
        ),
    ]

    merged, updated_count = merge_sprint_metadata_for_duplicates(
        existing,
        extraction,
        sprint_id="SPR-11",
        sprint_name="Sprint-11 Onboarding",
        sprint_scope="Planned",
    )
    assert updated_count == 1
    assert merged[0].sprint_id == "SPR-11"
    assert merged[0].sprint_name == "Sprint-11 Onboarding"
    assert merged[0].sprint_scope == "Planned"
    assert merged[1].sprint_id == "SPR-10"

    bulk_res, bulk_changed = bulk_assign_sprint(
        existing,
        sprint_id="SPR-12",
        sprint_name="Sprint 12",
        sprint_scope="Planned",
        only_unassigned=True,
    )
    assert bulk_changed == 1
    assert bulk_res[0].sprint_id == "SPR-12"
    assert bulk_res[1].sprint_id == "SPR-10"
