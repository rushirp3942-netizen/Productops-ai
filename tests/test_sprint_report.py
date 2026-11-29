"""Unit tests for Feature 3: AI-Powered Sprint Health Report Generator."""

from __future__ import annotations

import csv
import io
import json
from datetime import date

import pandas as pd
import pytest

from src.llm_client import (
    ConfigurationError,
    MalformedResponseError,
    generate_sprint_health_report,
    parse_and_validate_sprint_report,
)
from src.models import NOT_SPECIFIED, TrackedTask
from src.sheets_client import _row_to_task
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
from src.task_tracker import apply_tracker_edits, tasks_to_dataframe


def test_sample_sprint_metrics_scope_spillover_and_velocity() -> None:
    today = date(2026, 11, 29)
    sample_tasks = get_sample_sprint_tasks(reference_date=today)
    sprints = list_available_sprints(sample_tasks)

    assert [s.sprint_id for s in sprints] == ["SPR-12", "SPR-13"]

    metrics, spr12_tasks = analyze_sprint(sample_tasks, "SPR-12", reference_date=today)
    assert len(spr12_tasks) == 9
    assert metrics.total_tasks == 9
    assert metrics.completed_tasks == 4
    assert metrics.in_progress_tasks == 1
    assert metrics.pending_tasks == 3
    assert metrics.blocked_tasks == 1
    # Overdue tasks: SPR12-04 (Blocked, d-2) + SPR12-08 (Pending, d-1) = 2 (Done tasks excluded)
    assert metrics.overdue_tasks == 2
    assert metrics.spillover_tasks == 2
    assert metrics.completion_rate == round((4 / 9) * 100, 1)
    assert metrics.pending_rate == round((3 / 9) * 100, 1)
    assert metrics.blocked_rate == round((1 / 9) * 100, 1)
    assert metrics.spillover_rate == round((2 / 9) * 100, 1)

    # On-time completion: 3 on-time (SPR12-01, SPR12-03, SPR12-07), 1 late (SPR12-02) => 75.0%
    assert metrics.on_time_evaluable_count == 4
    assert metrics.on_time_count == 3
    assert metrics.late_count == 1
    assert metrics.on_time_completion_rate == 75.0

    # Scope clarity: 6 Planned vs 3 Added Mid-Sprint
    assert metrics.planned_tasks == 6
    assert metrics.planned_completed_tasks == 3
    assert metrics.planned_completion_rate == 50.0
    assert metrics.added_mid_sprint_tasks == 3
    assert metrics.added_completed_tasks == 1
    assert metrics.scope_creep_rate == 50.0

    # Story points: total = 5+8+3+5+3+2+2+3 = 31; completed = 5+8+3+2 = 18; missing = 1
    assert metrics.has_story_points is True
    assert metrics.total_story_points == 31
    assert metrics.completed_story_points == 18
    assert metrics.story_points_missing_count == 1
    assert metrics.story_point_completion_rate == round((18 / 31) * 100, 1)


def test_missing_story_points_and_empty_sprint_graceful() -> None:
    today = date(2026, 11, 29)
    sample_tasks = get_sample_sprint_tasks(reference_date=today)

    # SPR-13 has no story points on any task
    m13, _ = analyze_sprint(sample_tasks, "SPR-13", reference_date=today)
    assert m13.total_tasks == 2
    assert m13.has_story_points is False
    assert m13.total_story_points == 0
    assert m13.completed_story_points == 0
    assert m13.story_point_completion_rate is None
    assert m13.story_points_missing_count == 2

    # Empty sprint
    m_empty, empty_tasks = analyze_sprint(sample_tasks, "SPR-999", reference_date=today)
    assert empty_tasks == []
    assert m_empty.total_tasks == 0
    assert m_empty.completion_rate == 0.0
    assert m_empty.on_time_completion_rate is None
    assert m_empty.has_story_points is False


def test_legacy_nine_column_row_and_auto_completion_date_on_done() -> None:
    legacy_headers = [
        "task id",
        "meeting title",
        "task description",
        "owner",
        "deadline",
        "priority",
        "status",
        "blocker",
        "created date",
    ]
    col_index = {h: i for i, h in enumerate(legacy_headers)}
    parsed = _row_to_task(
        ["TSK-0001", "Sync", "Ship login", "Maya", "2026-12-01", "High", "Pending", "None", "2026-11-28"],
        col_index,
    )
    assert parsed is not None
    assert parsed.sprint_id == NOT_SPECIFIED
    assert parsed.story_points is None
    assert parsed.spillover == "No"

    df = tasks_to_dataframe([parsed], reference_date=date(2026, 11, 29))
    df.loc[0, "status"] = "Done"
    df.loc[0, "sprint_id"] = "SPR-12"
    df.loc[0, "story_points"] = 3
    updated, changed = apply_tracker_edits([parsed], df, today_date=date(2026, 11, 29))
    assert changed == 1
    assert updated[0].status == "Done"
    assert updated[0].completion_date == "2026-11-29"
    assert updated[0].sprint_id == "SPR-12"
    assert updated[0].story_points == 3


def test_ai_sprint_report_validation_and_error_handling() -> None:
    raw_valid = """```json
    {
      "overall_performance": "Sprint 12 completed 4 of 9 tasks (44.4%).",
      "key_observations": ["Planned completion is 50.0% (3/6).", "3 tasks were added mid-sprint."],
      "risks": ["2 tasks are overdue."],
      "blockers": ["SPR12-04 blocked on Finance Stripe webhook secret."],
      "recommended_next_actions": ["Escalate Finance Stripe secret request."]
    }
    ```"""
    report = parse_and_validate_sprint_report(raw_valid)
    assert "44.4%" in report.overall_performance
    assert len(report.key_observations) == 2

    with pytest.raises(MalformedResponseError):
        parse_and_validate_sprint_report("not valid json")

    with pytest.raises(ConfigurationError):
        generate_sprint_health_report(config=None, metrics_payload={"total_tasks": 0}, sprint_tasks=[])


def test_sprint_charts_and_pdf_csv_exports() -> None:
    today = date(2026, 11, 29)
    sample_tasks = get_sample_sprint_tasks(reference_date=today)
    metrics, spr12_tasks = analyze_sprint(sample_tasks, "SPR-12", reference_date=today)

    # Charts build cleanly
    assert build_status_chart(metrics).to_dict()["mark"]["type"] == "bar"
    assert build_scope_completion_chart(metrics).to_dict()["mark"]["type"] == "bar"
    assert build_workload_chart(metrics.workload_rows).to_dict()["mark"]["type"] == "bar"

    ai_report = parse_and_validate_sprint_report(
        json.dumps(
            {
                "overall_performance": "Sprint 12 delivered 18 of 31 story points — solid mid-sprint triage.",
                "key_observations": ["4 of 9 tasks completed."],
                "risks": ["2 overdue tasks."],
                "blockers": ["SPR12-04 waiting on Finance."],
                "recommended_next_actions": ["Unblock SPR12-04 today."],
            }
        )
    )

    csv_text = sprint_report_to_csv_bytes(metrics, spr12_tasks, ai_report=ai_report, reference_date=today).decode(
        "utf-8"
    )
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert any(r[:2] == ["Rates", "Task Completion Rate (%)"] for r in rows)
    assert any(r[:2] == ["AI SPRINT SUMMARY", "Overall Performance"] for r in rows)

    pdf_bytes = sprint_report_to_pdf_bytes(
        metrics, spr12_tasks, ai_report=ai_report, data_source_label="Sample Sprint Dataset", reference_date=today
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000

    # Also verify PDF export works when AI summary is None and sprint has no story points
    m13, spr13_tasks = analyze_sprint(sample_tasks, "SPR-13", reference_date=today)
    pdf_no_ai = sprint_report_to_pdf_bytes(m13, spr13_tasks, ai_report=None, reference_date=today)
    assert pdf_no_ai.startswith(b"%PDF-")
