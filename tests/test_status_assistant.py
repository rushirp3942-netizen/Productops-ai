"""Unit tests for Feature 4: AI Product Status Assistant across 10+ sample questions."""

from __future__ import annotations

import json
from datetime import date

import pytest

from src.llm_client import (
    ConfigurationError,
    MalformedResponseError,
    answer_status_question,
    parse_and_validate_status_answer,
)
from src.models import MeetingRecord
from src.sheets_client import MEETING_HEADERS, _meeting_to_row, _row_to_meeting
from src.sprint_report import get_sample_sprint_tasks
from src.status_assistant import (
    SOURCE_MEETINGS,
    SOURCE_SPRINTS,
    SOURCE_TASKS,
    classify_question_sources,
    finalize_assistant_result,
    get_sample_meeting_records,
    retrieve_and_compute_context,
)


def test_query_router_selects_appropriate_sources() -> None:
    assert SOURCE_TASKS in classify_question_sources("Which tasks are overdue right now?")
    assert SOURCE_SPRINTS in classify_question_sources("What is Sprint 12 velocity and spillover?")
    assert SOURCE_MEETINGS in classify_question_sources("What key decisions were made in recent meetings?")
    blocker_sources = classify_question_sources("What blockers are affecting Priya or recent syncs?")
    assert SOURCE_TASKS in blocker_sources and SOURCE_MEETINGS in blocker_sources


@pytest.mark.parametrize(
    ("question", "expected_source"),
    [
        ("Which tasks are currently overdue, and who owns them?", SOURCE_TASKS),
        ("What is Sprint 12's completion rate, velocity, and spillover?", SOURCE_SPRINTS),
        ("What blockers are affecting our tasks or sprints right now?", SOURCE_TASKS),
        ("How many tasks are assigned to Priya, and what is her workload?", SOURCE_TASKS),
        ("What key decisions came out of the Q4 Onboarding Funnel & Billing Sync meeting?", SOURCE_MEETINGS),
        ("Which tasks are missing an owner or story points?", SOURCE_TASKS),
        ("How many tasks were added mid-sprint vs. originally planned in SPR-12?", SOURCE_SPRINTS),
        ("What deadlines are coming up in the next 7 days?", SOURCE_TASKS),
        ("What is Sprint 99's completion rate?", SOURCE_SPRINTS),
        ("What did Alex commit to in Sprint 12, and what is task TSK-9999?", SOURCE_SPRINTS),
    ],
)
def test_retriever_handles_ten_distinct_questions_on_sample_data(question: str, expected_source: str) -> None:
    today = date(2026, 11, 29)
    tasks = get_sample_sprint_tasks(reference_date=today)
    meetings = get_sample_meeting_records(reference_date=today)

    ctx = retrieve_and_compute_context(question, tasks, meetings, reference_date=today)

    assert ctx.has_any_data is True
    assert expected_source in ctx.sources_selected
    assert ctx.computed_facts["global_task_counts"]["total"] == 11
    assert ctx.computed_facts["global_task_counts"]["overdue"] == 2
    assert ctx.computed_facts["owner_workload"]["Priya"]["total"] == 3
    assert ctx.computed_facts["sprints"][0]["sprint_id"] == "SPR-12"
    assert ctx.computed_facts["sprints"][0]["completion_rate"] == round((4 / 9) * 100, 1)

    if "Sprint 99" in question:
        assert any("SPR-99" in note for note in ctx.missing_entity_notes)
    if "TSK-9999" in question:
        assert any("TSK-9999" in note for note in ctx.missing_entity_notes)


def test_meeting_row_roundtrip_and_assistant_citations() -> None:
    rec = MeetingRecord(
        meeting_id="MTG-0001",
        meeting_title="Q4 Onboarding Funnel & Billing Sync",
        meeting_date="2026-11-29",
        meeting_summary="Reviewed onboarding drop-off and Stripe sandbox blocker.",
        key_decisions=["Delay upsell modal to January"],
        follow_ups=["Design QA walkthrough"],
        blockers=["Missing Finance sandbox API credentials"],
        action_item_count=6,
    )
    row = _meeting_to_row(rec)
    col_index = {h.lower(): i for i, h in enumerate(MEETING_HEADERS)}
    parsed = _row_to_meeting(row, col_index)
    assert parsed == rec
    assert _row_to_meeting(["", ""], col_index) is None

    today = date(2026, 11, 29)
    tasks = get_sample_sprint_tasks(reference_date=today)
    meetings = get_sample_meeting_records(reference_date=today)
    ctx = retrieve_and_compute_context("What blockers exist in SPR-12?", tasks, meetings, reference_date=today)

    raw_ai = json.dumps(
        {
            "answer": "SPR12-04 owned by Priya is blocked on Finance for the production Stripe webhook secret.",
            "information_found": True,
            "cited_task_ids": ["SPR12-04"],
            "cited_meetings": ["Sprint 12 Planning"],
            "cited_sprints": ["SPR-12"],
        }
    )
    ai_obj = parse_and_validate_status_answer(raw_ai)
    finalized = finalize_assistant_result(ai_obj, ctx)
    assert len(finalized.supporting_tasks) == 1
    assert finalized.supporting_tasks[0].task_id == "SPR12-04"
    assert len(finalized.supporting_meetings) == 1
    assert finalized.supporting_meetings[0].meeting_title == "Sprint 12 Planning"


def test_assistant_handles_empty_data_and_errors_gracefully() -> None:
    empty_ctx = retrieve_and_compute_context("What is overdue?", [], [], reference_date=date(2026, 11, 29))
    assert empty_ctx.has_any_data is False

    res = answer_status_question(config=None, retrieved=empty_ctx)
    assert res.information_found is False
    assert "could not find" in res.answer.lower()

    non_empty_ctx = retrieve_and_compute_context(
        "What is overdue?",
        get_sample_sprint_tasks(reference_date=date(2026, 11, 29)),
        [],
        reference_date=date(2026, 11, 29),
    )
    with pytest.raises(ConfigurationError):
        answer_status_question(config=None, retrieved=non_empty_ctx)

    with pytest.raises(MalformedResponseError):
        parse_and_validate_status_answer("not json")
