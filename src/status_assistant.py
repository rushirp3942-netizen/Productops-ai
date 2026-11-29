"""Query routing, deterministic Python calculations, and retrieval for Feature 4."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from src.models import (
    NOT_SPECIFIED,
    MeetingRecord,
    StatusAssistantAIResponse,
    TrackedTask,
)
from src.sprint_report import analyze_sprint, list_available_sprints
from src.task_tracker import compute_task_metrics, is_task_overdue, parse_deadline_date

SOURCE_TASKS = "Tasks"
SOURCE_SPRINTS = "Sprint Metrics"
SOURCE_MEETINGS = "Meetings"

SUGGESTED_QUESTIONS = [
    "Which tasks are currently overdue, and who owns them?",
    "What is Sprint 12's completion rate, velocity, and spillover?",
    "What blockers are affecting our tasks or sprints right now?",
    "How many tasks are assigned to Priya, and what is her workload?",
    "What key decisions and follow-ups came out of recent meetings?",
    "Which tasks are missing an owner or story points?",
    "How many tasks were added mid-sprint vs. originally planned in SPR-12?",
    "What deadlines are coming up in the next 7 days?",
]

_SPRINT_ID_MENTION = re.compile(r"\b(?:sprint|spr)[-_\s]?(\d+)\b", re.IGNORECASE)
_TASK_ID_MENTION = re.compile(r"\b(?:tsk|spr\d+)-\d+\b", re.IGNORECASE)


@dataclass(frozen=True)
class RetrievedStatusContext:
    """Grounded retrieval bundle containing Python-computed stats and matched records."""

    question: str
    sources_selected: list[str]
    computed_facts: dict[str, Any]
    matched_tasks: list[TrackedTask]
    matched_meetings: list[MeetingRecord]
    has_any_data: bool
    missing_entity_notes: list[str]


@dataclass(frozen=True)
class StatusAssistantResult:
    """Final validated assistant answer paired with supporting records and sources."""

    answer: str
    information_found: bool
    sources_used: list[str]
    cited_task_ids: list[str]
    cited_meetings: list[str]
    cited_sprints: list[str]
    supporting_tasks: list[TrackedTask]
    supporting_meetings: list[MeetingRecord]
    computed_facts: dict[str, Any]


def classify_question_sources(question: str) -> list[str]:
    """Identify which data source(s) to query based on the user's question."""
    q = question.lower()
    sources: list[str] = []

    sprint_terms = (
        "sprint",
        "velocity",
        "story point",
        "story-point",
        "spillover",
        "scope",
        "completion rate",
        "on-time",
        "on time",
        "planned",
        "mid-sprint",
        "spr-",
    )
    meeting_terms = (
        "meeting",
        "decision",
        "decisions",
        "follow-up",
        "follow up",
        "followup",
        "transcript",
        "sync",
        "kickoff",
        "triage",
        "discussed",
        "summary",
    )
    task_terms = (
        "task",
        "overdue",
        "deadline",
        "due",
        "owner",
        "assigned",
        "unassigned",
        "who",
        "priority",
        "pending",
        "blocked",
        "blocker",
        "status",
        "done",
        "completed",
        "workload",
        "tsk-",
    )
    broad_terms = ("project", "health", "risk", "overall", "everything", "update")

    if any(term in q for term in sprint_terms):
        sources.append(SOURCE_SPRINTS)
        if SOURCE_TASKS not in sources:
            sources.append(SOURCE_TASKS)

    if any(term in q for term in meeting_terms):
        sources.append(SOURCE_MEETINGS)

    if any(term in q for term in task_terms):
        if SOURCE_TASKS not in sources:
            sources.append(SOURCE_TASKS)
        # Blockers can live on both Tasks and Meeting records.
        if "blocker" in q and SOURCE_MEETINGS not in sources:
            sources.append(SOURCE_MEETINGS)

    if any(term in q for term in broad_terms) or not sources:
        for src in (SOURCE_TASKS, SOURCE_SPRINTS, SOURCE_MEETINGS):
            if src not in sources:
                sources.append(src)

    return sources


def get_sample_meeting_records(reference_date: date | None = None) -> list[MeetingRecord]:
    """Return realistic meeting records aligned with the sample transcript & sprints."""
    today = reference_date or date.today()
    d = lambda delta: (today + timedelta(days=delta)).isoformat()  # noqa: E731

    return [
        MeetingRecord(
            meeting_id="MTG-0001",
            meeting_title="Q4 Onboarding Funnel & Billing Sync",
            meeting_date=d(0),
            meeting_summary=(
                "The team reviewed the 28% signup drop-off on step 2 and aligned on simplifying "
                "the onboarding layout. Engineering reported a blocker on Stripe webhook migration "
                "due to missing Finance sandbox API credentials."
            ),
            key_decisions=[
                "Delay the annual-plan upsell modal to January so the core checkout launch is not risked."
            ],
            follow_ups=[
                "Hold a design QA walkthrough once the Figma prototype and analytics events are ready."
            ],
            blockers=[
                "Blocked on Stripe webhook migration because Finance sandbox API credentials have not arrived."
            ],
            action_item_count=6,
        ),
        MeetingRecord(
            meeting_id="MTG-0002",
            meeting_title="Sprint 12 Planning",
            meeting_date=d(-12),
            meeting_summary=(
                "Committed 6 planned tasks (26 story points) for Sprint 12 Checkout & Onboarding "
                "Hardening across Liam, Priya, Noah, and Maya."
            ),
            key_decisions=[
                "Prioritize 3-field signup validation and payment idempotency keys ahead of help center docs."
            ],
            follow_ups=[
                "Check in with Finance if Stripe webhook secrets are not received by mid-sprint."
            ],
            blockers=[
                "Waiting on Finance team for production Stripe webhook secret."
            ],
            action_item_count=6,
        ),
        MeetingRecord(
            meeting_id="MTG-0003",
            meeting_title="Mid-Sprint Triage Sync",
            meeting_date=d(-5),
            meeting_summary=(
                "Added 2 urgent mid-sprint tasks for password reset copy and duplicate invoice "
                "webhook retries reported by support."
            ),
            key_decisions=[
                "Accept 2 urgent support hotfixes into Sprint 12 scope and defer low-priority docs if needed."
            ],
            follow_ups=[
                "Verify webhook retry behavior in staging with Priya."
            ],
            blockers=[],
            action_item_count=2,
        ),
        MeetingRecord(
            meeting_id="MTG-0004",
            meeting_title="Sprint 13 Kickoff",
            meeting_date=d(-2),
            meeting_summary=(
                "Opened Sprint 13 Discovery with two initial research and spec tasks; story points "
                "have not been estimated yet."
            ),
            key_decisions=[
                "Run customer interview synthesis before estimating Sprint 13 engineering stories."
            ],
            follow_ups=[
                "Estimate story points in next backlog refinement session."
            ],
            blockers=[],
            action_item_count=2,
        ),
    ]


def _compute_owner_breakdown(tasks: list[TrackedTask], ref: date) -> dict[str, dict[str, Any]]:
    """Compute exact per-owner counts in Python."""
    breakdown: dict[str, dict[str, Any]] = {}
    for task in tasks:
        owner = task.owner or NOT_SPECIFIED
        if owner not in breakdown:
            breakdown[owner] = {
                "total": 0,
                "completed": 0,
                "in_progress": 0,
                "pending": 0,
                "blocked": 0,
                "overdue": 0,
                "story_points_total": 0,
                "story_points_completed": 0,
                "task_ids": [],
            }
        entry = breakdown[owner]
        entry["total"] += 1
        entry["task_ids"].append(task.task_id)
        if task.status == "Done":
            entry["completed"] += 1
        elif task.status == "In Progress":
            entry["in_progress"] += 1
        elif task.status == "Pending":
            entry["pending"] += 1
        elif task.status == "Blocked":
            entry["blocked"] += 1
        if is_task_overdue(task, reference_date=ref):
            entry["overdue"] += 1
        if task.story_points is not None:
            entry["story_points_total"] += task.story_points
            if task.status == "Done":
                entry["story_points_completed"] += task.story_points
    return breakdown


def _match_relevant_tasks(
    question: str,
    tasks: list[TrackedTask],
    ref: date,
) -> list[TrackedTask]:
    """Select relevant tasks for the question (or all tasks when dataset is compact)."""
    if len(tasks) <= 30:
        return list(tasks)

    q = question.lower()
    tokens = {tok for tok in re.findall(r"[a-z0-9-]+", q) if len(tok) >= 3}
    matched: list[TrackedTask] = []
    for task in tasks:
        haystack = " ".join(
            [
                task.task_id,
                task.meeting_title,
                task.task_description,
                task.owner,
                task.status,
                task.priority,
                task.blocker,
                task.sprint_id,
                task.sprint_name,
            ]
        ).lower()
        if any(tok in haystack for tok in tokens):
            matched.append(task)
        elif "overdue" in q and is_task_overdue(task, reference_date=ref):
            matched.append(task)
        elif "blocker" in q and (task.status == "Blocked" or task.blocker != "None"):
            matched.append(task)

    return matched[:30] if matched else tasks[:20]


def _match_relevant_meetings(question: str, meetings: list[MeetingRecord]) -> list[MeetingRecord]:
    """Select relevant meeting records for the question (or all when compact)."""
    if len(meetings) <= 15:
        return list(meetings)

    q = question.lower()
    tokens = {tok for tok in re.findall(r"[a-z0-9-]+", q) if len(tok) >= 3}
    matched: list[MeetingRecord] = []
    for meeting in meetings:
        haystack = " ".join(
            [
                meeting.meeting_id,
                meeting.meeting_title,
                meeting.meeting_summary,
                *meeting.key_decisions,
                *meeting.follow_ups,
                *meeting.blockers,
            ]
        ).lower()
        if any(tok in haystack for tok in tokens):
            matched.append(meeting)

    return matched[:15] if matched else meetings[:10]


def retrieve_and_compute_context(
    question: str,
    tasks: list[TrackedTask],
    meetings: list[MeetingRecord],
    reference_date: date | None = None,
) -> RetrievedStatusContext:
    """Route the question, compute all numerical metrics in Python, and gather records."""
    ref = reference_date or date.today()
    sources = classify_question_sources(question)

    task_summary = compute_task_metrics(tasks, reference_date=ref)
    owner_breakdown = _compute_owner_breakdown(tasks, ref)

    overdue_tasks = [t for t in tasks if is_task_overdue(t, reference_date=ref)]
    blocked_tasks = [t for t in tasks if t.status == "Blocked" or t.blocker != "None"]
    unassigned_tasks = [t for t in tasks if t.owner == NOT_SPECIFIED]
    missing_deadline_tasks = [t for t in tasks if t.deadline == NOT_SPECIFIED]
    missing_points_tasks = [t for t in tasks if t.story_points is None]

    upcoming_deadlines: list[dict[str, str]] = []
    horizon = ref + timedelta(days=7)
    for task in tasks:
        if task.status == "Done":
            continue
        due_dt = parse_deadline_date(task.deadline, reference_date=ref)
        if due_dt is not None and ref <= due_dt <= horizon:
            upcoming_deadlines.append(
                {
                    "task_id": task.task_id,
                    "task_description": task.task_description,
                    "owner": task.owner,
                    "deadline": task.deadline,
                    "status": task.status,
                    "sprint_id": task.sprint_id,
                }
            )

    sprint_options = list_available_sprints(tasks)
    sprints_summary: list[dict[str, Any]] = []
    for opt in sprint_options:
        m, _ = analyze_sprint(tasks, opt.sprint_id, opt.sprint_name, reference_date=ref)
        sprints_summary.append(m.to_prompt_dict())

    # Detect explicit sprint or task ID references that do not exist in stored records.
    missing_notes: list[str] = []
    existing_sprint_ids = {opt.sprint_id.upper() for opt in sprint_options}
    for match in _SPRINT_ID_MENTION.finditer(question):
        asked_sprint = f"SPR-{match.group(1)}".upper()
        if asked_sprint not in existing_sprint_ids:
            missing_notes.append(f"Sprint `{asked_sprint}` was not found in the stored task records.")

    existing_task_ids = {t.task_id.upper() for t in tasks}
    for match in _TASK_ID_MENTION.finditer(question):
        asked_tid = match.group(0).upper()
        if asked_tid not in existing_task_ids:
            missing_notes.append(f"Task `{asked_tid}` was not found in the stored task records.")

    computed_facts: dict[str, Any] = {
        "reference_date": ref.isoformat(),
        "sources_queried": sources,
        "global_task_counts": {
            **task_summary,
            "in_progress": sum(1 for t in tasks if t.status == "In Progress"),
            "unassigned_owner_count": len(unassigned_tasks),
            "missing_deadline_count": len(missing_deadline_tasks),
            "missing_story_points_count": len(missing_points_tasks),
        },
        "owner_workload": owner_breakdown,
        "overdue_task_ids": [t.task_id for t in overdue_tasks],
        "blocked_task_ids": [t.task_id for t in blocked_tasks],
        "unassigned_task_ids": [t.task_id for t in unassigned_tasks],
        "upcoming_deadlines_next_7_days": upcoming_deadlines,
        "sprints": sprints_summary,
        "meeting_count": len(meetings),
        "meeting_titles": [f"{m.meeting_id}: {m.meeting_title} ({m.meeting_date})" for m in meetings],
        "missing_entity_notes": missing_notes,
    }

    matched_tasks = _match_relevant_tasks(question, tasks, ref) if (SOURCE_TASKS in sources or SOURCE_SPRINTS in sources) else []
    matched_meetings = _match_relevant_meetings(question, meetings) if SOURCE_MEETINGS in sources else []

    return RetrievedStatusContext(
        question=question,
        sources_selected=sources,
        computed_facts=computed_facts,
        matched_tasks=matched_tasks,
        matched_meetings=matched_meetings,
        has_any_data=bool(tasks or meetings),
        missing_entity_notes=missing_notes,
    )


def finalize_assistant_result(
    ai_response: StatusAssistantAIResponse,
    retrieved: RetrievedStatusContext,
) -> StatusAssistantResult:
    """Attach verified supporting task & meeting records to the validated LLM response."""
    tasks_by_id = {t.task_id.upper(): t for t in retrieved.matched_tasks}
    supporting_tasks: list[TrackedTask] = []
    seen_tids: set[str] = set()

    for tid in ai_response.cited_task_ids:
        key = tid.upper()
        if key in tasks_by_id and key not in seen_tids:
            supporting_tasks.append(tasks_by_id[key])
            seen_tids.add(key)

    meetings_by_title = {m.meeting_title.lower(): m for m in retrieved.matched_meetings}
    meetings_by_id = {m.meeting_id.upper(): m for m in retrieved.matched_meetings}
    supporting_meetings: list[MeetingRecord] = []
    seen_mids: set[str] = set()

    for ref_str in ai_response.cited_meetings:
        match = meetings_by_id.get(ref_str.upper()) or meetings_by_title.get(ref_str.lower())
        if match is None:
            # Partial title match fallback
            lowered = ref_str.lower()
            match = next((m for m in retrieved.matched_meetings if lowered in m.meeting_title.lower()), None)
        if match is not None and match.meeting_id not in seen_mids:
            supporting_meetings.append(match)
            seen_mids.add(match.meeting_id)

    return StatusAssistantResult(
        answer=ai_response.answer,
        information_found=ai_response.information_found,
        sources_used=retrieved.sources_selected,
        cited_task_ids=ai_response.cited_task_ids,
        cited_meetings=ai_response.cited_meetings,
        cited_sprints=ai_response.cited_sprints,
        supporting_tasks=supporting_tasks,
        supporting_meetings=supporting_meetings,
        computed_facts=retrieved.computed_facts,
    )
