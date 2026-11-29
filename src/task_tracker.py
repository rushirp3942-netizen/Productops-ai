"""Business logic for Feature 2: Automated Task Tracker.

Handles task ID generation, duplicate prevention, deadline parsing, overdue
detection, summary metrics, filtering, table edit syncing, and CSV export.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date, datetime
from typing import Any

import pandas as pd

from src.models import NOT_SPECIFIED, MeetingExtractionResult, TrackedTask

TRACKER_HEADERS = [
    "Task ID",
    "Meeting Title",
    "Task Description",
    "Owner",
    "Deadline",
    "Priority",
    "Status",
    "Blocker",
    "Created Date",
]

_TASK_ID_PATTERN = re.compile(r"^TSK-(\d+)$", re.IGNORECASE)
_WEEKDAY_PREFIX = re.compile(
    r"^(?:monday|mon|tuesday|tue|tues|wednesday|wed|thursday|thu|thur|thurs|"
    r"friday|fri|saturday|sat|sunday|sun)[,\s]+",
    re.IGNORECASE,
)
_ORDINAL_SUFFIX = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE)

_FULL_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%d %b %Y",
    "%d %B %Y",
)

_MONTH_DAY_FORMATS = (
    "%b %d",
    "%B %d",
    "%d %b",
    "%d %B",
)


def parse_deadline_date(deadline: str, reference_date: date | None = None) -> date | None:
    """Parse an explicit calendar deadline string into a `date`.

    Returns `None` for `'Not specified'` or vague/relative deadlines like `'Friday'`
    so non-date strings are never mistakenly flagged as overdue.
    """
    if not deadline:
        return None
    cleaned = deadline.strip()
    if not cleaned or cleaned.lower() == NOT_SPECIFIED.lower():
        return None

    cleaned = _WEEKDAY_PREFIX.sub("", cleaned).strip()
    cleaned = _ORDINAL_SUFFIX.sub(r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)

    for fmt in _FULL_DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue

    ref = reference_date or date.today()
    for fmt in _MONTH_DAY_FORMATS:
        try:
            parsed = datetime.strptime(cleaned, fmt).date()
            return parsed.replace(year=ref.year)
        except ValueError:
            continue

    return None


def is_task_overdue(task: TrackedTask, reference_date: date | None = None) -> bool:
    """Return True if a non-completed task has a calendar deadline before today."""
    if task.status == "Done":
        return False
    ref = reference_date or date.today()
    due_date = parse_deadline_date(task.deadline, reference_date=ref)
    if due_date is None:
        return False
    return due_date < ref


def _dedup_key(meeting_title: str, task_description: str) -> tuple[str, str]:
    """Build a normalized deduplication key for a meeting task."""
    return (meeting_title.strip().lower(), task_description.strip().lower())


def _next_task_number(existing_tasks: list[TrackedTask]) -> int:
    """Find the next sequential task counter from existing `TSK-XXXX` IDs."""
    max_num = 0
    for task in existing_tasks:
        match = _TASK_ID_PATTERN.match(task.task_id.strip())
        if match:
            max_num = max(max_num, int(match.group(1)))
    return max_num + 1


def build_tasks_from_extraction(
    result: MeetingExtractionResult,
    existing_tasks: list[TrackedTask],
    created_date: date | None = None,
) -> tuple[list[TrackedTask], int]:
    """Convert extracted meeting action items into `TrackedTask` records.

    Skips tasks that already exist in `existing_tasks` (matching by normalized
    meeting title and task description) as well as duplicates in the same batch.
    Returns `(new_tasks, skipped_duplicates_count)`.
    """
    seen_keys = {_dedup_key(t.meeting_title, t.task_description) for t in existing_tasks}
    counter = _next_task_number(existing_tasks)
    today_str = (created_date or date.today()).isoformat()
    meeting_blocker_text = "; ".join(result.blockers) if result.blockers else "None"

    new_tasks: list[TrackedTask] = []
    skipped_count = 0

    for item in result.action_items:
        key = _dedup_key(result.meeting_title, item.action_item)
        if key in seen_keys:
            skipped_count += 1
            continue

        seen_keys.add(key)
        task_blocker = meeting_blocker_text if item.status == "Blocked" else "None"
        new_tasks.append(
            TrackedTask(
                task_id=f"TSK-{counter:04d}",
                meeting_title=result.meeting_title,
                task_description=item.action_item,
                owner=item.owner,
                deadline=item.deadline,
                priority=item.priority,
                status=item.status,
                blocker=task_blocker,
                created_date=today_str,
            )
        )
        counter += 1

    return new_tasks, skipped_count


def compute_task_metrics(
    tasks: list[TrackedTask],
    reference_date: date | None = None,
) -> dict[str, int]:
    """Calculate summary metrics for the Task Tracker dashboard."""
    ref = reference_date or date.today()
    return {
        "total": len(tasks),
        "completed": sum(1 for t in tasks if t.status == "Done"),
        "pending": sum(1 for t in tasks if t.status == "Pending"),
        "blocked": sum(1 for t in tasks if t.status == "Blocked"),
        "overdue": sum(1 for t in tasks if is_task_overdue(t, reference_date=ref)),
    }


def filter_tasks(
    tasks: list[TrackedTask],
    owners: list[str] | None = None,
    statuses: list[str] | None = None,
    priorities: list[str] | None = None,
    overdue_only: bool = False,
    reference_date: date | None = None,
) -> list[TrackedTask]:
    """Filter tracked tasks by owner, status, priority, and overdue flag."""
    ref = reference_date or date.today()
    filtered: list[TrackedTask] = []
    for task in tasks:
        if owners and task.owner not in owners:
            continue
        if statuses and task.status not in statuses:
            continue
        if priorities and task.priority not in priorities:
            continue
        if overdue_only and not is_task_overdue(task, reference_date=ref):
            continue
        filtered.append(task)
    return filtered


def tasks_to_dataframe(
    tasks: list[TrackedTask],
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Convert `TrackedTask` items into a DataFrame for the interactive tracker table."""
    columns = [
        "task_id",
        "meeting_title",
        "task_description",
        "owner",
        "deadline",
        "priority",
        "status",
        "blocker",
        "created_date",
        "overdue",
    ]
    if not tasks:
        return pd.DataFrame(columns=columns)

    ref = reference_date or date.today()
    rows: list[dict[str, str]] = []
    for task in tasks:
        row = task.model_dump()
        if task.status == "Done":
            row["overdue"] = "Completed"
        elif is_task_overdue(task, reference_date=ref):
            row["overdue"] = "Overdue"
        else:
            row["overdue"] = "On Track"
        rows.append(row)

    return pd.DataFrame(rows, columns=columns)


def apply_tracker_edits(
    all_tasks: list[TrackedTask],
    edited_df: pd.DataFrame,
) -> tuple[list[TrackedTask], int]:
    """Merge edits from a (possibly filtered) DataFrame back into `all_tasks`.

    Only `owner`, `deadline`, `priority`, and `status` are updated so hidden rows
    from active filters are preserved intact. Returns `(updated_tasks, changed_count)`.
    """
    if edited_df is None or edited_df.empty:
        return list(all_tasks), 0

    edits_by_id: dict[str, dict[str, Any]] = {}
    for record in edited_df.to_dict(orient="records"):
        tid = str(record.get("task_id", "")).strip()
        if tid:
            edits_by_id[tid] = record

    def _clean(val: Any) -> str:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return NOT_SPECIFIED
        return str(val)

    updated_tasks: list[TrackedTask] = []
    changed_count = 0

    for task in all_tasks:
        record = edits_by_id.get(task.task_id)
        if record is None:
            updated_tasks.append(task)
            continue

        candidate = TrackedTask(
            task_id=task.task_id,
            meeting_title=task.meeting_title,
            task_description=task.task_description,
            owner=_clean(record.get("owner")),
            deadline=_clean(record.get("deadline")),
            priority=_clean(record.get("priority")),
            status=_clean(record.get("status")),
            blocker=task.blocker,
            created_date=task.created_date,
        )
        if candidate != task:
            changed_count += 1
        updated_tasks.append(candidate)

    return updated_tasks, changed_count


def tasks_to_csv_bytes(
    tasks: list[TrackedTask],
    reference_date: date | None = None,
) -> bytes:
    """Serialize tracked tasks (including overdue status) to UTF-8 CSV bytes."""
    ref = reference_date or date.today()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([*TRACKER_HEADERS, "Overdue"])
    for task in tasks:
        overdue_label = "Yes" if is_task_overdue(task, reference_date=ref) else "No"
        writer.writerow(
            [
                task.task_id,
                task.meeting_title,
                task.task_description,
                task.owner,
                task.deadline,
                task.priority,
                task.status,
                task.blocker,
                task.created_date,
                overdue_label,
            ]
        )
    return buffer.getvalue().encode("utf-8")
