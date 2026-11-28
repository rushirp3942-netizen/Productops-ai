"""Export helpers and DataFrame synchronization for ProductOps AI."""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

import pandas as pd

from src.models import NOT_SPECIFIED, ActionItem, MeetingExtractionResult

ACTION_ITEM_COLUMNS = [
    "action_item",
    "owner",
    "deadline",
    "priority",
    "status",
]


def action_items_to_dataframe(items: list[ActionItem]) -> pd.DataFrame:
    """Convert validated `ActionItem` models into a DataFrame for `st.data_editor`."""
    if not items:
        return pd.DataFrame(columns=ACTION_ITEM_COLUMNS)
    rows = [item.model_dump() for item in items]
    return pd.DataFrame(rows, columns=ACTION_ITEM_COLUMNS)


def dataframe_to_action_items(df: pd.DataFrame) -> list[ActionItem]:
    """Convert an edited DataFrame back into validated `ActionItem` objects.

    Blank rows (for example, partially added empty rows) are skipped safely.
    Missing owner, deadline, priority, or status values normalize to `'Not specified'`.
    """
    if df is None or df.empty:
        return []

    items: list[ActionItem] = []
    for record in df.to_dict(orient="records"):
        raw_task: Any = record.get("action_item")
        if raw_task is None or (isinstance(raw_task, float) and pd.isna(raw_task)):
            continue
        task_text = str(raw_task).strip()
        if not task_text:
            continue

        def _clean_cell(key: str) -> str:
            val = record.get(key)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                return NOT_SPECIFIED
            return str(val)

        items.append(
            ActionItem(
                action_item=task_text,
                owner=_clean_cell("owner"),
                deadline=_clean_cell("deadline"),
                priority=_clean_cell("priority"),
                status=_clean_cell("status"),
            )
        )
    return items


def apply_table_edits(
    base_result: MeetingExtractionResult,
    edited_df: pd.DataFrame,
) -> MeetingExtractionResult:
    """Return a copy of `MeetingExtractionResult` updated with table edits."""
    updated_items = dataframe_to_action_items(edited_df)
    return base_result.model_copy(update={"action_items": updated_items})


def to_json_bytes(result: MeetingExtractionResult) -> bytes:
    """Serialize the full validated meeting extraction result to UTF-8 JSON bytes."""
    payload = result.model_dump()
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def to_csv_bytes(result: MeetingExtractionResult) -> bytes:
    """Serialize extracted action items (with meeting metadata) to UTF-8 CSV bytes."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "Meeting Title",
            "Meeting Date",
            "Action Item",
            "Owner",
            "Deadline",
            "Priority",
            "Status",
        ]
    )
    for item in result.action_items:
        writer.writerow(
            [
                result.meeting_title,
                result.meeting_date,
                item.action_item,
                item.owner,
                item.deadline,
                item.priority,
                item.status,
            ]
        )
    return buffer.getvalue().encode("utf-8")


def build_export_filename(meeting_title: str, meeting_date: str, extension: str) -> str:
    """Generate a clean, filesystem-safe download filename."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", meeting_title.strip().lower()).strip("-")
    slug = slug[:48] or "meeting"
    clean_date = re.sub(r"[^0-9-]+", "", meeting_date.strip()) or "undated"
    clean_ext = extension.lstrip(".")
    return f"productops-{clean_date}-{slug}.{clean_ext}"
