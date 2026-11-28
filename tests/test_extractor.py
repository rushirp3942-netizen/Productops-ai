"""Unit tests for validation, parsing, configuration, and exports."""

from __future__ import annotations

import csv
import io
import json

import pandas as pd
import pytest

from src.config import _is_usable_secret
from src.exporters import (
    action_items_to_dataframe,
    apply_table_edits,
    build_export_filename,
    to_csv_bytes,
    to_json_bytes,
)
from src.llm_client import (
    ConfigurationError,
    MalformedResponseError,
    extract_meeting_insights,
    parse_and_validate_response,
)
from src.models import NOT_SPECIFIED


def test_parse_valid_response_and_normalize_missing_fields() -> None:
    raw = json.dumps(
        {
            "meeting_summary": "Team reviewed Q4 onboarding tasks and Stripe migration blockers.",
            "action_items": [
                {
                    "action_item": "Update Figma prototype",
                    "owner": "Liam",
                    "deadline": "Dec 3",
                    "priority": "p1",
                    "status": "wip",
                },
                {
                    "action_item": "Audit password reset copy",
                    "owner": None,
                    "deadline": "TBD",
                    "priority": "",
                    "status": "N/A",
                },
            ],
            "blockers": ["Waiting on Stripe sandbox keys", ""],
            "key_decisions": ["Delay annual upsell modal to January"],
            "follow_ups": ["Design QA walkthrough"],
        }
    )

    result = parse_and_validate_response(
        raw_text=raw,
        meeting_title="Onboarding Sync",
        meeting_date="2026-11-28",
    )

    assert result.meeting_title == "Onboarding Sync"
    assert result.meeting_date == "2026-11-28"
    assert len(result.action_items) == 2

    first = result.action_items[0]
    assert first.owner == "Liam"
    assert first.priority == "High"
    assert first.status == "In Progress"

    second = result.action_items[1]
    assert second.owner == NOT_SPECIFIED
    assert second.deadline == NOT_SPECIFIED
    assert second.priority == NOT_SPECIFIED
    assert second.status == NOT_SPECIFIED

    assert result.blockers == ["Waiting on Stripe sandbox keys"]


def test_parse_strips_markdown_code_fences() -> None:
    raw = """```json
    {
      "meeting_summary": "Short sync.",
      "action_items": [],
      "blockers": [],
      "key_decisions": [],
      "follow_ups": []
    }
    ```"""
    result = parse_and_validate_response(raw, "Quick Sync", "2026-11-28")
    assert result.meeting_summary == "Short sync."
    assert result.action_items == []


def test_parse_rejects_malformed_json_and_missing_summary() -> None:
    with pytest.raises(MalformedResponseError):
        parse_and_validate_response("not json at all", "Sync", "2026-11-28")

    with pytest.raises(MalformedResponseError):
        parse_and_validate_response('{"action_items": []}', "Sync", "2026-11-28")


def test_missing_config_raises_configuration_error() -> None:
    with pytest.raises(ConfigurationError):
        extract_meeting_insights(
            config=None,
            meeting_title="Sync",
            meeting_date="2026-11-28",
            transcript="Maya: Let's ship the onboarding checklist by Friday.",
        )


def test_placeholder_keys_rejected() -> None:
    assert _is_usable_secret("your_openai_api_key_here") is False
    assert _is_usable_secret("   ") is False
    assert _is_usable_secret("sk-proj-real-example-value") is True


def test_table_edits_and_exports() -> None:
    raw = json.dumps(
        {
            "meeting_summary": "Reviewed sprint tasks.",
            "action_items": [
                {
                    "action_item": "Write API docs",
                    "owner": "Priya",
                    "deadline": "Friday",
                    "priority": "Medium",
                    "status": "Pending",
                }
            ],
            "blockers": [],
            "key_decisions": ["Ship docs on Friday"],
            "follow_ups": [],
        }
    )
    base = parse_and_validate_response(raw, "API Docs Review", "2026-11-28")
    df = action_items_to_dataframe(base.action_items)

    # Simulate user adding a row without an owner/deadline and an empty row.
    edited_df = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "action_item": "Verify webhook retries",
                        "owner": "",
                        "deadline": None,
                        "priority": "High",
                        "status": "Not specified",
                    },
                    {
                        "action_item": "   ",
                        "owner": "",
                        "deadline": "",
                        "priority": "Low",
                        "status": "Pending",
                    },
                ]
            ),
        ],
        ignore_index=True,
    )

    updated = apply_table_edits(base, edited_df)
    assert len(updated.action_items) == 2
    assert updated.action_items[1].owner == NOT_SPECIFIED
    assert updated.action_items[1].deadline == NOT_SPECIFIED

    json_data = json.loads(to_json_bytes(updated).decode("utf-8"))
    assert json_data["meeting_title"] == "API Docs Review"
    assert len(json_data["action_items"]) == 2

    csv_text = to_csv_bytes(updated).decode("utf-8")
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert rows[0] == [
        "Meeting Title",
        "Meeting Date",
        "Action Item",
        "Owner",
        "Deadline",
        "Priority",
        "Status",
    ]
    assert len(rows) == 3
    assert rows[2][3] == NOT_SPECIFIED

    assert build_export_filename("API Docs Review!", "2026-11-28", "csv") == "productops-2026-11-28-api-docs-review.csv"
