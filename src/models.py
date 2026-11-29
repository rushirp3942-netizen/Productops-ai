"""Pydantic schemas and normalization rules for extracted meeting insights."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

NOT_SPECIFIED = "Not specified"

_MISSING_TOKENS = {
    "",
    "n/a",
    "na",
    "none",
    "null",
    "nil",
    "unknown",
    "unspecified",
    "not specified",
    "not mentioned",
    "tbd",
    "to be determined",
    "-",
    "--",
}

_PRIORITY_MAP = {
    "high": "High",
    "urgent": "High",
    "critical": "High",
    "p0": "High",
    "p1": "High",
    "medium": "Medium",
    "med": "Medium",
    "normal": "Medium",
    "p2": "Medium",
    "low": "Low",
    "minor": "Low",
    "p3": "Low",
}

_STATUS_MAP = {
    "pending": "Pending",
    "to do": "Pending",
    "todo": "Pending",
    "open": "Pending",
    "not started": "Pending",
    "in progress": "In Progress",
    "in-progress": "In Progress",
    "ongoing": "In Progress",
    "started": "In Progress",
    "wip": "In Progress",
    "blocked": "Blocked",
    "on hold": "Blocked",
    "stuck": "Blocked",
    "done": "Done",
    "completed": "Done",
    "complete": "Done",
    "finished": "Done",
}

PRIORITY_OPTIONS = ["High", "Medium", "Low", NOT_SPECIFIED]
STATUS_OPTIONS = ["Pending", "In Progress", "Blocked", "Done", NOT_SPECIFIED]
SCOPE_OPTIONS = ["Planned", "Added Mid-Sprint", NOT_SPECIFIED]
SPILLOVER_OPTIONS = ["No", "Moved to Next Sprint"]

_SCOPE_MAP = {
    "planned": "Planned",
    "original": "Planned",
    "originally planned": "Planned",
    "added mid-sprint": "Added Mid-Sprint",
    "added": "Added Mid-Sprint",
    "mid-sprint": "Added Mid-Sprint",
    "unplanned": "Added Mid-Sprint",
    "scope creep": "Added Mid-Sprint",
}

_SPILLOVER_MAP = {
    "no": "No",
    "false": "No",
    "none": "No",
    "yes": "Moved to Next Sprint",
    "true": "Moved to Next Sprint",
    "moved": "Moved to Next Sprint",
    "spillover": "Moved to Next Sprint",
    "moved to next sprint": "Moved to Next Sprint",
}


def _normalize_optional_text(value: Any) -> str:
    """Normalize empty or placeholder values to `'Not specified'`."""
    if value is None:
        return NOT_SPECIFIED
    text = str(value).strip()
    if text.lower() in _MISSING_TOKENS:
        return NOT_SPECIFIED
    return text


def _normalize_string_list(value: Any) -> list[str]:
    """Ensure a field is a clean list of non-empty strings."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("Expected a list of text items.")
    cleaned: list[str] = []
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        if text and text.lower() not in _MISSING_TOKENS:
            cleaned.append(text)
    return cleaned


class ActionItem(BaseModel):
    """A single actionable task extracted from a meeting transcript."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    action_item: str = Field(..., min_length=1, description="Clear description of the task.")
    owner: str = Field(default=NOT_SPECIFIED, description="Person or team responsible.")
    deadline: str = Field(default=NOT_SPECIFIED, description="Due date or timeframe stated.")
    priority: str = Field(default=NOT_SPECIFIED, description="Task priority if stated.")
    status: str = Field(default=NOT_SPECIFIED, description="Current task status if stated.")

    @field_validator("action_item", mode="before")
    @classmethod
    def validate_action_item(cls, value: Any) -> str:
        if value is None:
            raise ValueError("Action item description cannot be null.")
        text = str(value).strip()
        if not text:
            raise ValueError("Action item description cannot be empty.")
        return text

    @field_validator("owner", "deadline", mode="before")
    @classmethod
    def normalize_owner_and_deadline(cls, value: Any) -> str:
        return _normalize_optional_text(value)

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_priority(cls, value: Any) -> str:
        text = _normalize_optional_text(value)
        if text == NOT_SPECIFIED:
            return NOT_SPECIFIED
        return _PRIORITY_MAP.get(text.lower(), text)

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, value: Any) -> str:
        text = _normalize_optional_text(value)
        if text == NOT_SPECIFIED:
            return NOT_SPECIFIED
        return _STATUS_MAP.get(text.lower(), text)


class MeetingExtractionPayload(BaseModel):
    """Validated JSON structure expected directly from the LLM."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    meeting_summary: str = Field(..., min_length=1)
    action_items: list[ActionItem] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    key_decisions: list[str] = Field(default_factory=list)
    follow_ups: list[str] = Field(default_factory=list)

    @field_validator("meeting_summary", mode="before")
    @classmethod
    def validate_summary(cls, value: Any) -> str:
        if value is None or not str(value).strip():
            raise ValueError("meeting_summary must be a non-empty string.")
        return str(value).strip()

    @field_validator("blockers", "key_decisions", "follow_ups", mode="before")
    @classmethod
    def validate_text_lists(cls, value: Any) -> list[str]:
        return _normalize_string_list(value)


class MeetingExtractionResult(MeetingExtractionPayload):
    """Full meeting extraction result enriched with meeting metadata."""

    meeting_title: str = Field(..., min_length=1)
    meeting_date: str = Field(..., min_length=1)


def _normalize_blocker(value: Any) -> str:
    """Normalize empty or placeholder blocker fields to `'None'`."""
    if value is None:
        return "None"
    text = str(value).strip()
    if not text or text.lower() in _MISSING_TOKENS:
        return "None"
    return text


def _normalize_story_points(value: Any) -> int | None:
    """Parse non-negative integer story points or return `None` when missing/invalid."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        if value != value:  # NaN check
            return None
        return int(value) if value >= 0 else None
    if isinstance(value, int):
        return value if value >= 0 else None
    text = str(value).strip()
    if not text or text.lower() in _MISSING_TOKENS:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    if parsed != parsed or parsed < 0:
        return None
    return int(round(parsed))


class TrackedTask(BaseModel):
    """A persistent task stored in the Google Sheets Task Tracker."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    task_id: str = Field(..., min_length=1)
    meeting_title: str = Field(..., min_length=1)
    task_description: str = Field(..., min_length=1)
    owner: str = Field(default=NOT_SPECIFIED)
    deadline: str = Field(default=NOT_SPECIFIED)
    priority: str = Field(default=NOT_SPECIFIED)
    status: str = Field(default=NOT_SPECIFIED)
    blocker: str = Field(default="None")
    created_date: str = Field(..., min_length=1)
    sprint_id: str = Field(default=NOT_SPECIFIED)
    sprint_name: str = Field(default=NOT_SPECIFIED)
    story_points: int | None = Field(default=None)
    completion_date: str = Field(default=NOT_SPECIFIED)
    sprint_scope: str = Field(default=NOT_SPECIFIED)
    spillover: str = Field(default="No")

    @field_validator("owner", "deadline", "sprint_id", "sprint_name", "completion_date", mode="before")
    @classmethod
    def normalize_optional_fields(cls, value: Any) -> str:
        return _normalize_optional_text(value)

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_priority(cls, value: Any) -> str:
        text = _normalize_optional_text(value)
        if text == NOT_SPECIFIED:
            return NOT_SPECIFIED
        return _PRIORITY_MAP.get(text.lower(), text)

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, value: Any) -> str:
        text = _normalize_optional_text(value)
        if text == NOT_SPECIFIED:
            return NOT_SPECIFIED
        return _STATUS_MAP.get(text.lower(), text)

    @field_validator("blocker", mode="before")
    @classmethod
    def normalize_blocker(cls, value: Any) -> str:
        return _normalize_blocker(value)

    @field_validator("story_points", mode="before")
    @classmethod
    def validate_story_points(cls, value: Any) -> int | None:
        return _normalize_story_points(value)

    @field_validator("sprint_scope", mode="before")
    @classmethod
    def normalize_sprint_scope(cls, value: Any) -> str:
        text = _normalize_optional_text(value)
        if text == NOT_SPECIFIED:
            return NOT_SPECIFIED
        return _SCOPE_MAP.get(text.lower(), text)

    @field_validator("spillover", mode="before")
    @classmethod
    def normalize_spillover(cls, value: Any) -> str:
        if value is None:
            return "No"
        text = str(value).strip()
        if not text:
            return "No"
        return _SPILLOVER_MAP.get(text.lower(), "No")


class SprintHealthReportAI(BaseModel):
    """Validated structured JSON output for the AI Sprint Health Report."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    overall_performance: str = Field(..., min_length=1)
    key_observations: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    recommended_next_actions: list[str] = Field(default_factory=list)

    @field_validator("overall_performance", mode="before")
    @classmethod
    def validate_performance(cls, value: Any) -> str:
        if value is None or not str(value).strip():
            raise ValueError("overall_performance must be a non-empty string.")
        return str(value).strip()

    @field_validator("key_observations", "risks", "blockers", "recommended_next_actions", mode="before")
    @classmethod
    def validate_report_lists(cls, value: Any) -> list[str]:
        return _normalize_string_list(value)


class MeetingRecord(BaseModel):
    """A persisted meeting record stored in Google Sheets (`Meetings` tab) or session."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    meeting_id: str = Field(..., min_length=1)
    meeting_title: str = Field(..., min_length=1)
    meeting_date: str = Field(..., min_length=1)
    meeting_summary: str = Field(..., min_length=1)
    key_decisions: list[str] = Field(default_factory=list)
    follow_ups: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    action_item_count: int = Field(default=0, ge=0)

    @field_validator("key_decisions", "follow_ups", "blockers", mode="before")
    @classmethod
    def validate_lists(cls, value: Any) -> list[str]:
        return _normalize_string_list(value)


class StatusAssistantAIResponse(BaseModel):
    """Validated structured JSON response returned by the AI Status Assistant."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    answer: str = Field(..., min_length=1)
    information_found: bool = Field(default=True)
    cited_task_ids: list[str] = Field(default_factory=list)
    cited_meetings: list[str] = Field(default_factory=list)
    cited_sprints: list[str] = Field(default_factory=list)

    @field_validator("answer", mode="before")
    @classmethod
    def validate_answer(cls, value: Any) -> str:
        if value is None or not str(value).strip():
            raise ValueError("answer must be a non-empty string.")
        return str(value).strip()

    @field_validator("cited_task_ids", "cited_meetings", "cited_sprints", mode="before")
    @classmethod
    def validate_citations(cls, value: Any) -> list[str]:
        return _normalize_string_list(value)
