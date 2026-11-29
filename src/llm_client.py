"""LLM integration and strict JSON response validation."""

from __future__ import annotations

import json
import re
import time
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from src.config import AppConfig
from src.models import (
    MeetingExtractionPayload,
    MeetingExtractionResult,
    SprintHealthReportAI,
    StatusAssistantAIResponse,
    TrackedTask,
)
from src.prompts import (
    SPRINT_REPORT_SYSTEM_PROMPT,
    STATUS_ASSISTANT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_sprint_report_prompt,
    build_status_assistant_prompt,
    build_user_prompt,
)
from src.status_assistant import (
    RetrievedStatusContext,
    StatusAssistantResult,
    finalize_assistant_result,
)

ModelT = TypeVar("ModelT", bound=BaseModel)


class ExtractionError(Exception):
    """Base error raised during LLM extraction or report generation."""


class ConfigurationError(ExtractionError):
    """Raised when the API key or provider configuration is missing or invalid."""


class LLMAPIError(ExtractionError):
    """Raised when the upstream LLM API fails (auth, rate limit, network, etc.)."""


class MalformedResponseError(ExtractionError):
    """Raised when the LLM output is not valid JSON or fails schema validation."""

    def __init__(self, message: str, raw_response: str = "") -> None:
        super().__init__(message)
        self.raw_response = raw_response


def _strip_code_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` markdown fences around JSON text."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _parse_json_model(raw_text: str, model_cls: type[ModelT]) -> ModelT:
    """Parse raw LLM text as JSON and validate against a Pydantic model."""
    if not raw_text or not raw_text.strip():
        raise MalformedResponseError("The model returned an empty response.", raw_response=raw_text or "")

    candidate = _strip_code_fences(raw_text)

    try:
        parsed: Any = json.loads(candidate)
    except json.JSONDecodeError as exc:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                raise MalformedResponseError(
                    f"The model response was not valid JSON: {exc.msg}.",
                    raw_response=raw_text,
                ) from exc
        else:
            raise MalformedResponseError(
                f"The model response was not valid JSON: {exc.msg}.",
                raw_response=raw_text,
            ) from exc

    if not isinstance(parsed, dict):
        raise MalformedResponseError(
            "Expected a JSON object at the top level of the model response.",
            raw_response=raw_text,
        )

    try:
        return model_cls.model_validate(parsed)
    except ValidationError as exc:
        raise MalformedResponseError(
            f"The model response did not match the required schema: {exc.errors()[0]['msg']}",
            raw_response=raw_text,
        ) from exc


def parse_and_validate_response(
    raw_text: str,
    meeting_title: str,
    meeting_date: str,
) -> MeetingExtractionResult:
    """Parse raw LLM text into JSON and validate it as a `MeetingExtractionResult`."""
    payload = _parse_json_model(raw_text, MeetingExtractionPayload)
    return MeetingExtractionResult(
        meeting_title=meeting_title.strip(),
        meeting_date=meeting_date.strip(),
        **payload.model_dump(),
    )


def parse_and_validate_sprint_report(raw_text: str) -> SprintHealthReportAI:
    """Parse raw LLM text into JSON and validate it as a `SprintHealthReportAI`."""
    return _parse_json_model(raw_text, SprintHealthReportAI)


def parse_and_validate_status_answer(raw_text: str) -> StatusAssistantAIResponse:
    """Parse raw LLM text into JSON and validate it as a `StatusAssistantAIResponse`."""
    return _parse_json_model(raw_text, StatusAssistantAIResponse)


def _call_openai(config: AppConfig, system_prompt: str, user_prompt: str) -> str:
    """Call OpenAI Chat Completions API with JSON mode enabled."""
    try:
        from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError
    except ImportError as exc:
        raise ConfigurationError("The `openai` package is not installed. Run `pip install -r requirements.txt`.") from exc

    try:
        client = OpenAI(api_key=config.api_key, timeout=45.0)
        response = client.chat.completions.create(
            model=config.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        return content or ""
    except AuthenticationError as exc:
        raise ConfigurationError("OpenAI rejected the API key. Check your `OPENAI_API_KEY` secret.") from exc
    except RateLimitError as exc:
        raise LLMAPIError("OpenAI rate limit or quota exceeded. Please wait a moment and try again.") from exc
    except APIConnectionError as exc:
        raise LLMAPIError("Could not reach the OpenAI API. Check your internet connection.") from exc
    except APIError as exc:
        raise LLMAPIError(f"OpenAI API error: {exc.message}") from exc
    except Exception as exc:
        raise LLMAPIError(f"Unexpected error calling OpenAI: {exc}") from exc


def _call_gemini(config: AppConfig, system_prompt: str, user_prompt: str) -> str:
    """Call Google Gemini API with structured JSON MIME type."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ConfigurationError(
            "The `google-genai` package is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    client = genai.Client(
        api_key=config.api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=config.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            return response.text or ""
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            lowered = msg.lower()
            if "api key" in lowered or "permission_denied" in lowered or "401" in lowered or "403" in lowered:
                raise ConfigurationError("Gemini rejected the API key. Check your `GEMINI_API_KEY` secret.") from exc
            is_transient = "503" in lowered or "unavailable" in lowered or "high demand" in lowered
            if is_transient and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            if is_transient:
                raise LLMAPIError(
                    "Gemini servers are temporarily busy (503). Please wait a few seconds and try again."
                ) from exc
            if "quota" in lowered or "429" in lowered or "resource_exhausted" in lowered:
                raise LLMAPIError("Gemini rate limit or quota exceeded. Please wait a moment and try again.") from exc
            raise LLMAPIError(f"Gemini API error: {msg}") from exc

    raise LLMAPIError(f"Gemini API error: {last_exc}")


def _call_llm_json(config: AppConfig | None, system_prompt: str, user_prompt: str) -> str:
    """Route a structured JSON generation request to the configured LLM provider."""
    if config is None:
        raise ConfigurationError(
            "No valid API key found. Add `OPENAI_API_KEY` or `GEMINI_API_KEY` to "
            "`.streamlit/secrets.toml` or your `.env` file."
        )

    if config.provider == "openai":
        return _call_openai(config, system_prompt, user_prompt)
    if config.provider == "gemini":
        return _call_gemini(config, system_prompt, user_prompt)
    raise ConfigurationError(f"Unsupported LLM provider: {config.provider}")


def extract_meeting_insights(
    *,
    config: AppConfig | None,
    meeting_title: str,
    meeting_date: str,
    transcript: str,
) -> MeetingExtractionResult:
    """Extract and validate structured meeting insights using the configured LLM."""
    user_prompt = build_user_prompt(meeting_title, meeting_date, transcript)
    raw_text = _call_llm_json(config, SYSTEM_PROMPT, user_prompt)
    return parse_and_validate_response(
        raw_text=raw_text,
        meeting_title=meeting_title,
        meeting_date=meeting_date,
    )


def generate_sprint_health_report(
    *,
    config: AppConfig | None,
    metrics_payload: dict[str, Any],
    sprint_tasks: list[TrackedTask],
) -> SprintHealthReportAI:
    """Generate a grounded AI Sprint Health Report from calculated metrics and tasks."""
    metrics_json = json.dumps(metrics_payload, indent=2)
    tasks_json = json.dumps([t.model_dump() for t in sprint_tasks], indent=2)
    user_prompt = build_sprint_report_prompt(metrics_json, tasks_json)
    raw_text = _call_llm_json(config, SPRINT_REPORT_SYSTEM_PROMPT, user_prompt)
    return parse_and_validate_sprint_report(raw_text)


def answer_status_question(
    *,
    config: AppConfig | None,
    retrieved: RetrievedStatusContext,
    recent_history: list[dict[str, str]] | None = None,
) -> StatusAssistantResult:
    """Generate a grounded natural-language answer for the AI Product Status Assistant."""
    if not retrieved.has_any_data:
        return StatusAssistantResult(
            answer=(
                "I could not find any task or meeting records yet. Extract a meeting in **Meeting "
                "Action-Item Extractor**, sync from **Google Sheets**, or switch to **Sample Data** "
                "to test questions."
            ),
            information_found=False,
            sources_used=retrieved.sources_selected,
            cited_task_ids=[],
            cited_meetings=[],
            cited_sprints=[],
            supporting_tasks=[],
            supporting_meetings=[],
            computed_facts=retrieved.computed_facts,
        )

    computed_facts_json = json.dumps(retrieved.computed_facts, indent=2)
    tasks_json = json.dumps([t.model_dump() for t in retrieved.matched_tasks], indent=2)
    meetings_json = json.dumps([m.model_dump() for m in retrieved.matched_meetings], indent=2)

    user_prompt = build_status_assistant_prompt(
        question=retrieved.question,
        computed_facts_json=computed_facts_json,
        tasks_json=tasks_json,
        meetings_json=meetings_json,
        recent_history=recent_history,
    )
    raw_text = _call_llm_json(config, STATUS_ASSISTANT_SYSTEM_PROMPT, user_prompt)
    ai_response = parse_and_validate_status_answer(raw_text)
    return finalize_assistant_result(ai_response, retrieved)
