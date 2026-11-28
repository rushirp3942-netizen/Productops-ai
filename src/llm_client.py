"""LLM integration and strict JSON response validation."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from src.config import AppConfig
from src.models import MeetingExtractionPayload, MeetingExtractionResult
from src.prompts import SYSTEM_PROMPT, build_user_prompt


class ExtractionError(Exception):
    """Base error raised during meeting extraction."""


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


def parse_and_validate_response(
    raw_text: str,
    meeting_title: str,
    meeting_date: str,
) -> MeetingExtractionResult:
    """Parse raw LLM text into JSON and validate it with Pydantic.

    Raises `MalformedResponseError` if the text cannot be parsed or violates
    the expected schema.
    """
    if not raw_text or not raw_text.strip():
        raise MalformedResponseError("The model returned an empty response.", raw_response=raw_text or "")

    candidate = _strip_code_fences(raw_text)

    try:
        parsed: Any = json.loads(candidate)
    except json.JSONDecodeError as exc:
        # Fallback: try extracting the outermost JSON object if extra prose surrounded it.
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
        payload = MeetingExtractionPayload.model_validate(parsed)
    except ValidationError as exc:
        raise MalformedResponseError(
            f"The model response did not match the required schema: {exc.errors()[0]['msg']}",
            raw_response=raw_text,
        ) from exc

    return MeetingExtractionResult(
        meeting_title=meeting_title.strip(),
        meeting_date=meeting_date.strip(),
        **payload.model_dump(),
    )


def _call_openai(config: AppConfig, user_prompt: str) -> str:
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
                {"role": "system", "content": SYSTEM_PROMPT},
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


def _call_gemini(config: AppConfig, user_prompt: str) -> str:
    """Call Google Gemini API with structured JSON MIME type."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ConfigurationError(
            "The `google-genai` package is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    try:
        client = genai.Client(
            api_key=config.api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        response = client.models.generate_content(
            model=config.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        return response.text or ""
    except Exception as exc:
        msg = str(exc)
        lowered = msg.lower()
        if "api key" in lowered or "permission_denied" in lowered or "401" in lowered or "403" in lowered:
            raise ConfigurationError("Gemini rejected the API key. Check your `GEMINI_API_KEY` secret.") from exc
        if "quota" in lowered or "429" in lowered or "resource_exhausted" in lowered:
            raise LLMAPIError("Gemini rate limit or quota exceeded. Please wait a moment and try again.") from exc
        raise LLMAPIError(f"Gemini API error: {msg}") from exc


def extract_meeting_insights(
    *,
    config: AppConfig | None,
    meeting_title: str,
    meeting_date: str,
    transcript: str,
) -> MeetingExtractionResult:
    """Extract and validate structured meeting insights using the configured LLM."""
    if config is None:
        raise ConfigurationError(
            "No valid API key found. Add `OPENAI_API_KEY` or `GEMINI_API_KEY` to "
            "`.streamlit/secrets.toml` or your `.env` file."
        )

    user_prompt = build_user_prompt(meeting_title, meeting_date, transcript)

    if config.provider == "openai":
        raw_text = _call_openai(config, user_prompt)
    elif config.provider == "gemini":
        raw_text = _call_gemini(config, user_prompt)
    else:
        raise ConfigurationError(f"Unsupported LLM provider: {config.provider}")

    return parse_and_validate_response(
        raw_text=raw_text,
        meeting_title=meeting_title,
        meeting_date=meeting_date,
    )
