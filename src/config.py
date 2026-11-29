"""Secure configuration loader for ProductOps AI.

Reads LLM API keys and Google Sheets service-account credentials from
Streamlit secrets first, then falls back to environment variables (including a
local `.env` file when present). Never hardcodes credentials in source code.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

load_dotenv()

ProviderName = Literal["openai", "gemini"]

DEFAULT_MODELS: dict[ProviderName, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
}

DEFAULT_WORKSHEET_NAME = "Tasks"

_PLACEHOLDER_PREFIXES = ("your_", "sk-your", "replace_", "example_")
_SHEET_URL_PATTERN = re.compile(r"/spreadsheets/d/([a-zA-Z0-9-_]+)")


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime configuration for the LLM extractor."""

    provider: ProviderName
    api_key: str
    model: str


@dataclass(frozen=True)
class SheetsConfig:
    """Resolved runtime configuration for the Google Sheets task tracker."""

    sheet_id: str
    worksheet_name: str
    service_account_info: dict[str, Any]

    @property
    def sheet_url(self) -> str:
        """Direct browser URL for the connected Google Sheet."""
        return f"https://docs.google.com/spreadsheets/d/{self.sheet_id}/edit"


def _is_usable_secret(value: str | None) -> bool:
    """Return True if a secret value is non-empty and not a template placeholder."""
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def _read_setting(key: str) -> str | None:
    """Read a string setting from `st.secrets` if available, else from `os.environ`."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = st.secrets[key]
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        # Running outside Streamlit or `.streamlit/secrets.toml` is absent.
        pass

    env_val = os.getenv(key)
    return env_val.strip() if env_val and env_val.strip() else None


def extract_sheet_id(raw_value: str) -> str:
    """Accept either a raw Google Sheet ID or a full Google Sheets URL."""
    cleaned = raw_value.strip()
    match = _SHEET_URL_PATTERN.search(cleaned)
    if match:
        return match.group(1)
    return cleaned


def _read_service_account_info() -> dict[str, Any] | None:
    """Load Google service-account JSON from `st.secrets` or environment variables."""
    try:
        import streamlit as st

        if "gcp_service_account" in st.secrets:
            raw_section = st.secrets["gcp_service_account"]
            info = dict(raw_section)
            if _is_usable_service_account(info):
                return info
    except Exception:
        pass

    raw_json = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON")
    if raw_json and raw_json.strip():
        try:
            info = json.loads(raw_json)
            if isinstance(info, dict) and _is_usable_service_account(info):
                return info
        except json.JSONDecodeError:
            return None

    json_file = _read_setting("GOOGLE_SERVICE_ACCOUNT_FILE") or _read_setting(
        "GOOGLE_APPLICATION_CREDENTIALS"
    )
    if json_file and json_file.strip():
        path = Path(json_file.strip())
        if path.is_file():
            try:
                info = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(info, dict) and _is_usable_service_account(info):
                    return info
            except (OSError, json.JSONDecodeError):
                return None

    return None


def _is_usable_service_account(info: dict[str, Any]) -> bool:
    """Verify required service-account fields exist and are not placeholder strings."""
    client_email = str(info.get("client_email", "")).strip()
    private_key = str(info.get("private_key", "")).strip()
    if not client_email or not private_key:
        return False
    if "YOUR_KEY_HERE" in private_key or "your-service-account" in client_email:
        return False
    return "BEGIN PRIVATE KEY" in private_key


def get_available_providers() -> list[ProviderName]:
    """Return providers that currently have a usable API key configured."""
    available: list[ProviderName] = []
    if _is_usable_secret(_read_setting("OPENAI_API_KEY")):
        available.append("openai")
    if _is_usable_secret(_read_setting("GEMINI_API_KEY")):
        available.append("gemini")
    return available


def load_llm_config(preferred_provider: str | None = None) -> AppConfig | None:
    """Load the active provider, API key, and model name.

    Returns `None` if no valid API key is configured for the selected provider.
    """
    raw_provider = (preferred_provider or _read_setting("LLM_PROVIDER") or "").lower()

    if raw_provider in ("openai", "gemini"):
        provider: ProviderName = raw_provider  # type: ignore[assignment]
    else:
        available = get_available_providers()
        if not available:
            return None
        provider = available[0]

    key_name = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY"
    model_env_name = "OPENAI_MODEL" if provider == "openai" else "GEMINI_MODEL"

    api_key = _read_setting(key_name)
    if not _is_usable_secret(api_key):
        return None

    model = _read_setting(model_env_name) or DEFAULT_MODELS[provider]
    return AppConfig(provider=provider, api_key=api_key, model=model)  # type: ignore[arg-type]


def load_sheets_config() -> SheetsConfig | None:
    """Load Google Sheets ID, worksheet name, and service-account credentials.

    Returns `None` when Google Sheets integration is not yet configured.
    """
    raw_sheet_id = _read_setting("GOOGLE_SHEET_ID")
    if not _is_usable_secret(raw_sheet_id):
        return None

    sheet_id = extract_sheet_id(raw_sheet_id)  # type: ignore[arg-type]
    if not _is_usable_secret(sheet_id):
        return None

    service_account_info = _read_service_account_info()
    if not service_account_info:
        return None

    worksheet_name = _read_setting("GOOGLE_WORKSHEET_NAME") or DEFAULT_WORKSHEET_NAME
    return SheetsConfig(
        sheet_id=sheet_id,
        worksheet_name=worksheet_name,
        service_account_info=service_account_info,
    )
