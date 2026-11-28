"""Secure configuration loader for ProductOps AI.

Reads API keys and provider settings from Streamlit secrets first, then falls
back to environment variables (including a local `.env` file when present).
Never hardcodes credentials in source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

ProviderName = Literal["openai", "gemini"]

DEFAULT_MODELS: dict[ProviderName, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
}

_PLACEHOLDER_PREFIXES = ("your_", "sk-your", "replace_", "example_")


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime configuration for the LLM extractor."""

    provider: ProviderName
    api_key: str
    model: str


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
    """Read a setting from `st.secrets` if available, else from `os.environ`."""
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
