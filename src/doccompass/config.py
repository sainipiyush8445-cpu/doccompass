"""Settings loaded from environment variables (and the .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

SUPPORTED_PROVIDERS = ("anthropic", "openai", "gemini", "ollama")

# Defaults only where we can name a sensible one. For other providers,
# set LLM_MODEL in .env from the provider's own model list.
DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "ollama": "llama3.2",
}

# Environment variable that must hold the API key for each provider.
API_KEY_VARS = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "ollama": (),
}


class ConfigError(ValueError):
    """Raised when the configuration in .env is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    ollama_host: str


def get_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ConfigError(
            f"LLM_PROVIDER='{provider}' is not supported. "
            f"Use one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS.get(provider, "")
    if not model:
        raise ConfigError(
            f"Set LLM_MODEL in .env for provider '{provider}' "
            "(copy a model name from your provider's model list)."
        )

    key_vars = API_KEY_VARS[provider]
    if key_vars and not any(os.getenv(v, "").strip() for v in key_vars):
        raise ConfigError(f"Set {key_vars[0]} in .env to use provider '{provider}'.")

    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/")
    return Settings(provider=provider, model=model, ollama_host=ollama_host)
