import pytest

from doccompass.config import ConfigError, get_settings


def _clear(monkeypatch):
    for var in (
        "LLM_PROVIDER", "LLM_MODEL", "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OLLAMA_HOST",
    ):
        monkeypatch.delenv(var, raising=False)


def test_anthropic_default_model(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    s = get_settings()
    assert s.provider == "anthropic"
    assert s.model == "claude-haiku-5-5"


def test_ollama_needs_no_key(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    s = get_settings()
    assert s.model == "llama3.2"
    assert s.ollama_host == "http://localhost:11434"


def test_unknown_provider_rejected(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ConfigError):
        get_settings()


def test_missing_key_rejected(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        get_settings()


def test_openai_requires_model(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        get_settings()
