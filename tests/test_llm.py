import pytest

from doccompass import llm
from doccompass.config import Settings

SETTINGS = Settings(provider="ollama", model="test-model", ollama_host="http://x")


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def test_parse_json_variants():
    assert llm.parse_json('{"a": 1}') == {"a": 1}
    assert llm.parse_json('```json\n[1, 2]\n```') == [1, 2]
    assert llm.parse_json('Sure! Here it is: {"a": 1} Hope that helps') == {"a": 1}
    with pytest.raises(ValueError):
        llm.parse_json("no json here")


def test_retries_on_rate_limit_then_caches(monkeypatch):
    calls = []

    def flaky(prompt, system, max_tokens, s):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return "ok"

    monkeypatch.setattr(llm, "_ollama", flaky)
    assert llm.complete("hi", settings=SETTINGS) == "ok"
    assert len(calls) == 3
    assert llm.complete("hi", settings=SETTINGS) == "ok"  # served from cache
    assert len(calls) == 3


def test_retries_on_dropped_connection(monkeypatch):
    class RemoteProtocolError(Exception):
        pass

    calls = []

    def flaky(prompt, system, max_tokens, s):
        calls.append(1)
        if len(calls) == 1:
            raise RemoteProtocolError("Server disconnected without sending a response.")
        return "ok"

    monkeypatch.setattr(llm, "_ollama", flaky)
    assert llm.complete("hello", settings=SETTINGS) == "ok"
    assert len(calls) == 2


def test_non_retryable_error_fails_fast(monkeypatch):
    calls = []

    def broken(prompt, system, max_tokens, s):
        calls.append(1)
        raise RuntimeError("invalid API key")

    monkeypatch.setattr(llm, "_ollama", broken)
    with pytest.raises(llm.LLMError, match="invalid API key"):
        llm.complete("hi", settings=SETTINGS)
    assert len(calls) == 1


def test_complete_json_retries_once_on_bad_json(monkeypatch):
    replies = iter(["not json", '{"x": 2}'])
    monkeypatch.setattr(llm, "_ollama", lambda *a: next(replies))
    assert llm.complete_json("give json", settings=SETTINGS) == {"x": 2}
