"""Call whichever LLM is set in .env.

- `complete()`      : prompt in, text out
- `complete_json()` : prompt in, parsed JSON out

Both retry automatically on rate limits (common on free tiers) and cache
answers on disk, so re-running the same step costs nothing. Provider SDKs
are imported lazily: only the one you use needs to be installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from .config import Settings, get_settings


class LLMError(RuntimeError):
    """Raised when the LLM call fails."""


# Errors worth retrying: rate limits, overloaded servers, and dropped or
# timed-out connections. Checked against the error message and its type name.
RETRYABLE = (
    "429", "rate", "quota", "resource_exhausted",
    "500", "502", "503", "504", "internal", "overloaded", "unavailable",
    "timeout", "timed out", "disconnected", "connection", "reset", "remoteprotocol",
)
BACKOFF_SECONDS = (5, 10, 20, 40, 60, 60)
CACHE_DIR = Path(os.getenv("DOCCOMPASS_CACHE", "data/cache/llm"))


def complete(
    prompt: str,
    system: str | None = None,
    max_tokens: int = 1024,
    settings: Settings | None = None,
    use_cache: bool = True,
) -> str:
    """Send a single prompt and return the model's text reply."""
    s = settings or get_settings()

    key = _cache_key(s, prompt, system, max_tokens)
    if use_cache and (cached := _cache_get(key)) is not None:
        return cached

    handlers = {"anthropic": _anthropic, "openai": _openai, "gemini": _gemini, "ollama": _ollama}
    last_error: Exception | None = None
    for attempt, wait in enumerate((0, *BACKOFF_SECONDS)):
        if wait:
            print(f"    ({type(last_error).__name__}: waiting {wait}s before retry {attempt}/{len(BACKOFF_SECONDS)})")
            time.sleep(wait)
        try:
            text = handlers[s.provider](prompt, system, max_tokens, s).strip()
            if use_cache:
                _cache_put(key, text)
            return text
        except LLMError:
            raise
        except Exception as exc:  # SDKs raise their own types; inspect the message
            last_error = exc
            detail = f"{type(exc).__name__} {exc}".lower()
            if not any(word in detail for word in RETRYABLE):
                break
    raise LLMError(
        f"{s.provider} call failed ({type(last_error).__name__}): {last_error}"
    ) from last_error


def complete_json(
    prompt: str,
    system: str | None = None,
    max_tokens: int = 2048,
    settings: Settings | None = None,
    use_cache: bool = True,
):
    """Like complete(), but parse the reply as JSON (one retry if it isn't)."""
    reply = complete(prompt, system, max_tokens, settings, use_cache=use_cache)
    try:
        return parse_json(reply)
    except ValueError:
        reply = complete(
            prompt + "\n\nIMPORTANT: reply with valid JSON only, no other text.",
            system, max_tokens, settings, use_cache=False,
        )
        return parse_json(reply)


def parse_json(text: str):
    """Parse JSON from an LLM reply, tolerating ```json fences and extra words."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if starts:
        start = min(starts)
        end = max(text.rfind("}"), text.rfind("]"))
        if end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError(f"LLM reply is not valid JSON: {text[:200]!r}")


# ---- cache -----------------------------------------------------------------

def _cache_key(s: Settings, prompt: str, system: str | None, max_tokens: int) -> str:
    raw = json.dumps([s.provider, s.model, system, prompt, max_tokens])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> str | None:
    path = CACHE_DIR / f"{key}.txt"
    return path.read_text(encoding="utf-8") if path.exists() else None


def _cache_put(key: str, text: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{key}.txt").write_text(text, encoding="utf-8")


# ---- providers -------------------------------------------------------------

def _messages(prompt: str, system: str | None) -> list[dict]:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _anthropic(prompt: str, system: str | None, max_tokens: int, s: Settings) -> str:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    kwargs = {
        "model": s.model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return "".join(block.text for block in resp.content if block.type == "text")


def _openai(prompt: str, system: str | None, max_tokens: int, s: Settings) -> str:
    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY (and OPENAI_BASE_URL, e.g. for Groq)
    resp = client.chat.completions.create(
        model=s.model,
        messages=_messages(prompt, system),
        max_completion_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def _gemini(prompt: str, system: str | None, max_tokens: int, s: Settings) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client()  # reads GEMINI_API_KEY or GOOGLE_API_KEY
    resp = client.models.generate_content(
        model=s.model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
        ),
    )
    return resp.text or ""


def _ollama(prompt: str, system: str | None, max_tokens: int, s: Settings) -> str:
    import httpx

    try:
        r = httpx.post(
            f"{s.ollama_host}/api/chat",
            json={
                "model": s.model,
                "messages": _messages(prompt, system),
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            timeout=300,
        )
    except httpx.ConnectError as exc:
        raise LLMError(
            f"Could not reach Ollama at {s.ollama_host}. Is `ollama serve` running?"
        ) from exc
    r.raise_for_status()
    return r.json()["message"]["content"]
