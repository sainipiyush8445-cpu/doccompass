"""One function, `complete()`, that calls whichever LLM is set in .env.

The rest of DocCompass only ever calls `complete()`, so switching providers
is a one-line change in .env. Provider SDKs are imported lazily, so you only
need the one you actually use installed.
"""

from __future__ import annotations

from .config import Settings, get_settings


class LLMError(RuntimeError):
    """Raised when the LLM call fails."""


def complete(
    prompt: str,
    system: str | None = None,
    max_tokens: int = 1024,
    settings: Settings | None = None,
) -> str:
    """Send a single prompt and return the model's text reply."""
    s = settings or get_settings()
    handlers = {
        "anthropic": _anthropic,
        "openai": _openai,
        "gemini": _gemini,
        "ollama": _ollama,
    }
    try:
        return handlers[s.provider](prompt, system, max_tokens, s).strip()
    except LLMError:
        raise
    except Exception as exc:  # surface a clear message whatever the SDK raised
        raise LLMError(f"{s.provider} call failed ({type(exc).__name__}): {exc}") from exc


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

    client = OpenAI()  # reads OPENAI_API_KEY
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
