"""Phase 0 check: can DocCompass talk to your LLM?

Usage:
    python scripts/test_llm.py
"""

import sys
import time

from doccompass.config import ConfigError, get_settings
from doccompass.llm import LLMError, complete


def main() -> int:
    try:
        s = get_settings()
    except ConfigError as exc:
        print(f"❌ Config problem: {exc}")
        return 1

    print(f"Provider: {s.provider}")
    print(f"Model:    {s.model}")
    print("Sending test prompt...")

    start = time.perf_counter()
    try:
        reply = complete("Reply with exactly this sentence: DocCompass is ready.", max_tokens=50)
    except LLMError as exc:
        print(f"❌ {exc}")
        return 1
    elapsed = time.perf_counter() - start

    print(f"Reply:    {reply}")
    print(f"✅ LLM connection works ({elapsed:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
