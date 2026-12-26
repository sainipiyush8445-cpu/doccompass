"""Phase 2: ask a question about an indexed document.

Usage:
    python scripts/ask.py wipro-2026 "What dividend did Wipro pay this year?"
    python scripts/ask.py infosys-2026 "How many employees does Infosys have?" --verbose
    python scripts/ask.py wipro-2026 "..." --json        # machine-readable output

The document id is the tree file name in data/trees (build it first with
scripts/build_index.py).
"""

import argparse
import sys
import textwrap
import time

from doccompass.config import ConfigError, get_settings
from doccompass.llm import LLMError, complete_json
from doccompass.retrieval import Document, ask
from doccompass.retrieval.navigator import MAX_STEPS, answer_to_json

ICONS = {"open": "📂", "read": "📖", "search": "🔎", "answer": "✅", "?": "⚠️"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Ask a question about an indexed document.")
    ap.add_argument("doc", help="document id, e.g. wipro-2026")
    ap.add_argument("question")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--verbose", action="store_true", help="show the model's reasoning at each step")
    ap.add_argument("--json", action="store_true", help="print the answer as JSON")
    args = ap.parse_args()

    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f"❌ Config problem: {exc}")
        return 1
    try:
        doc = Document.load(args.doc)
    except FileNotFoundError as exc:
        print(f"❌ {exc}")
        return 1

    def llm_json(prompt, **kw):
        return complete_json(prompt, settings=settings, **kw)

    def show_step(step):
        if args.json:
            return
        target = f" {step.target}" if step.target else ""
        detail = f"  → {step.observation}" if step.observation else ""
        print(f"  {ICONS.get(step.action, '•')} {step.action}{target}{detail}")
        if args.verbose and step.thought:
            print(textwrap.indent(textwrap.fill(step.thought, 86), "       💭 "))

    if not args.json:
        print(f"Question: {args.question}\n")
    start = time.perf_counter()
    try:
        result = ask(doc, args.question, llm_json, max_steps=args.max_steps, on_step=show_step)
    except LLMError as exc:
        print(f"❌ {exc}")
        return 1
    finally:
        doc.close()
    took = time.perf_counter() - start

    if args.json:
        print(answer_to_json(result))
        return 0

    print()
    if result.path:
        print("Path:    " + " → ".join(result.path))
    print("Answer:  " + textwrap.fill(result.answer, 90, subsequent_indent="         "))
    if result.sources:
        print("Sources:")
        for s in result.sources:
            printed = f", printed p.{s.printed_page}" if s.printed_page else ""
            check = "" if s.verified else "  (⚠️ not read by the model)"
            print(f"  - PDF p.{s.pdf_page}{printed}: [{s.node_id}] {s.title}{check}")
    print(f"Confidence: {result.confidence}  |  LLM calls: {result.llm_calls}  |  {took:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
