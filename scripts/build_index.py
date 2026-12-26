"""Phase 1: build a tree index for a PDF.

Usage:
    python scripts/build_index.py data/pdfs/infosys-2026.pdf
    python scripts/build_index.py data/pdfs/wipro-2026.pdf
    python scripts/build_index.py data/pdfs/x.pdf --no-summaries      # structure only, no LLM
    python scripts/build_index.py data/pdfs/x.pdf --strategy headings  # force a strategy
    python scripts/build_index.py data/pdfs/x.pdf --contents-page 3    # point at the Contents page

Output: data/trees/<pdf name>.json
LLM answers are cached in data/cache/llm, so re-running is free and fast.
"""

import argparse
import sys
import time
from pathlib import Path

import pymupdf

from doccompass.config import ConfigError, get_settings
from doccompass.indexer import build_tree, save_tree, summarize_tree
from doccompass.indexer.builder import STRATEGIES
from doccompass.llm import LLMError, complete_json


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a DocCompass tree index for a PDF.")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out", type=Path, help="output JSON (default: data/trees/<name>.json)")
    ap.add_argument("--strategy", choices=STRATEGIES, default="auto")
    ap.add_argument("--contents-page", type=int, help="1-based PDF page of the printed Contents")
    ap.add_argument("--no-summaries", action="store_true", help="skip LLM summaries")
    ap.add_argument("--no-subsections", action="store_true", help="top-level structure only")
    args = ap.parse_args()

    if not args.pdf.exists():
        print(f"❌ File not found: {args.pdf}")
        return 1
    out = args.out or Path("data/trees") / f"{args.pdf.stem}.json"

    needs_llm = not args.no_summaries or args.strategy in ("auto", "contents")
    settings = None
    if needs_llm:
        try:
            settings = get_settings()
        except ConfigError as exc:
            if not args.no_summaries:
                print(f"❌ Config problem: {exc}\n   (or run with --no-summaries)")
                return 1
            settings = None

    def llm_json(prompt, **kw):
        return complete_json(prompt, settings=settings, **kw)

    start = time.perf_counter()
    print(f"Indexing {args.pdf.name}")
    try:
        meta, root = build_tree(
            args.pdf,
            llm_json=llm_json if settings else None,
            strategy=args.strategy,
            contents_page=args.contents_page,
            subsections=not args.no_subsections,
        )
    except LLMError as exc:
        print(f"❌ LLM error while reading the Contents page: {exc}")
        return 1

    if meta["node_count"] <= 1:
        print("❌ Found no structure in this PDF. Try --strategy headings or --contents-page N.")
        return 1

    if not args.no_summaries:
        meta["model"] = f"{settings.provider}/{settings.model}"
        print(f"Writing summaries for {meta['node_count']} nodes with {meta['model']}...")
        try:
            with pymupdf.open(args.pdf) as doc:
                calls = summarize_tree(doc, root, llm_json, meta["title"])
            print(f"  LLM calls: {calls}")
        except LLMError as exc:
            missing = sum(1 for n in root.walk() if not n.summary)
            save_tree(out, meta, root)
            print(f"⚠️  Stopped early: {exc}")
            print(f"   Saved partial tree to {out} ({missing} nodes still without a summary).")
            print("   Run the same command again later: finished summaries are cached and free.")
            return 1

    save_tree(out, meta, root)
    took = time.perf_counter() - start
    missing = sum(1 for n in root.walk() if not n.summary)
    print(f"✅ Saved {out}  ({meta['node_count']} nodes, strategy: {meta['strategy']}, {took:.0f}s)")
    if not args.no_summaries and missing:
        print(f"   {missing} nodes have no summary (the model skipped them). Re-run to retry.")
    print(f"   View it with: python scripts/show_tree.py {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
