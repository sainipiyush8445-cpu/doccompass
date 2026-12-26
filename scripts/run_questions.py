"""Run a set of test questions and check the answers.

Usage:
    python scripts/run_questions.py data/questions/smoke.json

Each question in the file can say what a correct answer contains:
    {"doc": "wipro-2026", "question": "...", "expect": ["20,977"], "expect_pages": [97]}

- expect       : text that must appear in the answer (commas/spaces ignored)
- expect_pages : PDF pages known to hold the answer (optional)

A citation counts as correct if it is one of expect_pages, or if the cited page's
own text contains every expect value (checked automatically: a "grounded" citation).

Results are saved to data/results/<questions file name>.json.
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from doccompass.config import ConfigError, get_settings
from doccompass.llm import LLMError, complete_json
from doccompass.retrieval import Document, ask


def norm(text: str) -> str:
    return re.sub(r"[\s,]", "", text.lower())


def main() -> int:
    ap = argparse.ArgumentParser(description="Run test questions against indexed documents.")
    ap.add_argument("questions", type=Path)
    ap.add_argument("--out", type=Path, help="default: data/results/<name>.json")
    args = ap.parse_args()

    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f"❌ Config problem: {exc}")
        return 1
    items = json.loads(args.questions.read_text(encoding="utf-8"))
    out = args.out or Path("data/results") / f"{args.questions.stem}.json"

    def llm_json(prompt, **kw):
        return complete_json(prompt, settings=settings, **kw)

    docs: dict[str, Document] = {}
    results = []
    for i, item in enumerate(items, 1):
        print(f"\n[{i}/{len(items)}] {item['doc']}: {item['question']}")
        if item["doc"] not in docs:
            docs[item["doc"]] = Document.load(item["doc"])
        start = time.perf_counter()
        try:
            answer = ask(docs[item["doc"]], item["question"], llm_json,
                         on_step=lambda s: print(f"    {s.action} {s.target}".rstrip()))
        except LLMError as exc:
            print(f"    ❌ {exc}")
            results.append({**item, "error": str(exc)})
            continue
        took = time.perf_counter() - start

        expect = item.get("expect", [])
        answer_ok = all(norm(e) in norm(answer.answer) for e in expect) if expect else None
        cited = {s.pdf_page for s in answer.sources}
        expect_pages = set(item.get("expect_pages", []))
        doc = docs[item["doc"]]
        grounded = bool(expect) and any(
            all(norm(e) in norm(doc.page_text(p)) for e in expect) for p in cited
        )
        page_ok = (bool(cited & expect_pages) or grounded) if (expect_pages or expect) else None

        marks = []
        if answer_ok is not None:
            marks.append("answer ✅" if answer_ok else "answer ❌")
        if page_ok is not None:
            marks.append("page ✅" if page_ok else "page ❌")
        print(f"    → {answer.answer[:160]}")
        print(f"    {'  '.join(marks)}  | cited PDF p.{sorted(cited) or '-'} | "
              f"{answer.confidence} | {answer.llm_calls} calls | {took:.1f}s")

        results.append({
            **item,
            "answer": answer.to_dict(),
            "answer_ok": answer_ok,
            "page_ok": page_ok,
            "seconds": round(took, 1),
        })

    for d in docs.values():
        d.close()

    scored = [r for r in results if "error" not in r]
    def rate(key):
        vals = [r[key] for r in scored if r.get(key) is not None]
        return f"{sum(vals)}/{len(vals)}" if vals else "-"
    calls = [r["answer"]["llm_calls"] for r in scored]
    secs = [r["seconds"] for r in scored]

    summary = {
        "questions": len(items),
        "errors": len(results) - len(scored),
        "answers_correct": rate("answer_ok"),
        "pages_correct": rate("page_ok"),
        "avg_llm_calls": round(sum(calls) / len(calls), 1) if calls else None,
        "avg_seconds": round(sum(secs) / len(secs), 1) if secs else None,
        "model": f"{settings.provider}/{settings.model}",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False),
                   encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"Answers correct: {summary['answers_correct']}   Pages correct: {summary['pages_correct']}   "
          f"Errors: {summary['errors']}")
    print(f"Avg LLM calls: {summary['avg_llm_calls']}   Avg time: {summary['avg_seconds']}s")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
