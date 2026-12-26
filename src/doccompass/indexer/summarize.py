"""Write a short LLM summary for every node, bottom-up.

Leaves are summarised from their own text. Parents are summarised from their
children's summaries (plus a little of their own opening text). Nodes are sent
in batches to keep the number of API calls low on free tiers.
"""

from __future__ import annotations

import re
from typing import Callable

import pymupdf

from .strategies import JsonLLM
from .tree import Node

BATCH_SIZE = 8
LEAF_CHARS = 1500
INTRO_CHARS = 500

SYSTEM = (
    "You summarise sections of a long document so that a reader can decide which "
    "section to open to answer a question. You reply with JSON only."
)

PROMPT = """Document: "{doc_title}"

For EACH section below, write a summary of 1-2 sentences (max 40 words) saying what
information the section contains. Name concrete topics, metrics, policies or entities
(e.g. "revenue by segment, operating margin, dividend per share") instead of vague
phrases like "provides information about".

Return a JSON object mapping each section id to its summary, e.g. {{"3.1": "...", "3.2": "..."}}.

{sections}"""


def page_text(doc: pymupdf.Document, first: int, last: int, max_chars: int) -> str:
    parts, total = [], 0
    for p in range(first, last + 1):
        t = doc[p - 1].get_text()
        parts.append(t)
        total += len(t)
        if total >= max_chars * 2:
            break
    return "\n".join(parts)


def node_text(doc: pymupdf.Document, node: Node, max_chars: int) -> str:
    """The node's own text, starting at its heading when it begins mid-page."""
    text = page_text(doc, node.start_page, node.end_page, max_chars)
    if node.source == "heading":
        probe = node.title[:30]
        idx = _find_loose(text, probe)
        if idx != -1:
            text = text[idx:]
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text[:max_chars].strip()


def _find_loose(text: str, probe: str) -> int:
    """Find probe in text ignoring case and whitespace differences."""
    pattern = r"\s*".join(re.escape(ch) for ch in probe if not ch.isspace())
    m = re.search(pattern, text, re.IGNORECASE)
    return m.start() if m else -1


def summarize_tree(
    doc: pymupdf.Document,
    root: Node,
    llm_json: JsonLLM,
    doc_title: str,
    log: Callable[[str], None] = print,
) -> int:
    """Fill node.summary for every node that doesn't have one. Returns LLM calls made."""
    # Deepest nodes first, so children are summarised before their parents.
    by_depth: dict[int, list[Node]] = {}
    for node in root.walk():
        by_depth.setdefault(node.id.count(".") + (0 if node.id == "0" else 1), []).append(node)

    todo_total = sum(1 for n in root.walk() if not n.summary)
    done, calls = 0, 0
    for depth in sorted(by_depth, reverse=True):
        pending = [n for n in by_depth[depth] if not n.summary]
        for i in range(0, len(pending), BATCH_SIZE):
            batch = pending[i:i + BATCH_SIZE]
            calls += _summarize_batch(doc, batch, llm_json, doc_title)
            done += len(batch)
            log(f"  summaries: {done}/{todo_total}")
    return calls


def _section_block(doc: pymupdf.Document, node: Node) -> str:
    header = f"### id: {node.id} | title: {node.title} | pages {node.start_page}-{node.end_page}"
    if node.is_leaf:
        return f"{header}\nText:\n{node_text(doc, node, LEAF_CHARS)}"
    kids = "\n".join(f"  * {c.title}: {c.summary or '(no summary)'}" for c in node.children)
    intro = node_text(doc, node, INTRO_CHARS)
    return (
        f"{header}\n"
        f"Summarise this section AS A WHOLE in one entry under id \"{node.id}\". "
        f"The parts it contains are listed only as context; do not summarise them separately.\n"
        f"Parts (context only):\n{kids}\n"
        f"Opening text:\n{intro}"
    )


def _summarize_batch(doc, batch: list[Node], llm_json: JsonLLM, doc_title: str) -> int:
    calls = 0
    for attempt in range(2):  # second pass only for ids the model skipped
        missing = [n for n in batch if not n.summary]
        if not missing:
            break
        sections = "\n\n".join(_section_block(doc, n) for n in missing)
        prompt = PROMPT.format(doc_title=doc_title, sections=sections)
        kwargs = {"system": SYSTEM, "max_tokens": 2048}
        if attempt:
            # Be explicit about the keys, and skip the cache: a cached reply
            # would repeat the same mistake.
            ids = ", ".join(f'"{n.id}"' for n in missing)
            prompt += f"\n\nIMPORTANT: return a JSON object with exactly these keys: {ids}. No other keys."
            kwargs["use_cache"] = False
        try:
            result = llm_json(prompt, **kwargs)
        except ValueError:  # reply was not JSON even after a retry
            result = None
        calls += 1
        for node_id, text in extract_summaries(result, [n.id for n in missing]).items():
            node = next(n for n in missing if n.id == node_id)
            node.summary = text
    return calls


def extract_summaries(result, ids: list[str]) -> dict[str, str]:
    """Pull {id: summary} out of the shapes models actually return.

    Expected: {"3.1": "...", "3.2": "..."}. Also accepted:
      {"summaries": {...}}  /  [{"id": "3.1", "summary": "..."}, ...]
      and, for a single section, {"summary": "..."} or any one string value.
    """
    def clean(value) -> str:
        return " ".join(value.split()) if isinstance(value, str) else ""

    if isinstance(result, dict) and len(result) == 1:
        inner = next(iter(result.values()))
        if isinstance(inner, (dict, list)):
            result = inner
    found: dict[str, str] = {}
    if isinstance(result, dict):
        for node_id in ids:
            if clean(result.get(node_id)):
                found[node_id] = clean(result[node_id])
        if not found and len(ids) == 1:
            values = [clean(v) for v in result.values() if clean(v)]
            if len(values) == 1:
                found[ids[0]] = values[0]
    elif isinstance(result, list):
        for item in result:
            if isinstance(item, dict):
                node_id = str(item.get("id", "")).strip()
                text = clean(item.get("summary"))
                if node_id in ids and text:
                    found[node_id] = text
    return found
