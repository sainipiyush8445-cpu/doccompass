"""Build a DocCompass tree index from a PDF."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pymupdf

from .headings import find_headings, heading_levels
from .pagemap import PageMap
from .strategies import (
    JsonLLM,
    find_contents_pages,
    from_builtin_toc,
    from_document_headings,
    from_printed_contents,
)
from .tree import Node, finalize, nest

STRATEGIES = ("auto", "toc", "contents", "headings")
MIN_PAGES_FOR_SUBSECTIONS = 3
MAX_SUBSECTIONS = 80


def build_tree(
    pdf_path: str | Path,
    llm_json: JsonLLM | None = None,
    strategy: str = "auto",
    contents_page: int | None = None,
    subsections: bool = True,
    log: Callable[[str], None] = print,
) -> tuple[dict, Node]:
    """Return (metadata, root node) for the PDF. Summaries are added separately."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    pdf_path = Path(pdf_path)

    with pymupdf.open(pdf_path) as doc:
        title = _doc_title(doc, pdf_path)
        pagemap = PageMap.build(doc)
        log(f"  pages: {doc.page_count}, printed page numbers mapped: {len(pagemap)}")

        flat, used = _top_level(doc, pagemap, llm_json, strategy, contents_page, title, log)
        groups = sum(1 for n in flat if n.level == min((x.level for x in flat), default=1))
        log(f"  strategy: {used} -> {len(flat)} entries in {groups} top-level groups")

        root = Node(title=title, start_page=1, end_page=doc.page_count)
        root.children = nest(flat)
        finalize(root)

        if subsections:
            added = _add_subsections(doc, root)
            log(f"  sub-sections from headings: {added}")
            finalize(root)

        for node in root.walk():
            if node.printed_page is None:
                node.printed_page = pagemap.to_printed(node.start_page)

        meta = {
            "doc_id": pdf_path.stem,
            "source_file": pdf_path.name,
            "title": title,
            "pages": doc.page_count,
            "strategy": used,
            "node_count": sum(1 for _ in root.walk()),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    return meta, root


def _doc_title(doc: pymupdf.Document, path: Path) -> str:
    meta_title = (doc.metadata or {}).get("title", "").strip()
    if meta_title and len(meta_title) > 3 and not meta_title.lower().endswith((".pdf", ".indd")):
        return meta_title
    return re.sub(r"[-_]+", " ", path.stem).title()


def _top_level(doc, pagemap, llm_json, strategy, contents_page, title, log) -> tuple[list[Node], str]:
    if strategy in ("auto", "toc"):
        nodes = from_builtin_toc(doc)
        if len(nodes) >= 3 or strategy == "toc":
            return nodes, "toc"

    if strategy in ("auto", "contents"):
        pages = [contents_page] if contents_page else find_contents_pages(doc)[:1]
        if pages and llm_json is not None:
            log(f"  reading printed Contents on page {pages[0]} with the LLM...")
            nodes = from_printed_contents(doc, pagemap, pages, llm_json, title)
            if len(nodes) >= 3 or strategy == "contents":
                return nodes, "contents"
        elif pages:
            log("  found a Contents page, but no LLM is available to read it")

    nodes = from_document_headings(doc)
    return nodes, "headings"


def _add_subsections(doc: pymupdf.Document, root: Node) -> int:
    """Split each large leaf section into sub-sections using its headings."""
    added = 0
    for leaf in [n for n in root.walk() if n.is_leaf and n is not root]:
        if leaf.end_page - leaf.start_page + 1 < MIN_PAGES_FOR_SUBSECTIONS:
            continue
        headings = find_headings(doc, leaf.start_page, leaf.end_page)
        # The section's own title is not a sub-section.
        own = _norm(leaf.title)
        headings = [h for h in headings if _norm(h.text) != own]
        if len(headings) < 2:
            continue
        levels = heading_levels(headings)
        if len(headings) > MAX_SUBSECTIONS:  # too many: keep the top level only
            pairs = [(h, lv) for h, lv in zip(headings, levels) if lv == 1]
            headings, levels = [p[0] for p in pairs], [p[1] for p in pairs]
        flat = [
            Node(title=h.text, start_page=h.page, level=leaf.level + lv, source="heading")
            for h, lv in zip(headings, levels)
        ]
        leaf.children = nest(flat)
        added += len(flat)
    return added


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())
