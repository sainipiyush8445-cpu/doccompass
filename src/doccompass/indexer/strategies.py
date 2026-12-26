"""Three ways to find a document's top-level structure.

1. Built-in TOC     : PDF bookmarks. Exact and free (no LLM).
2. Printed Contents : the LLM reads the "Contents" page; printed page numbers
                      are mapped to PDF pages with the PageMap.
3. Headings         : no TOC at all; use the document's chapter-sized headings.
"""

from __future__ import annotations

import re
from typing import Callable

import pymupdf

from .headings import document_heading_size, find_headings
from .pagemap import PageMap, is_spread
from .tree import Node

CONTENTS_WORDS = ("contents", "table of contents", "index", "inside this report")
CONTENTS_SCAN_PAGES = 20

JsonLLM = Callable[..., object]  # complete_json-like: (prompt, system=..., max_tokens=...) -> parsed JSON


# ---- 1. Built-in TOC -------------------------------------------------------

def from_builtin_toc(doc: pymupdf.Document) -> list[Node]:
    nodes = []
    for level, title, page in doc.get_toc():
        title = " ".join(title.split())
        if title and 1 <= page <= doc.page_count:
            nodes.append(Node(title=title, start_page=page, level=level, source="toc"))
    return nodes


# ---- 2. Printed Contents page ----------------------------------------------

def find_contents_pages(doc: pymupdf.Document) -> list[int]:
    """1-based pages near the start that carry a short 'Contents' heading."""
    hits = []
    for i in range(min(CONTENTS_SCAN_PAGES, doc.page_count)):
        for line in doc[i].get_text().splitlines():
            clean = line.strip().lower()
            if clean and len(clean) <= 25 and any(clean == w or clean.startswith(w) for w in CONTENTS_WORDS):
                hits.append(i + 1)
                break
    return hits


def contents_page_text(page: pymupdf.Page) -> str:
    """Compact, layout-ordered text of a Contents page.

    On a two-page spread only the half that holds the 'Contents' title is
    read; layout padding (long runs of spaces) is squeezed out.
    """
    clip = page.rect
    if is_spread(page):
        mid = page.rect.width / 2
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip().lower()
                if text and len(text) <= 25 and any(text.startswith(w) for w in CONTENTS_WORDS):
                    left = line["bbox"][0] < mid
                    clip = pymupdf.Rect(0, 0, mid, page.rect.height) if left else \
                        pymupdf.Rect(mid, 0, page.rect.width, page.rect.height)
                    break
    raw = page.get_text(sort=True, clip=clip)
    lines = [re.sub(r"\s{2,}", "  ", ln).strip() for ln in raw.splitlines()]
    return "\n".join(ln for ln in lines if ln)


CONTENTS_SYSTEM = (
    "You extract the table of contents from the text of a document's Contents page. "
    "You reply with JSON only."
)

CONTENTS_PROMPT = """Below is the text of the Contents page of "{title}".
The text may be out of order because of the page layout.

Extract every entry, in reading order, as a JSON array of objects:
  {{"title": "<entry title>", "page": <printed page number as integer, or null>, "level": <1 or 2>}}

Rules:
- level 1 = a group heading (often has no page number), level 2 = an entry inside a group.
  If the page has no groups, use level 1 for everything.
- Use the page number printed next to each entry. Do not invent numbers; use null if none.
- Skip decorative text, slogans, and repeated big numbers that are not entries.
- Keep titles exactly as written, but join titles split across lines.

Contents page text:
---
{text}
---"""


def from_printed_contents(
    doc: pymupdf.Document,
    pagemap: PageMap,
    contents_pages: list[int],
    llm_json: JsonLLM,
    title: str,
) -> list[Node]:
    text = "\n".join(contents_page_text(doc[p - 1]) for p in contents_pages)
    entries = llm_json(
        CONTENTS_PROMPT.format(title=title, text=text[:12000]),
        system=CONTENTS_SYSTEM,
        max_tokens=4096,
    )
    if isinstance(entries, dict):  # some models wrap the list: {"entries": [...]}
        entries = next((v for v in entries.values() if isinstance(v, list)), [])
    if not isinstance(entries, list):
        return []

    # Group headings without a page start where their first entry starts.
    clean_entries = []
    for e in entries:
        if not isinstance(e, dict) or not str(e.get("title", "")).strip():
            continue
        page = e.get("page")
        try:
            page = int(page) if page is not None else None
        except (TypeError, ValueError):
            page = None
        level = 2 if e.get("level") == 2 else 1
        clean_entries.append({"title": " ".join(str(e["title"]).split()), "page": page, "level": level})
    for i, e in enumerate(clean_entries):
        if e["page"] is None:
            e["page"] = next((x["page"] for x in clean_entries[i + 1:] if x["page"] is not None), None)

    nodes = []
    for e in clean_entries:
        if e["page"] is None:
            continue
        pdf_page = pagemap.to_pdf(e["page"]) if len(pagemap) else e["page"]
        if pdf_page and 1 <= pdf_page <= doc.page_count:
            nodes.append(Node(title=e["title"], start_page=pdf_page, level=e["level"],
                              printed_page=e["page"], source="contents"))
    return nodes


# ---- 3. Headings across the whole document ----------------------------------

def from_document_headings(doc: pymupdf.Document) -> list[Node]:
    size = document_heading_size(doc)
    if size is None:
        return []
    headings = find_headings(doc, 1, doc.page_count, target_size=size)
    return [Node(title=h.text, start_page=h.page, level=1, source="heading") for h in headings]
