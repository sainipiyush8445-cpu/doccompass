"""Find headings inside a range of pages from font size and boldness."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import pymupdf

EDGE_BAND = 0.08  # ignore running headers/footers in the top/bottom 8%
MAX_HEADING_CHARS = 120
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
HAS_LETTERS = re.compile(r"[A-Za-z]{3,}")
LIST_MARK = re.compile(r"^\(?([0-9]{1,2}|[ivxlc]{1,5}|[a-z])[.)]\s+", re.IGNORECASE)


@dataclass
class Heading:
    text: str
    page: int  # 1-based PDF page
    size: float
    y: float


def clean(text: str) -> str:
    text = CONTROL.sub(" ", text).replace("\t", " ")
    return re.sub(r"\s+", " ", text).strip()


def _lines(page: pymupdf.Page):
    """Yield (block_no, text, size, bold, bbox) for each text line."""
    for b_no, block in enumerate(page.get_text("dict")["blocks"]):
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = clean(" ".join(s["text"] for s in spans))
            size = round(max(s["size"] for s in spans) * 2) / 2  # nearest 0.5pt
            bold = any(s["flags"] & 16 or "bold" in s["font"].lower() for s in spans)
            yield b_no, text, size, bold, line["bbox"]


def body_size(doc: pymupdf.Document, pages: range) -> float:
    """Most common font size (by characters) = the body text size."""
    sizes: Counter = Counter()
    for i in pages:
        for _, text, size, _, _ in _lines(doc[i - 1]):
            sizes[size] += len(text)
    return sizes.most_common(1)[0][0] if sizes else 10.0


def find_headings(
    doc: pymupdf.Document,
    first_page: int,
    last_page: int,
    min_gap: float = 1.5,
    target_size: float | None = None,
) -> list[Heading]:
    """Headings between first_page and last_page (1-based, inclusive).

    A heading is a short line, larger than body text (or bold and a bit
    larger), that is not a number. Multi-line headings in the same block are
    merged. Only the most frequent heading size is kept, which gives one
    consistent level of sub-sections. Text that repeats on many pages
    (running headers) is dropped.
    """
    pages = range(first_page, last_page + 1)
    body = body_size(doc, pages)

    raw: list[Heading] = []
    for p in pages:
        page = doc[p - 1]
        h = page.rect.height
        current: Heading | None = None
        current_block = None
        for b_no, text, size, bold, (x0, y0, x1, y1) in _lines(page):
            if y0 < h * EDGE_BAND or y1 > h * (1 - EDGE_BAND):
                continue
            big = size >= body + min_gap or (bold and size >= body + 1)
            if not big:
                current = None
                continue
            # Continue a multi-line heading in the same block and size.
            if current and b_no == current_block and abs(size - current.size) < 0.6:
                current.text = clean(f"{current.text} {text}")
                continue
            current = Heading(text=text, page=p, size=size, y=y0)
            current_block = b_no
            raw.append(current)

    # A heading line starting in lowercase continues the previous heading
    # (wrapped titles are sometimes split into separate blocks).
    merged: list[Heading] = []
    for hd in raw:
        prev = merged[-1] if merged else None
        if hd.text[:1].islower():
            if prev and prev.page == hd.page and 0 <= hd.y - prev.y < 4 * hd.size:
                prev.text = clean(f"{prev.text} {hd.text}")
            continue
        merged.append(hd)

    candidates = [hd for hd in merged if _looks_like_heading(hd.text)]
    if not candidates:
        return []

    # Drop running headers: same text on several pages.
    repeats = Counter(hd.text.lower() for hd in candidates)
    candidates = [hd for hd in candidates if repeats[hd.text.lower()] <= 2]
    if not candidates:
        return []

    # Pick the heading level: the LARGEST size that is used regularly (small
    # bold labels inside tables are frequent too, but they are not sections).
    # Rarer, even larger titles (e.g. "Annexure 2") are kept at the same level.
    counts = Counter(hd.size for hd in candidates)
    if target_size is None:
        floor = max(3, 0.25 * max(counts.values()))
        regular = [s for s, n in counts.items() if n >= floor]
        target_size = max(regular) if regular else counts.most_common(1)[0][0]
    keep_sizes = {s for s, n in counts.items() if abs(s - target_size) < 0.6 or (s > target_size and n >= 2)}
    result = [hd for hd in candidates if hd.size in keep_sizes]

    for hd in result:
        hd.text = LIST_MARK.sub("", hd.text).strip(" :-–")
    return [hd for hd in result if hd.text]


def heading_levels(headings: list[Heading], max_levels: int = 2) -> list[int]:
    """Relative level for each heading by size: biggest size = 1, next = 2, ...

    Sizes within 0.6pt are treated as the same level. Anything below the
    `max_levels`-th size group is folded into the lowest level.
    """
    groups: list[float] = []
    for size in sorted({hd.size for hd in headings}, reverse=True):
        if not groups or groups[-1] - size >= 0.6:
            groups.append(size)
    levels = []
    for hd in headings:
        idx = next(i for i, g in enumerate(groups) if g - hd.size < 0.6)
        levels.append(min(idx, max_levels - 1) + 1)
    return levels


NUMBERING = re.compile(r"^(\d+(\.\d+)*\.?|[ivxlc]{1,5}[.)]|\(?[a-z]\))\s+", re.IGNORECASE)


def _looks_like_heading(text: str) -> bool:
    """Short, mostly words, and starting with a word (not an amount or a %)."""
    if len(text) > MAX_HEADING_CHARS or not HAS_LETTERS.search(text):
        return False
    core = NUMBERING.sub("", text).strip()
    if not core or not (core[0].isalpha() or core[0] in "\"'‘“("):
        return False
    letters = sum(ch.isalpha() for ch in core)
    return letters >= 0.6 * len(core.replace(" ", ""))


def document_heading_size(doc: pymupdf.Document) -> float | None:
    """For PDFs with no TOC at all: the largest heading size used on several pages.

    Chapter titles are usually the biggest text that repeats across the
    document a handful of times (not once, like a cover, and not hundreds of
    times, like body text).
    """
    pages_by_size: dict[float, set[int]] = {}
    body = body_size(doc, range(1, doc.page_count + 1))
    for p in range(1, doc.page_count + 1):
        page = doc[p - 1]
        h = page.rect.height
        for _, text, size, _, (x0, y0, x1, y1) in _lines(page):
            if size >= body + 4 and HAS_LETTERS.search(text) and len(text) <= MAX_HEADING_CHARS:
                if h * EDGE_BAND <= y0 and y1 <= h * (1 - EDGE_BAND):
                    pages_by_size.setdefault(size, set()).add(p)
    good = [s for s, pages in pages_by_size.items() if 3 <= len(pages) <= max(60, doc.page_count // 4)]
    return max(good) if good else None
