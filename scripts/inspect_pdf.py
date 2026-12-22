"""Phase 0 check: what does a PDF look like before we index it?

Reports what Phase 1 needs to decide how to build the tree:
  1. Built-in table of contents (bookmarks), if any
  2. Whether pages have real text (or are scanned images)
  3. Printed "Contents" pages near the start of the document
  4. Font sizes used, to see if headings can be detected by size

Usage:
    python scripts/inspect_pdf.py data/pdfs/your-report.pdf
"""

import sys
from collections import Counter
from pathlib import Path

import pymupdf

CONTENTS_WORDS = ("contents", "table of contents", "index", "inside this report")
SCAN_PAGES = 20  # how many pages at the start to search for a printed Contents page


def text_stats(doc) -> tuple[int, int]:
    """Return (pages with text, pages checked) over a spread of sample pages."""
    n = doc.page_count
    sample = sorted({int(i * (n - 1) / 19) for i in range(20)}) if n > 20 else range(n)
    with_text = sum(1 for i in sample if len(doc[i].get_text().strip()) > 50)
    return with_text, len(sample)


def find_contents_pages(doc) -> list[int]:
    """Pages near the start that have a 'Contents'-style heading.

    Looks at every text line on the page (designed reports often place the
    big "Contents" title anywhere on the page), and keeps short lines only,
    so body text that merely mentions the word doesn't count.
    """
    hits = []
    for i in range(min(SCAN_PAGES, doc.page_count)):
        for line in doc[i].get_text().splitlines():
            clean = line.strip().lower()
            if clean and len(clean) <= 25 and any(w == clean or clean.startswith(w) for w in CONTENTS_WORDS):
                hits.append(i)
                break
    return hits


def spread_pages(doc) -> list[int]:
    """PDF pages that are much wider than tall (two printed pages side by side)."""
    return [i for i in range(doc.page_count) if doc[i].rect.width > 1.2 * doc[i].rect.height]


def font_sizes(doc, max_pages: int = 60) -> Counter:
    """Count characters per rounded font size over the first pages."""
    sizes: Counter = Counter()
    for i in range(min(max_pages, doc.page_count)):
        for block in doc[i].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    text = span["text"].strip()
                    if text:
                        sizes[round(span["size"])] += len(text)
    return sizes


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python scripts/inspect_pdf.py <path-to-pdf>")
        return 1

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"❌ File not found: {path}")
        return 1

    with pymupdf.open(path) as doc:
        print(f"File:   {path.name}")
        print(f"Pages:  {doc.page_count}")

        # 1. Built-in TOC
        toc = doc.get_toc()
        print(f"\n[1] Built-in TOC entries: {len(toc)}")
        for level, title, page in toc[:20]:
            print(f"    {'  ' * (level - 1)}- {title}  (p.{page})")
        if len(toc) > 20:
            print(f"    ... and {len(toc) - 20} more")

        # 2. Text or scanned?
        with_text, checked = text_stats(doc)
        print(f"\n[2] Sample pages with real text: {with_text}/{checked}")
        if with_text < checked * 0.5:
            print("    ⚠️  Mostly image-only pages: this PDF may be scanned and need OCR.")

        spreads = spread_pages(doc)
        if spreads:
            print(f"    ⚠️  {len(spreads)} two-page spreads (PDF pages {spreads[0] + 1}–{spreads[-1] + 1}): "
                  "printed page numbers won't match PDF page numbers.")

        # 3. Printed Contents page
        contents = find_contents_pages(doc)
        print(f"\n[3] Printed 'Contents' pages in first {SCAN_PAGES}: "
              f"{[p + 1 for p in contents] or 'none found'}")
        if contents:
            preview = doc[contents[0]].get_text().strip()
            print(f"    Preview of page {contents[0] + 1}:")
            for line in preview.splitlines()[:40]:
                if line.strip():
                    print(f"      {line.strip()[:90]}")

        # 4. Font sizes
        sizes = font_sizes(doc)
        total = sum(sizes.values()) or 1
        print("\n[4] Font sizes in first 60 pages (size: share of text):")
        for size, count in sorted(sizes.items(), key=lambda kv: -kv[0])[:12]:
            print(f"    {size:>4}pt: {100 * count / total:5.1f}%")

        # Verdict
        print("\nVerdict:")
        if toc:
            print("  ✅ Use the built-in TOC to build the tree.")
        elif contents:
            print("  ✅ Use the printed Contents page (LLM extracts chapters + page numbers).")
        else:
            print("  ➡️  Detect headings from font sizes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
