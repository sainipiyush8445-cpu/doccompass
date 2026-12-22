"""Phase 0 check: what does a PDF look like before we index it?

Prints the page count, whether the PDF has a built-in table of contents
(bookmarks), and the first entries of that table of contents. PDFs with a
good built-in TOC are the easiest to turn into a tree in Phase 1.

Usage:
    python scripts/inspect_pdf.py data/pdfs/your-report.pdf
"""

import sys
from pathlib import Path

import pymupdf


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python scripts/inspect_pdf.py <path-to-pdf>")
        return 1

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"❌ File not found: {path}")
        return 1

    with pymupdf.open(path) as doc:
        toc = doc.get_toc()  # [[level, title, page], ...]
        print(f"File:   {path.name}")
        print(f"Pages:  {doc.page_count}")
        print(f"Built-in TOC entries: {len(toc)}")

        if toc:
            levels = sorted({level for level, _, _ in toc})
            print(f"TOC depth: {max(levels)} level(s)\n")
            print("First entries:")
            for level, title, page in toc[:30]:
                print(f"  {'  ' * (level - 1)}- {title}  (p.{page})")
            if len(toc) > 30:
                print(f"  ... and {len(toc) - 30} more")
            print("\n✅ Good candidate: Phase 1 can start from the built-in TOC.")
        else:
            first_text = doc[0].get_text().strip()[:300] if doc.page_count else ""
            print("\nNo built-in TOC. Phase 1 will detect headings from font sizes instead.")
            print(f"First page text preview:\n{first_text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
