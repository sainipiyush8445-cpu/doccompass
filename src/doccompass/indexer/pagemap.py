"""Map page numbers printed on the pages to PDF page numbers.

Annual reports often mix normal pages with two-page spreads, so "page 122"
in a printed Contents list may be PDF page 96. We read the printed number in
each page's header/footer and build a lookup table.
"""

from __future__ import annotations

import re
from collections import Counter

import pymupdf

PAGE_NUM = re.compile(r"^\d{1,4}$")
EDGE_BAND = 0.12  # page numbers live in the top or bottom 12% of the page


def is_spread(page: pymupdf.Page) -> bool:
    """True if this PDF page holds two printed pages side by side."""
    return page.rect.width > 1.2 * page.rect.height


def _numeric_lines(page: pymupdf.Page):
    """Yield (number, x_center, y_top) for short all-digit lines near the page edges."""
    h = page.rect.height
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if not PAGE_NUM.match(text):
                continue
            x0, y0, x1, y1 = line["bbox"]
            if y1 < h * EDGE_BAND or y0 > h * (1 - EDGE_BAND):
                yield int(text), (x0 + x1) / 2, round(y0)


class PageMap:
    """Lookup between printed page numbers and 1-based PDF page numbers."""

    def __init__(self, printed_to_pdf: dict[int, int], pdf_to_printed: dict[int, list[int]]):
        self.printed_to_pdf = printed_to_pdf
        self.pdf_to_printed = pdf_to_printed

    @classmethod
    def build(cls, doc: pymupdf.Document) -> "PageMap":
        # 1. Collect numeric lines near the edges of every page.
        candidates = {i: list(_numeric_lines(doc[i])) for i in range(doc.page_count)}

        # 2. Real page numbers sit at the same height on most pages: learn it.
        y_counts = Counter(y for c in candidates.values() for _, _, y in c)
        if not y_counts:
            return cls({}, {})
        page_num_ys = {y for y, n in y_counts.items() if n >= max(3, 0.2 * y_counts.most_common(1)[0][1])}

        # 3. Read the number(s) on each page: one per half on a spread.
        raw: dict[int, list[int]] = {}
        for i, cands in candidates.items():
            cands = [c for c in cands if any(abs(c[2] - y) <= 3 for y in page_num_ys)]
            if not cands:
                continue
            page = doc[i]
            if is_spread(page):
                mid = page.rect.width / 2
                left = [n for n, x, _ in cands if x < mid]
                right = [n for n, x, _ in cands if x >= mid]
                nums = []
                if left:
                    nums.append(min(left))
                if right:
                    nums.append(max(right))
                if len(nums) == 1:  # only one half numbered: infer the other
                    n = nums[0]
                    nums = [n, n + 1] if left else [n - 1, n]
                raw[i + 1] = sorted(set(nums))
            else:
                raw[i + 1] = [cands[0][0]]

        # 4. Keep only numbers that agree with their neighbours (drop stray digits).
        clean = cls._drop_outliers(raw)

        printed_to_pdf: dict[int, int] = {}
        for pdf_page, nums in sorted(clean.items()):
            for n in nums:
                printed_to_pdf.setdefault(n, pdf_page)
        return cls(printed_to_pdf, clean)

    @staticmethod
    def _drop_outliers(raw: dict[int, list[int]]) -> dict[int, list[int]]:
        """Keep the longest chain of pages whose printed numbers rise steadily.

        Stray digits (a year like "2026", a figure label) break the chain and
        are dropped. Within the chain, each step may advance the printed number
        by at most 2 per PDF page (a spread holds two printed pages), plus a
        small allowance for unnumbered pages in between.
        """
        pages = sorted(raw)
        n = len(pages)
        best = [1] * n
        prev = [-1] * n
        for j in range(n):
            pj, first_j = pages[j], raw[pages[j]][0]
            for i in range(max(0, j - 40), j):  # look back a bounded window
                pi, last_i = pages[i], raw[pages[i]][-1]
                gap = pj - pi
                if last_i < first_j <= last_i + 2 * gap + 2 and best[i] + 1 > best[j]:
                    best[j] = best[i] + 1
                    prev[j] = i
        if not n:
            return {}
        j = max(range(n), key=lambda k: best[k])
        keep: dict[int, list[int]] = {}
        while j != -1:
            keep[pages[j]] = raw[pages[j]]
            j = prev[j]
        return keep

    def to_pdf(self, printed: int) -> int | None:
        """PDF page (1-based) for a printed page number, interpolating gaps."""
        if not self.printed_to_pdf:
            return None
        if printed in self.printed_to_pdf:
            return self.printed_to_pdf[printed]
        known = sorted(self.printed_to_pdf)
        lower = [k for k in known if k < printed]
        if not lower:
            return None
        base = lower[-1]
        # Between two known pages: assume single pages after the last known one.
        guess = self.printed_to_pdf[base] + (printed - base)
        higher = [k for k in known if k > printed]
        if higher:
            guess = min(guess, self.printed_to_pdf[higher[0]])
        return guess

    def to_printed(self, pdf_page: int) -> int | None:
        nums = self.pdf_to_printed.get(pdf_page)
        return nums[0] if nums else None

    def __len__(self) -> int:
        return len(self.printed_to_pdf)
