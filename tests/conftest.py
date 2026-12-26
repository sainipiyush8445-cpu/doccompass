"""Small synthetic PDFs for tests, so no real reports are needed in CI."""

import pymupdf
import pytest

BODY = "This is ordinary body text for the section. " * 12


def _page(doc, number=None, width=595, height=842, spread_numbers=None):
    page = doc.new_page(width=width, height=height)
    if number is not None:
        page.insert_text((width / 2, height - 30), str(number), fontsize=8)
    if spread_numbers:
        left, right = spread_numbers
        page.insert_text((40, height - 30), str(left), fontsize=8)
        page.insert_text((width - 50, height - 30), str(right), fontsize=8)
    return page


def _body(page, y=200):
    page.insert_textbox(pymupdf.Rect(50, y, page.rect.width / 2 - 20, y + 300), BODY, fontsize=9)


@pytest.fixture
def toc_pdf(tmp_path):
    """10 single pages, a built-in TOC, and 12pt headings inside chapter 2."""
    doc = pymupdf.open()
    for i in range(10):
        page = _page(doc, number=i + 1)
        _body(page)
    for p, title in [(3, "Revenue"), (4, "Operating costs"), (6, "Dividend policy")]:
        doc[p - 1].insert_text((50, 150), title, fontsize=13)
    doc.set_toc([[1, "Introduction", 1], [1, "Financial review", 3], [1, "Governance", 8]])
    path = tmp_path / "toc.pdf"
    doc.save(path)
    return path


@pytest.fixture
def spread_pdf(tmp_path):
    """Cover, 3 two-page spreads (printed 1-6), then single pages printed 7-10.

    Page 2 is a printed Contents page listing printed page numbers.
    A stray '2026' near the footer of one page must not break the page map.
    """
    doc = pymupdf.open()
    _page(doc)  # cover, unnumbered
    for left in (1, 3, 5):
        _page(doc, width=1190, height=842, spread_numbers=(left, left + 1))
    for n in range(7, 11):
        page = _page(doc, number=n)
        _body(page)
    contents = doc[1]
    contents.insert_text((60, 100), "Contents", fontsize=24)
    for i, (num, title) in enumerate([(3, "About us"), (7, "Board report"), (9, "Financials")]):
        contents.insert_text((60, 140 + 18 * i), f"{num:02d}  {title}", fontsize=9)
    doc[5].insert_text((300, 790), "2026", fontsize=8)  # stray year near footer
    path = tmp_path / "spread.pdf"
    doc.save(path)
    return path
