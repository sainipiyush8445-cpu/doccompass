import re

import pymupdf

from doccompass.indexer import build_tree, load_tree, save_tree, summarize_tree
from doccompass.indexer.summarize import extract_summaries
from doccompass.indexer.headings import find_headings, heading_levels, Heading
from doccompass.indexer.pagemap import PageMap
from doccompass.indexer.tree import Node, finalize, nest


# ---- tree -------------------------------------------------------------------

def test_nest_and_finalize_page_ranges():
    flat = [
        Node("A", 1, level=1, source="toc"),
        Node("A.1", 2, level=2, source="toc"),
        Node("A.2", 4, level=2, source="toc"),
        Node("B", 6, level=1, source="toc"),
    ]
    root = Node("Doc", 1, end_page=10)
    root.children = nest(flat)
    finalize(root)
    a, b = root.children
    assert [c.title for c in a.children] == ["A.1", "A.2"]
    assert (a.start_page, a.end_page) == (1, 5)
    assert (a.children[0].id, a.children[0].end_page) == ("1.1", 3)
    assert (a.children[1].start_page, a.children[1].end_page) == (4, 5)
    assert (b.id, b.start_page, b.end_page) == ("2", 6, 10)


def test_heading_nodes_end_on_next_heading_page():
    root = Node("Doc", 1, end_page=5)
    root.children = [Node("H1", 1, level=1, source="heading"), Node("H2", 3, level=1, source="heading")]
    finalize(root)
    assert root.children[0].end_page == 3  # next heading may start mid-page


def test_tree_json_roundtrip(tmp_path):
    root = Node("Doc", 1, end_page=3, summary="s")
    root.children = [Node("A", 2, level=1, source="toc")]
    finalize(root)
    save_tree(tmp_path / "t.json", {"title": "Doc"}, root)
    meta, loaded = load_tree(tmp_path / "t.json")
    assert meta["title"] == "Doc"
    assert loaded.find("1").title == "A"
    assert loaded.summary == "s"


# ---- page map ---------------------------------------------------------------

def test_pagemap_handles_spreads_and_stray_numbers(spread_pdf):
    with pymupdf.open(spread_pdf) as doc:
        pm = PageMap.build(doc)
    # PDF page 2 holds printed 1-2, page 3 holds 3-4, page 4 holds 5-6, then 7 -> page 5
    assert pm.to_pdf(1) == 2
    assert pm.to_pdf(4) == 3
    assert pm.to_pdf(7) == 5
    assert pm.to_pdf(10) == 8
    assert 2026 not in pm.printed_to_pdf


# ---- headings ---------------------------------------------------------------

def test_find_headings(toc_pdf):
    with pymupdf.open(toc_pdf) as doc:
        found = find_headings(doc, 3, 7)
    assert [h.text for h in found] == ["Revenue", "Operating costs", "Dividend policy"]


def test_heading_levels_by_size():
    hs = [Heading("Annexure", 1, 22, 0), Heading("A", 1, 12, 0), Heading("B", 2, 12.3, 0)]
    assert heading_levels(hs) == [1, 2, 2]


# ---- builder ----------------------------------------------------------------

def test_build_tree_from_builtin_toc(toc_pdf):
    meta, root = build_tree(toc_pdf, log=lambda m: None)
    assert meta["strategy"] == "toc"
    titles = [c.title for c in root.children]
    assert titles == ["Introduction", "Financial review", "Governance"]
    review = root.children[1]
    assert (review.start_page, review.end_page) == (3, 7)
    assert [c.title for c in review.children] == ["Revenue", "Operating costs", "Dividend policy"]


def test_build_tree_from_printed_contents(spread_pdf):
    seen = {}

    def fake_llm(prompt, system=None, max_tokens=0, **kw):
        seen["prompt"] = prompt
        return [
            {"title": "About us", "page": 3, "level": 1},
            {"title": "Board report", "page": 7, "level": 1},
            {"title": "Financials", "page": 9, "level": 1},
        ]

    meta, root = build_tree(spread_pdf, llm_json=fake_llm, log=lambda m: None)
    assert meta["strategy"] == "contents"
    assert "Board report" in seen["prompt"]  # the Contents text reached the LLM
    pages = {c.title: (c.start_page, c.printed_page) for c in root.children}
    assert pages == {"About us": (3, 3), "Board report": (5, 7), "Financials": (7, 9)}


def test_summarize_tree_batches_and_fills_all(toc_pdf):
    calls = []

    def fake_llm(prompt, system=None, max_tokens=0, **kw):
        calls.append(prompt)
        ids = re.findall(r"### id: (\S+) \|", prompt)
        return {i: f"About {i}" for i in ids}

    meta, root = build_tree(toc_pdf, log=lambda m: None)
    with pymupdf.open(toc_pdf) as doc:
        summarize_tree(doc, root, fake_llm, meta["title"], log=lambda m: None)
    assert all(n.summary for n in root.walk())
    assert len(calls) < sum(1 for _ in root.walk())  # batched, not one call per node


def test_extract_summaries_accepts_common_shapes():
    assert extract_summaries({"1": "a", "2": "b"}, ["1", "2"]) == {"1": "a", "2": "b"}
    assert extract_summaries({"summaries": {"1": "a"}}, ["1"]) == {"1": "a"}
    assert extract_summaries([{"id": "1", "summary": "a"}], ["1"]) == {"1": "a"}
    assert extract_summaries({"summary": "whole doc"}, ["0"]) == {"0": "whole doc"}
    assert extract_summaries(None, ["1"]) == {}


def test_retry_skips_cache_when_model_skips_a_section(toc_pdf):
    seen = []

    def forgetful_llm(prompt, system=None, max_tokens=0, use_cache=True):
        seen.append(use_cache)
        ids = re.findall(r"### id: (\S+) \|", prompt)
        return {i: f"About {i}" for i in ids[1:]} if use_cache else {i: "x" for i in ids}

    meta, root = build_tree(toc_pdf, log=lambda m: None)
    with pymupdf.open(toc_pdf) as doc:
        summarize_tree(doc, root, forgetful_llm, meta["title"], log=lambda m: None)
    assert all(n.summary for n in root.walk())
    assert False in seen  # the second attempt bypassed the cache


def test_parent_keyed_by_child_titles_is_retried_with_explicit_ids(toc_pdf):
    """Real Gemini bug: for a parent, it re-summarised the children by title."""
    prompts = []

    def confused_llm(prompt, system=None, max_tokens=0, use_cache=True):
        prompts.append(prompt)
        ids = re.findall(r"### id: (\S+) \|", prompt)
        if ids == ["0"] and use_cache:
            return {"Introduction": "x", "Financial review": "y", "Governance": "z"}
        return {i: f"About {i}" for i in ids}

    meta, root = build_tree(toc_pdf, log=lambda m: None)
    with pymupdf.open(toc_pdf) as doc:
        summarize_tree(doc, root, confused_llm, meta["title"], log=lambda m: None)
    assert root.summary == "About 0"
    assert 'exactly these keys: "0"' in prompts[-1]
    assert "AS A WHOLE" in prompts[-1]
