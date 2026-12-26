import pymupdf
import pytest

from doccompass.indexer import build_tree, save_tree
from doccompass.retrieval import Document, ask


@pytest.fixture
def doc(toc_pdf, tmp_path):
    """A Document built from the synthetic TOC PDF (no LLM needed)."""
    meta, root = build_tree(toc_pdf, log=lambda m: None)
    trees = tmp_path / "trees"
    save_tree(trees / "toc.json", meta, root)
    d = Document.load("toc", trees_dir=trees, pdfs_dir=toc_pdf.parent)
    yield d
    d.close()


def scripted(*actions):
    """A fake LLM that replays the given actions and records the prompts."""
    queue = list(actions)
    prompts = []

    def llm(prompt, system=None, max_tokens=0, **kw):
        prompts.append(prompt)
        return queue.pop(0)

    llm.prompts = prompts
    return llm


def test_outline_lists_children_with_pages(doc):
    text = doc.outline("0")
    assert "[2] Financial review (PDF p.3-7, 3 parts)" in text
    assert "[2.1] Revenue" in doc.outline("2")


def test_read_heading_section_stops_at_next_heading(doc):
    revenue = next(n for n in doc.root.walk() if n.title == "Revenue")
    text, pages = doc.read(revenue.id)
    assert text.splitlines()[1].startswith("Revenue")
    assert "Operating costs" not in text
    assert pages == [revenue.start_page] or pages[0] == revenue.start_page


def test_read_labels_pages_with_printed_numbers(doc):
    text, pages = doc.read("1")
    assert "--- [PDF p.1 | printed p.1] ---" in text
    assert pages == [1, 2]


def test_search_finds_pages_and_nodes(doc):
    hits = doc.search("Dividend policy")
    assert hits and hits[0].pdf_page == 6
    assert hits[0].node_title == "Dividend policy"
    assert "No page contains" in doc.search_text("zzzz qqqq")


def test_path_to(doc):
    node = next(n for n in doc.root.walk() if n.title == "Dividend policy")
    assert [n.title for n in doc.path_to(node.id)][-2:] == ["Financial review", "Dividend policy"]


def test_ask_navigates_reads_and_cites(doc):
    node = next(n for n in doc.root.walk() if n.title == "Dividend policy")
    llm = scripted(
        {"thought": "financial", "action": "open", "node": "2"},
        {"thought": "dividends", "action": "read", "node": node.id},
        {"action": "answer", "answer": "It is described on page 6.",
         "sources": [{"node": node.id, "pdf_page": 6}], "confidence": "high"},
    )
    steps = []
    result = ask(doc, "What is the dividend policy?", llm, on_step=steps.append)
    assert [s.action for s in steps] == ["open", "read", "answer"]
    assert result.answer == "It is described on page 6."
    assert result.sources[0].verified and result.sources[0].printed_page == 6
    assert result.path[-1] == "Dividend policy"
    assert result.confidence == "high"
    assert result.llm_calls == 3
    assert "Dividend policy" in llm.prompts[-1]  # the read text reached the model


def test_citation_of_unread_page_is_flagged_low_confidence(doc):
    llm = scripted({"action": "answer", "answer": "Guess.", "sources": [{"node": "3", "pdf_page": 9}],
                    "confidence": "high"})
    result = ask(doc, "Anything?", llm)
    assert result.sources[0].verified is False
    assert result.confidence == "low"


def test_search_results_count_as_evidence(doc):
    llm = scripted(
        {"action": "search", "query": "Operating costs"},
        {"action": "answer", "answer": "Page 4.", "sources": [{"pdf_page": 4}], "confidence": "medium"},
    )
    result = ask(doc, "Where are operating costs?", llm)
    assert result.sources[0].verified
    assert result.sources[0].title == "Operating costs"


def test_bad_node_id_is_reported_not_crashing(doc):
    llm = scripted(
        {"action": "read", "node": "9.9"},
        {"action": "answer", "answer": "No.", "sources": [], "confidence": "low"},
    )
    result = ask(doc, "Q?", llm)
    assert "No node with id '9.9'" in llm.prompts[1]
    assert result.answer == "No."


def test_step_limit_forces_an_answer(doc):
    llm = scripted(*[{"action": "open", "node": "0"}] * 3)
    result = ask(doc, "Q?", llm, max_steps=3)
    assert result.llm_calls == 3
    assert "could not find" in result.answer.lower()
    assert "last step" in llm.prompts[-1]
