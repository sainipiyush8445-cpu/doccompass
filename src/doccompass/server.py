"""Phase 3: DocCompass as an MCP server.

Any MCP client (Claude Desktop, Cursor, ...) can navigate your indexed
documents with the same tools the Phase 2 navigator uses. The client's own
model does the reasoning; this server only serves the tree and the pages.

Run it (stdio transport, as MCP clients expect):
    python -m doccompass.server

Data location: the `data/` folder of this project, or the folder named by the
DOCCOMPASS_DATA environment variable (must contain trees/ and pdfs/).

Note: a stdio server talks to its client over stdout, so nothing in here
may print(); diagnostics go to stderr via logging.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .indexer import load_tree
from .retrieval.document import Document

log = logging.getLogger("doccompass")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DOCCOMPASS_DATA", PROJECT_ROOT / "data"))
TREES_DIR = DATA_DIR / "trees"
PDFS_DIR = DATA_DIR / "pdfs"

INSTRUCTIONS = """DocCompass serves long PDF documents (e.g. company annual reports) as a navigable
tree of sections with summaries. There are no embeddings: you find answers by navigating.

How to answer a question:
1. list_documents to see what is available.
2. get_outline(doc) for the top level; the summaries say what each section contains.
3. get_outline(doc, node) to go deeper into the most promising section.
4. read_section(doc, node) to read the actual text; continue long sections with from_page.
5. search(doc, query) for exact names, numbers or terms, or when browsing doesn't find it.
Cite the PDF page numbers shown in the page labels. Answer only from text you have read."""

READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

server = MCPServer(name="DocCompass", instructions=INSTRUCTIONS, version="0.3.0")

_open_docs: dict[str, Document] = {}


def _doc(doc_id: str) -> Document:
    doc_id = doc_id.strip().removesuffix(".json")
    if doc_id not in _open_docs:
        _open_docs[doc_id] = Document.load(doc_id, trees_dir=TREES_DIR, pdfs_dir=PDFS_DIR)
    return _open_docs[doc_id]


@server.tool(annotations=READ_ONLY)
def list_documents() -> str:
    """List the indexed documents: id, title, page count and a one-line summary.

    Use the id with the other tools.
    """
    trees = sorted(TREES_DIR.glob("*.json"))
    if not trees:
        return f"No indexed documents in {TREES_DIR}. Build one with scripts/build_index.py."
    lines = []
    for path in trees:
        try:
            meta, root = load_tree(path)
        except Exception as exc:  # a broken file shouldn't hide the others
            lines.append(f"- {path.stem}: (could not read: {exc})")
            continue
        has_pdf = (PDFS_DIR / meta.get("source_file", "")).exists()
        lines.append(
            f"- {path.stem}: {meta.get('title', path.stem)} | {meta.get('pages', '?')} pages | "
            f"{meta.get('node_count', '?')} sections{'' if has_pdf else ' | PDF MISSING'}\n"
            f"  {root.summary}"
        )
    return "Indexed documents:\n" + "\n".join(lines)


@server.tool(annotations=READ_ONLY)
def get_outline(doc: str, node: str = "0") -> str:
    """Show a section and its direct sub-sections, with page ranges and summaries.

    Args:
        doc: document id from list_documents, e.g. "wipro-2026"
        node: section id such as "7.1"; "0" (default) is the whole document
    """
    try:
        return _doc(doc).outline(node)
    except (KeyError, FileNotFoundError) as exc:
        return f"Error: {exc}"


@server.tool(annotations=READ_ONLY)
def read_section(doc: str, node: str, from_page: int | None = None) -> str:
    """Read the text of a section, labelled with PDF and printed page numbers.

    Long sections are truncated; the note at the end says how to continue
    (pass from_page). Prefer the most specific section that holds the answer.

    Args:
        doc: document id, e.g. "wipro-2026"
        node: section id from get_outline, e.g. "7.1.5"
        from_page: optional PDF page to continue a truncated section from
    """
    try:
        text, _pages = _doc(doc).read(node, from_page=from_page)
        return text
    except (KeyError, FileNotFoundError) as exc:
        return f"Error: {exc}"


@server.tool(annotations=READ_ONLY)
def search(doc: str, query: str, max_hits: int = 8) -> str:
    """Keyword search over every page of a document (rare words weigh more).

    Returns the best pages with the section they belong to and a snippet.
    Use a few distinctive words, e.g. "subsidiaries associate joint venture".

    Args:
        doc: document id, e.g. "wipro-2026"
        query: words to look for
        max_hits: number of pages to return (1-20)
    """
    try:
        return _doc(doc).search_text(query, max_hits=max(1, min(int(max_hits), 20)))
    except (KeyError, FileNotFoundError) as exc:
        return f"Error: {exc}"


@server.prompt()
def research_question(doc: str, question: str) -> str:
    """A ready-made prompt: answer a question about a document by navigating it."""
    return (
        f"Answer this question about the document '{doc}' using the DocCompass tools.\n\n"
        f"Question: {question}\n\n"
        "Start with get_outline, go deeper with get_outline on the most promising section, "
        "read_section to read the text, and search for exact terms. "
        "Answer only from text you read, and cite the PDF page numbers (and printed page "
        "numbers) from the page labels. Show the path of sections you followed."
    )


def main() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(name)s: %(message)s")
    log.info("serving %s", DATA_DIR)
    server.run("stdio")


if __name__ == "__main__":
    main()
