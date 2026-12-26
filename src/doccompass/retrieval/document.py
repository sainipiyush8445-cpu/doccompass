"""A loaded document: its tree index plus the PDF, with the tools an LLM uses.

Tools (also exposed over MCP in Phase 3):
  outline(node_id)  -> the node's children: titles, pages, summaries
  read(node_id)     -> the node's text, labelled with PDF and printed page numbers
  search(query)     -> exact keyword search across all pages
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from ..indexer import Node, load_tree
from ..indexer.pagemap import PageMap

TREES_DIR = Path("data/trees")
PDFS_DIR = Path("data/pdfs")
READ_CHARS = 6000


@dataclass
class SearchHit:
    pdf_page: int
    printed_page: int | None
    node_id: str
    node_title: str
    snippet: str
    score: int


class Document:
    def __init__(self, tree_path: Path, pdf_path: Path):
        self.meta, self.root = load_tree(tree_path)
        self.doc_id = self.meta.get("doc_id", tree_path.stem)
        self.pdf_path = pdf_path
        self.pdf = pymupdf.open(pdf_path)
        self._pagemap: PageMap | None = None
        self._page_text: dict[int, str] = {}
        self._order = list(self.root.walk())  # document order, for "next node"

    # ---- loading -----------------------------------------------------------
    @classmethod
    def load(cls, doc_id: str, trees_dir: Path = TREES_DIR, pdfs_dir: Path = PDFS_DIR) -> "Document":
        """Open by id ("wipro-2026") or by a path to the tree JSON."""
        tree_path = Path(doc_id)
        if not tree_path.suffix:
            tree_path = Path(trees_dir) / f"{doc_id}.json"
        if not tree_path.exists():
            available = sorted(p.stem for p in Path(trees_dir).glob("*.json"))
            raise FileNotFoundError(
                f"No tree index '{tree_path}'. Build it with scripts/build_index.py. "
                f"Available: {', '.join(available) or 'none'}"
            )
        meta, _ = load_tree(tree_path)
        pdf_path = Path(pdfs_dir) / meta.get("source_file", f"{tree_path.stem}.pdf")
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        return cls(tree_path, pdf_path)

    def close(self) -> None:
        self.pdf.close()

    # ---- helpers -------------------------------------------------------------
    @property
    def pagemap(self) -> PageMap:
        if self._pagemap is None:
            self._pagemap = PageMap.build(self.pdf)
        return self._pagemap

    def printed(self, pdf_page: int) -> int | None:
        return self.pagemap.to_printed(pdf_page)

    def page_label(self, pdf_page: int) -> str:
        printed = self.printed(pdf_page)
        return f"PDF p.{pdf_page}" + (f" | printed p.{printed}" if printed else "")

    def page_text(self, pdf_page: int) -> str:
        if pdf_page not in self._page_text:
            self._page_text[pdf_page] = self.pdf[pdf_page - 1].get_text()
        return self._page_text[pdf_page]

    def node(self, node_id: str) -> Node:
        node = self.root.find(str(node_id).strip())
        if node is None:
            raise KeyError(f"No node with id '{node_id}'")
        return node

    def path_to(self, node_id: str) -> list[Node]:
        """Nodes from the root down to node_id (inclusive)."""
        target = self.node(node_id)
        parts = target.id.split(".") if target.id != "0" else []
        path = [self.root]
        for i in range(1, len(parts) + 1):
            path.append(self.node(".".join(parts[:i])))
        return path

    def node_at_page(self, pdf_page: int) -> Node:
        """Deepest node whose page range contains pdf_page (latest-starting on ties)."""
        best, best_key = self.root, (0, 0)
        for node in self._order[1:]:
            if node.start_page <= pdf_page <= node.end_page:
                key = (node.id.count(".") + 1, node.start_page)
                if key >= best_key:
                    best, best_key = node, key
        return best

    # ---- tools ---------------------------------------------------------------
    def outline(self, node_id: str = "0") -> str:
        """The node and its direct children, as compact text for an LLM."""
        node = self.node(node_id)
        lines = [f"[{node.id}] {node.title} ({self.page_label(node.start_page)} to PDF p.{node.end_page})"]
        if node.summary:
            lines.append(f"    {node.summary}")
        if not node.children:
            lines.append("    (no sub-sections: use read to see its text)")
        for child in node.children:
            more = f", {len(child.children)} parts" if child.children else ""
            lines.append(f"  [{child.id}] {child.title} (PDF p.{child.start_page}-{child.end_page}{more})")
            if child.summary:
                lines.append(f"      {child.summary}")
        return "\n".join(lines)

    def read(self, node_id: str, max_chars: int = READ_CHARS) -> tuple[str, list[int]]:
        """The node's own text with page labels, and the PDF pages it covers.

        A heading-based node starts at its heading and stops where the next
        heading begins, even when both are on the same page.
        """
        node = self.node(node_id)
        nxt = self._next_node(node)
        parts, pages, total, truncated = [], [], 0, False
        for p in range(node.start_page, node.end_page + 1):
            text = self.page_text(p)
            begin, stop = 0, len(text)
            if p == node.start_page and node.source == "heading":
                i = _find_loose(text, node.title[:30])
                if i >= 0:
                    begin = i
            if nxt is not None and nxt.source == "heading" and p == nxt.start_page:
                j = _find_loose(text[begin + 1:], nxt.title[:30])
                if j >= 0:
                    stop = begin + 1 + j
            chunk = _compact(text[begin:stop])
            if not chunk or chunk.isdigit():  # nothing left but a page number
                continue
            if total + len(chunk) > max_chars:
                chunk = chunk[: max(0, max_chars - total)]
                truncated = True
            parts.append(f"--- [{self.page_label(p)}] ---\n{chunk}")
            pages.append(p)
            total += len(chunk)
            if truncated:
                break
        out = "\n".join(parts) or "(this section has no extractable text)"
        if truncated:
            hint = "open it to see its parts" if node.children else "search for specific words"
            out += f"\n... (truncated: this section runs to PDF p.{node.end_page}; {hint})"
        return out, pages

    def search(self, query: str, max_hits: int = 8) -> list[SearchHit]:
        """Pages containing the query words, best matches first.

        Exact phrase matches score highest, then pages containing every word.
        """
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2] or query.lower().split()
        phrase = " ".join(query.lower().split())
        hits: list[SearchHit] = []
        for p in range(1, self.pdf.page_count + 1):
            text = self.page_text(p)
            low = " ".join(text.lower().split())
            counts = [low.count(w) for w in words]
            if not words or min(counts) == 0:
                continue
            score = sum(counts) + (50 * low.count(phrase) if len(words) > 1 else 0)
            idx = low.find(phrase) if phrase in low else low.find(words[0])
            snippet = low[max(0, idx - 120): idx + 200].strip()
            node = self.node_at_page(p)
            hits.append(SearchHit(p, self.printed(p), node.id, node.title, snippet, score))
        hits.sort(key=lambda h: -h.score)
        return hits[:max_hits]

    def search_text(self, query: str, max_hits: int = 8, hits: list[SearchHit] | None = None) -> str:
        hits = self.search(query, max_hits) if hits is None else hits
        if not hits:
            return f'No page contains all of the words in "{query}". Try fewer or different words.'
        lines = [f'Pages matching "{query}" (best first):']
        for h in hits:
            lines.append(f"- {self.page_label(h.pdf_page)} in [{h.node_id}] {h.node_title}: \"...{h.snippet}...\"")
        return "\n".join(lines)

    def _next_node(self, node: Node) -> Node | None:
        """The node that follows this one in reading order, outside its subtree."""
        if node is self.root:
            return None
        idx = self._order.index(node)
        for other in self._order[idx + 1:]:
            if not other.id.startswith(node.id + "."):
                return other
        return None


def _compact(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def _find_loose(text: str, probe: str) -> int:
    pattern = r"\s*".join(re.escape(ch) for ch in probe if not ch.isspace())
    if not pattern:
        return -1
    m = re.search(pattern, text, re.IGNORECASE)
    return m.start() if m else -1
