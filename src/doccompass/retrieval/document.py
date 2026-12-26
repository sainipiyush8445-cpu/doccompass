"""A loaded document: its tree index plus the PDF, with the tools an LLM uses.

Tools (also exposed over MCP in Phase 3):
  outline(node_id)  -> the node's children: titles, pages, summaries
  read(node_id)     -> the node's text, labelled with PDF and printed page numbers
  search(query)     -> exact keyword search across all pages
"""

from __future__ import annotations

import math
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

    def node_at_page(self, pdf_page: int, position: int | None = None) -> Node:
        """Deepest node containing pdf_page.

        Several heading-based sections can share a page. With `position` (a
        character offset in the page text) the section whose heading comes
        last before that position wins; otherwise the latest-starting one.
        """
        candidates = [n for n in self._order[1:] if n.start_page <= pdf_page <= n.end_page]
        if not candidates:
            return self.root
        depth = max(n.id.count(".") for n in candidates)
        deepest = [n for n in candidates if n.id.count(".") == depth]
        if position is not None and len(deepest) > 1:
            text = self.page_text(pdf_page)
            best, best_at = None, -1
            for n in deepest:
                at = -1 if n.start_page < pdf_page else _find_loose(text, n.title[:30])
                if at <= position and at > best_at or (best is None and at <= position):
                    best, best_at = n, at
            if best is not None:
                return best
        return max(deepest, key=lambda n: n.start_page)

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

    def read(self, node_id: str, max_chars: int = READ_CHARS, from_page: int | None = None) -> tuple[str, list[int]]:
        """The node's own text with page labels, and the PDF pages it covers.

        A heading-based node starts at its heading and stops where the next
        heading begins, even when both are on the same page. Long sections are
        truncated; `from_page` continues reading from a later page.
        """
        node = self.node(node_id)
        nxt = self._next_node(node)
        first = node.start_page
        if from_page is not None:
            if not node.start_page <= from_page <= node.end_page:
                raise KeyError(f"page {from_page} is outside [{node.id}] (PDF p.{node.start_page}-{node.end_page})")
            first = from_page
        parts, pages, total, truncated = [], [], 0, False
        for p in range(first, node.end_page + 1):
            text = self.page_text(p)
            begin, stop = 0, len(text)
            if p == node.start_page and p == first and node.source == "heading":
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
            last = pages[-1] if pages else first
            # The last page was cut mid-way: resume from it (or the next page if
            # this read already started there, so reading always moves forward).
            nxt_page = last if last > first else min(last + 1, node.end_page)
            how = f'open it to see its parts, or continue with {{"action": "read", "node": "{node.id}", "from_page": {nxt_page}}}' \
                if node.children else f'continue with {{"action": "read", "node": "{node.id}", "from_page": {nxt_page}}}'
            out += f"\n... (truncated at PDF p.{last}; this section runs to PDF p.{node.end_page}. To read on, {how})"
        return out, pages

    def search(self, query: str, max_hits: int = 8) -> list[SearchHit]:
        """Pages matching the query words, best first (a small BM25-like score).

        - rare words count more than common ones (IDF), so "subsidiaries"
          outweighs "March" or "2026"
        - repeating a word helps only a little (log), so long lists of names
          don't swamp a page that states the fact once
        - an exact phrase, or all words close together, earns a bonus
        - with 3+ words, a page may miss one of them
        """
        words = list(dict.fromkeys(w for w in re.findall(r"\w+", query.lower()) if len(w) > 2))
        if not words:
            words = query.lower().split()
        if not words:
            return []
        phrase = " ".join(query.lower().split())
        n_pages = self.pdf.page_count
        texts = {p: " ".join(self.page_text(p).lower().split()) for p in range(1, n_pages + 1)}
        df = {w: sum(1 for t in texts.values() if w in t) for w in words}
        idf = {w: math.log((n_pages + 1) / (df[w] + 0.5)) for w in words}
        need = len(words) if len(words) < 3 else len(words) - 1

        hits: list[SearchHit] = []
        for p, low in texts.items():
            counts = {w: low.count(w) for w in words}
            present = [w for w in words if counts[w]]
            if len(present) < need:
                continue
            score = sum(idf[w] * (1 + math.log(counts[w])) for w in present)
            if len(words) > 1 and phrase in low:
                score += 2 * sum(idf.values())
            elif len(present) == len(words) and len(words) > 1 and _close_together(low, words):
                score += sum(idf.values())
            idx = low.find(phrase) if len(words) > 1 and phrase in low else _best_window(low, present, idf)
            snippet = low[max(0, idx - 120): idx + 220].strip()
            # Label the hit with the section where the snippet is, not the page's first section.
            probe = low[idx: idx + 40]
            raw_pos = _find_loose(self.page_text(p), probe)
            node = self.node_at_page(p, raw_pos if raw_pos >= 0 else None)
            hits.append(SearchHit(p, self.printed(p), node.id, node.title, snippet, round(score, 2)))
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


def _best_window(text: str, words: list[str], idf: dict[str, float], window: int = 200) -> int:
    """Position in text where the most (IDF-weighted) query words occur together.

    Candidates are the occurrences of the rarest word; the snippet is centred
    there, so a page that mentions the word in passing early on still shows
    the sentence that actually matches the query.
    """
    rarest = max(words, key=lambda w: idf[w])
    best_pos, best_score = text.find(rarest), -1.0
    for m in re.finditer(re.escape(rarest), text):
        lo, hi = max(0, m.start() - window), m.end() + window
        chunk = text[lo:hi]
        score = sum(idf[w] for w in words if w in chunk)
        if score > best_score:
            best_pos, best_score = m.start(), score
    return best_pos


def _close_together(text: str, words: list[str], window: int = 300) -> bool:
    """True if every word occurs within `window` characters of the rarest one."""
    rarest = min(words, key=text.count)
    for m in re.finditer(re.escape(rarest), text):
        lo, hi = max(0, m.start() - window), m.end() + window
        if all(w in text[lo:hi] for w in words):
            return True
    return False


def _compact(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def _find_loose(text: str, probe: str) -> int:
    pattern = r"\s*".join(re.escape(ch) for ch in probe if not ch.isspace())
    if not pattern:
        return -1
    m = re.search(pattern, text, re.IGNORECASE)
    return m.start() if m else -1
