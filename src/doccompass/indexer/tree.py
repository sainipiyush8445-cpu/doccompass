"""The tree data structure: a document is a tree of Nodes with page ranges."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Node:
    title: str
    start_page: int  # 1-based PDF page where the node starts
    end_page: int = 0  # 1-based PDF page where the node ends (inclusive)
    level: int = 0  # 0 = whole document, 1 = chapter, 2 = section, ...
    id: str = ""
    printed_page: int | None = None  # page number printed on the page, if known
    summary: str = ""
    source: str = ""  # how the node was found: toc | contents | heading
    children: list["Node"] = field(default_factory=list)

    # ---- traversal -------------------------------------------------------
    def walk(self):
        """Yield this node and all descendants, depth first."""
        yield self
        for child in self.children:
            yield from child.walk()

    def find(self, node_id: str) -> "Node | None":
        return next((n for n in self.walk() if n.id == node_id), None)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    # ---- serialisation ---------------------------------------------------
    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "title": self.title,
            "level": self.level,
            "start_page": self.start_page,
            "end_page": self.end_page,
        }
        if self.printed_page is not None:
            d["printed_page"] = self.printed_page
        if self.source:
            d["source"] = self.source
        d["summary"] = self.summary
        d["children"] = [c.to_dict() for c in self.children]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        return cls(
            id=d["id"],
            title=d["title"],
            level=d["level"],
            start_page=d["start_page"],
            end_page=d["end_page"],
            printed_page=d.get("printed_page"),
            source=d.get("source", ""),
            summary=d.get("summary", ""),
            children=[cls.from_dict(c) for c in d.get("children", [])],
        )


def nest(flat: list[Node]) -> list[Node]:
    """Turn a flat, ordered list of nodes with levels into a nested list.

    A node becomes the child of the closest earlier node with a smaller level.
    """
    roots: list[Node] = []
    stack: list[Node] = []
    for node in flat:
        while stack and stack[-1].level >= node.level:
            stack.pop()
        (stack[-1].children if stack else roots).append(node)
        stack.append(node)
    return roots


def finalize(root: Node) -> Node:
    """Assign ids, sort children by page, and fill in end pages.

    A node ends where its next sibling starts. TOC and Contents sections start
    on a fresh page, so they end the page before; headings can start mid-page,
    so a heading-based node ends ON the page where the next one starts.
    """

    def visit(node: Node, node_id: str, level: int) -> None:
        node.id = node_id
        node.level = level
        node.children.sort(key=lambda c: c.start_page)
        for i, child in enumerate(node.children):
            if i + 1 < len(node.children):
                nxt = node.children[i + 1]
                end = nxt.start_page if nxt.source == "heading" else nxt.start_page - 1
                child.end_page = max(child.start_page, min(end, node.end_page))
            else:
                child.end_page = node.end_page
            prefix = "" if node_id == "0" else f"{node_id}."
            visit(child, f"{prefix}{i + 1}", level + 1)

    visit(root, "0", 0)
    return root


def save_tree(path: Path, meta: dict, root: Node) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {**meta, "root": root.to_dict()}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_tree(path: Path) -> tuple[dict, Node]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Node.from_dict(data.pop("root"))
    return data, root
