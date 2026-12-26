"""Print a tree index so you can check it by eye.

Usage:
    python scripts/show_tree.py data/trees/infosys-2026.json
    python scripts/show_tree.py data/trees/infosys-2026.json --depth 2
    python scripts/show_tree.py data/trees/infosys-2026.json --summaries
    python scripts/show_tree.py data/trees/infosys-2026.json --node 3.1
"""

import argparse
import sys
import textwrap
from pathlib import Path

from doccompass.indexer import load_tree


def main() -> int:
    ap = argparse.ArgumentParser(description="Print a DocCompass tree index.")
    ap.add_argument("tree", type=Path)
    ap.add_argument("--depth", type=int, default=2, help="levels to show below the start node")
    ap.add_argument("--summaries", action="store_true", help="show node summaries")
    ap.add_argument("--node", default="0", help="start from this node id (default: root)")
    args = ap.parse_args()

    if not args.tree.exists():
        print(f"❌ File not found: {args.tree}")
        return 1
    meta, root = load_tree(args.tree)
    start = root.find(args.node)
    if start is None:
        print(f"❌ No node with id {args.node}")
        return 1

    print(f"{meta['title']}  |  {meta['pages']} pages  |  {meta['node_count']} nodes  |  "
          f"strategy: {meta['strategy']}  |  model: {meta.get('model', 'none')}\n")

    def show(node, depth):
        if depth > args.depth:
            return
        indent = "  " * depth
        printed = f", printed p.{node.printed_page}" if node.printed_page else ""
        more = f"  [+{len(node.children)}]" if node.children and depth == args.depth else ""
        print(f"{indent}[{node.id}] {node.title}  (PDF p.{node.start_page}-{node.end_page}{printed}){more}")
        if args.summaries and node.summary:
            for line in textwrap.wrap(node.summary, 90):
                print(f"{indent}      {line}")
        for child in node.children:
            show(child, depth + 1)

    show(start, 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
