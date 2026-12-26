"""Phase 3 check: start the DocCompass MCP server the way Claude Desktop does
(a subprocess over stdio), list its tools and make a few calls.

Usage:
    python scripts/check_mcp.py
    python scripts/check_mcp.py wipro-2026 "subsidiaries associate joint venture"
"""

import os
import sys

import anyio
from mcp import Client, StdioServerParameters


async def main(doc: str | None, query: str) -> int:
    env = {k: v for k, v in os.environ.items() if k.startswith("DOCCOMPASS_")}
    params = StdioServerParameters(command=sys.executable, args=["-m", "doccompass.server"], env=env or None)
    async with Client(params) as client:
        print(f"✅ Connected to {client.server_info.name} {client.server_info.version}")
        tools = (await client.list_tools()).tools
        print("Tools: " + ", ".join(t.name for t in tools))

        docs = (await client.call_tool("list_documents", {})).content[0].text
        print("\n" + docs)
        if doc is None:
            ids = [line[2:].split(":")[0] for line in docs.splitlines() if line.startswith("- ")]
            if not ids:
                print("\n⚠️  No indexed documents yet: run scripts/build_index.py first.")
                return 1
            doc = ids[0]

        outline = (await client.call_tool("get_outline", {"doc": doc})).content[0].text
        print(f"\nget_outline({doc}):\n" + "\n".join(outline.splitlines()[:12]) + "\n  ...")
        hits = (await client.call_tool("search", {"doc": doc, "query": query, "max_hits": 3})).content[0].text
        print(f"\nsearch({doc}, {query!r}):\n{hits}")
    if outline.startswith("Error") or hits.startswith("Error"):
        print("\n⚠️  The server runs, but a tool returned an error (see above).")
        return 1
    print("\n✅ The MCP server works. Next: add it to Claude Desktop (see README, Phase 3).")
    return 0


if __name__ == "__main__":
    doc = sys.argv[1] if len(sys.argv) > 1 else None
    query = sys.argv[2] if len(sys.argv) > 2 else "dividend per share"
    sys.exit(anyio.run(main, doc, query))
