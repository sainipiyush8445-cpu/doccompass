"""The MCP server, tested in memory with the official MCP client."""

import anyio
import pytest
from mcp import Client

from doccompass import server as srv
from doccompass.indexer import build_tree, save_tree


@pytest.fixture
def data_dir(toc_pdf, tmp_path, monkeypatch):
    meta, root = build_tree(toc_pdf, log=lambda m: None)
    trees = tmp_path / "trees"
    save_tree(trees / "toc.json", meta, root)
    monkeypatch.setattr(srv, "TREES_DIR", trees)
    monkeypatch.setattr(srv, "PDFS_DIR", toc_pdf.parent)
    srv._open_docs.clear()
    yield
    srv._open_docs.clear()


def call(tool, **args):
    async def run():
        async with Client(srv.server) as client:
            result = await client.call_tool(tool, args)
            return result.content[0].text
    return anyio.run(run)


def test_tools_are_listed_and_read_only(data_dir):
    async def run():
        async with Client(srv.server) as client:
            tools = (await client.list_tools()).tools
            prompts = (await client.list_prompts()).prompts
            return tools, prompts, client.instructions
    tools, prompts, instructions = anyio.run(run)
    assert {t.name for t in tools} == {"list_documents", "get_outline", "read_section", "search"}
    assert all(t.annotations.read_only_hint for t in tools)
    assert [p.name for p in prompts] == ["research_question"]
    assert "get_outline" in instructions


def test_list_documents(data_dir):
    text = call("list_documents")
    assert "- toc:" in text and "10 pages" in text


def test_outline_read_and_search(data_dir):
    assert "[2] Financial review" in call("get_outline", doc="toc")
    revenue_id = call("search", doc="toc", query="Revenue").split("in [")[1].split("]")[0]
    assert "Revenue" in call("read_section", doc="toc", node=revenue_id)


def test_errors_are_returned_as_text(data_dir):
    assert call("get_outline", doc="missing").startswith("Error: No tree index")
    assert call("read_section", doc="toc", node="9.9").startswith("Error:")
