# DocCompass

**Vectorless, reasoning-based RAG for long documents — served over MCP.**

DocCompass reads long PDFs (annual reports, manuals, legal acts) the way a human expert does:
it builds a **tree index** of chapters → sections → subsections, and lets an LLM **navigate**
that tree to find the answer. No embeddings, no vector database, no chunking.

Every answer comes with the **navigation path** the model took and **page-level citations**.

```
Q: How does the company manage currency risk?

Path:    Annual Report → Risk Management (p.88) → Currency Risk (p.92)
Answer:  ...
Sources: Section 3.2 "Currency Risk", pages 92–94
```

> 🚧 **Status:** Phase 3 — MCP server done. See the roadmap below.

---

## Why vectorless?

Vector RAG retrieves text that is *similar* to the question. For long, structured documents,
similar is often not *relevant*: context gets split across chunks, and the retriever can't use
the document's own structure. DocCompass replaces similarity search with LLM reasoning over the
document's hierarchy — and benchmarks the two approaches head to head.

## Architecture (planned)

```
PDF ──► Tree Indexer ──► tree.json ──► MCP Server ──► LLM client
        (headings, TOC,                (list_documents,   (Claude Desktop,
         LLM summaries)                 get_outline,        Cursor, or the
                                        read_section,       DocCompass UI)
                                        keyword_search)
```

## Roadmap

- [x] **Phase 0 — Setup:** repo, environment, LLM connection test, PDF inspection
- [x] **Phase 1 — Tree indexer:** PDF → hierarchical tree JSON with node summaries
- [x] **Phase 2 — Retrieval engine:** LLM navigates the tree, answers with path + citations
- [x] **Phase 3 — MCP server:** expose navigation tools to any MCP client
- [ ] **Phase 4 — Benchmark:** compare against a vector-RAG baseline (accuracy, citations, cost, latency)
- [ ] **Phase 5 — Demo & polish:** tree-path web UI, demo GIF, PyPI release

## How the indexer works (Phase 1)

```
PDF
 ├─ 1. Top-level structure, best source first:
 │     a. built-in bookmarks (TOC)            → exact, no LLM needed
 │     b. printed "Contents" page             → LLM extracts titles + printed page numbers
 │     c. chapter-sized headings (font size)  → fallback for PDFs with neither
 ├─ 2. Page map: printed page numbers → PDF pages
 │     (annual reports mix two-page spreads with single pages, so "page 122"
 │      can be PDF page 96; footers are read and the longest consistent
 │      sequence of numbers is kept, ignoring stray digits like years)
 ├─ 3. Sub-sections: headings inside each large section, detected by font
 │     size, nested by size (e.g. "Annexure" titles above their sub-headings)
 └─ 4. Summaries: 1–2 sentences per node, bottom-up, batched 8 nodes per call;
       retries on rate limits and caches every answer on disk
```

Results on real annual reports:

| Report | Pages | Strategy | Nodes | LLM calls for summaries |
|---|---|---|---|---|
| Infosys 2025-26 | 383 | built-in TOC | 215 | 30 |
| Wipro 2025-26 | 548 | printed Contents | 601 | 77 |

### Build and view an index

```bash
python scripts/build_index.py data/pdfs/infosys-2026.pdf
python scripts/show_tree.py data/trees/infosys-2026.json --depth 2
python scripts/show_tree.py data/trees/infosys-2026.json --node 3.1 --summaries
```

Useful options: `--no-summaries` (structure only, no LLM), `--strategy toc|contents|headings`,
`--contents-page N`.

## How question answering works (Phase 2)

```bash
python scripts/ask.py wipro-2026 "What dividend did Wipro pay this year?" --verbose
```

```
  📂 open 7.1  → Board’s Report
  📖 read 7.1.2  → Key highlights of the financial performance ... (PDF p.96)
  ✅ answer

Path:    Wipro 2026 → Statutory Reports and Financial Statements → Board’s Report → Key highlights ...
Answer:  ...
Sources:
  - PDF p.96, printed p.122: [7.1.2] Key highlights of the financial performance ...
Confidence: high  |  LLM calls: 3
```

The LLM never sees the whole document. It starts from the root outline (titles +
summaries) and, one JSON action per step, chooses to:

| Action | What it does |
|---|---|
| `open <id>` | show a section's parts and their summaries (go deeper) |
| `read <id>` | read a section's text, labelled with PDF and printed page numbers |
| `search <words>` | exact keyword search over every page (names, numbers, terms) |
| `answer` | answer with sources and a confidence level |

### Results on real questions

`scripts/run_questions.py` runs a question set and checks every answer against the
expected value, and every citation against the cited page's own text ("grounded").

```bash
python scripts/run_questions.py data/questions/smoke.json
```

Three runs on 7 questions (Infosys + Wipro), each fixing what the previous run exposed:

| Run | Answers correct | Citations correct | Avg LLM calls | What changed before this run |
|---|---|---|---|---|
| 1 | 5/6 | 4/7 | 5.0 | first run |
| 2 | 5/6 | 6/7 | 4.4 | continue truncated reads, block repeated actions, tolerant id/action parsing, IDF-weighted search |
| 3 | **6/6** | **7/7** | **3.4** | search snippets centred on the best-matching sentence; prefer stated figures over counting lists |

Model: `gemini-3.5-flash-lite` (free tier). The climate-risks question is open-ended, so only its citation is scored.

Failures found and fixed along the way: the model re-reading a truncated section six
times; answers missing the `"action"` field; node ids written as `[2]`; search ranking long
lists of subsidiary names above the one sentence stating "148 subsidiaries"; and a search
hit labelled with the wrong section because two sections shared a page.

Safeguards: a step limit (forces an answer), helpful errors for invalid ids,
older page text shortened to keep prompts small, and **citation checking** — an
answer citing a page the model never read or saw in a search result is marked
unverified and downgraded to low confidence. Text of heading-based sections is cut
precisely at the next heading, even mid-page. Add `--json` for machine-readable output.

## MCP server (Phase 3)

DocCompass runs as an MCP server, so any MCP client (Claude Desktop, Cursor, ...) can
navigate your documents. The client's own model does the reasoning; the server only
serves the tree and the pages — the same tools the Phase 2 navigator uses.

| Tool | What it returns |
|---|---|
| `list_documents()` | indexed documents with titles, page counts and summaries |
| `get_outline(doc, node="0")` | a section and its parts, with page ranges and summaries |
| `read_section(doc, node, from_page=None)` | a section's text with PDF + printed page labels |
| `search(doc, query, max_hits=8)` | best-matching pages with their section and a snippet |

All tools are marked read-only. There is also a `research_question` prompt. Built with the
official MCP Python SDK 2.x (`MCPServer`), stdio transport.

Check it locally (starts the server as a subprocess, like Claude Desktop does):

```bash
python scripts/check_mcp.py
```

### Connect it to Claude Desktop

Easiest: run the installer (with the virtual environment active). It finds Claude Desktop's
config file, backs it up, and adds DocCompass without touching other settings:

```bash
python scripts/install_claude_desktop.py
```

Then quit Claude Desktop completely (system tray icon → Quit) and reopen it.

Or by hand:

1. In Claude Desktop: **Settings → Desktop app → Manage** (next to Extensions) → **Local MCP servers → Edit config**.
2. Open `claude_desktop_config.json` in a text editor and add, inside the outer braces:

```json
"mcpServers": {
  "doccompass": {
    "command": "C:\\Users\\<you>\\Desktop\\doccompass\\.venv\\Scripts\\python.exe",
    "args": ["-m", "doccompass.server"]
  }
}
```

   (use the full path to your virtual environment's Python; double every backslash on Windows;
   on macOS/Linux it is `.venv/bin/python`.)
3. Quit Claude Desktop completely and reopen it. Then ask, for example:
   *"Using DocCompass, how many subsidiaries did Wipro have as of March 31, 2026?"*

## Project structure

```
doccompass/
├── src/doccompass/
│   ├── config.py            # settings loaded from .env
│   ├── llm.py               # any LLM: retries, JSON parsing, disk cache
│   └── indexer/
│       ├── tree.py          # Node, nesting, page ranges, JSON save/load
│       ├── pagemap.py       # printed page numbers → PDF pages
│       ├── headings.py      # heading detection from font sizes
│       ├── strategies.py    # TOC / printed Contents / headings
│       ├── builder.py       # build_tree(): puts it all together
│       └── summarize.py     # batched, bottom-up LLM summaries
│   ├── server.py            # the MCP server (Phase 3)
│   └── retrieval/
│       ├── document.py      # tools: outline, read, search (+ page labels)
│       └── navigator.py     # the agent loop and citation checks
├── scripts/
│   ├── test_llm.py          # check your LLM connection
│   ├── inspect_pdf.py       # what structure does a PDF have?
│   ├── build_index.py       # PDF → data/trees/<name>.json
│   ├── show_tree.py         # print a tree index
│   ├── ask.py               # ask a question, get a cited answer
│   ├── run_questions.py     # run a question set and score it
│   └── check_mcp.py         # test the MCP server locally
├── tests/                   # pytest tests (synthetic PDFs, fake LLM)
├── data/
│   ├── pdfs/                # your PDFs (not committed)
│   ├── trees/               # generated tree indexes
│   └── cache/               # cached LLM answers (not committed)
├── .env.example
├── requirements.txt
└── pyproject.toml
```

## Setup

```bash
git clone https://github.com/sainipiyush8445-cpu/doccompass.git
cd doccompass

python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt
pip install -e .

cp .env.example .env      # Windows: copy .env.example .env
# then open .env and set LLM_PROVIDER, LLM_MODEL and your API key
```

Check that everything works:

```bash
python scripts/test_llm.py
python scripts/inspect_pdf.py data/pdfs/your-report.pdf
pytest
```

Then build your first index:

```bash
python scripts/build_index.py data/pdfs/your-report.pdf
```

## Supported LLMs

| Provider | `LLM_PROVIDER` | Key in `.env` |
|---|---|---|
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Google Gemini | `gemini` | `GEMINI_API_KEY` |
| Ollama (local, free) | `ollama` | none — run `ollama serve` |

## License

MIT
