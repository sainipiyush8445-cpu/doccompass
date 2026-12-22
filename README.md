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

> 🚧 **Status:** Phase 0 — project setup. See the roadmap below.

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
- [ ] **Phase 1 — Tree indexer:** PDF → hierarchical tree JSON with node summaries
- [ ] **Phase 2 — Retrieval engine:** LLM navigates the tree, answers with path + citations
- [ ] **Phase 3 — MCP server:** expose navigation tools to any MCP client
- [ ] **Phase 4 — Benchmark:** compare against a vector-RAG baseline (accuracy, citations, cost, latency)
- [ ] **Phase 5 — Demo & polish:** tree-path web UI, demo GIF, PyPI release

## Project structure

```
doccompass/
├── src/doccompass/      # the package
│   ├── config.py        # settings loaded from .env
│   └── llm.py           # one function to call any supported LLM
├── scripts/
│   ├── test_llm.py      # check your LLM connection
│   └── inspect_pdf.py   # check a PDF's pages and built-in table of contents
├── tests/               # pytest tests
├── data/
│   ├── pdfs/            # your PDFs (not committed)
│   └── trees/           # generated tree indexes (Phase 1)
├── .env.example         # copy to .env and fill in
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

## Supported LLMs

| Provider | `LLM_PROVIDER` | Key in `.env` |
|---|---|---|
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Google Gemini | `gemini` | `GEMINI_API_KEY` |
| Ollama (local, free) | `ollama` | none — run `ollama serve` |

## License

MIT
