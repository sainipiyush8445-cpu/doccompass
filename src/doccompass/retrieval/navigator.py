"""Answer a question by letting the LLM navigate the document tree.

The loop (a small ReAct-style agent, provider-agnostic: plain JSON actions):

    outline of the root
        -> LLM picks an action: open / read / search / answer
        -> the tool runs, its result is added to the transcript
        -> repeat until the LLM answers or the step limit is reached

Citations are checked: an answer may only cite pages the LLM actually read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from .document import Document

MAX_STEPS = 10
KEEP_FULL_READS = 2  # older read results are shortened to save tokens
SHORT_READ_CHARS = 800

SYSTEM = """You answer questions about one long document by navigating its table of contents like an expert reader.

The document is indexed as a tree of sections. Each step, reply with ONE JSON action:

  {"thought": "<short reasoning>", "action": "open",   "node": "<id>"}     show a section's parts and their summaries
  {"thought": "<short reasoning>", "action": "read",   "node": "<id>"}     read a section's text (with page labels)
  {"thought": "<short reasoning>", "action": "search", "query": "<words>"} exact keyword search over all pages
  {"thought": "<short reasoning>", "action": "answer", "answer": "<answer>",
   "sources": [{"node": "<id>", "pdf_page": <int>}], "confidence": "high|medium|low"}

How to navigate:
- Use the summaries to choose the most promising section; open it to go deeper.
- Read the most specific section that should contain the answer. Large sections are truncated: open them instead.
- Use search for exact names, numbers or terms, or when browsing doesn't find the answer.
- If a section doesn't have the answer, go back and try another branch.

How to answer:
- Answer only from text you have read. Quote numbers exactly, with their units and the year they refer to.
- Cite the pdf_page values shown in the page labels of the text you read.
- In this PDF's text, the rupee sign (₹) may appear as a stray letter or symbol (such as H, l, c or `) before a number.
- If the document does not contain the answer, say so plainly with confidence "low" and an empty sources list.

Reply with the JSON object only."""

STEP_PROMPT = """Question: {question}

{transcript}

Step {step} of {max_steps}.{final} Reply with one JSON action."""


@dataclass
class Source:
    node_id: str
    title: str
    pdf_page: int
    printed_page: int | None
    verified: bool  # True if the LLM read this page (or saw it in a search result)


@dataclass
class Step:
    action: str
    target: str
    thought: str
    observation: str = ""


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source]
    path: list[str]  # titles from the root to the main cited section
    confidence: str
    steps: list[Step] = field(default_factory=list)
    llm_calls: int = 0
    pages_read: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": self.confidence,
            "path": self.path,
            "sources": [s.__dict__ for s in self.sources],
            "steps": [{"action": s.action, "target": s.target, "thought": s.thought} for s in self.steps],
            "llm_calls": self.llm_calls,
            "pages_read": self.pages_read,
        }


def ask(
    doc: Document,
    question: str,
    llm_json: Callable[..., object],
    max_steps: int = MAX_STEPS,
    on_step: Callable[[Step], None] | None = None,
) -> Answer:
    history: list[tuple[Step, str]] = []  # (step, full observation)
    pages_read: set[int] = set()
    start = f"Table of contents (root):\n{doc.outline('0')}"
    calls = 0

    for step_no in range(1, max_steps + 1):
        final = " This is the last step: you must answer now." if step_no == max_steps else ""
        prompt = STEP_PROMPT.format(
            question=question,
            transcript=_transcript(start, history),
            step=step_no,
            max_steps=max_steps,
            final=final,
        )
        try:
            action = llm_json(prompt, system=SYSTEM, max_tokens=1024)
        except ValueError:
            action = {}
        calls += 1
        if isinstance(action, list) and action:
            action = action[0]
        if not isinstance(action, dict):
            action = {}

        kind = str(action.get("action", "")).lower().strip()
        thought = str(action.get("thought", ""))[:300]

        if kind == "answer" or (final and kind not in ("answer",)):
            if kind != "answer":  # forced: the model kept exploring on the last step
                action = {"answer": "I could not find the answer within the step limit.",
                          "sources": [], "confidence": "low"}
            step = Step("answer", "", thought)
            if on_step:
                on_step(step)
            history.append((step, ""))
            return _finish(doc, question, action, history, pages_read, calls)

        step, observation = _run_tool(doc, kind, action, thought, pages_read)
        if on_step:
            on_step(step)
        history.append((step, observation))

    return _finish(doc, question, {"answer": "No answer.", "sources": [], "confidence": "low"},
                   history, pages_read, calls)


def _run_tool(doc: Document, kind: str, action: dict, thought: str, pages_read: set[int]):
    node_id = str(action.get("node", "")).strip()
    try:
        if kind == "open":
            obs = doc.outline(node_id)
            return Step("open", node_id, thought, f"{doc.node(node_id).title}"), obs
        if kind == "read":
            text, pages = doc.read(node_id)
            pages_read.update(pages)
            label = f"{doc.node(node_id).title} (PDF p.{pages[0]}-{pages[-1]})" if pages else doc.node(node_id).title
            return Step("read", node_id, thought, label), text
        if kind == "search":
            query = str(action.get("query", "")).strip()
            hits = doc.search(query) if query else []
            pages_read.update(h.pdf_page for h in hits)  # the snippets are evidence too
            obs = doc.search_text(query, hits=hits) if query else "Empty query."
            return Step("search", query, thought, f"{len(hits)} hits"), obs
    except KeyError as exc:
        return Step(kind or "?", node_id, thought, "invalid node"), f"Error: {exc}. Use an id shown in an outline."
    return Step("?", "", thought, "invalid action"), (
        'Error: unknown action. Use "open", "read", "search" or "answer" as JSON.'
    )


def _transcript(start: str, history: list[tuple[Step, str]]) -> str:
    parts = [start]
    read_positions = [i for i, (s, _) in enumerate(history) if s.action == "read"]
    keep_full = set(read_positions[-KEEP_FULL_READS:])
    for i, (step, obs) in enumerate(history):
        target = f" {step.target}" if step.target else ""
        if step.action == "read" and i not in keep_full:
            obs = obs[:SHORT_READ_CHARS] + "\n... (older read shortened; read again if needed)"
        parts.append(f"> You: {step.action}{target}\n{obs}")
    return "\n\n".join(parts)


def _finish(doc, question, action, history, pages_read, calls) -> Answer:
    sources: list[Source] = []
    for raw in action.get("sources") or []:
        if not isinstance(raw, dict):
            continue
        node_id = str(raw.get("node", "")).strip()
        try:
            page = int(raw.get("pdf_page"))
        except (TypeError, ValueError):
            page = None
        try:
            node = doc.node(node_id) if node_id else (doc.node_at_page(page) if page else None)
        except KeyError:
            node = doc.node_at_page(page) if page else None
        if node is None:
            continue
        if page is None:
            page = node.start_page
        sources.append(Source(node.id, node.title, page, doc.printed(page), page in pages_read))

    path: list[str] = []
    if sources:
        path = [n.title for n in doc.path_to(sources[0].node_id)]

    confidence = str(action.get("confidence", "medium")).lower()
    if sources and not any(s.verified for s in sources):
        confidence = "low"  # cited pages it never read

    return Answer(
        question=question,
        answer=str(action.get("answer", "")).strip(),
        sources=sources,
        path=path,
        confidence=confidence,
        steps=[s for s, _ in history],
        llm_calls=calls,
        pages_read=sorted(pages_read),
    )


def answer_to_json(answer: Answer) -> str:
    return json.dumps(answer.to_dict(), indent=2, ensure_ascii=False)
