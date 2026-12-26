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
import re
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
  {"thought": "<short reasoning>", "action": "read",   "node": "<id>", "from_page": <int>}   continue a truncated read
  {"thought": "<short reasoning>", "action": "search", "query": "<words>"} exact keyword search over all pages
  {"thought": "<short reasoning>", "action": "answer", "answer": "<answer>",
   "sources": [{"node": "<id>", "pdf_page": <int>}], "confidence": "high|medium|low"}

How to navigate:
- Start by browsing: the summaries were written to tell you where things are. Open the most promising
  section and go deeper; summaries often name the exact fact (e.g. "148 subsidiaries").
- Read the most specific section that should contain the answer. If a read is truncated, continue it
  with "from_page" as the truncation note says; never repeat the same read.
- Use search for exact names, numbers or terms, or when browsing doesn't find the answer. Use a few
  distinctive words (e.g. "subsidiaries associate joint venture"), not a whole sentence.
- If a section doesn't have the answer, go back and try another branch.
- Node ids are written like 7.1.4 (no brackets).

How to answer:
- Always read (or search) the page before answering: summaries alone are not evidence.
- Answer only from text you have read. Quote numbers exactly, with their units and the year they refer to.
- Prefer a sentence that states a figure ("had 148 subsidiaries") over counting items in a list yourself;
  lists are often split across several tables and pages.
- Cite the pdf_page values shown in the page labels of the text you read.
- In this PDF's text, the rupee sign (₹) may appear as a stray letter or symbol (such as H, l, c or `) before a number.
- If the document does not contain the answer, say so plainly with confidence "low" and an empty sources list.
- For broad questions (e.g. "key risks"), answer with a concise list of the main points you read.

Reply with the JSON object only, and always include the "action" field."""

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
    seen_actions: set[tuple] = set()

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

        kind = _action_kind(action)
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

        signature = (kind, _node_id(action.get("node")), str(action.get("from_page", "")),
                     str(action.get("query", "")).lower().strip())
        if signature in seen_actions and kind in ("open", "read", "search"):
            step = Step(kind, signature[1] or signature[3], thought, "repeated")
            observation = ("You already did exactly this; the result would be the same. "
                           "Continue a truncated read with from_page, try another section or search, or answer now.")
        else:
            seen_actions.add(signature)
            step, observation = _run_tool(doc, kind, action, thought, pages_read)
        if on_step:
            on_step(step)
        history.append((step, observation))

    return _finish(doc, question, {"answer": "No answer.", "sources": [], "confidence": "low"},
                   history, pages_read, calls)


def _action_kind(action: dict) -> str:
    """The action name, tolerating models that forget or misspell the field."""
    kind = str(action.get("action", "")).lower().strip().strip('"')
    aliases = {"open_node": "open", "expand": "open", "read_node": "read", "read_section": "read",
               "keyword_search": "search", "final_answer": "answer", "respond": "answer"}
    kind = aliases.get(kind, kind)
    if kind not in ("open", "read", "search", "answer"):
        if "answer" in action:  # wrote an answer but forgot "action"
            return "answer"
        if "query" in action:
            return "search"
    return kind


def _node_id(raw) -> str:
    """Accept '7.1.4', '[7.1.4]', 'node 7.1.4', 7.1 (a number) ..."""
    text = str(raw or "").strip()
    m = re.search(r"\d+(?:\.\d+)*", text)
    return m.group(0) if m else text


def _run_tool(doc: Document, kind: str, action: dict, thought: str, pages_read: set[int]):
    node_id = _node_id(action.get("node"))
    try:
        if kind == "open":
            obs = doc.outline(node_id)
            return Step("open", node_id, thought, f"{doc.node(node_id).title}"), obs
        if kind == "read":
            from_page = action.get("from_page")
            try:
                from_page = int(from_page) if from_page not in (None, "") else None
            except (TypeError, ValueError):
                from_page = None
            text, pages = doc.read(node_id, from_page=from_page)
            pages_read.update(pages)
            label = f"{doc.node(node_id).title} (PDF p.{pages[0]}-{pages[-1]})" if pages else doc.node(node_id).title
            target = f"{node_id} from p.{from_page}" if from_page else node_id
            return Step("read", target, thought, label), text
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
        node_id = _node_id(raw.get("node"))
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
