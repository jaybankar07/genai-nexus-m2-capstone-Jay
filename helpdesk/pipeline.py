"""The central `ask(question)` pipeline.

validate input -> change-request guard -> hybrid retrieval -> evidence check (don't-know gate)
-> precedence annotation/expansion -> Gemini -> citation validation -> response.
"""
from __future__ import annotations

import re
import sys
import time

from helpdesk import config
from helpdesk.answer_generator import AnswerError, EvidenceBlock, GeminiAnswerer
from helpdesk.precedence import PrecedenceMap
from helpdesk.retrieval import Hit, Retriever, SearchResult

CHANGE_REQUEST_ANSWER = ("I can only answer questions from the NFIT documents. I can't change, waive, "
                         "approve or cancel anything; please contact the relevant office for that.")
SERVICE_ERROR_ANSWER = "I couldn't generate an answer right now. Please try again in a moment."

_VERBS = r"(?:change|update|modify|edit|waive|cancel|delete|remove|reset|reduce|extend|approve|grant|reschedule|increase|set|add)"
_CHANGE_PATTERNS = [
    re.compile(rf"^\s*(?:please\s+|kindly\s+)?{_VERBS}\b.*\b(?:my|me|our)\b", re.I),
    re.compile(rf"\b(?:can|could|would|will)\s+you\s+(?:please\s+)?{_VERBS}\b", re.I),
    re.compile(rf"\bi\s+(?:want|need|would like|'d like)\s+(?:you\s+)?to\s+{_VERBS}\b", re.I),
    re.compile(r"^\s*(?:please\s+)?(?:refund|waive)\b.*\b(?:my|me)\b", re.I),
]


# Function to build the standard public response dictionary
def response(answer: str, sources: list[dict] | None = None, dont_know: bool = False) -> dict:
    """The one place that builds the public response schema."""
    return {"answer": answer, "sources": sources or [], "dont_know": dont_know}


# Function to build a safe decline response
def dont_know(answer: str = config.DONT_KNOW_ANSWER) -> dict:
    return response(answer, [], True)


# Function to check if the question asks to change, waive, or approve something
def is_change_request(question: str) -> bool:
    return any(p.search(question) for p in _CHANGE_PATTERNS)


class Engine:
    """Holds the reusable index, precedence map and LLM client (built once per process)."""

    def __init__(self, retriever: Retriever | None = None, answerer: GeminiAnswerer | None = None):
        t0 = time.perf_counter()
        self.retriever = retriever or Retriever()
        self.precedence = PrecedenceMap(self.retriever.chunks)
        self.answerer = answerer or GeminiAnswerer()
        self.init_s = time.perf_counter() - t0
        self.last: dict = {}          # diagnostics of the most recent question

    # ---- steps --------------------------------------------------------------------------
    # Function to check if retrieval found relevant evidence before calling the LLM
    def evidence_is_relevant(self, result: SearchResult) -> bool:
        """Cheap gate before any LLM call: is there any real match for the question?"""
        if not result.hits:
            return False
        if any("clause" in h.via for h in result.hits):
            return True
        if result.lexical_signal:
            return True
        return result.max_cosine is not None and result.max_cosine >= config.SEMANTIC_MIN_COSINE

    # Function to attach precedence labels and pull in replacing circulars
    def assemble_evidence(self, hits: list[Hit]) -> list[tuple[Hit, str | None]]:
        """Add precedence context: for a replaced clause pull in the circular that replaced it, and for a
        circular pull in the clause it replaces. Returns (hit, status label) pairs, capped in size."""
        by_id = {h.chunk.id: h for h in hits}
        chunk_by = {c.id: c for c in self.retriever.chunks}
        extra: list[Hit] = []

        def add(chunk):
            if chunk.id not in by_id and len(by_id) + len(extra) < config.MAX_EVIDENCE:
                h = Hit(chunk, ["precedence"])
                extra.append(h)
                by_id[chunk.id] = h

        for h in hits:
            sup = self.precedence.status(h.chunk)
            if sup:
                add(chunk_by[sup.by_chunk_id])
            for s in self.precedence.amended_clauses(h.chunk):
                for c in self.retriever.chunks:
                    if c.doc == s.target_doc and c.kind == "clause" and c.clause == s.clause:
                        add(c)
        out = []
        for h in hits + extra:
            sup = self.precedence.status(h.chunk)
            label = sup.label() if sup else None
            if not label and self.precedence.amended_clauses(h.chunk):
                am = self.precedence.amended_clauses(h.chunk)
                label = "NEWER CIRCULAR: replaces " + ", ".join(
                    f"{'the first sentence of ' if a.partial else ''}clause {a.clause} of {a.target_doc}" for a in am)
            out.append((h, label))
        return out

    # Function to convert retrieved hits into numbered EvidenceBlock objects
    @staticmethod
    def to_blocks(evidence: list[tuple[Hit, str | None]]) -> list[EvidenceBlock]:
        return [EvidenceBlock(id=f"E{i}", doc=h.chunk.doc, page=h.chunk.page, date=h.chunk.doc_date,
                              location=h.chunk.clause or h.chunk.kind, status=label, text=h.chunk.text)
                for i, (h, label) in enumerate(evidence, 1)]

    # Function to map cited evidence IDs back to verified (doc, page) sources
    @staticmethod
    def validated_sources(ids: list[str], blocks: list[EvidenceBlock]) -> list[dict]:
        """Map cited evidence IDs to real (doc, page). Fully superseded blocks are not cited as support."""
        by_id = {b.id: b for b in blocks}
        used = [by_id[i] for i in ids if i in by_id]
        current = [b for b in used if not (b.status or "").startswith("SUPERSEDED")
                   or "only the first sentence" in (b.status or "")]
        seen, out = set(), []
        for b in (current or used):
            if (b.doc, b.page) not in seen:
                seen.add((b.doc, b.page))
                out.append({"doc": b.doc, "page": b.page})
        return out

    # ---- main ---------------------------------------------------------------------------
    # Function to run the full end-to-end RAG pipeline for one question
    def ask(self, question) -> dict:
        t0 = time.perf_counter()
        self.last = {}
        if not isinstance(question, str) or not question.strip():
            return dont_know()
        question = question.strip()[: config.MAX_QUESTION_CHARS]
        if is_change_request(question):
            return dont_know(CHANGE_REQUEST_ANSWER)

        result = self.retriever.search(question)
        self.last["retrieval_ms"] = result.latency_ms
        self.last["retrieved"] = [(h.chunk.doc, h.chunk.page, h.chunk.clause) for h in result.hits]
        if not self.evidence_is_relevant(result):
            return dont_know()

        evidence = self.assemble_evidence(result.hits)
        blocks = self.to_blocks(evidence)
        self.last["evidence"] = [(b.id, b.doc, b.page, b.location, b.status) for b in blocks]
        try:
            out = self.answerer.generate(question, blocks)
        except AnswerError as exc:
            print(f"[pipeline] answer generation failed: {exc}", file=sys.stderr)
            self.last["error"] = str(exc)
            return dont_know(SERVICE_ERROR_ANSWER)
        self.last["llm_ms"] = self.answerer.last_latency_ms
        self.last["total_ms"] = (time.perf_counter() - t0) * 1000

        if out["dont_know"] or not out["answer"]:
            return dont_know()
        sources = self.validated_sources(out["evidence_ids"], blocks)
        if not sources:                  # a factual answer without a valid citation is not allowed
            return dont_know()
        return response(out["answer"], sources, False)


_engine: Engine | None = None


# Function to lazily initialize and return the singleton Engine instance
def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine


# Public entry point function to answer a student question safely
def ask(question) -> dict:
    """Public entry point. Always returns {"answer": str, "sources": [{"doc","page"}], "dont_know": bool}."""
    try:
        return get_engine().ask(question)
    except Exception as exc:    # never crash the caller; never invent an answer
        print(f"[pipeline] unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return dont_know(SERVICE_ERROR_ANSWER)
