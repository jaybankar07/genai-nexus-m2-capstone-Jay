"""Gemini answer generation (official google-genai SDK) with strict, validated JSON output.

The model never types document names or page numbers. It only returns the IDs of the evidence
blocks it used ("E1", "E3"); the pipeline maps those IDs back to the real (doc, page), so a
citation cannot be invented.
"""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass

from pydantic import BaseModel

from helpdesk import config

SYSTEM_INSTRUCTION = """You are the Campus Student Help Desk for Northfield Institute of Technology.

Answer questions exclusively using the supplied document evidence.

Do not use outside knowledge.

Do not invent facts, policies, dates, percentages, fees, or procedures.

If the evidence does not adequately support an answer, decline and return dont_know=true.

If multiple documents conflict, respect explicitly established circular precedence.

Write concise answers in simple language.

Return the exact supporting document filenames and PDF page numbers.

Never fabricate citations.

Additional rules for this task:
- Each evidence block has an ID such as E1. Cite by returning the IDs of the blocks you actually used in
  "evidence_ids" (the system turns them into file names and page numbers). Never write IDs in the answer text.
- A block whose status says SUPERSEDED describes an old rule that a newer circular replaced. Do not state it as
  the current rule; use the replacing circular instead. If the status says only the first sentence is replaced,
  the rest of that clause still applies. Blocks without a SUPERSEDED status are in force.
- A newer circular overrides an older rule only for what it explicitly names. Never assume it overrides more.
- If the question needs arithmetic (a late fee, a refund amount, a percentage conversion, or "how much" given a
  rate or percentage and a quantity or fee), calculate the exact final figure using the numbers and formulas in
  the evidence and the question, and state both the percentage/rate and the final amount in rupees or percent.
- Set dont_know=true when the question asks for something the documents do not contain (for example contact
  details, or any fact not in the evidence), asks you to predict a decision about one student (for example
  "will I get ...?"), or asks you to change, approve or waive anything. In that case leave evidence_ids empty.
- Answer only what was asked, in at most four short sentences."""


class AnswerModel(BaseModel):
    answer: str
    dont_know: bool
    evidence_ids: list[str]


class AnswerError(RuntimeError):
    """The LLM call failed or returned something unusable. Never turned into an invented answer."""


@dataclass
class EvidenceBlock:
    id: str
    doc: str
    page: int
    date: str | None
    location: str
    status: str | None
    text: str


# Function to build the grounded prompt with numbered evidence blocks
def build_prompt(question: str, blocks: list[EvidenceBlock]) -> str:
    parts = [f"QUESTION:\n{question}\n", "EVIDENCE (the only information you may use):"]
    for b in blocks:
        head = f"[{b.id}] document: {b.doc} | page: {b.page} | document date: {b.date or 'unknown'} | location: {b.location}"
        parts.append(head + (f"\nstatus: {b.status}" if b.status else "") + f"\n{b.text}")
    parts.append("Return JSON with fields: answer (string), dont_know (boolean), evidence_ids (list of IDs used).")
    return "\n\n".join(parts)


# Function to parse and validate the JSON response from Gemini
def parse_response(raw: str, valid_ids: set[str]) -> dict:
    """Validate the model output. Raises AnswerError when it cannot be trusted."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise AnswerError(f"invalid JSON from model: {exc}") from exc
    if not isinstance(data, dict):
        raise AnswerError("model JSON is not an object")
    answer, dk, ids = data.get("answer"), data.get("dont_know"), data.get("evidence_ids", [])
    if not isinstance(answer, str) or not isinstance(dk, bool) or not isinstance(ids, list) \
            or not all(isinstance(i, str) for i in ids):
        raise AnswerError("model JSON has missing or wrongly typed fields")
    return {"answer": answer.strip(), "dont_know": dk,
            "evidence_ids": [i for i in dict.fromkeys(ids) if i in valid_ids]}   # unknown IDs are dropped


class GeminiAnswerer:
    def __init__(self, client=None, model: str | None = None):
        self._client = client
        self.model = model or config.GEMINI_MODEL
        self.last_latency_ms = 0.0

    # Function to initialize or return the Gemini API client
    def _get_client(self):
        if self._client is None:
            if not config.GEMINI_API_KEY:
                raise AnswerError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
            from google import genai
            self._client = genai.Client(api_key=config.GEMINI_API_KEY)
        return self._client

    # Function to call the Gemini API with retries and JSON schema enforcement
    def _call(self, prompt: str) -> str:
        client = self._get_client()
        from google.genai import types
        cfg = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION, temperature=config.LLM_TEMPERATURE,
            response_mime_type="application/json", response_schema=AnswerModel)
        last: Exception | None = None
        for attempt in range(config.LLM_MAX_RETRIES):
            try:
                resp = client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                if not getattr(resp, "text", None):
                    raise AnswerError("empty response (possibly blocked by safety filters)")
                return resp.text
            except AnswerError:
                raise
            except Exception as exc:       # network, quota (429), server (5xx) ...
                last = exc
                if attempt < config.LLM_MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
        # the message never includes the API key
        raise AnswerError(f"Gemini request failed after {config.LLM_MAX_RETRIES} attempts: {type(last).__name__}")

    # Function to generate and validate an answer from evidence blocks
    def generate(self, question: str, blocks: list[EvidenceBlock]) -> dict:
        prompt = build_prompt(question, blocks)
        valid = {b.id for b in blocks}
        t0 = time.perf_counter()
        try:
            try:
                return parse_response(self._call(prompt), valid)
            except AnswerError as exc:
                if "invalid JSON" not in str(exc) and "wrongly typed" not in str(exc):
                    raise
                print(f"[answer] {exc}; retrying once", file=sys.stderr)
                return parse_response(self._call(prompt), valid)
        finally:
            self.last_latency_ms = (time.perf_counter() - t0) * 1000
