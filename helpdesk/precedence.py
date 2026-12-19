"""Policy-conflict resolution: which clauses has a newer circular replaced?

The supersession map is *derived from the circular text* ("... (replaces clause 3.1)",
"this replaces clauses 7.2 and 7.3 of the Academic Regulations R2024"), never hard-coded.
A clause is marked superseded only when a circular names it AND that circular is newer than the
document that holds the clause. Clauses a circular does not name are left untouched, and a
"replaces the first sentence of clause X" statement is recorded as a *partial* replacement.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from helpdesk.chunking import Chunk

_REPLACES = re.compile(
    r"replaces\s+(?P<partial>the\s+first\s+sentence\s+of\s+)?clauses?\s+"
    r"(?P<nums>\d+\.\d+(?:\s*(?:,|and|&)\s*\d+\.\d+)*)", re.I)
_REG_CODE = re.compile(r"Academic Regulations\s+(R\d{4})", re.I)


@dataclass(frozen=True)
class Supersession:
    target_doc: str
    clause: str
    by_chunk_id: str
    by_doc: str
    by_item: str
    by_date: str | None
    partial: bool

    def label(self) -> str:
        scope = "only the first sentence is replaced; the rest of the clause still applies" if self.partial \
            else "the whole clause is replaced"
        return f"SUPERSEDED by {self.by_doc} ({self.by_item}, dated {self.by_date}): {scope}"


class PrecedenceMap:
    def __init__(self, chunks: list[Chunk]):
        self.by_id = {c.id: c for c in chunks}
        self.rules: dict[tuple[str, str], list[Supersession]] = {}
        self.replaced_by_circular_chunk: dict[str, list[Supersession]] = {}
        self._build(chunks)

    # Function to find which base document a circular amends
    def _target_doc(self, circular_chunks: list[Chunk], all_chunks: list[Chunk]) -> str | None:
        """Which document does this circular amend? Resolved from the 'Academic Regulations R2024' text."""
        for c in circular_chunks:
            m = _REG_CODE.search(c.text)
            if m:
                for other in all_chunks:
                    if other.kind == "clause" and m.group(1).lower() in other.doc_title.lower():
                        return other.doc
        return None

    # Function to build the supersession map from circular text and dates
    def _build(self, chunks: list[Chunk]) -> None:
        by_doc: dict[str, list[Chunk]] = {}
        for c in chunks:
            by_doc.setdefault(c.doc, []).append(c)
        date_of = {d: cs[0].doc_date for d, cs in by_doc.items()}
        for doc, cs in by_doc.items():
            if not any(c.kind == "item" for c in cs):
                continue                                   # not a circular
            target = self._target_doc(cs, chunks)
            if not target:
                continue
            # newer-than check: ISO dates compare correctly as strings
            if not (date_of.get(doc) and date_of.get(target) and date_of[doc] > date_of[target]):
                continue
            for c in cs:
                for m in _REPLACES.finditer(c.text):
                    for clause in re.findall(r"\d+\.\d+", m.group("nums")):
                        s = Supersession(target, clause, c.id, doc, c.clause, c.doc_date,
                                         partial=bool(m.group("partial")))
                        self.rules.setdefault((target, clause), []).append(s)
                        self.replaced_by_circular_chunk.setdefault(c.id, []).append(s)

    # Function to check if a clause chunk has been superseded
    def status(self, chunk: Chunk) -> Supersession | None:
        """Supersession record for a clause chunk, if a newer circular replaced it."""
        found = self.rules.get((chunk.doc, chunk.clause))
        return found[-1] if found else None   # latest rule wins if several circulars name it

    # Function to list clauses amended by a circular chunk
    def amended_clauses(self, circular_chunk: Chunk) -> list[Supersession]:
        return self.replaced_by_circular_chunk.get(circular_chunk.id, [])
