"""Structure-aware chunking (plus a fixed-size baseline used only for the experiment).

Structure-aware rules
  * a numbered clause ("3.1 ...") is one chunk, wrapped continuation lines included;
  * a section heading ("5. Grades") is not a chunk by itself: it is attached to its clauses
    and to the table that follows it, so a table never loses its heading;
  * a [TABLE]...[/TABLE] block is always one whole chunk, together with its section heading and
    the sentence(s) that introduce it;
  * circular items ("1.  Minimum attendance (replaces clause 3.1). ...") are one chunk each;
  * chunks never cross a page boundary, so every chunk has exactly one (doc, page) citation.
Each chunk's text starts with a context line "<doc title> (<date>) | <section> | <clause>" so both
BM25 and the embedding model can see where the text comes from.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from helpdesk import config
from helpdesk.document_loader import TABLE_END, TABLE_START, Page

CLAUSE_RE = re.compile(r"^(\d{1,2}\.\d{1,2})\s+(.*)")          # "3.1  A student must..."
ITEM_RE = re.compile(r"^(\d{1,2})\.\s+(.*)")                     # "1.  Minimum attendance ..."
HEADING_RE = re.compile(r"^(\d{1,2})\.\s+([A-Z](?:[^.]|\.(?=\S)){2,80})$")  # "5. Grades" (no sentence-ending full stop)


@dataclass
class Chunk:
    id: str
    doc: str
    page: int
    doc_date: str | None
    doc_title: str
    section: str          # e.g. "3. Attendance" (empty for circulars)
    clause: str           # "3.1", "item 2", "table", "header", "" ...
    kind: str             # clause | table | item | header | fixed
    text: str             # includes the context line; used for indexing and shown to the LLM

    def to_dict(self) -> dict:
        return asdict(self)


# Function to build the context header line for a chunk
def _context_line(p: Page, section: str, clause: str) -> str:
    bits = [p.doc_title + (f" ({p.doc_date})" if p.doc_date else "")]
    if section:
        bits.append(section)
    if clause:
        bits.append(f"clause {clause}" if re.fullmatch(r"\d+\.\d+", clause) else clause)
    return " | ".join(bits)


# Function to construct a Chunk object with metadata
def _make(p: Page, n: int, section: str, clause: str, kind: str, body: str) -> Chunk:
    text = f"{_context_line(p, section, clause)}\n{body.strip()}"
    return Chunk(id=f"{p.doc}#p{p.page}-{n}", doc=p.doc, page=p.page, doc_date=p.doc_date,
                 doc_title=p.doc_title, section=section, clause=clause, kind=kind, text=text)


# Function to detect circular sign-off lines
def _is_signature(lines: list[str]) -> bool:
    """Sign-off block of a circular: a few short lines, none of them a sentence."""
    return all(len(ln) < 60 and not ln.endswith(".") for ln in lines)


# Function to split one page into structure-aware chunks
def chunk_page_structured(p: Page, section: str = "") -> tuple[list[Chunk], str]:
    """Chunk one page. `section` is the heading in force at the top of the page (it can continue
    from the previous page); the heading in force at the bottom is returned for the next page."""
    lines = p.text.splitlines()
    chunks: list[Chunk] = []
    cur: dict | None = None        # clause/item being collected
    pending: list[str] = []        # intro lines waiting for a table, a clause or an item
    in_table, table_rows = False, []
    has_clauses = any(CLAUSE_RE.match(ln) for ln in lines)

    def emit(sec, clause, kind, body):
        chunks.append(_make(p, len(chunks) + 1, sec, clause, kind, body))

    def flush():
        nonlocal cur
        if cur:
            emit(cur["section"], cur["clause"], cur["kind"], " ".join(cur["lines"]))
            cur = None

    def flush_pending(clause="header"):
        nonlocal pending
        if pending:
            emit(section, clause, "header", " ".join(pending))
        pending = []

    blank = False                  # True right after a paragraph boundary
    for ln in lines:
        if not ln.strip():
            blank = True
            continue
        was_blank, blank = blank, False
        if ln.strip() == TABLE_START:
            flush()
            in_table, table_rows = True, []
            continue
        if ln.strip() == TABLE_END:
            in_table = False
            emit(section, "table", "table", "\n".join(pending + [TABLE_START, *table_rows, TABLE_END]))
            pending = []
            continue
        if in_table:
            table_rows.append(ln)
            continue

        m_clause, m_head, m_item = CLAUSE_RE.match(ln), HEADING_RE.match(ln), ITEM_RE.match(ln)
        if m_clause:
            flush()
            flush_pending()
            cur = {"section": section, "clause": m_clause.group(1), "kind": "clause",
                   "lines": [m_clause.group(2).strip()]}
        elif m_head and has_clauses:
            flush()
            flush_pending()
            section = f"{m_head.group(1)}. {m_head.group(2).strip()}"
        elif m_item and not has_clauses:                 # circular numbered item
            flush()
            flush_pending()
            cur = {"section": "", "clause": f"item {m_item.group(1)}", "kind": "item",
                   "lines": [m_item.group(2).strip()]}
        elif cur is not None and was_blank:
            flush()                                      # new paragraph after a clause/item
            pending = [ln.strip()]
        elif cur is not None:
            cur["lines"].append(ln.strip())              # wrapped continuation line
        else:
            pending.append(ln.strip())                   # intro text, circular header, closing note
    flush()
    if pending:
        if chunks and chunks[-1].kind in ("item", "clause") and _is_signature(pending):
            pass                                         # sign-off lines carry no policy content
        elif chunks and chunks[-1].kind == "item":
            # closing paragraph: keep the leading sentences, drop a trailing sign-off block
            while pending and len(pending[-1]) < 60 and not pending[-1].endswith("."):
                pending.pop()
            flush_pending("note")
        else:
            flush_pending()
    return chunks, section


# Function to split one page into fixed-size character chunks (baseline)
def chunk_page_fixed(p: Page) -> list[Chunk]:
    """Baseline: arbitrary fixed-size character windows with overlap (ignores structure)."""
    size, overlap = config.FIXED_CHUNK_CHARS, config.FIXED_CHUNK_OVERLAP
    text, out, start = p.text.replace(TABLE_START, "").replace(TABLE_END, ""), [], 0
    while start < len(text):
        piece = text[start:start + size]
        out.append(Chunk(id=f"{p.doc}#p{p.page}-{len(out) + 1}", doc=p.doc, page=p.page,
                         doc_date=p.doc_date, doc_title=p.doc_title, section="", clause="",
                         kind="fixed", text=f"{p.doc_title}\n{piece}"))
        if start + size >= len(text):
            break
        start += size - overlap
    return out


# Function to chunk all loaded pages using the selected strategy
def chunk_pages(pages: list[Page], strategy: str | None = None) -> list[Chunk]:
    strategy = strategy or config.CHUNKING_STRATEGY
    out: list[Chunk] = []
    section_by_doc: dict[str, str] = {}
    for p in pages:
        if strategy == "fixed":
            out.extend(chunk_page_fixed(p))
        else:
            chunks, section_by_doc[p.doc] = chunk_page_structured(p, section_by_doc.get(p.doc, ""))
            out.extend(chunks)
    return out
