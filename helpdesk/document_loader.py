"""PDF discovery and page-level text extraction (PyMuPDF).

Every record keeps (doc filename, 1-based PDF page, document date), so citations stay exact.
Tables found by PyMuPDF are re-emitted as pipe-separated rows between TABLE markers so the
chunker can keep each table whole.
"""
from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pymupdf

TABLE_START = "[TABLE]"
TABLE_END = "[/TABLE]"

# Lines repeated on every page that carry no policy content.
_BOILERPLATE = (
    re.compile(r"is a fictional institute made for this course", re.I),
    re.compile(r"^.+ - page \d+$", re.I),
)
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
_DATE_RE = re.compile(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})")
# A date only counts as the *document* date when introduced by one of these cues.
_DATE_CUES = re.compile(r"(?:^Date:|\bIssued on|\bApproved by [^.]*? on)\s*$|(?:^Date:|\bIssued on|\bApproved by [^.]*? on)", re.I | re.M)


@dataclass
class Page:
    doc: str                 # file name, e.g. "circular_AC-07-2026_attendance.pdf"
    page: int                # 1-based PDF page number
    text: str                # cleaned text (tables marked with TABLE markers)
    doc_date: str | None = None   # ISO date of the document, if found
    doc_title: str = ""
    path: str = ""
    warnings: list[str] = field(default_factory=list)


# Function to find all PDF files in the data folder
def discover_pdfs(data_dir: Path) -> list[Path]:
    return sorted(p for p in Path(data_dir).rglob("*.pdf") if p.is_file())


# Function to compute a hash of all PDF files for cache validation
def pdf_fingerprint(paths: list[Path]) -> str:
    """Hash of file names + bytes: changes whenever any source PDF changes."""
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


# Function to extract the document issue or approval date from text
def parse_doc_date(text: str) -> str | None:
    """Find the document's own date (issue / approval / circular date) in its text."""
    for m in _DATE_CUES.finditer(text):
        d = _DATE_RE.search(text, m.end(), m.end() + 400)
        if d and d.group(2).lower() in _MONTHS:
            # the cue must be followed (within the same sentence) by the date
            between = text[m.end():d.start()]
            if "." in between.replace("...", ""):
                continue
            return date(int(d.group(3)), _MONTHS[d.group(2).lower()], int(d.group(1))).isoformat()
    return None


# Function to check if a line is repeated page boilerplate
def _is_boilerplate(line: str) -> bool:
    return any(p.search(line.strip()) for p in _BOILERPLATE)


# Function to extract page text and tables in reading order
def _page_text(page: "pymupdf.Page") -> str:
    """Page text in reading order, with each table rendered as one marked block."""
    tables = []
    try:
        tables = page.find_tables().tables
    except Exception:  # table detection is best-effort
        tables = []
    table_boxes = [pymupdf.Rect(t.bbox) for t in tables]

    items: list[tuple[float, str]] = []  # (y position, text)
    for x0, y0, x1, y1, txt, *_ in page.get_text("blocks"):
        if any(pymupdf.Rect(x0, y0, x1, y1).intersects(tb) for tb in table_boxes):
            continue  # content of a table is emitted by the table itself
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not _is_boilerplate(ln)]
        if lines:
            items.append((y0, "\n".join(lines)))
    for t, box in zip(tables, table_boxes):
        rows = [" | ".join((c or "").replace("\n", " ").strip() for c in row) for row in t.extract()]
        items.append((box.y0, "\n".join([TABLE_START, *rows, TABLE_END])))
    items.sort(key=lambda it: it[0])
    return "\n\n".join(t for _, t in items)   # blank line = paragraph (PDF block) boundary


# Function to load one PDF into per-page records
def load_pdf(path: Path) -> list[Page]:
    """Extract one PDF into per-page records. Failures yield a warning, never an exception."""
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        print(f"[loader] could not open {path.name}: {exc}", file=sys.stderr)
        return []
    pages: list[Page] = []
    with doc:
        for i, pg in enumerate(doc, 1):
            try:
                text = _page_text(pg)
            except Exception as exc:
                print(f"[loader] extraction failed on {path.name} p{i}: {exc}", file=sys.stderr)
                continue
            if not text.strip():
                print(f"[loader] {path.name} p{i}: no text (scanned/empty page?), skipped", file=sys.stderr)
                continue
            pages.append(Page(doc=path.name, page=i, text=text, path=str(path)))
    full = "\n".join(p.text for p in pages)
    doc_date = parse_doc_date(full)
    title = next((ln for ln in full.splitlines() if ln.strip() and "NORTHFIELD" not in ln.upper()
                  and not ln.startswith(("Office of", "Finance Office"))), path.stem)
    for p in pages:
        p.doc_date, p.doc_title = doc_date, title.strip()
    return pages


# Function to load all discovered PDFs from the data folder
def load_all(data_dir: Path) -> list[Page]:
    pages: list[Page] = []
    for p in discover_pdfs(data_dir):
        pages.extend(load_pdf(p))
    return pages
