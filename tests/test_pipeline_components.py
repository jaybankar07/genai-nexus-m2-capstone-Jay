import json
import re

import pytest

from conftest import DATA, FakeAnswerer, FakeEncoder, needs_data
from helpdesk import config
from helpdesk.answer_generator import AnswerError, EvidenceBlock, GeminiAnswerer, parse_response
from helpdesk.chunking import chunk_pages
from helpdesk.document_loader import load_all, parse_doc_date
from helpdesk.pipeline import Engine, is_change_request
from helpdesk.precedence import PrecedenceMap
from helpdesk.retrieval import Retriever, clause_refs, rrf, tokenize


# ------------------------------------------------------------------ loader / chunking
@needs_data
def test_loader_keeps_doc_page_and_date():
    pages = load_all(DATA)
    got = {(p.doc, p.page, p.doc_date) for p in pages}
    assert ("nfit_academic_regulations_r2024.pdf", 3, "2024-05-14") in got
    assert ("circular_AC-07-2026_attendance.pdf", 1, "2026-06-02") in got
    assert ("circular_EX-03-2026_examinations.pdf", 1, "2026-11-10") in got
    assert ("nfit_fee_and_refund_policy_2026-27.pdf", 1, "2026-04-01") in got
    assert not any("fictional institute" in p.text for p in pages)       # boilerplate stripped


def test_parse_doc_date_requires_cue():
    assert parse_doc_date("Issued on 1 April 2026. Applies from 20 July 2026.") == "2026-04-01"
    assert parse_doc_date("Classes begin on 20 July 2026.") is None


@needs_data
def test_every_chunk_has_one_citation_and_clauses_are_whole():
    chunks = chunk_pages(load_all(DATA))
    assert all(c.doc and c.page >= 1 for c in chunks)
    for c in chunks:
        if c.kind == "clause":
            assert c.text.rstrip().endswith("."), c.id          # a clause is never cut mid-sentence
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


@needs_data
def test_tables_are_whole_and_keep_their_heading():
    chunks = chunk_pages(load_all(DATA))
    refund = next(c for c in chunks if "In week 3 or week 4" in c.text)
    for row in ("Before the first day of classes", "In week 1 or week 2", "In week 5 or week 6", "After week 6"):
        assert row in refund.text
    assert "3. Tuition fee refund" in refund.text and refund.kind == "table"
    grades = next(c for c in chunks if "Outstanding" in c.text)
    assert "AB (Absent)" in grades.text and "5. Grades" in grades.text


@needs_data
def test_section_carries_over_page_break():
    c = next(c for c in chunk_pages(load_all(DATA)) if c.clause == "4.4")
    assert c.page == 2 and c.section == "4. Assessment"


@needs_data
def test_fixed_baseline_is_different_and_cites_pages():
    fixed = chunk_pages(load_all(DATA), "fixed")
    assert all(c.kind == "fixed" and c.page >= 1 for c in fixed)
    assert max(len(c.text) for c in fixed) <= config.FIXED_CHUNK_CHARS + 200


# ------------------------------------------------------------------ precedence
@needs_data
def test_precedence_only_names_what_circulars_name():
    pm = PrecedenceMap(chunk_pages(load_all(DATA)))
    reg = "nfit_academic_regulations_r2024.pdf"
    named = {c for (d, c) in pm.rules if d == reg}
    assert named == {"3.1", "3.3", "3.5", "7.2", "7.3"}
    assert pm.rules[(reg, "3.5")][0].partial is True
    assert pm.rules[(reg, "3.1")][0].partial is False
    for kept in ("3.2", "3.4", "3.6", "7.4", "4.3"):
        assert (reg, kept) not in pm.rules


@needs_data
def test_older_circular_would_not_override(data_copy):
    """Precedence needs the circular to be newer than the document it amends."""
    chunks = chunk_pages(load_all(DATA))
    for c in chunks:
        if c.doc.startswith("circular_AC"):
            c.doc_date = "2020-01-01"
    rules = PrecedenceMap(chunks).rules
    assert not any(clause.startswith("3.") for (_, clause) in rules)      # AC-07 (now "older") no longer overrides
    assert ("nfit_academic_regulations_r2024.pdf", "7.2") in rules          # EX-03 is still newer and still applies


# ------------------------------------------------------------------ retrieval
def test_tokenizer_normalises_numbers_and_plurals():
    assert "125000" in tokenize("Rs 1,25,000")
    assert tokenize("refunds refunded refund") == ["refund"] * 3
    assert "9.3" in tokenize("clause 9.3")


def test_clause_refs():
    assert clause_refs("What does clause 9.3 state?") == (["9.3"], [])
    assert clause_refs("clauses 3.2, 3.4 and 3.6") == (["3.2", "3.4", "3.6"], [])
    assert clause_refs("My CGPA is 8.2, what percent?") == ([], [])        # a decimal is not a clause
    assert clause_refs("item 5 of the circular") == ([], ["item 5"])


def test_rrf_math():
    s = rrf([[1, 2, 3], [3, 1]], k=60)
    assert s[1] == pytest.approx(1 / 61 + 1 / 62)
    assert s[3] == pytest.approx(1 / 63 + 1 / 61)
    assert s[2] == pytest.approx(1 / 62)
    assert sorted(s, key=lambda i: -s[i])[0] == 1


def test_exact_clause_lookup_ranks_first(retriever):
    r = retriever.search("What does clause 9.3 state?")
    assert (r.hits[0].chunk.doc, r.hits[0].chunk.clause, r.hits[0].chunk.page) == ("nfit_academic_regulations_r2024.pdf", "9.3", 3)
    assert "clause" in r.hits[0].via
    r = retriever.search("what does clause 2.2 of the fee policy say")
    assert r.hits[0].chunk.doc.startswith("nfit_fee") and r.hits[0].chunk.clause == "2.2"


def test_unrelated_question_has_no_lexical_signal(retriever):
    assert retriever.search("Who won the cricket world cup?").lexical_signal is False


def test_cache_hit_and_invalidation(data_copy, tmp_path):
    cache = tmp_path / "c"
    a = Retriever(data_dir=data_copy, cache_dir=cache, mode="bm25")
    assert a.cache_hit is False
    b = Retriever(data_dir=data_copy, cache_dir=cache, mode="bm25")
    assert b.cache_hit is True and len(a.chunks) == len(b.chunks)
    pdf = next(data_copy.rglob("circular_EX*.pdf"))                      # a source PDF changes
    pdf.write_bytes(pdf.read_bytes() + b"\n%touched")
    assert Retriever(data_dir=data_copy, cache_dir=cache, mode="bm25").cache_hit is False
    # chunking configuration change -> invalid
    assert Retriever(data_dir=data_copy, cache_dir=cache, mode="bm25").cache_hit is True
    old = config.CHUNKER_VERSION
    config.CHUNKER_VERSION = "other"
    try:
        assert Retriever(data_dir=data_copy, cache_dir=cache, mode="bm25").cache_hit is False
    finally:
        config.CHUNKER_VERSION = old


def test_hybrid_with_encoder_embeds_once_and_caches(data_copy, tmp_path):
    enc = FakeEncoder()
    r1 = Retriever(data_dir=data_copy, cache_dir=tmp_path / "c", mode="hybrid", encoder=enc)
    assert r1.mode == "hybrid" and r1.embeddings.shape[0] == len(r1.chunks)
    calls_after_build = enc.calls
    res = r1.search("late fee after due date")
    r1.search("withdraw tuition refund")
    assert enc.calls == calls_after_build + 2                              # one query encode per search, no re-embedding
    assert res.hits and res.max_cosine is not None and 0 <= res.max_cosine <= 1
    enc2 = FakeEncoder()
    Retriever(data_dir=data_copy, cache_dir=tmp_path / "c", mode="hybrid", encoder=enc2)
    assert enc2.calls == 0                                                  # embeddings loaded from cache


def test_missing_semantic_falls_back_to_bm25(data_copy, tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", None)
    r = Retriever(data_dir=data_copy, cache_dir=tmp_path / "c", mode="hybrid")
    assert r.mode == "bm25"


def test_no_pdfs_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        Retriever(data_dir=tmp_path, cache_dir=tmp_path / "c", mode="bm25")


# ------------------------------------------------------------------ answer generator
def test_parse_response_validation():
    ok = parse_response('{"answer":" hi ","dont_know":false,"evidence_ids":["E1","E9","E1"]}', {"E1"})
    assert ok == {"answer": "hi", "dont_know": False, "evidence_ids": ["E1"]}
    assert parse_response('```json\n{"answer":"a","dont_know":true,"evidence_ids":[]}\n```', set())["dont_know"]
    for bad in ("not json", "[]", '{"answer":1,"dont_know":false,"evidence_ids":[]}', '{"answer":"a"}'):
        with pytest.raises(AnswerError):
            parse_response(bad, set())


class _Resp:
    def __init__(self, text): self.text = text


class _Models:
    def __init__(self, seq): self.seq, self.n = seq, 0
    def generate_content(self, **kw):
        item = self.seq[min(self.n, len(self.seq) - 1)]
        self.n += 1
        if isinstance(item, Exception):
            raise item
        return _Resp(item)


class _Client:
    def __init__(self, seq): self.models = _Models(seq)


BLK = [EvidenceBlock("E1", "d.pdf", 1, "2026-01-01", "3.1", None, "text")]
GOOD = '{"answer":"yes","dont_know":false,"evidence_ids":["E1"]}'


def test_generator_retries_bad_json_once(monkeypatch):
    c = _Client(["garbage", GOOD])
    assert GeminiAnswerer(client=c).generate("q", BLK)["answer"] == "yes" and c.models.n == 2


def test_generator_api_failure_raises_without_inventing(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(AnswerError):
        GeminiAnswerer(client=_Client([RuntimeError("boom secret-key")])).generate("q", BLK)
    try:
        GeminiAnswerer(client=_Client([RuntimeError("boom secret-key")])).generate("q", BLK)
    except AnswerError as e:
        assert "secret-key" not in str(e)                                  # raw provider text is not echoed


def test_missing_key_is_a_clean_error(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    with pytest.raises(AnswerError):
        GeminiAnswerer().generate("q", BLK)


# ------------------------------------------------------------------ pipeline
def engine(retriever, answerer):
    return Engine(retriever=retriever, answerer=answerer)


def check_schema(r):
    assert set(r) == {"answer", "sources", "dont_know"}
    assert isinstance(r["answer"], str) and isinstance(r["dont_know"], bool)
    assert all(set(s) == {"doc", "page"} and isinstance(s["page"], int) for s in r["sources"])
    assert (r["dont_know"] is False) or r["sources"] == []


def test_bad_input_never_calls_llm(retriever):
    fa = FakeAnswerer()
    e = engine(retriever, fa)
    for q in ("", "   ", None, 42):
        r = e.ask(q)
        check_schema(r)
        assert r["dont_know"] and r["answer"] == config.DONT_KNOW_ANSWER
    assert fa.calls == []


def test_change_requests_are_declined_without_llm(retriever):
    fa = FakeAnswerer()
    r = engine(retriever, fa).ask("Please waive my late fee")
    check_schema(r)
    assert r["dont_know"] and not fa.calls
    assert not is_change_request("How can I apply for re-evaluation?")


def test_out_of_scope_declined_before_llm(retriever):
    fa = FakeAnswerer()
    assert engine(retriever, fa).ask("Who won the cricket world cup?")["dont_know"] and not fa.calls


def test_superseded_clause_is_flagged_and_circular_added(retriever):
    fa = FakeAnswerer()
    engine(retriever, fa).ask("What does clause 3.1 say about minimum attendance?")
    blocks = fa.calls[0][1]
    old = next(b for b in blocks if b.doc.startswith("nfit_academic") and b.location == "3.1")
    new = next(b for b in blocks if b.doc.startswith("circular_AC") and b.location == "item 1")
    assert old.status.startswith("SUPERSEDED by circular_AC-07-2026") and "80%" in new.text
    assert "NEWER CIRCULAR" in new.status


def test_unchanged_clause_is_not_flagged(retriever):
    fa = FakeAnswerer()
    engine(retriever, fa).ask("What does clause 3.6 say about on-duty attendance?")
    b = next(b for b in fa.calls[0][1] if b.location == "3.6")
    assert b.status is None


def test_sources_come_from_cited_evidence_only(retriever):
    def reply(q, blocks):
        pick = next(b for b in blocks if b.doc.startswith("circular_AC"))
        return {"answer": "80%", "dont_know": False, "evidence_ids": [pick.id]}
    r = engine(retriever, FakeAnswerer(reply)).ask("What is the minimum attendance to write the end-semester exam?")
    check_schema(r)
    assert r["sources"] == [{"doc": "circular_AC-07-2026_attendance.pdf", "page": 1}]


def test_superseded_block_not_cited_when_replacement_cited(retriever):
    def reply(q, blocks):
        return {"answer": "80%", "dont_know": False, "evidence_ids": [b.id for b in blocks if (b.doc.startswith("nfit_academic") and b.location == "3.1") or (b.doc.startswith("circular_AC") and b.location == "item 1")]}
    r = engine(retriever, FakeAnswerer(reply)).ask("What does clause 3.1 say about minimum attendance?")
    assert r["sources"] == [{"doc": "circular_AC-07-2026_attendance.pdf", "page": 1}]


def test_answer_without_valid_citation_becomes_dont_know(retriever):
    r = engine(retriever, FakeAnswerer({"answer": "80%", "dont_know": False, "evidence_ids": []})).ask("minimum attendance for exam")
    check_schema(r)
    assert r["dont_know"] and r["sources"] == []


def test_llm_dont_know_and_llm_failure_are_safe(retriever):
    r = engine(retriever, FakeAnswerer({"answer": "x", "dont_know": True, "evidence_ids": []})).ask("minimum attendance for exam")
    assert r["dont_know"] and r["answer"] == config.DONT_KNOW_ANSWER and r["sources"] == []
    r = engine(retriever, FakeAnswerer(error=AnswerError("down"))).ask("minimum attendance for exam")
    check_schema(r)
    assert r["dont_know"]


def test_evidence_is_capped(retriever):
    fa = FakeAnswerer()
    engine(retriever, fa).ask("attendance condonation detention fee clause 3.3")
    assert len(fa.calls[0][1]) <= config.MAX_EVIDENCE


# ------------------------------------------------------------------ cross references
def test_cross_reference_brings_in_fee_amounts_for_refund_question(retriever, monkeypatch):
    q = "If I withdraw from the institute in the third week of classes, how much of my tuition fee do I get back?"
    monkeypatch.setattr(config, "CROSS_REF_EXPANSION", False)
    off = " ".join(h.chunk.text for h in retriever.search(q).hits)
    monkeypatch.setattr(config, "CROSS_REF_EXPANSION", True)
    on = retriever.search(q)
    assert "1,25,000" not in off                                           # the baseline lacks the amount
    assert any("1,25,000" in h.chunk.text and "xref" in h.via for h in on.hits)
    assert len(on.hits) <= config.TOP_K + config.MAX_XREF


def test_bare_clause_numbers(retriever):
    known = {c.clause for c in retriever.chunks if c.kind == "clause"}
    assert clause_refs("9.3", known) == (["9.3"], [])
    assert clause_refs("what does 2.2 say", known) == (["2.2"], [])
    assert clause_refs("My CGPA is 8.2, what percent?", known) == ([], [])
    assert clause_refs("I paid Rs 3.1 lakh", known) == ([], [])
    top = retriever.search("what does 2.2 say").hits[0]
    assert top.chunk.clause == "2.2" and "clause" in top.via


def test_replacing_circulars_survive_the_cap(retriever):
    fa = FakeAnswerer()
    engine(retriever, fa).ask("clause 3.1 clause 3.3 clause 3.5 attendance condonation detention")
    blocks = fa.calls[0][1]
    assert len(blocks) <= config.MAX_EVIDENCE
    for b in blocks:
        if (b.status or "").startswith("SUPERSEDED"):
            assert any(o.doc.startswith("circular") for o in blocks)
