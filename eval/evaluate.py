"""Transparent evaluation of the help desk.

  python eval/evaluate.py --retrieval-only          # no API key needed: retrieval metrics only
  python eval/evaluate.py                           # full run (needs GEMINI_API_KEY): answers + citations + retrieval
  python eval/evaluate.py --retriever bm25 --chunking fixed --top-k 5 --samples   # experiment variants

Metrics (every one is a plain count, printed as k/n, nothing is weighted or smoothed):
  retrieval hit@K        a gold (doc, page) appears among the K retrieved chunks
  evidence complete      every gold evidence string is in the evidence the LLM would receive (after precedence expansion)
  answer correct         not dont_know, every must_include group matched, no must_not_include string present
  citation (any / all)   any gold source cited (what score.py checks) / every gold source cited
  decline correct        questions that must be declined came back dont_know=true
  false decline          answerable questions that were wrongly declined
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from helpdesk import config  # noqa: E402


# Function to normalize numbers and text for string comparison
def norm(t: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", str(t).lower())          # same normalisation as the pack's score.py


# Function to evaluate retrieval hit@K and evidence completeness
def retrieval_eval(engine, items, k):
    rows = []
    for it in items:
        if it["kind"] != "document":
            continue
        t0 = time.perf_counter()
        res = engine.retriever.search(it["question"], top_k=k)
        ms = (time.perf_counter() - t0) * 1000
        got = {(h.chunk.doc, h.chunk.page) for h in res.hits}
        gold = {(s["doc"], s["page"]) for s in it["gold_sources"]}
        evidence = engine.assemble_evidence(res.hits)
        text = norm(" ".join(h.chunk.text for h, _ in evidence))
        rows.append({"id": it["id"], "hit": bool(got & gold), "complete": all(norm(s) in text for s in it["evidence_must_contain"]),
                     "n_chunks": len(evidence), "ms": ms,
                     "missing": [s for s in it["evidence_must_contain"] if norm(s) not in text]})
    return rows


# Function to evaluate end-to-end answer accuracy, citations, and declines
def answer_eval(items):
    from helpdesk import pipeline
    rows = []
    for it in items:
        t0 = time.perf_counter()
        r = pipeline.ask(it["question"])
        ms = (time.perf_counter() - t0) * 1000
        err = bool(pipeline.get_engine().last.get("error"))      # LLM/service failure is not a real decline
        row = {"id": it["id"], "kind": it["kind"], "tags": it.get("tags", []), "ms": ms, "answer": r["answer"],
               "sources": r["sources"], "dont_know": r["dont_know"], "service_error": err}
        if it["kind"] == "decline":
            row["decline_ok"] = r["dont_know"] and not err
        else:
            a = norm(r["answer"])
            row["correct"] = (not r["dont_know"] and all(any(norm(o) in a for o in g) for g in it["must_include"])
                              and not any(norm(b) in a for b in it["must_not_include"]))
            cited = {(s["doc"], s["page"]) for s in r["sources"]}
            gold = {(s["doc"], s["page"]) for s in it["gold_sources"]}
            row["cite_any"], row["cite_all"] = bool(cited & gold), gold <= cited
            row["false_decline"] = r["dont_know"]
        rows.append(row)
    return rows


# Function to check how many PDF tables remain whole in a single chunk
def table_integrity(strategy):
    """How many of the PDF tables survive chunking whole, i.e. all rows inside one chunk with their heading?"""
    from helpdesk.chunking import chunk_pages
    from helpdesk.document_loader import TABLE_END, TABLE_START, load_all
    pages = load_all(config.DATA_DIR)
    chunks = chunk_pages(pages, strategy)
    whole = total = 0
    for p in pages:
        for block in re.findall(re.escape(TABLE_START) + r"\n(.*?)\n" + re.escape(TABLE_END), p.text, re.S):
            rows = [r.strip() for r in block.splitlines()]
            total += 1
            # whole = some chunk of that page contains every row (the pipe-joined row text, or the cells for fixed chunks)
            def has(c, r):
                return r in c.text or all(cell.strip() in c.text for cell in r.split("|"))
            whole += any(c.doc == p.doc and c.page == p.page and all(has(c, r) for r in rows) for c in chunks)
    return whole, total


# Function to format a boolean metric as a k/n string
def frac(rows, key):
    vals = [r[key] for r in rows if key in r]
    return f"{sum(bool(v) for v in vals)}/{len(vals)}"


# Function to parse evaluation CLI flags and run the selected benchmarks
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-set", default=str(ROOT / "eval/test_set.json"))
    ap.add_argument("--samples", action="store_true", help="also report retrieval on the 8 answerable pack samples")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--retriever", choices=["hybrid", "bm25", "semantic"], default=None)
    ap.add_argument("--chunking", choices=["structure", "fixed"], default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--no-xref", action="store_true", help="disable cross-reference expansion")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    if a.top_k:
        config.TOP_K = a.top_k
    if a.no_xref:
        config.CROSS_REF_EXPANSION = False
    from helpdesk.pipeline import Engine
    from helpdesk.retrieval import Retriever
    t0 = time.perf_counter()
    retriever = Retriever(mode=a.retriever, strategy=a.chunking)
    engine = Engine(retriever=retriever)
    from helpdesk import pipeline
    pipeline._engine = engine          # answer_eval must use the same retriever/chunking as the retrieval metrics
    print(f"config: retriever={retriever.mode} chunking={retriever.strategy} top_k={config.TOP_K} "
          f"xref={config.CROSS_REF_EXPANSION} chunks={len(retriever.chunks)} index_ready_in={time.perf_counter() - t0:.2f}s cache_hit={retriever.cache_hit}")

    items = json.loads(Path(a.test_set).read_text(encoding="utf-8"))
    k = config.TOP_K
    sets = {"independent test set": items}
    if a.samples:
        gold = json.loads((ROOT / "eval/sample_retrieval_gold.json").read_text(encoding="utf-8"))
        samples = json.loads((config.DATA_DIR / "questions/sample_questions.json").read_text(encoding="utf-8"))
        sets["pack sample questions"] = [dict(s, gold_sources=s["sources"], evidence_must_contain=gold[s["id"]])
                                         for s in samples if s["kind"] == "document"]
    summary = {}
    w, t = table_integrity(retriever.strategy)
    print(f"tables kept whole in a single chunk: {w}/{t}")
    for name, its in sets.items():
        rows = retrieval_eval(engine, its, k)
        lat = [r["ms"] for r in rows]
        print(f"\n[{name}] retrieval (top-{k}): hit@{k} {frac(rows, 'hit')} | evidence complete {frac(rows, 'complete')} | "
              f"avg chunks to LLM {statistics.mean(r['n_chunks'] for r in rows):.1f} | "
              f"retrieval latency median {statistics.median(lat):.1f} ms")
        for r in rows:
            if not r["hit"] or not r["complete"]:
                print(f"   miss {r['id']}: hit={r['hit']} missing evidence={r['missing']}")
        summary[name] = {"hit": frac(rows, "hit"), "complete": frac(rows, "complete"), "rows": rows}

    if not a.retrieval_only:
        rows = answer_eval(items)
        docs = [r for r in rows if r["kind"] == "document"]
        decl = [r for r in rows if r["kind"] == "decline"]
        prec = [r for r in docs if "newer_circular" in r["tags"]]
        errs = sum(r["service_error"] for r in rows)
        if errs:
            print(f"\n!! {errs}/{len(rows)} questions hit an LLM/service error (e.g. missing GEMINI_API_KEY); those get no credit.")
        print(f"\n[answers] correct {frac(docs, 'correct')} | citation any {frac(docs, 'cite_any')} | citation all {frac(docs, 'cite_all')} "
              f"| false declines {frac(docs, 'false_decline')} | declined when required {frac(decl, 'decline_ok')} "
              f"| precedence-tagged correct {frac(prec, 'correct')}")
        print(f"          latency median {statistics.median(r['ms'] for r in rows):.0f} ms, max {max(r['ms'] for r in rows):.0f} ms")
        for r in rows:
            ok = r.get("correct", r.get("decline_ok"))
            print(f"   {r['id']} {'ERR ' if r['service_error'] else ('OK  ' if ok else 'FAIL')} dk={r['dont_know']} src={[(s['doc'][:14], s['page']) for s in r['sources']]} :: {r['answer'][:110]}")
        summary["answers"] = rows
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
