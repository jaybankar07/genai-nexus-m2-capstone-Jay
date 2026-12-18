# Experiments

All numbers on this page were produced by `eval/evaluate.py` (commands shown) in the build sandbox.
**Important limits of what was measured**

* The sandbox could not download `all-MiniLM-L6-v2` or reach the Gemini API. Every retrieval number
  below is therefore **BM25 (+ clause look-up) only**. Semantic and hybrid retrieval, and every
  answer-quality metric, are **not measured yet**. The tables for those are at the end, empty on purpose.
* The question sets are tiny: 8 answerable questions in `eval/test_set.json` (written by me from the PDFs)
  plus the 8 answerable pack samples. One question is 6 percentage points. Treat 8/8 as "no failure found",
  not as "accurate".
* "hit@K" = a gold (doc, page) is among the K retrieved chunks. "Evidence complete" = every string the answer
  needs (see `evidence_must_contain`) is present in the evidence that would be sent to Gemini. Neither metric says
  whether Gemini then answers correctly.
* Both question sets were seen while developing (the sample questions by design, the test set by me), so these
  numbers are optimistic about unseen questions.

## Setup
* Corpus: the 4 supplied PDFs, 6 pages, 68 structure-aware chunks (33 fixed-size chunks).
* Retriever: `--retriever bm25`, default BM25 parameters (k1=1.5, b=0.75), clause look-up on.
* Command pattern: `python eval/evaluate.py --retrieval-only --samples --retriever bm25 --chunking {fixed|structure} --top-k K [--no-xref]`

## Experiment 1: fixed-size vs structure-aware chunking (baseline vs change)
*Baseline:* 500-character windows with 100 overlap, no clause metadata, tables not protected.
*Change:* split at clauses / items / tables, each chunk carries doc, page, date, section, clause. Cross-references off in both (`--no-xref`), K=5.

| | fixed (baseline) | structure-aware |
|---|---|---|
| chunks | 33 | 68 |
| tables kept whole in one chunk | 2/3 | **3/3** |
| independent set: hit@5 / evidence complete | 8/8 / 8/8 | 8/8 / 8/8 |
| pack samples: hit@5 / evidence complete | 8/8 / **8/8** | 8/8 / 7/8 (S01 misses the tuition amount) |
| avg chunks sent to LLM | 4.9 / 5.0 | 4.9 / 5.0 |

**Result: no retrieval improvement was measured.** On this tiny corpus the 500-character windows are big enough
to drag useful neighbours along, so fixed-size is as good as structure-aware (and slightly better on S01, by luck of
where the window falls). The one measured advantage of structure-aware chunking is table integrity (3/3 vs 2/3).
It is kept because the brief and the pack README require whole tables and exact clause look-up, and because
per-clause chunks let a clause be cited and superseded individually (fixed windows carry no clause id, so
`clause 4.3` look-up and precedence cannot work on them). That is a design reason, **not** a measured accuracy gain.

## Experiment 2: how many chunks to send (K), structure-aware, no cross-references

| K | indep hit@K | indep evidence complete | samples hit@K | samples evidence complete | avg chunks sent |
|---|---|---|---|---|---|
| 3 | 7/8 (T02 missed) | 8/8 | 8/8 | 7/8 | 3.1 / 3.1 |
| 5 | 8/8 | 8/8 | 8/8 | 7/8 | 4.9 / 5.0 |
| 8 | 8/8 | 8/8 | 8/8 | 7/8 | 7.2 / 7.4 |

K=3 loses the page-level hit for T02 (the circular is outranked by the old clause it replaces). K=8 gains nothing over
K=5 and sends ~45% more text. **Decision: K=5** (`config.TOP_K`). (For fixed-size chunks, K=3 gave 6/8 evidence-complete on the independent set; K=5 and 8 gave 8/8.)

## Experiment 3 (negative result): BM25 length normalisation and bigrams
Question: can BM25 alone surface the fee table for S01 ("how much of my tuition fee do I get back")?
Tried b in {0.75, 0.5, 0.3, 0.1} and unigram+bigram indexing, K=5 and 6, on all 16 answerable questions
(ad-hoc script, not shipped). Evidence-complete stayed **15/16 in every setting**; S01's fee table ranked 10th
(8th with heading words removed from the index). **Nothing changed; defaults kept.**
Cause: the refund section's heading is repeated in all its clauses, and the amount is in a different table whose
words ("tuition fee") are outnumbered by "withdraw/week/classes" matches elsewhere.

## Experiment 4: cross-reference expansion (kept)
*Change:* after fusion, follow pointers the documents contain: a hit in section N pulls in a chunk that says
"see section N" (the fee table says "In part, see section 3"); a hit that says "(clause X)" pulls in clause X.
At most `MAX_XREF=2` extra chunks. *Why:* Experiment 3's failure is a link the document states explicitly.

| structure-aware, BM25, K=5 | xref off | xref on |
|---|---|---|
| independent: hit@5 / evidence complete | 8/8 / 8/8 | 8/8 / 8/8 |
| samples: hit@5 / evidence complete | 8/8 / 7/8 | 8/8 / **8/8** |
| avg chunks sent to LLM | 4.9 / 5.0 | 5.6 / 5.6 |
| median retrieval latency | 0.1 ms | 0.5 ms |

**Result:** evidence-complete 15/16 → 16/16 for +0.7 chunks on average. **Caveat:** the gain is one question (S01),
and I designed the feature after diagnosing that exact question, so it may be over-fitted. It is kept because it
fixes a documented, explainable link and the cost is small. Re-check it with hybrid retrieval: if the semantic leg
already retrieves the fee table, this feature may be unnecessary (`--no-xref` shows the difference).

## Performance (sandbox, BM25 only, no LLM)

| measurement | result |
|---|---|
| Cold index build (PDF extraction + chunking + BM25, no cache), 5 runs | median 1,294 ms (1,273 to 1,740) |
| Warm start (chunk cache present), 10 runs | median 2 ms (max 4 ms) |
| Retrieval latency, 400 searches (20 questions x 20) | median 0.46 ms, p95 0.71 ms, max 1.09 ms |
| Whole `python ask.py` process, warm cache, BM25, no LLM call (3 runs) | 0.58 to 0.60 s |

**Not measured yet (needs your machine):** embedding-model load time, embedding the 68 chunks (cold index with
semantic search), semantic query latency, and Gemini latency. Cold and repeated-question latency will be dominated
by those, not by the numbers above.

## To fill in on your machine (needs internet + `GEMINI_API_KEY`)

```
python eval/evaluate.py --retrieval-only --samples --retriever bm25
python eval/evaluate.py --retrieval-only --samples --retriever semantic
python eval/evaluate.py --retrieval-only --samples --retriever hybrid
python eval/evaluate.py --retrieval-only --samples --retriever hybrid --no-xref
python eval/evaluate.py --samples --retriever hybrid          # full run: answers, citations, don't-know
python data/score.py data/questions/sample_questions.json results.json   # after run_questions.py
```

| retriever (structure-aware, K=5) | indep hit@5 | indep evidence | samples hit@5 | samples evidence | median latency |
|---|---|---|---|---|---|
| BM25 (measured locally, xref on) | 8/8 | 8/8 | 8/8 | 8/8 | 1.1 ms / 1.1 ms |
| semantic only (all-MiniLM-L6-v2, xref on) | 8/8 | 8/8 | 8/8 | 7/8 (misses S06) | 13.6 ms / 16.7 ms |
| hybrid (RRF, xref on) | 8/8 | 8/8 | 8/8 | 8/8 | 11.8 ms / 11.3 ms |
| hybrid (RRF, `--no-xref`) | 8/8 | 8/8 | 8/8 | 7/8 (misses S01) | 10.9 ms / 10.6 ms |

Notes from local retrieval runs:
- `semantic only` missed `S06` (`'9:30 AM to 12:30 PM'`), whereas BM25 and hybrid got `8/8`.
- `hybrid --no-xref` still missed `S01` (`'Rs 1,25,000'`), so cross-reference expansion remains necessary even with hybrid retrieval.
- `max_cosine` check for `SEMANTIC_MIN_COSINE = 0.20`: off-topic `"Who won the cricket world cup?"` scored `0.177` (`lex=False`, blocked before LLM); `T09` (`library`) and `S10` (`Dean (Academics)`) scored `0.404` and `0.396` (`lex=True`, rely on Gemini `dont_know=true`); answerable `T01`–`T08` ranged from `0.422` to `0.700`.

| full pipeline (hybrid + Gemini `gemini-3.5-flash-lite`) | result |
|---|---|
| independent set: correct / citation any / citation all / false declines / declined when required | **8/8** / **8/8** / **8/8** / **0/8** / **2/2** (precedence-tagged: **3/3**) |
| `score.py` on the 10 samples | **50.0 / 50** (correct answers 30.0/30, right sources 10.0/10, knows when to say no 10.0/10) |
| hybrid retrieval latency / end-to-end ask() latency | retrieval median 20.9 ms (indep) / 20.6 ms (samples); end-to-end median 1,053 ms, max 2,279 ms |

Keep or revert each feature according to these results. If semantic or hybrid does not beat BM25, report that here.
`SEMANTIC_MIN_COSINE = 0.20` in `helpdesk/config.py` is an **uncalibrated guess**: check it against a few out-of-scope questions.
