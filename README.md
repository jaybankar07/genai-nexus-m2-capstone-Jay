# Campus Student Help Desk (GenAI Nexus, Module 2 capstone)

[![CI](https://github.com/jaybankar07/genai-nexus-m2-capstone-Jay/actions/workflows/ci.yml/badge.svg)](https://github.com/jaybankar07/genai-nexus-m2-capstone-Jay/actions/workflows/ci.yml)

> **CI note:** The green CI badge covers **10 of the 38 tests** (the `data/`-independent unit tests), because `data/` is git-ignored. All **38** tests pass locally with `data/` present.

A terminal RAG assistant for the fictional **Northfield Institute of Technology (NFIT)**. It answers student
questions only from the supplied PDFs, cites the document and PDF page, prefers newer circulars where they
replace older clauses, and says "I don't know" when the documents do not support an answer.

> **Status.** Tested end-to-end locally with `all-MiniLM-L6-v2` hybrid retrieval and Gemini (`gemini-3.5-flash-lite`):
> **50.0 / 50** on `data/score.py` (10 sample questions), **8/8** correct and **2/2** declines on `eval/test_set.json`,
> and **38/38** offline `pytest` tests passing. See [Actual experimental results](#15-actual-experimental-results) and
> `eval/experiments.md` for all measured numbers and caveats.

## 1. Overview and 2. Problem
Students ask about attendance, fees, refunds, exams and re-evaluation. The answers are spread over four documents,
two of which are circulars that change clauses of the regulations. Plain LLM answers would invent policies, and
plain search would return the old 75% attendance rule. The system must therefore be grounded, cited and
precedence-aware.

## 3. Architecture
```
question
  -> input validation, change-request guard ("waive my fee": declined, no LLM call)
  -> hybrid retrieval: clause look-up + BM25 + MiniLM embeddings, fused with RRF   (retrieval.py)
  -> cross-reference expansion ("see section 3")
  -> don't-know gate (no lexical/semantic match and no clause hit: decline, no LLM call)
  -> precedence: mark replaced clauses SUPERSEDED, pull in the replacing circular        (precedence.py)
  -> Gemini, structured JSON (answer, dont_know, evidence_ids)                            (answer_generator.py)
  -> citation validation: IDs mapped back to real (doc, page); no valid citation -> don't know
  -> {"answer", "sources": [{"doc","page"}], "dont_know"}                                 (pipeline.py)
```
Design points worth explaining in a viva:
* **Gemini never writes a file name or page number.** It returns evidence IDs (`E1`, `E3`); the code maps them to
  the real `(doc, page)`. A fabricated citation is therefore impossible, and an answer with no valid citation becomes a decline.
* **Precedence is computed from the circular text, not hard-coded.** `precedence.py` parses "(replaces clause 3.1)",
  "replaces clauses 7.2 and 7.3 of the Academic Regulations R2024" and "replaces the first sentence of clause 3.5",
  resolves the target document from "R2024", and only applies a circular that is **newer** than the document it amends.
  Clauses it does not name stay in force (3.2, 3.4, 3.6, 7.4 ...). A "first sentence" replacement is marked partial.
* **Declines happen at three levels:** deterministic guards (empty input, change requests, nothing relevant retrieved),
  the model's `dont_know`, and citation validation.
* Failures never fabricate: a missing key, API error or invalid JSON gives `dont_know=true` and a message on stderr.

## 4. Technology stack
Python 3.10+, `google-genai` (Gemini, model from `.env`), PyMuPDF, `sentence-transformers` (`all-MiniLM-L6-v2`),
`rank-bm25`, NumPy, `python-dotenv`, `pydantic` (response schema), `pytest`. No web framework, no vector database,
no LangChain/LlamaIndex.

## 5. Repository structure
```
README.md  requirements.txt  .env.example  .gitignore  ask.py  run_questions.py
helpdesk/  config.py document_loader.py chunking.py retrieval.py precedence.py answer_generator.py pipeline.py
eval/      test_set.json  sample_retrieval_gold.json  evaluate.py  experiments.md
tests/     38 pytest tests (fake LLM / fake encoder; no network needed)
data/      the supplied pack (git-ignored)      .cache/  generated indexes (git-ignored)
```
`config.py` (all tunables) and `precedence.py` are small supporting modules beyond the required list.

## 6. Installation
Python 3.10 or newer.
```
python -m venv .venv
.venv\Scripts\activate          # Windows;   source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```
## 7. Environment configuration
```
copy .env.example .env          # cp on macOS/Linux
```
Edit `.env`: `GEMINI_API_KEY=<your free key>` and `GEMINI_MODEL=<a model your key can use>`.
If `GEMINI_MODEL` is empty the default in `helpdesk/config.py` (`gemini-2.5-flash`) is used; **check that this
model name is available to your key**. `.env` is git-ignored and the key is never printed.

## 8. Adding the data pack
Unzip the pack so that `data/` contains `documents/*.pdf`, `questions/sample_questions.json` and `score.py`
(the PDF folder is discovered recursively, so other layouts work too). `data/` is git-ignored.

## 9. How document processing works
`document_loader.py` extracts text page by page with PyMuPDF, drops the repeated footer lines, renders each table
as one `[TABLE]` block, and parses the document date from cues such as "Date:", "Issued on", "Approved ... on".
`chunking.py` makes one chunk per numbered clause or circular item, keeps each table with its heading and intro
sentence, carries the section heading across page breaks, and never crosses a page, so each chunk has exactly
one `(doc, page)`. Each chunk starts with a context line (title, date, section, clause). Chunks and embeddings
are cached in `.cache/`; the cache key covers the PDF bytes, chunker version/parameters and embedding model, so it
rebuilds automatically when any of them changes.

## 10. How hybrid retrieval works
1. **Clause look-up**: "clause 9.3", "section 2.2 of the fee policy" or "item 5" return that exact chunk first (a bare decimal such as "CGPA 8.2" is not mistaken for a clause).
2. **BM25** over stemmed tokens (numbers normalised, so `1,25,000` matches `125000`).
3. **Semantic**: MiniLM embeddings, L2-normalised so the dot product is cosine, clipped to [0, 1]; weak matches below `SEMANTIC_MIN_COSINE` are not candidates.
4. **RRF** (`score = sum 1/(60 + rank)`) fuses the two rankings; top K=5 plus clause hits.
5. **Cross-references** add up to 2 chunks the documents point to. If sentence-transformers or the model is unavailable the retriever warns on stderr and continues with BM25 only.

## 11. How the Gemini integration works
The prompt contains the question and numbered evidence blocks (file, page, document date, clause, precedence
status). The system instruction is the one from the brief plus rules for citations by ID, superseded evidence,
arithmetic, and when to set `dont_know`. Temperature 0, JSON mode with a pydantic schema; the reply is validated
(invalid JSON is retried once; API errors retried with back-off) and never trusted blindly.
A decline returns `"I don't have enough information in the provided documents to answer this question."`,
`sources: []`, `dont_know: true`.

## 12. Running individual questions
```
python ask.py "What attendance is required for examinations?"
python ask.py "What does clause 9.3 state?" --debug        # shows retrieved chunks and timings
python ask.py "How much late fee do I pay after 12 days?" --json
```
## 13. Batch execution and scoring
```
python run_questions.py data/questions/sample_questions.json results.json
python data/score.py data/questions/sample_questions.json results.json
pytest -q                                                   # offline unit tests
python eval/evaluate.py --retrieval-only --samples          # retrieval metrics, no key needed
python eval/evaluate.py --samples                           # full evaluation (needs key)
```
`run_questions.py <questions> <results>` reads a JSON list with `id` and `question`, writes a list of
`{id, question, answer, sources, dont_know}`, never stops on a bad item, and exits non-zero for an unreadable file.

## 14. Evaluation methodology
`eval/test_set.json`: 10 questions written from the PDFs, independent of the pack samples: exact clause lookup,
three newer-circular cases (one also needs an unchanged clause), a circular-only fact, two fee-policy facts
(one a calculation), a table lookup, one unanswerable and one change-request question. Each has an expected answer,
`must_include` groups, `must_not_include` stale values (e.g. "750", "5 working days"), gold sources and evidence strings.
Metrics are plain k/n counts: hit@K, evidence complete, answer correct, citation any/all, false declines, correct declines.
Service errors (e.g. no API key) get no credit. Answer matching is string-based like `score.py`, so it can mark a correct paraphrase wrong: read the printed answers too.

## 15. Actual experimental results
Measured (BM25 baseline + local hybrid/Gemini; see `eval/experiments.md` for tables, commands and caveats):
* structure-aware chunking keeps **3/3** tables whole vs **2/3** for fixed-size; retrieval metrics were equal on this small corpus, so no accuracy gain is claimed for it.
* cross-reference expansion: evidence-complete **15/16 -> 16/16** (one question; possible over-fitting, flagged).
* BM25 tuning and bigrams: no effect (negative result).
* K=5 chosen over 3 (loses a hit) and 8 (no gain, +45% context).
* Performance, BM25 only: cold build median 1.29 s; warm start 2 ms; retrieval median 0.46 ms; whole `ask.py` process (no LLM) 0.58 to 0.60 s.
* Hybrid + Gemini (`gemini-3.5-flash-lite`) end-to-end:
  * `data/score.py` on the 10 pack samples: **50.0 / 50** (30.0/30 answers, 10.0/10 sources, 10.0/10 declines).
  * `eval/evaluate.py --samples --retriever hybrid` on the 10 independent test questions: **8/8** correct, **8/8** citation any/all, **0/8** false declines, **2/2** required declines, **3/3** precedence-tagged correct; end-to-end latency median **1,053 ms** (max 2,279 ms).
  * Retrieval comparison (top-5): BM25 `8/8` (`1.1 ms`), semantic-only `7/8` on samples (misses `S06`, `16.7 ms`), hybrid `8/8` (`11.3–20.9 ms`), hybrid `--no-xref` `7/8` on samples (misses `S01`).
* Unit tests: 38 passing (fake LLM and encoder, so they test the logic, not answer quality).

## 16. Known limitations
* `SEMANTIC_MIN_COSINE = 0.20` is **not** calibrated: it only blocked 1 of 3 off-topic questions tested (`"Who won the cricket world cup?"`, `0.177`), while `T09` (`library`, `0.404`) and `S10` (`Dean (Academics)`, `0.396`) matched corpus words and were declined by Gemini instead.
* Prediction questions ("Will I get condonation?") are declined with the standard message, as the brief specifies, rather than the sample's longer "I can't know that, but the rules are..." text.
* Precedence parsing recognises the circulars' current wording ("replaces clause(s) X"); a differently worded circular would need a new pattern. Unnamed clauses are never overridden, even if a circular seems to contradict them.
* The change-request guard is a small set of regex patterns; unusual phrasings fall through to Gemini's own `dont_know` rule.
* Evidence selection is by chunk; a question needing facts from many places may exceed K=5 plus 2 cross-references.
* Tested on Python 3.11.9 (`numpy>=2.0` relaxed in `requirements.txt` for Python 3.10+ compatibility); default model updated to `gemini-3.5-flash-lite` after `gemini-2.5-flash` returned `404 NOT_FOUND` for new keys.
