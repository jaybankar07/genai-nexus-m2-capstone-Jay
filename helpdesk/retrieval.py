"""Hybrid retrieval: BM25 + sentence-transformer embeddings, fused with Reciprocal Rank Fusion.

Also: exact clause look-up ("clause 4.3"), a cached reusable index, and relevance diagnostics
used by the pipeline's don't-know gate.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from helpdesk import config
from helpdesk.chunking import Chunk, chunk_pages
from helpdesk.document_loader import discover_pdfs, load_all, pdf_fingerprint

# --------------------------------------------------------------------------- text analysis
_STOP = set("""a an the is are was were be been am do does did of to in on at for from by with and or if
what which who whom whose when where why how can could would should will shall may might must i me my we our
you your it its this that these those there their they them as about into than then so such any some
tell please get got have has had not no yes say says said much many""".split())
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")


# Function to normalize numbers and stem English words
def _stem(t: str) -> str:
    if t[0].isdigit():
        return t.replace(",", "")                 # 1,25,000 -> 125000
    for suf, minlen in (("ies", 5), ("ing", 6), ("able", 8), ("ed", 5), ("al", 7), ("es", 5), ("s", 4)):
        if t.endswith(suf) and len(t) >= minlen and not t.endswith("ss"):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


# Function to tokenize and stem text into search terms
def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    toks = [_stem(t) for t in _TOKEN.findall(text.lower())]
    return toks if keep_stop else [t for t in toks if t not in _STOP]


# --------------------------------------------------------------------------- fusion
# Function to combine ranked lists using Reciprocal Rank Fusion (RRF)
def rrf(rankings: list[list[int]], k: int = config.RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank(d)), rank starting at 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


# --------------------------------------------------------------------------- clause references
_CLAUSE_REF = re.compile(
    r"\b(?:clauses?|sections?|rules?|paragraphs?|para|regulations?|articles?)\s+"
    r"(\d{1,2}\.\d{1,2}(?:\s*(?:,|and|&|or)\s*\d{1,2}\.\d{1,2})*)", re.I)
_ITEM_REF = re.compile(r"\bitems?\s+(\d{1,2})\b", re.I)
_BARE_NUM = re.compile(r"(?<![\d.])(\d{1,2}\.\d{1,2})(?![\d.]*\d)")
_NOT_A_CLAUSE_CUE = re.compile(r"\b(?:cgpa|sgpa|gpa|rs|inr|marks?|score|percent|percentage|grade)\b[^.?!]{0,12}$", re.I)


# Function to extract explicit or bare clause and item references from a question
def clause_refs(question: str, known: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Clause/item references in a question. A bare number ("9.3", "what is 2.2?") counts only if it is a real
    clause id (`known`) and is not preceded by CGPA / Rs / marks style words ("my CGPA is 8.2")."""
    clauses = [c for m in _CLAUSE_REF.finditer(question) for c in re.findall(r"\d{1,2}\.\d{1,2}", m.group(1))]
    for m in _BARE_NUM.finditer(question):
        if known and m.group(1) in known and not _NOT_A_CLAUSE_CUE.search(question[: m.start()]):
            clauses.append(m.group(1))
    clauses = list(dict.fromkeys(clauses))
    items = [f"item {n}" for n in _ITEM_REF.findall(question)]
    return list(dict.fromkeys(clauses)), items


_SEE_SECTION = re.compile(r"\bsee section (\d{1,2})\b", re.I)
_MENTIONS_CLAUSE = re.compile(r"\bclauses? (\d{1,2}\.\d{1,2})\b", re.I)


# --------------------------------------------------------------------------- data classes
@dataclass
class Hit:
    chunk: Chunk
    via: list[str] = field(default_factory=list)   # clause | bm25 | semantic | precedence
    rrf: float = 0.0
    bm25: float = 0.0
    cosine: float | None = None


@dataclass
class SearchResult:
    hits: list[Hit]
    clause_refs: list[str]
    lexical_signal: bool          # a discriminative query term occurs in a top BM25 chunk
    max_cosine: float | None      # best normalised cosine (None if semantic search is off)
    latency_ms: float = 0.0


# --------------------------------------------------------------------------- index + cache
class Retriever:
    def __init__(self, data_dir: Path | None = None, cache_dir: Path | None = None,
                 mode: str | None = None, strategy: str | None = None, encoder=None,
                 use_cache: bool = True):
        t0 = time.perf_counter()
        self.data_dir = Path(data_dir or config.DATA_DIR)
        self.cache_dir = Path(cache_dir or config.CACHE_DIR)
        self.mode = mode or config.RETRIEVER_MODE
        self.strategy = strategy or config.CHUNKING_STRATEGY
        self.use_cache = use_cache
        self._encoder = encoder
        self.timings: dict[str, float] = {}
        self.cache_hit = False

        self.chunks = self._load_chunks()
        self._tokens = [tokenize(c.text) for c in self.chunks]
        t1 = time.perf_counter()
        self.bm25 = BM25Okapi(self._tokens)            # cheap (milliseconds): rebuilt from cached chunks
        self.timings["bm25_build_s"] = time.perf_counter() - t1

        self.embeddings: np.ndarray | None = None
        if self.mode in ("hybrid", "semantic"):
            self.embeddings = self._load_embeddings()
            if self.embeddings is None:
                print("[retrieval] WARNING: semantic search unavailable, using BM25 only. "
                      "Check that sentence-transformers is installed and the model can be downloaded.",
                      file=sys.stderr)
                self.mode = "bm25"
        df: dict[str, int] = {}
        for toks in self._tokens:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        self._df, self._n = df, len(self.chunks)
        self.timings["total_init_s"] = time.perf_counter() - t0

    # ----- caching ---------------------------------------------------------------------
    # Function to compute the cache key from PDF bytes and chunking config
    def _chunk_key(self, paths: list[Path]) -> str:
        cfg = json.dumps([config.CHUNKER_VERSION, self.strategy, config.FIXED_CHUNK_CHARS,
                          config.FIXED_CHUNK_OVERLAP])
        return hashlib.sha256((pdf_fingerprint(paths) + cfg).encode()).hexdigest()

    # Function to load chunks from cache or build them from PDFs
    def _load_chunks(self) -> list[Chunk]:
        paths = discover_pdfs(self.data_dir)
        if not paths:
            raise FileNotFoundError(f"No PDF files found under {self.data_dir}. See README: 'Adding the data pack'.")
        self._key = self._chunk_key(paths)
        cache_file = self.cache_dir / f"chunks-{self.strategy}.json"
        if self.use_cache and cache_file.exists():
            try:
                blob = json.loads(cache_file.read_text(encoding="utf-8"))
                if blob.get("key") == self._key:
                    self.cache_hit = True
                    return [Chunk(**c) for c in blob["chunks"]]
            except (OSError, ValueError, TypeError):
                pass                                    # corrupt cache: rebuild below
        t0 = time.perf_counter()
        chunks = chunk_pages(load_all(self.data_dir), self.strategy)
        self.timings["extract_chunk_s"] = time.perf_counter() - t0
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"key": self._key, "chunks": [c.to_dict() for c in chunks]}),
                                  encoding="utf-8")
        return chunks

    # Function to lazy-load the sentence-transformer embedding model
    def _get_encoder(self):
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._encoder = SentenceTransformer(config.EMBEDDING_MODEL)   # loaded once per process
            except Exception as exc:
                print(f"[retrieval] could not load embedding model: {exc}", file=sys.stderr)
                return None
        return self._encoder

    # Function to load chunk embeddings from cache or compute them
    def _load_embeddings(self) -> np.ndarray | None:
        model_name = getattr(self._encoder, "name", None) or config.EMBEDDING_MODEL
        key = hashlib.sha256((self._key + model_name).encode()).hexdigest()
        f = self.cache_dir / f"embeddings-{self.strategy}.npz"
        if self.use_cache and f.exists():
            try:
                with np.load(f, allow_pickle=False) as z:
                    if str(z["key"]) == key and z["matrix"].shape[0] == len(self.chunks):
                        return z["matrix"]
            except (OSError, ValueError, KeyError):
                pass
        enc = self._get_encoder()
        if enc is None:
            return None
        t0 = time.perf_counter()
        m = np.asarray(enc.encode([c.text for c in self.chunks], normalize_embeddings=True,
                                  show_progress_bar=False), dtype=np.float32)
        self.timings["embed_s"] = time.perf_counter() - t0
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(f, key=np.array(key), matrix=m)
        return m

    # ----- search ----------------------------------------------------------------------
    # Function to detect document filename hints in the question
    def _doc_hint(self, question: str) -> set[str]:
        """Docs whose file-name words appear in the question (e.g. 'regulations', 'fee')."""
        q = set(tokenize(question))
        hinted = set()
        for doc in {c.doc for c in self.chunks}:
            words = {_stem(w) for w in re.findall(r"[a-z]{3,}", Path(doc).stem.lower())} - {"nfit", "circular", "pdf"}
            if words & q:
                hinted.add(doc)
        return hinted

    # Function to find exact chunk indices matching clause or item references
    def _clause_hits(self, question: str) -> list[int]:
        clauses, items = clause_refs(question, {c.clause for c in self.chunks if c.kind == 'clause'})
        if not clauses and not items:
            return []
        idx = [i for i, c in enumerate(self.chunks)
               if (c.kind == "clause" and c.clause in clauses) or (c.kind == "item" and c.clause in items)]
        hint = self._doc_hint(question)
        narrowed = [i for i in idx if self.chunks[i].doc in hint]
        return narrowed or idx

    # Function to expand retrieved hits with cross-referenced sections or clauses
    def _cross_references(self, hits: list[Hit]) -> list[Hit]:
        """Follow pointers written in the documents themselves (capped by config.MAX_XREF):
          * forward:  a hit that says "(clause 2.2)" -> that clause in the same document;
          * backward: a hit in section N -> chunks of the same document that say "see section N"
            (e.g. the fee table that holds the amount points to the refund section that holds the rule)."""
        have = {h.chunk.id for h in hits}
        extra: list[Hit] = []

        def add(c: Chunk, tag: str):
            if c.id not in have and len(extra) < config.MAX_XREF:
                have.add(c.id)
                extra.append(Hit(c, [tag]))

        for h in hits:
            for ref in dict.fromkeys(_MENTIONS_CLAUSE.findall(h.chunk.text)):
                for c in self.chunks:
                    if c.doc == h.chunk.doc and c.kind == "clause" and c.clause == ref:
                        add(c, "xref")
        for h in hits:
            m = re.match(r"(\d{1,2})\.", h.chunk.section)
            if not m:
                continue
            for c in self.chunks:
                if c.doc == h.chunk.doc and m.group(1) in _SEE_SECTION.findall(c.text):
                    add(c, "xref")
        return extra

    # Function to run hybrid search (clause lookup + BM25 + semantic + RRF)
    def search(self, question: str, top_k: int | None = None) -> SearchResult:
        t0 = time.perf_counter()
        top_k = top_k or config.TOP_K
        q_tokens = tokenize(question)
        refs = clause_refs(question, {c.clause for c in self.chunks if c.kind == 'clause'})
        clause_idx = self._clause_hits(question)

        # --- BM25 ranking (only chunks with a positive score are candidates)
        scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(self._n)
        bm25_rank = [int(i) for i in np.argsort(-scores)[: config.CANDIDATES_PER_RANKER] if scores[i] > 0]

        # --- semantic ranking
        sem_rank, cos, max_cos = [], None, None
        if self.mode in ("hybrid", "semantic") and self.embeddings is not None:
            qv = np.asarray(self._get_encoder().encode([question], normalize_embeddings=True,
                                                       show_progress_bar=False), dtype=np.float32)[0]
            cos = np.clip(self.embeddings @ qv, 0.0, 1.0)      # unit vectors: dot product = cosine; clip to [0,1]
            max_cos = float(cos.max())
            sem_rank = [int(i) for i in np.argsort(-cos)[: config.CANDIDATES_PER_RANKER]
                        if cos[i] >= config.SEMANTIC_MIN_COSINE]

        rankings = {"bm25": bm25_rank, "semantic": sem_rank}
        if self.mode == "bm25":
            rankings = {"bm25": bm25_rank}
        elif self.mode == "semantic":
            rankings = {"semantic": sem_rank}
        fused = rrf(list(rankings.values()))
        ordered = sorted(fused, key=lambda i: -fused[i])

        # exact clause matches first, then fused candidates
        final: list[int] = list(dict.fromkeys(clause_idx + ordered))[: max(top_k, len(clause_idx))]
        hits = []
        for i in final:
            via = (["clause"] if i in clause_idx else []) + [n for n, r in rankings.items() if i in r]
            hits.append(Hit(self.chunks[i], via, fused.get(i, 0.0), float(scores[i]),
                            float(cos[i]) if cos is not None else None))

        if config.CROSS_REF_EXPANSION:
            hits.extend(self._cross_references(hits))

        # lexical signal: a rare-ish query term occurs in one of the top BM25 chunks
        discriminative = {t for t in q_tokens if self._df.get(t, 0) / max(self._n, 1) <= 0.5}
        lexical = any(discriminative & set(self._tokens[i]) for i in bm25_rank[:5])
        return SearchResult(hits, refs[0] + refs[1], lexical, max_cos, (time.perf_counter() - t0) * 1000)
