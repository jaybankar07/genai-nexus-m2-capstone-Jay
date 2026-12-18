"""Central configuration. Every tunable value lives here (nothing is scattered through the code)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / ".cache"

# --- LLM -------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash-lite"
LLM_TEMPERATURE = 0.0
LLM_MAX_RETRIES = 3

# --- Chunking (bump CHUNKER_VERSION whenever chunking/extraction logic changes) --
CHUNKER_VERSION = "structure-v1"
CHUNKING_STRATEGY = os.getenv("HELPDESK_CHUNKING", "structure")  # "structure" | "fixed"
FIXED_CHUNK_CHARS = 500
FIXED_CHUNK_OVERLAP = 100

# --- Retrieval -----------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RETRIEVER_MODE = os.getenv("HELPDESK_RETRIEVER", "hybrid")  # "hybrid" | "bm25" | "semantic"
RRF_K = 60
CANDIDATES_PER_RANKER = 10
TOP_K = 5                 # chunks passed on after fusion
MAX_EVIDENCE = 10         # hard cap after precedence expansion (TOP_K + MAX_XREF + room for replacing circulars)
CROSS_REF_EXPANSION = os.getenv("HELPDESK_XREF", "1") != "0"   # follow "see section N" / "clause X" pointers
MAX_XREF = 2              # at most this many chunks added by cross-references
SEMANTIC_MIN_COSINE = 0.20  # below this (and no lexical match) a question is treated as out of scope
BM25_WEIGHT_NOTE = "RRF gives each ranker equal weight"

# --- Input ---------------------------------------------------------------------
MAX_QUESTION_CHARS = 1000

DONT_KNOW_ANSWER = "I don't have enough information in the provided documents to answer this question."
