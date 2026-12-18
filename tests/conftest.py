import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"
HAS_DATA = (DATA / "documents").is_dir()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="data/ pack not present (git-ignored)")


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder: tests the semantic plumbing, not semantic quality."""
    name = "fake-encoder"

    def __init__(self):
        self.calls = 0

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        self.calls += 1
        out = np.zeros((len(texts), 128), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in t.lower().split():
                out[r, int(hashlib.md5(w.encode()).hexdigest(), 16) % 128] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


class FakeAnswerer:
    """Records the evidence it was given and returns a scripted result."""
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls, self.last_latency_ms = reply, error, [], 0.0

    def generate(self, question, blocks):
        self.calls.append((question, blocks))
        if self.error:
            raise self.error
        if callable(self.reply):
            return self.reply(question, blocks)
        return self.reply or {"answer": "ok", "dont_know": False, "evidence_ids": [blocks[0].id]}


@pytest.fixture(scope="session")
def retriever(tmp_path_factory):
    if not HAS_DATA:
        pytest.skip("data/ pack not present (git-ignored)")
    from helpdesk.retrieval import Retriever
    return Retriever(data_dir=DATA, cache_dir=tmp_path_factory.mktemp("cache"), mode="bm25")


@pytest.fixture
def data_copy(tmp_path):
    if not HAS_DATA:
        pytest.skip("data/ pack not present (git-ignored)")
    d = tmp_path / "data"
    shutil.copytree(DATA, d)
    return d
