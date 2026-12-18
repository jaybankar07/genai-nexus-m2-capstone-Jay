import importlib.util
import json
import os
import subprocess
import sys

import pytest

from conftest import DATA, ROOT, FakeAnswerer, needs_data
from helpdesk import pipeline


@pytest.fixture
def fake_engine(retriever, monkeypatch):
    eng = pipeline.Engine(retriever=retriever, answerer=FakeAnswerer())
    monkeypatch.setattr(pipeline, "_engine", eng)
    return eng


def load_run_questions():
    spec = importlib.util.spec_from_file_location("run_questions", ROOT / "run_questions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_questions_format_and_scorer_compatibility(fake_engine, tmp_path):
    out = tmp_path / "results.json"
    rc = load_run_questions().main(["run_questions.py", str(DATA / "questions/sample_questions.json"), str(out)])
    assert rc == 0
    results = json.loads(out.read_text(encoding="utf-8"))
    questions = json.loads((DATA / "questions/sample_questions.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in results] == [q["id"] for q in questions]
    for r in results:
        assert set(r) == {"id", "question", "answer", "sources", "dont_know"}
    spec = importlib.util.spec_from_file_location("score", DATA / "score.py")        # the pack's own scorer
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    rows, points = score.score(questions, results)
    assert len(rows) == 10 and "total (50)" in points                                  # scorer accepts our file


def test_run_questions_survives_malformed_items(fake_engine, tmp_path):
    qf, out = tmp_path / "q.json", tmp_path / "r.json"
    qf.write_text(json.dumps([{"id": "A", "question": ""}, {"id": "B"}, "just a string",
                              {"id": "C", "question": "What is the late fee per day?"}]))
    assert load_run_questions().main(["x", str(qf), str(out)]) == 0
    res = json.loads(out.read_text())
    assert len(res) == 4 and res[0]["dont_know"] and res[1]["dont_know"] and res[2]["dont_know"]
    assert res[3]["dont_know"] is False and res[3]["sources"]


def test_run_questions_bad_inputs(tmp_path):
    rq = load_run_questions()
    assert rq.main(["x"]) == 2
    assert rq.main(["x", str(tmp_path / "nope.json"), str(tmp_path / "o.json")]) == 1
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert rq.main(["x", str(bad), str(tmp_path / "o.json")]) == 1
    obj = tmp_path / "obj.json"
    obj.write_text('{"a": 1}')
    assert rq.main(["x", str(obj), str(tmp_path / "o.json")]) == 1


@needs_data
def test_ask_cli_without_api_key_is_graceful(tmp_path):
    env = {**os.environ, "HELPDESK_RETRIEVER": "bm25", "GEMINI_API_KEY": ""}
    p = subprocess.run([sys.executable, str(ROOT / "ask.py"), "What is the late fee per day?", "--json"],
                       capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120)
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout)
    assert r["dont_know"] is True and r["sources"] == []          # no key: no invented answer
    assert "GEMINI_API_KEY" in p.stderr                            # the cause is reported
