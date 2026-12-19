"""Batch runner:  python run_questions.py <questions.json> <results.json>

Reads a JSON list of {"id", "question"} and writes a JSON list of
{"id", "question", "answer", "sources", "dont_know"}, one object per question, same order.
"""
import json
import os
import sys
import tempfile


# Function to run a batch of questions from a JSON file and save results
def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Usage: python run_questions.py <questions.json> <results.json>", file=sys.stderr)
        return 2
    q_path, out_path = argv[1], argv[2]
    try:
        with open(q_path, encoding="utf-8") as f:
            questions = json.load(f)
        if not isinstance(questions, list):
            raise ValueError("top level of the questions file must be a JSON list")
    except (OSError, ValueError) as exc:
        print(f"Cannot read questions file '{q_path}': {exc}", file=sys.stderr)
        return 1

    from helpdesk import pipeline
    results = []
    for i, q in enumerate(questions, 1):
        qid = q.get("id", f"Q{i}") if isinstance(q, dict) else f"Q{i}"
        text = q.get("question") if isinstance(q, dict) else None
        try:
            resp = pipeline.ask(text)                    # ask() never raises, but stay defensive
        except Exception as exc:
            print(f"[{qid}] failed: {exc}", file=sys.stderr)
            resp = pipeline.dont_know()
        results.append({"id": qid, "question": text, "answer": resp["answer"],
                        "sources": resp["sources"], "dont_know": resp["dont_know"]})
        flag = "dont_know" if resp["dont_know"] else ", ".join(f"{s['doc']} p{s['page']}" for s in resp["sources"])
        print(f"[{i}/{len(questions)}] {qid}: {flag}")

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".tmp")           # write atomically
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    os.replace(tmp, out_path)
    print(f"Wrote {len(results)} results to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
