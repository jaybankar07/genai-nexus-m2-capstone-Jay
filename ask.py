"""Ask one question from the terminal:  python ask.py "What attendance is required for examinations?" """
import argparse
import json
import sys
import time


# Function to parse CLI arguments, run one question, and print the answer
def main() -> int:
    parser = argparse.ArgumentParser(description="Campus Student Help Desk (NFIT)")
    parser.add_argument("question", help="your question, in quotes")
    parser.add_argument("--json", action="store_true", help="print the raw response dict as JSON")
    parser.add_argument("--debug", action="store_true", help="show retrieved chunks and timings")
    args = parser.parse_args()

    t0 = time.perf_counter()
    from helpdesk import pipeline
    try:
        engine = pipeline.get_engine()
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    ready = time.perf_counter() - t0
    resp = engine.ask(args.question)
    total = time.perf_counter() - t0

    if args.json:
        print(json.dumps(resp, indent=2, ensure_ascii=False))
    else:
        print(f"\nQuestion: {args.question}\n")
        if resp["dont_know"]:
            print(f"Answer (I don't know): {resp['answer']}")
        else:
            print(f"Answer: {resp['answer']}\n\nSources:")
            for s in resp["sources"]:
                print(f"  - {s['doc']}, page {s['page']}")
    if args.debug:
        print(f"\n[debug] startup {ready:.2f}s, total {total:.2f}s, "
              f"retrieval {engine.last.get('retrieval_ms', 0):.1f} ms, llm {engine.last.get('llm_ms', 0):.0f} ms")
        for r in engine.last.get("retrieved", []):
            print("  retrieved:", r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
