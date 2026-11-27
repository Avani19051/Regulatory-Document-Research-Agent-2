"""Ask a question:  python -m regrag.cli "What are the breach notification timelines?" --mode agent"""
import argparse
import json


def main() -> None:
    p = argparse.ArgumentParser(description="Question answering over regulatory documents.")
    p.add_argument("question")
    p.add_argument("--mode", choices=["baseline", "agent"], default="agent")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = p.parse_args()

    if args.mode == "baseline":
        from regrag.baseline.chain import ask
        result = ask(args.question)
    else:
        from regrag.agent.graph import run
        result = run(args.question)

    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(result["answer"])
    print("\nSources:", ", ".join(dict.fromkeys(s for s in result["sources"] if s)) or "none")
    print("Path:   ", " -> ".join(result["trace"]))


if __name__ == "__main__":
    main()
