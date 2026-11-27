"""Run both stages on the same questions and save a side-by-side comparison.

    python -m eval.compare            # uses eval/questions.json
    -> eval/results.md                (answers, paths taken, latency, grader verdicts)
"""
import json
import time
from pathlib import Path

from regrag.agent.graph import build_graph, run
from regrag.baseline.chain import ask

HERE = Path(__file__).parent


def main() -> None:
    questions = json.loads((HERE / "questions.json").read_text())
    graph = build_graph()
    rows = []
    for q in questions:
        t0 = time.perf_counter(); base = ask(q); t1 = time.perf_counter()
        agent = run(q, graph); t2 = time.perf_counter()
        rows.append((q, base, t1 - t0, agent, t2 - t1))
        print(f"done: {q}")

    lines = ["# Baseline vs agent\n"]
    for q, base, tb, agent, ta in rows:
        lines += [
            f"## {q}\n",
            f"**Baseline** ({tb:.1f}s)\n\n{base['answer']}\n",
            f"**Agent** ({ta:.1f}s, verdict `{agent['verdict']}`, web used: {agent['web_used']})\n",
            f"Path: `{' -> '.join(agent['trace'])}`\n\n{agent['answer']}\n",
        ]
    (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {HERE / 'results.md'}")


if __name__ == "__main__":
    main()
