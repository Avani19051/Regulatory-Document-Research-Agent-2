"""Run the questions that failed during development against the REAL local models and check
the outcome:  python -m eval.smoke

Needs Ollama running and the index built (python -m regrag.ingest). Web cases need TAVILY_API_KEY.
"""
import time

from regrag import config
from regrag.agent.graph import build_graph, run

CASES = [
    # (question, check, what it guards against)
    ("Within how many hours must a breach be reported?",
     lambda r: "72" in r["answer"] and r["verdict"] == "ok",
     "F1: 1b judge rejected the chunk containing the answer"),
    ("What is the penalty for not appointing a compliance officer?",
     lambda r: "50 lakh" in r["answer"].replace(",", "") or "50" in r["answer"],
     "local document answer with an amount"),
    ("What is the minimum capital requirement for a bank?",
     lambda r: (r["web_used"] and r["verdict"] == "ok") if config.TAVILY_API_KEY else r["verdict"] == "no_sources",
     "F3/F9: web results dropped after a rewrite; digits in links flagged as invented figures"),
    ("What is RBI's minimum capital requirement for banks?",
     lambda r: r["verdict"] in {"ok", "no_sources"} or not config.TAVILY_API_KEY,
     "F4/F5: same-prompt retries and a judge that rejects supported answers"),
]


def main() -> None:
    graph = build_graph()
    passed = 0
    print(f"model: {config.LLM_MODEL}   web fallback: {'on' if config.TAVILY_API_KEY else 'off'}\n")
    for q, check, guards in CASES:
        t0 = time.perf_counter()
        r = run(q, graph)
        ok = bool(check(r))
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {q}  ({time.perf_counter() - t0:.0f}s)")
        print(f"       guards: {guards}")
        print(f"       verdict: {r['verdict']}   path: {' -> '.join(r['trace'])}")
        print(f"       answer: {r['answer'][:160].strip()!r}\n")
    print(f"{passed}/{len(CASES)} passed")


if __name__ == "__main__":
    main()
