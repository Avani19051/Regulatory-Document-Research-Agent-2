"""Offline tests for the Stage 2 graph's routing. No Ollama or Tavily needed: every model call is faked."""
from langchain_core.documents import Document

from regrag.agent.components import Components, parse_yes_no
from regrag.agent.graph import build_graph, run

DOC = Document(page_content="Breaches must be reported within 72 hours.", metadata={"source": "reg.md"})
WEB = Document(page_content="From the web.", metadata={"source": "https://example.gov"})


def fake(relevant=True, grounded=(True,), useful=(True,), web=(WEB,)):
    grounded, useful = list(grounded), list(useful)
    return Components(
        retrieve=lambda q: [DOC, DOC, DOC],
        grade_document=lambda q, d: relevant,
        generate=lambda q, docs: f"answer from {len(docs)} docs",
        is_grounded=lambda docs, g: grounded.pop(0) if len(grounded) > 1 else grounded[0],
        answers_question=lambda q, g: useful.pop(0) if len(useful) > 1 else useful[0],
        rewrite=lambda q: q + " (rewritten)",
        web_search=lambda q: list(web),
    )


def test_happy_path_uses_local_docs_only():
    r = run("q", build_graph(fake()))
    assert r["verdict"] == "ok" and not r["web_used"]
    assert r["trace"] == ["retrieve", "grade_documents(3 kept)", "generate", "grade_generation:ok"]


def test_falls_back_to_web_when_no_chunk_is_relevant():
    r = run("q", build_graph(fake(relevant=False)))
    assert r["web_used"] and r["verdict"] == "ok"
    assert "web_search(1 hits)" in r["trace"]
    assert r["sources"] == ["https://example.gov"]


def test_regenerates_after_hallucination():
    r = run("q", build_graph(fake(grounded=(False, True))))
    assert r["trace"].count("generate") == 2 and r["verdict"] == "ok"


def test_rewrites_query_when_answer_misses_the_question():
    r = run("q", build_graph(fake(useful=(False, True))))
    assert "rewrite_query" in r["trace"] and r["verdict"] == "ok"


def test_stops_after_max_retries():
    r = run("q", build_graph(fake(grounded=(False,)), max_retries=2))
    assert r["verdict"] == "gave_up"
    assert r["trace"].count("generate") == 3
    assert "did not fully pass" in r["answer"]


def test_no_sources_anywhere():
    r = run("q", build_graph(fake(relevant=False, web=())))
    assert r["verdict"] == "no_sources"
    assert "could not find" in r["answer"]


def test_parse_yes_no_is_lenient():
    assert parse_yes_no('{"score": "yes"}')
    assert not parse_yes_no('{"score": "no"}')
    assert parse_yes_no("Yes, it is relevant")
    assert not parse_yes_no("nope")
    # formats small models actually produce
    assert parse_yes_no('{"relevant": true}')
    assert parse_yes_no('{"score": "Yes"}')
    assert parse_yes_no('{"score": 1}')
    assert parse_yes_no('{"answer": "yes, it mentions breach timelines"}')
    assert not parse_yes_no('{"relevant": false}')
    assert not parse_yes_no("The passage is not relevant.")
    assert parse_yes_no("Yes, there is no conflict with the question.")


def test_hallucination_retry_uses_strict_prompt():
    calls = []
    c = fake(grounded=(False, True))
    c.generate = lambda q, docs: calls.append("normal") or "long answer"
    c.generate_strict = lambda q, docs: calls.append("strict") or "short cited answer [1]"
    r = run("q", build_graph(c))
    assert calls == ["normal", "strict"]
    assert r["answer"] == "short cited answer [1]" and r["verdict"] == "ok"
    assert "generate(strict)" in r["trace"]
