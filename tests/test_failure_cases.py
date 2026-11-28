"""Regression tests: one test (or group) per real failure seen while running the agent with
llama3.2:1b on a MacBook. Each test reproduces the failing input and checks the fix.
No Ollama or Tavily needed."""
from langchain_core.documents import Document

from regrag.agent.components import (
    Components,
    hybrid_grounded,
    hybrid_relevance,
    keyword_overlap,
    numbers,
    parse_yes_no,
    unsupported_numbers,
)
from regrag.agent.graph import build_graph, run

Q_BREACH = "Within how many hours must a breach be reported?"
Q_RBI = "What is RBI's minimum capital requirement for banks?"

# Shortened versions of the three web results the agent actually got for Q_RBI.
RBI_WEB = [
    Document(page_content="India's new bank rules: a universal bank needs a minimum paid-up voting "
                          "equity capital of Rs 1,000 crore.", metadata={"source": "https://supportflex.example"}),
    Document(page_content="Payments banks must have a minimum paid-up capital of Rs 100 crore and "
                          "maintain a CRAR of 15%.", metadata={"source": "https://legalserviceindia.example"}),
    Document(page_content="RBI doubles minimum capital requirement to Rs 200 cr for small finance banks.",
             metadata={"source": "https://economictimes.example"}),
]
# The 7-bullet first answer: the cooperative / RRB / UCB lines were invented.
RBI_ANSWER_WITH_INVENTIONS = (
    "* For universal banks: ₹1,000 crore\n* For small finance banks (SFBs): ₹200 crore\n"
    "* Payments banks: ₹100 crore, with a minimum CRAR of 15%\n* Cooperative banks: ₹50 crore\n"
    "* Regional Rural Banks (RRBs): ₹50 crore\n* Urban Co-operative Banks (UCBs): ₹50 crore"
)
# The 2-bullet strict retry: everything in it is supported, yet the 1b judge said "hallucinated".
RBI_STRICT_ANSWER = (
    "* For universal banks (those offering full-service banking): ₹1,000 crore\n"
    "* For small finance banks (SFBs) targeting unbanked segments: ₹200 crore"
)


def sample_chunks():
    from regrag.store import load_documents, split
    return split(load_documents())


# F1. The 1b judge replied {"score": "no"} to the chunk that literally says "72 hours",
#     so the agent kept 0 chunks while the baseline answered correctly.
def test_f1_keyword_net_keeps_breach_chunk_when_llm_says_no():
    chunks = sample_chunks()
    kept = [c for c in chunks if hybrid_relevance(False, Q_BREACH, c.page_content)]
    assert len(kept) == 1 and "72 hours" in kept[0].page_content


def test_f1_keyword_net_still_drops_off_topic_chunks():
    q = "What is the minimum capital requirement for a bank?"
    assert not [c for c in sample_chunks() if hybrid_relevance(False, q, c.page_content)]


def test_f1_keyword_overlap_stems_and_ignores_stopwords():
    assert keyword_overlap("How many hours to report a breach?", "breaches reported within 72 hours") == 3
    assert keyword_overlap("What is the penalty?", "The office is open on weekdays") == 0


# F2. Small models don't follow the reply format exactly.
def test_f2_grader_reply_formats():
    for yes in ['{"score": "yes"}', '{"score": "Yes"}', '{"score": 1}', '{"relevant": true}',
                '{"answer": "yes, it mentions breach timelines"}', "Yes, it is relevant",
                "Yes, there is no conflict with the question."]:
        assert parse_yes_no(yes), yes
    for no in ['{"score": "no"}', '{"relevant": false}', "The passage is not relevant.", "nope", ""]:
        assert not parse_yes_no(no), no


# F3. After a web-based answer was judged off-target, the rewritten question re-searched only
#     the local documents, dropped the web results and ended with "no sources".
def test_f3_rewrite_after_web_answer_searches_web_again():
    queries = []
    web_doc = RBI_WEB[2]

    def web(q):
        queries.append(q)
        return [web_doc]

    useful = iter([False, True])
    c = Components(
        retrieve=lambda q: [], grade_document=lambda q, d: False,
        generate=lambda q, docs: "SFBs need ₹200 crore [1]",
        is_grounded=lambda docs, g: True, answers_question=lambda q, g: next(useful),
        rewrite=lambda q: q + " (rewritten)", web_search=web,
    )
    r = run(Q_RBI, build_graph(c))
    assert r["verdict"] == "ok" and r["sources"] == [web_doc.metadata["source"]]
    assert queries == [Q_RBI, Q_RBI + " (rewritten)"]


# F4. Retrying with the same prompt reproduced the same unsupported answer three times.
def test_f4_hallucination_retry_uses_strict_prompt():
    calls, grounded = [], iter([False, True])
    c = Components(
        retrieve=lambda q: RBI_WEB, grade_document=lambda q, d: True,
        generate=lambda q, docs: calls.append("normal") or RBI_ANSWER_WITH_INVENTIONS,
        generate_strict=lambda q, docs: calls.append("strict") or RBI_STRICT_ANSWER,
        is_grounded=lambda docs, g: next(grounded), answers_question=lambda q, g: True,
        rewrite=lambda q: q, web_search=lambda q: [],
    )
    r = run(Q_RBI, build_graph(c))
    assert calls == ["normal", "strict"] and "generate(strict)" in r["trace"]
    assert r["answer"] == RBI_STRICT_ANSWER


# F5. The strict answer was fully supported, but the 1b judge still said "hallucinated" twice
#     and the agent gave up. The number check accepts it because every figure is in the sources.
def test_f5_supported_answer_passes_even_if_llm_judge_says_no():
    assert hybrid_grounded(False, RBI_WEB, RBI_STRICT_ANSWER)


def test_f5_end_to_end_with_a_judge_that_always_says_no():
    c = Components(
        retrieve=lambda q: RBI_WEB, grade_document=lambda q, d: True,
        generate=lambda q, docs: RBI_ANSWER_WITH_INVENTIONS,
        generate_strict=lambda q, docs: RBI_STRICT_ANSWER,
        is_grounded=lambda docs, g: hybrid_grounded(False, docs, g),  # 1b judge: always "no"
        answers_question=lambda q, g: True, rewrite=lambda q: q, web_search=lambda q: [],
    )
    r = run(Q_RBI, build_graph(c))
    assert r["verdict"] == "ok" and r["answer"] == RBI_STRICT_ANSWER
    assert r["trace"][-3:] == ["grade_generation:hallucinated", "generate(strict)", "grade_generation:ok"]


# F6. Invented figures must be caught even when the LLM judge (wrongly) says the answer is fine.
def test_f6_invented_numbers_fail_even_if_llm_judge_says_yes():
    assert unsupported_numbers(RBI_ANSWER_WITH_INVENTIONS, RBI_WEB) == {"50"}
    assert not hybrid_grounded(True, RBI_WEB, RBI_ANSWER_WITH_INVENTIONS)


def test_f6_wrong_deadline_is_caught():
    breach = [c for c in sample_chunks() if "72 hours" in c.page_content]
    assert hybrid_grounded(True, breach, "A breach must be reported within 72 hours [1].")
    assert not hybrid_grounded(True, breach, "A breach must be reported within 48 hours [1].")


def test_f6_answers_without_figures_fall_back_to_the_llm_judge():
    assert hybrid_grounded(True, RBI_WEB, "Universal banks need more capital than payments banks.")
    assert not hybrid_grounded(False, RBI_WEB, "Universal banks need more capital than payments banks.")


# F7. Number parsing details that would otherwise cause false alarms.
def test_f7_citations_are_not_figures():
    assert numbers("SFBs need ₹200 crore [1][2].") == {"200"}


def test_f7_number_formats_match_between_answer_and_source():
    assert numbers("₹1,000 crore") == numbers("Rs 1000 crore") == {"1000"}
    assert numbers("9.0% CRAR") == numbers("9% CRAR") == {"9"}
    assert numbers("₹1,00,000") == {"100000"}
    assert numbers("Section 3.1 says 72 hours.") == {"3.1", "72"}


# F8. "I could not find this" must not be treated as grounded just because it has no figures
#     and must not crash when there are no sources.
def test_f8_no_sources_ends_cleanly():
    c = Components(
        retrieve=lambda q: [], grade_document=lambda q, d: False,
        generate=lambda q, docs: "I could not find this in the provided documents.",
        is_grounded=lambda docs, g: hybrid_grounded(False, docs, g),
        answers_question=lambda q, g: False, rewrite=lambda q: q, web_search=lambda q: [],
    )
    r = run("What is the minimum capital requirement for a bank?", build_graph(c))
    assert r["verdict"] == "no_sources" and "could not find" in r["answer"]


# F9. The model copied the source link into its answer ("[1] (source: https://www.ecfr.gov/...
#     /part-217)"); the digits in the URL were treated as figures, so a correct answer was flagged
#     as hallucinated and the agent gave up.
def test_f9_digits_in_links_are_not_figures():
    web = [Document(page_content="The minimum common equity requirement is 4.5 percent of risk-weighted assets.",
                    metadata={"source": "https://www.ecfr.gov/current/title-12/part-217"})]
    answer = ("The minimum capital requirement is 4.5 percent of risk-weighted assets, as stated in [1] "
              "(source: https://www.ecfr.gov/current/title-12/part-217).")
    assert numbers(answer) == {"4.5"}
    assert hybrid_grounded(False, web, answer)


def test_f9_page_labels_copied_from_context_are_not_hallucinations():
    pdf = [Document(page_content="Breaches must be reported within 72 hours.",
                    metadata={"source": "dpdp_rules.pdf", "page": 11})]
    assert hybrid_grounded(False, pdf, "Within 72 hours [1] (source: dpdp_rules.pdf, page 12).")
    assert not hybrid_grounded(True, pdf, "Within 48 hours [1] (source: dpdp_rules.pdf, page 12).")
