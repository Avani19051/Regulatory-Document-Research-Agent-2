"""The building blocks the Stage 2 graph calls.

Each block is a plain function, bundled in `Components`. The real ones use Ollama, Chroma and
Tavily; the tests swap in fakes, so the graph's routing can be tested without any model running.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from regrag import config
from regrag.prompts import (
    ANSWER, GRADE_ANSWERS, GRADE_DOCUMENT, GRADE_GROUNDED, REWRITE, STRICT_ANSWER,
)
from regrag.store import format_docs


@dataclass
class Components:
    retrieve: Callable[[str], list[Document]]
    grade_document: Callable[[str, Document], bool]
    generate: Callable[[str, list[Document]], str]
    is_grounded: Callable[[list[Document], str], bool]
    answers_question: Callable[[str, str], bool]
    rewrite: Callable[[str], str]
    web_search: Callable[[str], list[Document]]
    # used for the retry after a failed grounding check; falls back to `generate` if None
    generate_strict: Callable[[str, list[Document]], str] | None = None


YES = {"yes", "y", "true", "1", "relevant", "grounded", "correct"}
NO = {"no", "n", "false", "0", "irrelevant", "not relevant", "not grounded", "incorrect"}


def parse_yes_no(text: str) -> bool:
    """Read a yes/no verdict. Small local models (e.g. llama3.2:1b) often ignore the exact format:
    they use other keys ({"relevant": true}), booleans, or prose, so accept all of those."""
    t = (text or "").strip()
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        values = [data["score"]] if "score" in data else list(data.values())
    elif data is not None:
        values = [data]
    else:
        values = []
    for v in values:
        s = str(v).strip().lower()
        if v is True or s in YES or s.startswith("yes"):
            return True
        if v is False or s in NO or s.startswith("no"):
            return False
    low = t.lower().lstrip("\"'{[ ")
    if low.startswith("yes"):
        return True
    if low.startswith("no"):
        return False
    if re.search(r"\bnot (relevant|grounded)\b|\bno\b|\bfalse\b", low):
        return False
    return bool(re.search(r"\b(yes|true|relevant|grounded)\b", low))


STOPWORDS = set(
    "a an the of to in on for by with from at as is are was were be been must shall should can "
    "could would will do does did what which who whom when where why how many much within under "
    "any all each every this that these those it its their there than then and or not no if "
    "about into per i we you they he she my our your".split()
)


def keywords(text):
    out = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOPWORDS or len(w) < 3:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                w = w[: -len(suffix)]
                break
        out.add(w)
    return out


def keyword_overlap(question, passage):
    return len(keywords(question) & keywords(passage))


def hybrid_relevance(llm_says_yes, question, passage, min_overlap=2):
    """Keep a chunk if the LLM grader says yes OR it shares >= 2 content words with the question.
    Small local judges (llama3.2:1b) reject obviously relevant text; this is a deterministic safety net."""
    return llm_says_yes or keyword_overlap(question, passage) >= min_overlap



# --- Number check for grounding --------------------------------------------------------------
# In regulatory answers the dangerous hallucinations are wrong figures (deadlines, amounts,
# ratios). Small judges (llama3.2:1b) both reject supported answers and accept invented numbers,
# so every figure in the answer is checked against the sources, exactly.

CITATION = re.compile(r"\[\d+\]")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
URL = re.compile(r"https?://\S+|www\.\S+")


def numbers(text):
    """Figures in a text, normalised: '₹1,000' -> '1000', '9.0%' -> '9', '1,00,000' -> '100000'.
    Citation markers like [1] are ignored."""
    out = set()
    for raw in NUMBER.findall(CITATION.sub(" ", URL.sub(" ", text or ""))):
        n = raw.replace(",", "").rstrip(".")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        if n:
            out.add(n)
    return out


def unsupported_numbers(generation, docs):
    # the model may also repeat the "(source: file, page N)" labels it was shown
    labels = [f"{d.metadata.get('source', '')} page {d.metadata['page'] + 1}" if "page" in d.metadata
              else str(d.metadata.get("source", "")) for d in docs]
    source_text = " ".join(d.page_content for d in docs) + " " + " ".join(labels)
    return numbers(generation) - numbers(source_text)


def hybrid_grounded(llm_says_yes, docs, generation):
    """Grounding verdict = LLM judge + exact number check.
    - any figure in the answer that is not in the sources  -> NOT grounded (even if the LLM said yes)
    - the answer has figures and all of them are in sources -> grounded (even if the LLM said no)
    - no figures in the answer                               -> trust the LLM judge"""
    figures = numbers(generation)
    if not figures:
        return llm_says_yes
    return not unsupported_numbers(generation, docs)


def default_components() -> Components:
    from regrag.llm import chat
    from regrag.store import retriever

    retr = retriever(k=config.TOP_K)
    llm = chat()
    judge = chat(json_mode=True) | StrOutputParser()
    answer_chain = ANSWER | llm | StrOutputParser()
    rewrite_chain = REWRITE | llm | StrOutputParser()
    strict_chain = STRICT_ANSWER | llm | StrOutputParser()

    def web_search(query: str) -> list[Document]:
        if not config.TAVILY_API_KEY:
            return []  # no key -> fallback is skipped and the agent says it found nothing
        from langchain_tavily import TavilySearch

        hits = TavilySearch(max_results=config.WEB_RESULTS).invoke({"query": query})
        return [
            Document(page_content=h.get("content", ""), metadata={"source": h.get("url", "web")})
            for h in hits.get("results", [])
        ]

    return Components(
        retrieve=retr.invoke,
        grade_document=lambda q, d: hybrid_relevance(
            parse_yes_no((GRADE_DOCUMENT | judge).invoke({"question": q, "document": d.page_content})),
            q,
            d.page_content,
        ),
        generate=lambda q, docs: answer_chain.invoke({"question": q, "context": format_docs(docs)}),
        is_grounded=lambda docs, g: hybrid_grounded(
            parse_yes_no((GRADE_GROUNDED | judge).invoke({"context": format_docs(docs), "generation": g})),
            docs,
            g,
        ),
        answers_question=lambda q, g: parse_yes_no(
            (GRADE_ANSWERS | judge).invoke({"question": q, "generation": g})
        ),
        rewrite=lambda q: rewrite_chain.invoke({"question": q}).strip().strip('"'),
        web_search=web_search,
        generate_strict=lambda q, docs: strict_chain.invoke(
            {"question": q, "context": format_docs(docs)}
        ),
    )
