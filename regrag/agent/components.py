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
from regrag.prompts import ANSWER, GRADE_ANSWERS, GRADE_DOCUMENT, GRADE_GROUNDED, REWRITE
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


def parse_yes_no(text: str) -> bool:
    """Read a {"score": "yes"|"no"} verdict; small local models are sometimes messy, so be lenient."""
    try:
        return str(json.loads(text).get("score", "")).strip().lower() == "yes"
    except (json.JSONDecodeError, AttributeError):
        return bool(re.search(r"\byes\b", text, re.IGNORECASE))


def default_components() -> Components:
    from regrag.llm import chat
    from regrag.store import retriever

    retr = retriever(k=config.TOP_K)
    llm = chat()
    judge = chat(json_mode=True) | StrOutputParser()
    answer_chain = ANSWER | llm | StrOutputParser()
    rewrite_chain = REWRITE | llm | StrOutputParser()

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
        grade_document=lambda q, d: parse_yes_no(
            (GRADE_DOCUMENT | judge).invoke({"question": q, "document": d.page_content})
        ),
        generate=lambda q, docs: answer_chain.invoke({"question": q, "context": format_docs(docs)}),
        is_grounded=lambda docs, g: parse_yes_no(
            (GRADE_GROUNDED | judge).invoke({"context": format_docs(docs), "generation": g})
        ),
        answers_question=lambda q, g: parse_yes_no(
            (GRADE_ANSWERS | judge).invoke({"question": q, "generation": g})
        ),
        rewrite=lambda q: rewrite_chain.invoke({"question": q}).strip().strip('"'),
        web_search=web_search,
    )
