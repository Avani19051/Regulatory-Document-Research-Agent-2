"""Stage 1 - LangChain baseline.

A single linear LCEL pipeline: retrieve top-k chunks -> stuff into prompt -> local LLM.
No checking, no retries, no fallback. This is the reference the agent is compared against.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from regrag.llm import chat
from regrag.prompts import ANSWER
from regrag.store import format_docs, retriever


def build_chain(retr=None, llm=None):
    retr = retr or retriever()
    llm = llm or chat()

    retrieve = RunnableParallel(
        documents=RunnableLambda(lambda q: retr.invoke(q)),
        question=RunnablePassthrough(),
    )
    answer = (
        RunnableLambda(lambda x: {"context": format_docs(x["documents"]), "question": x["question"]})
        | ANSWER
        | llm
        | StrOutputParser()
    )
    # Return both the answer and the chunks used, so results can be inspected / evaluated.
    return retrieve | RunnablePassthrough.assign(answer=answer)


def ask(question: str) -> dict:
    out = build_chain().invoke(question)
    return {
        "question": question,
        "answer": out["answer"],
        "sources": [d.metadata.get("source") for d in out["documents"]],
        "trace": ["retrieve", "generate"],
    }
