"""Stage 2 - LangGraph agentic RAG.

    retrieve (top-3) -> grade_documents --relevant--> generate -> grade_generation --ok--> END
                              |                          ^              |
                              +--none relevant--> web_search (Tavily)   +--hallucinated--> generate (retry)
                                                                        +--off-target----> rewrite_query -> retrieve
                                                                        +--retries used--> END (flagged)

Every answer is graded twice: is it grounded in the sources, and does it answer the question?
"""
from __future__ import annotations

from typing import Literal, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from regrag import config
from regrag.agent.components import Components, default_components


class State(TypedDict, total=False):
    question: str            # the question as currently phrased (may be rewritten)
    original_question: str   # what the user asked
    documents: list[Document]
    generation: str
    web_used: bool
    retries: int
    verdict: str             # last grading result
    trace: list[str]         # nodes visited, for debugging and the README demo


def build_graph(c: Components | None = None, max_retries: int = config.MAX_RETRIES):
    c = c or default_components()

    def retrieve(s: State) -> State:
        return {"documents": c.retrieve(s["question"]), "trace": s["trace"] + ["retrieve"]}

    def grade_documents(s: State) -> State:
        kept = [d for d in s["documents"] if c.grade_document(s["question"], d)]
        return {"documents": kept, "trace": s["trace"] + [f"grade_documents({len(kept)} kept)"]}

    def web_search(s: State) -> State:
        hits = c.web_search(s["question"])
        return {"documents": s["documents"] + hits, "web_used": True,
                "trace": s["trace"] + [f"web_search({len(hits)} hits)"]}

    def generate(s: State) -> State:
        # After a failed grounding check, retry with the strict prompt (short, every line cited)
        # instead of repeating the same prompt, which would give the same unsupported answer.
        if s.get("verdict") == "hallucinated" and c.generate_strict is not None:
            return {"generation": c.generate_strict(s["original_question"], s["documents"]),
                    "trace": s["trace"] + ["generate(strict)"]}
        return {"generation": c.generate(s["original_question"], s["documents"]),
                "trace": s["trace"] + ["generate"]}

    def grade_generation(s: State) -> State:
        if not s["documents"]:
            verdict = "no_sources"
        elif not c.is_grounded(s["documents"], s["generation"]):
            verdict = "hallucinated"
        elif not c.answers_question(s["original_question"], s["generation"]):
            verdict = "off_target"
        else:
            verdict = "ok"
        if verdict in {"hallucinated", "off_target"} and s["retries"] >= max_retries:
            verdict = "gave_up"
        retries = s["retries"] + (verdict in {"hallucinated", "off_target"})
        return {"verdict": verdict, "retries": retries,
                "trace": s["trace"] + [f"grade_generation:{verdict}"]}

    def rewrite_query(s: State) -> State:
        return {"question": c.rewrite(s["question"]), "trace": s["trace"] + ["rewrite_query"]}

    def after_doc_grading(s: State) -> Literal["generate", "web_search"]:
        # No relevant local chunks -> search the web with the current (possibly rewritten) question.
        return "generate" if s["documents"] else "web_search"

    def after_answer_grading(s: State) -> Literal["generate", "rewrite_query", "__end__"]:
        return {"hallucinated": "generate", "off_target": "rewrite_query"}.get(s["verdict"], END)

    g = StateGraph(State)
    for name, fn in [("retrieve", retrieve), ("grade_documents", grade_documents),
                     ("web_search", web_search), ("generate", generate),
                     ("grade_generation", grade_generation), ("rewrite_query", rewrite_query)]:
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", after_doc_grading)
    g.add_edge("web_search", "generate")
    g.add_edge("generate", "grade_generation")
    g.add_conditional_edges("grade_generation", after_answer_grading)
    g.add_edge("rewrite_query", "retrieve")
    return g.compile()


def run(question: str, graph=None) -> dict:
    graph = graph or build_graph()
    s = graph.invoke({"question": question, "original_question": question,
                      "documents": [], "retries": 0, "web_used": False, "trace": []})
    answer = s.get("generation", "")
    if s.get("verdict") == "gave_up":
        answer += "\n\n[Warning: this answer did not fully pass the agent's checks.]"
    elif s.get("verdict") == "no_sources":
        answer = "I could not find this in the documents or on the web."
    return {
        "question": question,
        "answer": answer,
        "sources": [d.metadata.get("source") for d in s.get("documents", [])],
        "verdict": s.get("verdict"),
        "web_used": s.get("web_used", False),
        "trace": s["trace"],
    }
