"""Offline test for the Stage 1 chain with a fake retriever and fake LLM."""
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from regrag.baseline.chain import build_chain


def test_baseline_passes_top_chunks_to_llm():
    docs = [Document(page_content=f"chunk {i}", metadata={"source": "reg.md"}) for i in range(3)]
    seen = {}

    def capture(prompt_value):
        seen["prompt"] = prompt_value.to_string()
        return prompt_value

    llm = FakeListChatModel(responses=["72 hours [1]"])
    chain = build_chain(retr=RunnableLambda(lambda q: docs), llm=RunnableLambda(capture) | llm)
    out = chain.invoke("breach deadline?")
    assert out["answer"] == "72 hours [1]"
    assert len(out["documents"]) == 3
    assert "[3] (source: reg.md)" in seen["prompt"]
