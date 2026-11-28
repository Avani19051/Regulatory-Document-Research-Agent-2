"""See exactly what the local model replies when grading:  python -m regrag.debug_graders "your question"

Useful when the agent keeps 0 chunks: it prints each retrieved chunk, the raw grader reply and
how that reply was read.
"""
import sys

from langchain_core.output_parsers import StrOutputParser

from regrag import config
from regrag.agent.components import parse_yes_no
from regrag.llm import chat
from regrag.prompts import GRADE_DOCUMENT
from regrag.store import retriever


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Within how many hours must a breach be reported?"
    judge = GRADE_DOCUMENT | chat(json_mode=True) | StrOutputParser()
    print(f"model: {config.LLM_MODEL}\nquestion: {question}\n")
    for i, doc in enumerate(retriever().invoke(question), 1):
        raw = judge.invoke({"question": question, "document": doc.page_content})
        print(f"--- chunk {i}: {doc.page_content[:120].strip()!r}...")
        print(f"raw reply: {raw!r}\nread as:   {'relevant' if parse_yes_no(raw) else 'NOT relevant'}\n")


if __name__ == "__main__":
    main()
