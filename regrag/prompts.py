"""All prompts in one place so both stages answer the same way."""
from langchain_core.prompts import ChatPromptTemplate

ANSWER = ChatPromptTemplate.from_messages([
    ("system",
     "You are a compliance research assistant. Answer ONLY from the numbered context below. "
     "Cite sources inline like [1] or [2]. If the context does not contain the answer, say "
     "\"I could not find this in the provided documents.\" Keep the answer under 200 words.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])

# Graders. Small local models tend to copy the last example they see, so each prompt shows a
# worked example of both verdicts (ending on "yes") and asks the question before showing the text.
GRADE_DOCUMENT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a grader. Decide if a passage is relevant to a question about regulations. "
     "Relevant means the passage talks about the same topic as the question, even if it does not "
     "fully answer it. Only say no if the passage is about a clearly different topic. "
     'Reply with JSON only, in the form {{"score": "yes"}} or {{"score": "no"}}.'),
    ("human", "Question: What is the penalty for late filing?\n\nPassage:\n"
              "Section 9 - Office hours. The registry is open from 9am to 5pm on weekdays."),
    ("ai", '{{"score": "no"}}'),
    ("human", "Question: When must the annual return be filed?\n\nPassage:\n"
              "Section 4 - Annual Return. Every company shall file its annual return within 60 days "
              "of the annual general meeting."),
    ("ai", '{{"score": "yes"}}'),
    ("human", "Question: {question}\n\nPassage:\n{document}"),
])

GRADE_GROUNDED = ChatPromptTemplate.from_messages([
    ("system",
     "You are a grader. Decide if an answer is supported by the given facts: every claim in the "
     "answer must appear in, or follow directly from, the facts. "
     'Reply with JSON only, in the form {{"score": "yes"}} or {{"score": "no"}}.'),
    ("human", "Facts:\n[1] Returns must be filed within 60 days.\n\n"
              "Answer:\nReturns must be filed within 30 days and a fine of INR 1 lakh applies."),
    ("ai", '{{"score": "no"}}'),
    ("human", "Facts:\n[1] Returns must be filed within 60 days.\n\n"
              "Answer:\nReturns must be filed within 60 days [1]."),
    ("ai", '{{"score": "yes"}}'),
    ("human", "Facts:\n{context}\n\nAnswer:\n{generation}"),
])

GRADE_ANSWERS = ChatPromptTemplate.from_messages([
    ("system",
     "You are a grader. Decide if an answer actually responds to the question that was asked. "
     'Reply with JSON only, in the form {{"score": "yes"}} or {{"score": "no"}}.'),
    ("human", "Question: When must the return be filed?\n\n"
              "Answer:\nThe registry is open on weekdays."),
    ("ai", '{{"score": "no"}}'),
    ("human", "Question: When must the return be filed?\n\n"
              "Answer:\nWithin 60 days of the annual general meeting [1]."),
    ("ai", '{{"score": "yes"}}'),
    ("human", "Question: {question}\n\nAnswer:\n{generation}"),
])

REWRITE = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's question into a better search query for a vector database of "
     "regulatory and compliance documents. Use precise legal/regulatory terms. "
     "Return only the rewritten query, nothing else."),
    ("human", "{question}"),
])


# Used when the previous answer failed the grounding check: shorter, every sentence cited,
# nothing that is not literally in the sources.
STRICT_ANSWER = ChatPromptTemplate.from_messages([
    ("system",
     "You are a compliance research assistant. Your previous answer included claims that are NOT "
     "in the sources, so it was rejected. Write a new, shorter answer:\n"
     "- At most 4 short sentences or bullet points.\n"
     "- Use ONLY facts written in the numbered context. Copy numbers and amounts exactly.\n"
     "- End every sentence or bullet with its source number, like [1] or [2].\n"
     "- Leave out anything you cannot cite, even if you believe it is true. No general advice, "
     "no 'subject to change' remarks.\n"
     "- If the context does not answer the question, reply only: "
     "\"I could not find this in the provided documents.\"\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])
