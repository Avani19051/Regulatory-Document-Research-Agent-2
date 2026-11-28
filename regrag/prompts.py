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

GRADE_DOCUMENT = ChatPromptTemplate.from_messages([
    ("system",
     "You check whether a retrieved passage is relevant to a user's question about regulations. "
     "It is relevant if it mentions the topic of the question or contains keywords or meaning "
     "that could help answer it, even partly. This is a loose filter to drop clearly off-topic "
     'passages: when unsure, answer yes. Reply with JSON only: {{"score": "yes"}} or {{"score": "no"}}.'),
    ("human", "Passage:\n{document}\n\nQuestion: {question}"),
])

GRADE_GROUNDED = ChatPromptTemplate.from_messages([
    ("system",
     "You check whether an answer is fully supported by the given facts. "
     "Every claim in the answer must be backed by the facts. "
     'Reply with JSON only: {{"score": "yes"}} if grounded, {{"score": "no"}} if not.'),
    ("human", "Facts:\n{context}\n\nAnswer:\n{generation}"),
])

GRADE_ANSWERS = ChatPromptTemplate.from_messages([
    ("system",
     "You check whether an answer actually resolves the user's question. "
     'Reply with JSON only: {{"score": "yes"}} or {{"score": "no"}}.'),
    ("human", "Question: {question}\n\nAnswer:\n{generation}"),
])

REWRITE = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's question into a better search query for a vector database of "
     "regulatory and compliance documents. Use precise legal/regulatory terms. "
     "Return only the rewritten query, nothing else."),
    ("human", "{question}"),
])
