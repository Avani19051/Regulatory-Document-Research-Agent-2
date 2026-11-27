"""Document loading, chunking and the Chroma vector store (shared by both stages)."""
from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from regrag import config


def embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)


def load_documents(data_dir: Path = config.DATA_DIR) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif path.suffix.lower() in {".txt", ".md"} and path.name.lower() != "readme.md":
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    return docs


def split(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
        c.metadata["source"] = Path(c.metadata.get("source", "unknown")).name
    return chunks


def vector_store() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=embeddings(),
        persist_directory=str(config.CHROMA_DIR),
    )


def retriever(k: int = config.TOP_K):
    return vector_store().as_retriever(search_kwargs={"k": k})


def format_docs(docs: list[Document]) -> str:
    """Render chunks with source tags so the LLM can cite them."""
    return "\n\n".join(
        f"[{i + 1}] (source: {d.metadata.get('source', 'web')}"
        f"{', page ' + str(d.metadata['page'] + 1) if 'page' in d.metadata else ''})\n{d.page_content}"
        for i, d in enumerate(docs)
    )
