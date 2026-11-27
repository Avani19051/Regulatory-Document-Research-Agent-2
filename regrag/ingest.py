"""Build the vector index:  python -m regrag.ingest [--reset]"""
import argparse
import shutil

from regrag import config
from regrag.store import load_documents, split, vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Index documents in data/ into Chroma.")
    parser.add_argument("--reset", action="store_true", help="delete the existing index first")
    args = parser.parse_args()

    if args.reset and config.CHROMA_DIR.exists():
        shutil.rmtree(config.CHROMA_DIR)

    docs = load_documents()
    if not docs:
        raise SystemExit(f"No .pdf/.txt/.md files found in {config.DATA_DIR}")
    chunks = split(docs)
    vector_store().add_documents(chunks, ids=[f"chunk-{c.metadata['chunk_id']}" for c in chunks])
    print(f"Indexed {len(docs)} pages/files -> {len(chunks)} chunks into {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
