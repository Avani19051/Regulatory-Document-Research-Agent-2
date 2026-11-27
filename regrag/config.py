"""Central settings. Override any of these with environment variables (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

# Local models served by Ollama
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Retrieval
TOP_K = int(os.getenv("TOP_K", "3"))  # number of chunks retrieved per query
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / ".chroma"))
COLLECTION = os.getenv("COLLECTION", "regulatory_docs")

# Agent behaviour
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))  # query rewrites / regenerations before giving up
WEB_RESULTS = int(os.getenv("WEB_RESULTS", "3"))
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
