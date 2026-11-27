"""Factory for the local Ollama chat model."""
from langchain_ollama import ChatOllama

from regrag import config


def chat(json_mode: bool = False, temperature: float = 0.0) -> ChatOllama:
    return ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=temperature,
        format="json" if json_mode else "",
    )
