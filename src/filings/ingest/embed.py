from typing import Protocol

from langchain_openai import OpenAIEmbeddings


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, model: str, batch_size: int = 100):
        self._client = OpenAIEmbeddings(model=model, chunk_size=batch_size, max_retries=3, request_timeout=60)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)
