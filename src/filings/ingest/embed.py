import os
from typing import Protocol

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

from filings.config import Settings


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, model: str, batch_size: int = 100):
        self._client = OpenAIEmbeddings(model=model, chunk_size=batch_size, max_retries=3, request_timeout=60)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)


class GeminiEmbedder:
    """Gemini embeddings truncated to the schema's vector size (Matryoshka dims, e.g. 1536 of 3072)."""

    def __init__(self, model: str, dim: int, batch_size: int = 100):
        self._client = GoogleGenerativeAIEmbeddings(model=f"models/{model}",
                                                    google_api_key=os.environ.get("GEMINI_API_KEY"))
        self._dim, self._batch = dim, batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        # shortcut: same task type for documents and queries; try RETRIEVAL_DOCUMENT/QUERY if evals show a gap.
        return self._client.embed_documents(texts, batch_size=self._batch, output_dimensionality=self._dim)


def make_embedder(settings: Settings) -> Embedder:
    if settings.embedding_model.startswith("gemini"):
        return GeminiEmbedder(settings.embedding_model, settings.embedding_dim)
    return OpenAIEmbedder(settings.embedding_model)
