"""Rerankers score (question, passage) pairs jointly: slower than vectors, much better at ordering a short list."""
import logging
import os
from typing import Protocol

import httpx

from filings.config import Settings

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class LocalReranker:
    """Open Hugging Face cross-encoder run locally (dev stand-in; a paid rerank API plugs in behind the same Protocol)."""

    def __init__(self, model: str, max_length: int = 1024, batch_size: int = 16, model_obj=None):
        if model_obj is None:
            from sentence_transformers import CrossEncoder  # optional extra: uv sync --extra local
            model_obj = CrossEncoder(model, max_length=max_length)
        self.name, self._model, self._batch = model, model_obj, batch_size

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._model.predict([(query, t) for t in texts], batch_size=self._batch)]


class CohereReranker:
    """Paid rerank API (production default). Configure as RERANK_MODEL=cohere:<model>, e.g. cohere:rerank-v3.5."""
    URL = "https://api.cohere.com/v2/rerank"

    def __init__(self, model: str, api_key: str, client: httpx.Client | None = None, timeout_s: float = 30):
        self.model, self.name = model, f"cohere:{model}"
        self._client = client or httpx.Client(timeout=timeout_s, transport=httpx.HTTPTransport(retries=2))
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        try:
            r = self._client.post(self.URL, headers=self._headers,
                                  json={"model": self.model, "query": query, "documents": texts})
            r.raise_for_status()
        except httpx.HTTPError as e:
            # an outage degrades to the fused (hybrid search) order instead of failing the question
            log.warning("rerank_failed", extra={"error": type(e).__name__})
            return [float(-i) for i in range(len(texts))]
        scores = [0.0] * len(texts)
        for res in r.json()["results"]:  # sorted by relevance; index points back into `texts`
            scores[res["index"]] = float(res["relevance_score"])
        return scores


def make_reranker(settings: Settings) -> Reranker | None:
    model = settings.rerank_model.strip()
    if model.lower() in ("", "none"):
        return None
    if model.startswith("cohere:"):
        if not os.environ.get("COHERE_API_KEY"):
            raise RuntimeError("RERANK_MODEL uses Cohere but COHERE_API_KEY is not set")
        return CohereReranker(model.removeprefix("cohere:"), os.environ["COHERE_API_KEY"])
    return LocalReranker(model)
