"""Rerankers score (question, passage) pairs jointly: slower than vectors, much better at ordering a short list."""
from typing import Protocol

from filings.config import Settings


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


def make_reranker(settings: Settings) -> Reranker | None:
    if settings.rerank_model.strip().lower() in ("", "none"):
        return None
    return LocalReranker(settings.rerank_model)
