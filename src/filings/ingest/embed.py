import os
import time
from collections import deque
from typing import Protocol

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

from filings.config import Settings


class Embedder(Protocol):
    name: str  # stored with each vector; vectors from different models are not comparable

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, model: str, batch_size: int = 100):
        self.name = model
        self._client = OpenAIEmbeddings(model=model, chunk_size=batch_size, max_retries=3, request_timeout=60)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)


class GeminiEmbedder:
    """Gemini embeddings truncated to the schema's vector size (Matryoshka dims, e.g. 1536 of 3072).

    Paced to a tokens-per-minute budget (the free tier allows 30k/min) and retried on quota errors.
    """

    QUOTA_RETRIES = 6
    QUOTA_WAIT_S = 30
    TRANSIENT = ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "SSL", "EOF occurred", "Connection", "timed out")

    def __init__(self, model: str, dim: int, tokens_per_minute: int = 30_000, max_batch_tokens: int = 20_000,
                 client=None, clock=time.monotonic, sleep=time.sleep):
        self.name = model
        self._client = client or GoogleGenerativeAIEmbeddings(model=f"models/{model}",
                                                              google_api_key=os.environ.get("GEMINI_API_KEY"))
        self._dim, self._tpm, self._max_batch = dim, tokens_per_minute, max_batch_tokens
        self._clock, self._sleep = clock, sleep
        self._sent: deque[tuple[float, int]] = deque()  # (time, tokens) in the last minute

    @staticmethod
    def _tokens(text: str) -> int:
        return len(text) // 3 + 1  # conservative estimate (English averages ~4 chars/token)

    def _batches(self, texts: list[str]) -> list[list[str]]:
        batches, cur, cur_tokens = [], [], 0
        for t in texts:
            n = self._tokens(t)
            if cur and cur_tokens + n > self._max_batch:
                batches.append(cur)
                cur, cur_tokens = [], 0
            cur.append(t)
            cur_tokens += n
        return batches + ([cur] if cur else [])

    def _wait_for_budget(self, tokens: int) -> None:
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0][0] >= 60:
                self._sent.popleft()
            if not self._sent or sum(n for _, n in self._sent) + tokens <= self._tpm:
                return
            self._sleep(60 - (now - self._sent[0][0]) + 0.5)

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        for attempt in range(self.QUOTA_RETRIES):
            try:
                # shortcut: same task type for documents and queries; try RETRIEVAL_DOCUMENT/QUERY if evals show a gap.
                return self._client.embed_documents(batch, batch_size=len(batch), output_dimensionality=self._dim)
            except Exception as e:
                transient = any(k in str(e) for k in self.TRANSIENT) and "PerDay" not in str(e)
                if not transient or attempt == self.QUOTA_RETRIES - 1:
                    raise
                self._sleep(self.QUOTA_WAIT_S)

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for batch in self._batches(texts):
            tokens = sum(self._tokens(t) for t in batch)
            self._wait_for_budget(tokens)
            out += self._embed_batch(batch)
            self._sent.append((self._clock(), tokens))
        return out


class LocalEmbedder:
    """Open Hugging Face model run locally with sentence-transformers (free, no rate limits).

    Vectors are zero-padded to the schema's column size: padding leaves cosine similarity unchanged, and the
    column stays the size of the paid default (1536) so switching back needs no migration.
    """

    def __init__(self, model: str, dim: int, batch_size: int = 16, model_obj=None):
        if model_obj is None:
            from sentence_transformers import SentenceTransformer  # optional extra: uv sync --extra local
            model_obj = SentenceTransformer(model)
        self.name, self._model, self._dim, self._batch = model, model_obj, dim, batch_size
        native = model_obj.get_sentence_embedding_dimension()
        if native > dim:
            raise ValueError(f"{model} makes {native}-dim vectors; the chunks column holds {dim}")
        self._pad = [0.0] * (dim - native)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, batch_size=self._batch, normalize_embeddings=True)
        return [v.tolist() + self._pad for v in vecs]


def make_embedder(settings: Settings) -> Embedder:
    if "/" in settings.embedding_model:  # Hugging Face repo id, e.g. Alibaba-NLP/gte-modernbert-base
        return LocalEmbedder(settings.embedding_model, settings.embedding_dim)
    if settings.embedding_model.startswith("gemini"):
        return GeminiEmbedder(settings.embedding_model, settings.embedding_dim,
                              tokens_per_minute=int(os.environ.get("EMBED_TOKENS_PER_MINUTE", "30000")))
    return OpenAIEmbedder(settings.embedding_model)
