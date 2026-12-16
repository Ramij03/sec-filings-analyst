from dataclasses import replace

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from filings.config import Settings
from filings.ingest.embed import GeminiEmbedder, OpenAIEmbedder, make_embedder

BASE = Settings("db", "", "", "gemini-3.5-flash-lite", "gemini-embedding-001", 1536, 0.0, 0.0)


def test_gemini_embedder_requests_schema_dimension(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    seen = {}

    def fake_embed(self, texts, **kwargs):
        seen.update(kwargs, model=self.model)
        return [[0.0] * kwargs["output_dimensionality"] for _ in texts]

    monkeypatch.setattr(GoogleGenerativeAIEmbeddings, "embed_documents", fake_embed)
    emb = make_embedder(BASE)
    assert isinstance(emb, GeminiEmbedder)
    out = emb.embed(["a", "b"])
    assert len(out) == 2 and len(out[0]) == 1536
    assert seen["output_dimensionality"] == 1536 and seen["model"].endswith("gemini-embedding-001")


def test_openai_embedder_still_selected(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    assert isinstance(make_embedder(replace(BASE, embedding_model="text-embedding-3-small")), OpenAIEmbedder)
