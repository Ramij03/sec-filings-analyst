import pytest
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


class FakeGemini:
    def __init__(self, fail_first: int = 0):
        self.batches, self.fail_first = [], fail_first

    def embed_documents(self, texts, batch_size=100, output_dimensionality=None):
        if self.fail_first:
            self.fail_first -= 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED: EmbedContentTokensPerMinute")
        self.batches.append(list(texts))
        return [[0.1] * output_dimensionality for _ in texts]


class Clock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


def _embedder(client, clock, tpm=1000, max_batch=400):
    return GeminiEmbedder("gemini-embedding-001", 8, tokens_per_minute=tpm, max_batch_tokens=max_batch,
                          client=client, clock=lambda: clock.now, sleep=clock.sleep)


def test_batches_stay_under_token_budget_and_keep_order():
    client, clock = FakeGemini(), Clock()
    texts = [f"t{i} " + "x" * 290 for i in range(10)]  # ~100 estimated tokens each
    out = _embedder(client, clock).embed(texts)
    assert len(out) == 10 and len(out[0]) == 8
    assert [t for b in client.batches for t in b] == texts
    assert all(sum(len(t) for t in b) // 3 <= 400 for b in client.batches)


def test_waits_when_minute_budget_is_used_up():
    client, clock = FakeGemini(), Clock()
    _embedder(client, clock, tpm=500, max_batch=400).embed(["x" * 900] * 4)  # ~300 tokens each
    assert clock.slept and clock.now >= 60  # had to wait for the window to roll over


def test_retries_after_quota_error():
    client, clock = FakeGemini(fail_first=2), Clock()
    out = _embedder(client, clock).embed(["hello"])
    assert len(out) == 1 and len(clock.slept) >= 2


def test_retries_after_dropped_connection():
    client, clock = FakeGemini(), Clock()
    calls = {"n": 0}
    real = client.embed_documents

    def flaky(texts, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Error embedding content: [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred")
        return real(texts, **kw)

    client.embed_documents = flaky
    assert len(_embedder(client, clock).embed(["hello"])) == 1 and calls["n"] == 2


class FakeST:
    def __init__(self, dim=4):
        self.dim = dim

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, batch_size=16, normalize_embeddings=True):
        np = pytest.importorskip("numpy")  # comes with the local extra; CI runs without it
        return np.array([[1.0, 2.0, 2.0, 0.0][:self.dim] + [0.5] * (self.dim - 4) for _ in texts])


def test_local_embedder_zero_pads_to_column_size():
    from filings.ingest.embed import LocalEmbedder
    e = LocalEmbedder("org/model", 8, model_obj=FakeST(4))
    v = e.embed(["a", "b"])
    assert len(v) == 2 and v[0] == [1.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0] and e.name == "org/model"


def test_local_embedder_rejects_model_wider_than_column():
    from filings.ingest.embed import LocalEmbedder
    with pytest.raises(ValueError, match="1536"):
        LocalEmbedder("org/big", 1536, model_obj=FakeST(3072))
