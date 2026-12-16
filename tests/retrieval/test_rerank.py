from dataclasses import replace

from filings.config import Settings
from filings.retrieval.rerank import LocalReranker, make_reranker

BASE = Settings("db", "", "", "m", "e", 1536, 0.0, 0.0)


class FakeCrossEncoder:
    def predict(self, pairs, batch_size=16):
        import pytest
        np = pytest.importorskip("numpy")  # comes with the local extra; CI runs without it
        return np.array([float(len(text)) for _, text in pairs])


def test_local_reranker_scores_with_injected_model():
    r = LocalReranker("org/rr", model_obj=FakeCrossEncoder())
    assert r.name == "org/rr" and r.score("q", ["a", "bbb"]) == [1.0, 3.0] and r.score("q", []) == []


def test_make_reranker_none_disables():
    assert make_reranker(replace(BASE, rerank_model="none")) is None


import json  # noqa: E402
import logging  # noqa: E402

import httpx  # noqa: E402
import pytest  # noqa: E402

from filings.retrieval.rerank import CohereReranker  # noqa: E402


def cohere(handler):
    return CohereReranker("rerank-v3.5", "key-123", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_cohere_scores_come_back_in_input_order():
    seen = {}

    def handler(req):
        seen.update(auth=req.headers["authorization"], url=str(req.url), body=json.loads(req.content))
        return httpx.Response(200, json={"results": [{"index": 2, "relevance_score": 0.9},
                                                     {"index": 0, "relevance_score": 0.5},
                                                     {"index": 1, "relevance_score": 0.1}]})

    assert cohere(handler).score("q", ["a", "b", "c"]) == [0.5, 0.1, 0.9]
    assert seen == {"auth": "Bearer key-123", "url": "https://api.cohere.com/v2/rerank",
                    "body": {"model": "rerank-v3.5", "query": "q", "documents": ["a", "b", "c"]}}


def test_cohere_empty_input_makes_no_call():
    assert cohere(lambda req: pytest.fail("no call expected")).score("q", []) == []


def test_cohere_outage_keeps_the_fused_order(caplog):
    with caplog.at_level(logging.WARNING, logger="filings.retrieval.rerank"):
        scores = cohere(lambda req: httpx.Response(503)).score("q", ["a", "b", "c"])
    assert scores[0] > scores[1] > scores[2] and "rerank_failed" in caplog.text


def test_make_reranker_routes_cohere(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "k")
    r = make_reranker(replace(BASE, rerank_model="cohere:rerank-v3.5"))
    assert isinstance(r, CohereReranker) and r.name == "cohere:rerank-v3.5" and r.model == "rerank-v3.5"
    monkeypatch.delenv("COHERE_API_KEY")
    with pytest.raises(RuntimeError, match="COHERE_API_KEY"):
        make_reranker(replace(BASE, rerank_model="cohere:rerank-v3.5"))
