from dataclasses import replace

from filings.config import Settings
from filings.retrieval.rerank import LocalReranker, make_reranker

BASE = Settings("db", "", "", "m", "e", 1536, 0.0, 0.0)


class FakeCrossEncoder:
    def predict(self, pairs, batch_size=16):
        import numpy as np
        return np.array([float(len(text)) for _, text in pairs])


def test_local_reranker_scores_with_injected_model():
    r = LocalReranker("org/rr", model_obj=FakeCrossEncoder())
    assert r.name == "org/rr" and r.score("q", ["a", "bbb"]) == [1.0, 3.0] and r.score("q", []) == []


def test_make_reranker_none_disables():
    assert make_reranker(replace(BASE, rerank_model="none")) is None
