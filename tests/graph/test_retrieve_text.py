from collections import Counter

from filings.graph.nodes.retrieve_text import retrieve_text
from filings.graph.state import GraphConfig, QueryPlan
from tests.fakes import FakeEmbedder, FakeReranker

EMB = FakeEmbedder()


def plan(tickers, **kw):
    return QueryPlan(**{"tickers": tickers, "fiscal_years": [2024], "intent": "narrative", **kw})


def test_every_target_gets_its_quota(seeded_db):
    hits = retrieve_text("supply chain risk", plan(["AAPL", "JPM"]), seeded_db, EMB, None, GraphConfig(k=8))
    per = Counter(h.ticker for h in hits)
    assert len(hits) <= 8 and per["AAPL"] >= 2 and per["JPM"] >= 2
    assert all(h.fiscal_year == 2024 for h in hits)


def test_reranker_decides_order(seeded_db):
    rr = FakeReranker("supply")
    hits = retrieve_text("risks", plan(["AAPL"]), seeded_db, EMB, rr, GraphConfig(k=4))
    assert rr.calls == 1 and hits[0].text.lower().count("supply") == max(h.text.lower().count("supply") for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_rerank_off_does_not_call_reranker(seeded_db):
    rr = FakeReranker()
    retrieve_text("risks", plan(["AAPL"]), seeded_db, EMB, rr, GraphConfig(k=4, rerank=False))
    assert rr.calls == 0


def test_filters_off_searches_everything(seeded_db):
    n = seeded_db.execute("select count(*) from chunks").fetchone()[0]
    hits = retrieve_text("risks", plan(["AAPL"]), seeded_db, EMB, None, GraphConfig(k=n, filters=False))
    assert {h.ticker for h in hits} == {"AAPL", "JPM"}
