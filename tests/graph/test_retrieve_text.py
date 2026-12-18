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


def test_reranker_failure_keeps_fused_order(seeded_db, caplog):
    class Down:
        name, calls = "down", 0

        def score(self, query, texts):
            raise RuntimeError("rerank outage")
    cfg = GraphConfig(k=8)
    fused = retrieve_text("supply chain risk", plan(["AAPL", "JPM"]), seeded_db, EMB, None, cfg)
    with caplog.at_level("WARNING"):
        hits = retrieve_text("supply chain risk", plan(["AAPL", "JPM"]), seeded_db, EMB, Down(), cfg)
    assert [h.content_hash for h in hits] == [h.content_hash for h in fused] and "rerank_failed" in caplog.text


def test_sub_questions_are_fused_once_and_can_be_switched_off(seeded_db):
    calls = []

    class Counting(FakeEmbedder):
        def embed(self, texts):
            calls.append(len(texts))
            return super().embed(texts)
    p = plan(["AAPL"], sub_questions=["supply chain", "litigation"])
    retrieve_text("risks", p, seeded_db, Counting(), None, GraphConfig(k=4))
    retrieve_text("risks", p, seeded_db, Counting(), None, GraphConfig(k=4, sub_questions=False))
    assert calls == [3, 1]


def test_section_hint_survives_stub_section(seeded_db):
    seven = [h for (h,) in seeded_db.execute(
        "select content_hash from chunks join filings using (accession) join companies using (cik) "
        "where ticker = 'AAPL' and section = '7' order by content_hash")]
    years = [y for (y,) in seeded_db.execute("select distinct fiscal_year from filings where fiscal_year is not null")]
    assert len(seven) >= 2
    seeded_db.execute("update chunks set section = '15' where content_hash = any(%s)", (seven[1:],))
    seeded_db.execute("update chunks set text = 'See Item 15.' where content_hash = %s", (seven[0],))
    p = plan(["AAPL"], sections=["7"], fiscal_years=years)
    hits = retrieve_text("MDNA results", p, seeded_db, EMB, None, GraphConfig(k=5))
    assert len(hits) == 5 and "15" in {h.section for h in hits}


def test_section_hint_ranks_hinted_section_higher(seeded_db):
    on = retrieve_text("results", plan(["AAPL"], sections=["1A"]), seeded_db, EMB, None, GraphConfig(k=4, rerank=False))
    off = retrieve_text("results", plan(["AAPL"], sections=["1A"]), seeded_db, EMB, None,
                        GraphConfig(k=4, rerank=False, section_hint=False))
    assert sum(h.section == "1A" for h in on) >= sum(h.section == "1A" for h in off)
    assert sum(h.section == "1A" for h in on) > 0
