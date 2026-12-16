from filings.db.queries import vector_search
from filings.ingest.edgar_client import EdgarError
from filings.ingest.pipeline import ingest
from tests.fakes import FakeEdgar, FakeEmbedder


def test_ingest_then_rerun_is_noop(db):
    emb = FakeEmbedder()
    r1 = ingest(["AAPL"], 3, FakeEdgar(), emb, db)
    assert r1.ok == ["AAPL"] and r1.facts > 0 and r1.chunks_new > 0 and r1.filings == 3
    calls = emb.calls
    r2 = ingest(["AAPL"], 3, FakeEdgar(), emb, db)
    assert r2.chunks_new == 0 and emb.calls == calls
    assert db.execute("select count(*) from facts").fetchone()[0] == r1.facts
    assert db.execute("select count(*) from chunks").fetchone()[0] == r1.chunks_new


def test_one_ticker_failing_does_not_stop_others(db):
    r = ingest(["AAPL", "JPM"], 3, FakeEdgar(fail={"JPM": EdgarError("429")}), FakeEmbedder(), db)
    assert r.ok == ["AAPL"] and "JPM" in r.failed
    assert db.execute("select count(*) from companies").fetchone()[0] == 1


def test_failed_ticker_recovers_on_rerun(db):
    ingest(["JPM"], 3, FakeEdgar(fail={"JPM": EdgarError("429")}), FakeEmbedder(), db)
    r = ingest(["JPM"], 3, FakeEdgar(), FakeEmbedder(), db)
    assert r.ok == ["JPM"] and r.chunks_new > 0


def test_missing_metrics_reported(db):
    r = ingest(["AAPL"], 3, FakeEdgar(), FakeEmbedder(), db)
    assert "gross_profit" in r.missing_metrics["AAPL"]


def test_fiscal_year_and_company_stored(db):
    ingest(["AAPL"], 3, FakeEdgar(), FakeEmbedder(), db)
    assert db.execute("select fiscal_year_end_month from companies where ticker='AAPL'").fetchone()[0] == 9
    years = {r[0] for r in db.execute("select fiscal_year from filings")}
    assert {2023, 2024} <= years


def test_vector_search_returns_metadata(db):
    ingest(["AAPL"], 3, FakeEdgar(), FakeEmbedder(), db)
    hits = vector_search(db, FakeEmbedder().embed(["supply chain disruption"])[0], k=3)
    assert len(hits) == 3 and hits[0].ticker == "AAPL" and hits[0].section
    assert hits[0].filing_url.startswith("https://www.sec.gov/Archives/")
    assert hits[0].score >= hits[-1].score
