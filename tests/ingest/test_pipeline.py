from filings.db.queries import vector_search
from filings.ingest.edgar_client import EdgarError
from filings.ingest.chunking import chunk_sections
from filings.ingest.pipeline import ingest
from filings.ingest.sections import split_items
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


def test_fewer_filings_than_requested_is_reported(db):
    r = ingest(["AAPL"], 5, FakeEdgar(), FakeEmbedder(), db)
    assert r.ok == ["AAPL"] and "found 3 of 5 10-K filings" in r.warnings["AAPL"][0]


def test_reingest_with_changed_text_removes_stale_chunks(db):
    ingest(["AAPL"], 3, FakeEdgar(), FakeEmbedder(), db)
    changed = FakeEdgar(doc_extra="New paragraph added to every section.")
    r = ingest(["AAPL"], 3, changed, FakeEmbedder(), db)
    expected = len(chunk_sections(split_items(changed.get_document("")), "any"))
    per_filing = db.execute("select accession, count(*) from chunks group by accession").fetchall()
    assert r.chunks_new > 0 and len(per_filing) == 3 and all(n == expected for _, n in per_filing)


def test_vector_search_returns_k_beyond_default_ef_search_and_filters(db):
    ingest(["AAPL", "JPM"], 3, FakeEdgar(extra_paragraphs=30), FakeEmbedder(), db)
    db.execute("set local enable_seqscan = off")  # force the HNSW index, as at real data volume
    q = FakeEmbedder().embed(["anything"])[0]
    assert len(vector_search(db, q, k=60)) == 60
    hits = vector_search(db, q, k=10, ticker="JPM", fiscal_year=2024, section="1A")
    assert len(hits) == 10 and all(h.ticker == "JPM" and h.fiscal_year == 2024 and h.section == "1A" for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_vector_search_widens_hnsw_on_autocommit_connection(db):
    """The serving pool is autocommit: transaction-local settings must still reach the search query."""
    import psycopg
    from pgvector.psycopg import register_vector
    from tests.conftest import TEST_DB

    ingest(["AAPL"], 1, FakeEdgar(), FakeEmbedder(), db)
    db.commit()
    seen = []

    class Recording(psycopg.Connection):  # notes the settings in force when the search query itself runs
        def execute(self, query, params=None, **kw):
            if "with hits" in str(query):
                seen.append((super().execute("select current_setting('hnsw.ef_search', true)").fetchone()[0],
                             super().execute("select current_setting('hnsw.iterative_scan', true)").fetchone()[0]))
            return super().execute(query, params, **kw)

    with Recording.connect(TEST_DB, autocommit=True) as ac:
        register_vector(ac)
        vector_search(ac, FakeEmbedder().embed(["anything"])[0], k=60)
    assert seen == [("60", "relaxed_order")]


class OtherModel(FakeEmbedder):
    name = "fake-embedder-v2"


def test_changing_embedding_model_reembeds_and_search_uses_current_model(db):
    ingest(["AAPL"], 3, FakeEdgar(), FakeEmbedder(), db)
    before = db.execute("select count(*) from chunks").fetchone()[0]
    v2 = OtherModel()
    r = ingest(["AAPL"], 3, FakeEdgar(), v2, db)
    assert r.chunks_new == before and v2.calls > 0
    assert db.execute("select count(*), count(*) filter (where embedding_model = %s) from chunks",
                      (v2.name,)).fetchone() == (before, before)
    db.execute("update chunks set embedding_model = 'old' where ctid in (select ctid from chunks limit 3)")
    hits = vector_search(db, v2.embed(["supply chain"])[0], k=before, embedding_model=v2.name)
    assert len(hits) == before - 3


def test_reingest_removes_facts_stored_under_a_wrong_year(db):
    ingest(["AAPL"], 3, FakeEdgar(), FakeEmbedder(), db)
    before = db.execute("select count(*) from facts").fetchone()[0]
    db.execute("update facts set fiscal_year = 1999 where fiscal_year = 2024")  # as if the year had been mislabelled
    ingest(["AAPL"], 3, FakeEdgar(), FakeEmbedder(), db)
    assert db.execute("select count(*), count(*) filter (where fiscal_year = 1999) from facts").fetchone() == (before, 0)


def test_chunks_are_embedded_with_their_company_year_and_section(db):
    class Recorder(FakeEmbedder):
        seen = []

        def embed(self, texts):
            self.seen += texts
            return super().embed(texts)
    ingest(["AAPL"], 1, FakeEdgar(), Recorder(), db)
    assert any(t.startswith("Apple Inc., fiscal 2024 10-K, Item 1A Risk factors\n") for t in Recorder.seen)
    assert not db.execute("select 1 from chunks where text like '%fiscal 2024 10-K, Item%'").fetchall()  # stored as filed
