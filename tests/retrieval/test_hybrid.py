from filings.db.queries import text_search
from filings.retrieval.hybrid import hybrid_search, rrf
from tests.fakes import FakeEmbedder

EMB = FakeEmbedder()


def test_rrf_fuses_rankings():
    assert rrf([["a", "b", "c"], ["c", "a"]]) == ["a", "c", "b"]
    assert rrf([]) == []


def test_text_search_ors_words_and_filters(seeded_db):
    hits = text_search(seeded_db, "supply disruption zyzzyva", k=5, ticker="JPM", embedding_model=EMB.name)
    assert hits and all(h.ticker == "JPM" for h in hits)
    assert all("supply" in h.text.lower() or "disruption" in h.text.lower() for h in hits)


def test_text_search_respects_embedding_model(seeded_db):
    assert text_search(seeded_db, "supply disruption", k=5, embedding_model="other-model") == []


def test_section_hint_survives_stub_section(seeded_db):
    seven = [h for (h,) in seeded_db.execute(
        "select content_hash from chunks join filings using (accession) join companies using (cik) "
        "where ticker = 'AAPL' and section = '7' order by content_hash")]
    assert len(seven) >= 2
    seeded_db.execute("update chunks set section = '15' where content_hash = any(%s)", (seven[1:],))
    seeded_db.execute("update chunks set text = 'See Item 15.' where content_hash = %s", (seven[0],))
    q = "MDNA results"
    hits = hybrid_search(seeded_db, q, EMB.embed([q])[0], EMB.name, k=5, ticker="AAPL", sections=["7"])
    assert len(hits) == 5 and "15" in {h.section for h in hits} and all(h.ticker == "AAPL" for h in hits)


def test_vector_only_when_text_off(seeded_db):
    q = "supply chain"
    vec = EMB.embed([q])[0]
    hits = hybrid_search(seeded_db, q, vec, EMB.name, k=4, use_text=False)
    from filings.db.queries import vector_search
    expected = vector_search(seeded_db, vec, k=20, embedding_model=EMB.name)[:4]  # same candidate pool (HNSW is approximate)
    assert [h.content_hash for h in hits] == [h.content_hash for h in expected]
