from filings.db.queries import text_search, text_search_targets, vector_search_targets
from filings.retrieval.hybrid import rrf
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


def test_vector_search_targets_is_exact_per_company_year(seeded_db):
    q = EMB.embed(["supply chain"])[0]
    hits = vector_search_targets(seeded_db, q, 3, ["AAPL", "JPM"], [2023, 2024], EMB.name)
    groups = {(h.ticker, h.fiscal_year) for h in hits}
    assert groups == {("AAPL", 2023), ("AAPL", 2024), ("JPM", 2023), ("JPM", 2024)} and len(hits) == 12
    for t, y in groups:  # the true nearest 3 of each filing, not an approximation
        exact = [r[0] for r in seeded_db.execute(
            "select ch.content_hash from chunks ch join filings f using (accession) join companies co using (cik)"
            " where co.ticker = %s and f.fiscal_year = %s order by ch.embedding <=> %s, ch.content_hash limit 3",
            (t, y, __import__("pgvector").Vector(q)))]
        assert [h.content_hash for h in hits if (h.ticker, h.fiscal_year) == (t, y)] == exact


def test_text_search_targets_keeps_each_company_year(seeded_db):
    hits = text_search_targets(seeded_db, "supply disruption", 2, ["AAPL", "JPM"], [2024], EMB.name)
    assert {h.ticker for h in hits} == {"AAPL", "JPM"} and all(h.fiscal_year == 2024 for h in hits)
    assert text_search_targets(seeded_db, "supply", 2, ["AAPL"], [2024], "other-model") == []


def test_keyword_search_ranks_a_rare_word_above_a_repeated_common_one(seeded_db):
    acc = seeded_db.execute("select accession from filings f join companies using (cik)"
                            " where ticker = 'AAPL' and fiscal_year = 2024").fetchone()[0]
    texts = ["revenue " * 6 + "grew", "a tariff lowered revenue", *(f"revenue in region {i}" for i in range(8))]
    seeded_db.execute("delete from chunks where accession = %s", (acc,))
    for i, t in enumerate(texts):
        seeded_db.execute("insert into chunks (accession, section, chunk_index, text, token_count, embedding,"
                          " content_hash, embedding_model) values (%s, '7', %s, %s, %s, %s, %s, %s)",
                          (acc, i, t, len(t.split()), str(EMB.embed([t])[0]), f"bm25-{i}", EMB.name))
    hits = text_search_targets(seeded_db, "tariff revenue", 3, ["AAPL"], [2024], EMB.name)
    assert hits[0].text == "a tariff lowered revenue"
