from filings.ingest.chunking import chunk_sections
from filings.ingest.sections import Section


def test_chunks_stay_inside_sections_and_are_bounded():
    secs = [Section("1A", "Risk Factors", "word " * 3000), Section("7", "MD&A", "other " * 50)]
    chunks = chunk_sections(secs, accession="0000320193-24-000123")
    assert {c.section for c in chunks} == {"1A", "7"}
    assert all(c.token_count <= 700 for c in chunks)
    assert not any("word" in c.text and "other" in c.text for c in chunks)
    assert [c.index for c in chunks if c.section == "1A"] == list(range(len([c for c in chunks if c.section == "1A"])))


def test_content_hash_stable_and_scoped_to_accession():
    s = [Section("7", "MD&A", "same text")]
    a = chunk_sections(s, "A-1")[0].content_hash
    assert a == chunk_sections(s, "A-1")[0].content_hash
    assert a != chunk_sections(s, "A-2")[0].content_hash
