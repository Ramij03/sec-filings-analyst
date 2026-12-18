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


def _table(rows):
    return "Net sales by region (in millions):\nRegion | 2026 | 2025\n" + "\n".join(
        f"Region {i} | {i},908 | {i},703" for i in range(rows))


def test_a_table_that_fits_is_never_cut():
    text = "\n".join("Prose sentence about the business. " * 6 for _ in range(11)) + "\n" + _table(20) + "\nSales grew."
    with_rows = [c.text for c in chunk_sections([Section("7", "MD&A", text)], "A-1") if "Region 3 |" in c.text]
    assert with_rows and all(_table(20) in t for t in with_rows)


def test_every_piece_of_a_long_table_keeps_its_column_headings():
    chunks = chunk_sections([Section("7", "MD&A", "Intro.\n" + _table(200))], "A-1")
    pieces = [c for c in chunks if " | " in c.text]
    assert len(pieces) > 2 and all("Region | 2026 | 2025" in c.text and c.token_count <= 700 for c in pieces)
    assert all(any(f"Region {i} | {i},908 | {i},703" in c.text for c in pieces) for i in range(200))


def test_prose_around_a_table_fills_chunks_and_overlaps():
    para = [f"Paragraph {i} explains the business in some detail. " + "More words follow here. " * 8 for i in range(40)]
    text = "\n".join(para[:20]) + "\n" + _table(5) + "\n" + "\n".join(para[20:])
    chunks = chunk_sections([Section("7", "MD&A", text)], "A-1")
    assert all(c.token_count > 500 for c in chunks[:-1])  # a table does not force a cut
    assert all(a.text.split("\n")[-1] == b.text.split("\n")[0] for a, b in zip(chunks, chunks[1:]))  # one paragraph shared
