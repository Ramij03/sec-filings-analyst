from pathlib import Path

from filings.ingest.sections import split_items

HTML = Path("tests/fixtures/tenk_sample.html").read_text()


def test_skips_table_of_contents():
    secs = {s.item: s for s in split_items(HTML)}
    assert {"1", "1A", "7", "7A"} <= set(secs)
    assert "supply chain disruption" in secs["1A"].text
    assert len(secs["1A"].text) > 500


def test_heading_variants_normalized_and_titled():
    secs = split_items(HTML)
    assert [s.item for s in secs] == ["1", "1A", "7", "7A"]
    assert secs[1].title.lower().startswith("risk factors")


def test_inline_cross_reference_does_not_split_section():
    secs = {s.item: s for s in split_items(HTML)}
    assert "results may vary" in secs["1A"].text
    assert "MDNA sentence number 0" in secs["7"].text


def test_scripts_dropped_tables_kept():
    secs = {s.item: s for s in split_items(HTML)}
    assert "var x" not in " ".join(s.text for s in secs.values())
    assert "$391,035" in secs["7"].text
