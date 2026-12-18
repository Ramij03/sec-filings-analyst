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


FILLER = " ".join(f"Sentence {i} explains more about the business." for i in range(40))
IXBRL = f"""<html><body>
<div><span>Item 1A.</span><span> Risk Factors</span></div>
<p>Our supply chain is concentrated. <span>Item 7 of this Form 10-K</span> discusses results. {FILLER} Tail of risk section.</p>
<div><span>Item 7.</span><span> Management's Discussion and Analysis</span></div>
<p>Net sales were $<ix:nonfraction name="us-gaap:Revenues">391,035</ix:nonfraction> million. {FILLER}</p>
</body></html>"""


def test_inline_tags_do_not_break_lines_or_fake_headings():
    secs = {s.item: s for s in split_items(IXBRL)}
    assert "Tail of risk section." in secs["1A"].text
    assert "$391,035 million" in secs["7"].text
    assert secs["7"].title.startswith("Management")


def test_combined_items_heading():
    html = f"<html><body><div>ITEMS 1 AND 2. BUSINESS AND PROPERTIES</div><p>{FILLER}</p></body></html>"
    secs = split_items(html)
    assert [s.item for s in secs] == ["1"] and secs[0].title.startswith("BUSINESS")


def test_lowercase_continuation_is_not_a_heading():
    html = f"<html><body><div>Item 1A. Risk Factors</div><p>{FILLER}</p><div>Item 7 of this report has more.</div><p>{FILLER} End.</p></body></html>"
    secs = split_items(html)
    assert [s.item for s in secs] == ["1A"] and secs[0].text.endswith("End.")


def test_repeated_page_headers_merge_into_one_section():
    page = lambda n: f"<p>Risk page {n}. {FILLER}</p>"
    html = ("<html><body><table><tr><td>Item 1A.</td><td>Risk Factors</td></tr><tr><td>Item 7.</td><td>MD&amp;A</td></tr></table>"
            "<div>ITEM 1A. RISK FACTORS</div>" + page(1) + "<div>Item 1A</div>" + page(2) + "<div>Item 1A</div>" + page(3)
            + "<div>ITEM 7. MANAGEMENT'S DISCUSSION</div>" + f"<p>{FILLER}</p>" + "</body></html>")
    secs = {s.item: s for s in split_items(html)}
    assert all(f"Risk page {n}." in secs["1A"].text for n in (1, 2, 3))
    assert secs["1A"].title.startswith("RISK FACTORS")


def test_filing_without_item_headings_keeps_its_text():
    # GE and Morgan Stanley print no "Item 7" headings; Intel has only an index of Items on the last page
    hidden = "<div style='display:none'><ix:header><ix:hidden>us-gaap:RevenuesMember</ix:hidden></ix:header></div>"
    body = hidden + "<p>Our revenue grew because demand for chips rose.</p>" * 20
    assert "us-gaap" not in split_items(body)[0].text  # XBRL metadata is not prose
    assert [(s.item, "demand for chips" in s.text) for s in split_items(body)] == [("", True)]
    with_index = split_items(body + "<p>Item 7. Management's Discussion</p><p>Pages 20-40</p>")
    assert [s.item for s in with_index] == ["", "7"] and "demand for chips" in with_index[0].text
    assert "" not in {s.item for s in split_items(HTML)}  # a normal filing's cover page is still skipped


def test_table_rows_stay_on_one_line():
    html = """<p>Item 7. Management's Discussion</p><p>Net sales by region:</p>
      <table><tr><td></td><td>2026</td><td>Change</td><td>2025</td></tr>
      <tr><td><div>Japan</div></td><td>$</td><td>30,908</td><td></td><td>8</td><td>%</td><td>$</td><td>(28,703</td><td>)</td></tr></table>
      <table><tr><td>•</td><td>Demand for phones may fall.</td></tr></table>
      <table><tr><td>Long prose in a layout table. """ + "word " * 80 + """</td><td>Right column</td></tr></table>"""
    text = split_items(html)[0].text
    assert "Net sales by region:\n2026 | Change | 2025\nJapan | $30,908 | 8% | $(28,703)" in text
    assert "• Demand for phones may fall." in text
    assert "word\nRight column" in text  # prose laid out in columns is not a data row


def test_item_heading_laid_out_as_a_table_is_still_a_heading():
    html = "<table><tr><td>Item 7.</td><td>Management's Discussion</td></tr></table><p>Sales grew.</p>"
    assert [(s.item, s.title, s.text) for s in split_items(html)] == [("7", "Management's Discussion", "Sales grew.")]
