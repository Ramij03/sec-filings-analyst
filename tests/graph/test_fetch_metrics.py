from dataclasses import replace
from datetime import date
from decimal import Decimal

from filings.db.queries import FactRow
from filings.graph.nodes.fetch_metrics import cite, derive, fetch_metrics
from filings.graph.state import QueryPlan


def row(metric, year, value):
    return FactRow("ACME", "Acme Corp", metric, year, Decimal(value), "USD", date(year, 12, 31),
                   f"0000000001-{year % 100}-000001", "us-gaap:X", "https://sec.example/acme")


def plan(**kw):
    return QueryPlan(**{"tickers": ["ACME"], "fiscal_years": [2023, 2024], "intent": "compare", **kw})


def test_change_and_margin_computed_in_code():
    raw = cite([row("revenue", 2023, "100"), row("revenue", 2024, "110"), row("operating_income", 2024, "20")])
    derived = derive(raw, plan(metrics=["revenue", "operating_margin"]))
    by_snip = {f.snippet: f for f in derived}
    assert [f.id for f in derived] == [f"F{i}" for i in range(4, 4 + len(derived))]
    chg = next(f for f in derived if "revenue change" in f.snippet and f.unit == "USD")
    pct = next(f for f in derived if "revenue change" in f.snippet and f.unit == "%")
    margin = next(f for f in derived if "operating_margin" in f.snippet)
    assert chg.value == Decimal("10") and pct.value == Decimal("10.00") and margin.value == Decimal("18.18")
    assert "computed from F1 and F2" in chg.snippet and "computed from F3 / F2" in margin.snippet
    assert all(f.ref.startswith("computed|") for f in by_snip.values())


def test_raw_snippet_format():
    (f,) = cite([row("revenue", 2024, "391035000000")])
    assert f.id == "F1" and f.snippet == ("ACME revenue FY2024 (period ended 2024-12-31) = 391,035,000,000 USD "
                                          "[us-gaap:X, 10-K 0000000001-24-000001]")
    assert f.ref == "ACME|revenue|2024"


def test_fetches_facts_with_citable_snippets(seeded_db):
    years = [y for (y,) in seeded_db.execute("select distinct fiscal_year from facts order by 1")]
    b = fetch_metrics(QueryPlan(tickers=["AAPL"], fiscal_years=years, intent="metric", metrics=["revenue"]), seeded_db)
    raw = [f for f in b.facts if not f.ref.startswith("computed|")]
    assert raw and [f.id for f in b.facts] == [f"F{i}" for i in range(1, len(b.facts) + 1)]
    for f in raw:
        assert "AAPL" in f.snippet and f"FY{f.fiscal_year}" in f.snippet and f"{f.value:,}" in f.snippet
        assert "(period ended 20" in f.snippet and f.filing_url


def test_missing_metric_listed_not_invented(seeded_db):
    b = fetch_metrics(QueryPlan(tickers=["JPM"], fiscal_years=[2024], intent="metric",
                                metrics=["gross_profit", "gross_margin"]), seeded_db)
    assert ("JPM", "gross_profit", 2024) in b.missing and ("JPM", "gross_margin", 2024) in b.missing
    assert not any(f.metric in ("gross_profit", "gross_margin") for f in b.facts)


def test_no_change_across_different_xbrl_tags():
    a, b = row("revenue", 2023, "100"), replace(row("revenue", 2024, "110"), xbrl_tag="us-gaap:Revenues")
    notes = []
    derived = derive(cite([a, b]), plan(metrics=["revenue"]), notes)
    assert derived == [] and notes == ["ACME revenue FY2023 and FY2024 are reported under different XBRL tags "
                                       "(us-gaap:X, us-gaap:Revenues): no change computed"]


def test_value_from_a_later_filing_says_so():
    (f,) = cite([replace(row("net_income", 2023, "97000000000"), reported_in_fy=2024)])
    assert f.snippet.endswith("as reported in the FY2024 10-K (may restate the original)")
