from decimal import Decimal

from evals.crosscheck_filing_text import crosscheck, printed_forms
from evals.golden_schema import ExpectedValue


def ev(value, unit="USD", ticker="AAPL"):
    return ExpectedValue(ticker=ticker, metric="revenue", fiscal_year=2024, value=Decimal(value), unit=unit)


def test_printed_forms_follow_statement_style():
    assert printed_forms(ev("416161000000")) == ["416,161", "416,161,000"]
    assert printed_forms(ev("-3708000000")) == ["3,708", "3,708,000"]
    assert printed_forms(ev("6.08", "USD/shares")) == ["6.08"]
    assert printed_forms(ev("-12.33", "USD/shares")) == ["12.33"]  # printed (12.33)
    assert printed_forms(ev("3909500000")) == ["3,909.5", "3,909,500"]  # millions with a decimal, or thousands
    assert printed_forms(ev("382263000")) == ["382,263"]
    assert printed_forms(ev("1234567")) == ["1,234,567"]  # whole dollars


def test_crosscheck_finds_values_printed_in_the_filing(seeded_db):
    seeded_db.execute("update chunks set text = text || ' Total net sales 777,123 and 1,555,444' where content_hash = "
                      "(select content_hash from chunks join filings using (accession) join companies using (cik)"
                      " where ticker = 'AAPL' limit 1)")
    rows = crosscheck(seeded_db, [ev("777123000000"), ev("999000000"), ev("777123000000", ticker="JPM"),
                                  ev("555444000000")])  # 555,444 only inside 1,555,444: not a match
    assert [r["found"] for r in rows] == [True, False, False, False]
