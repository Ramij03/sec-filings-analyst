import copy
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from filings.ingest.edgar_client import FilingRef
from filings.ingest.xbrl import extract_annual_facts, fiscal_year_map

CIK = "0000320193"
A23, A24 = "0000320193-23-000106", "0000320193-24-000123"
FILINGS = [
    FilingRef(A24, CIK, "10-K", date(2024, 11, 1), date(2024, 9, 28), "u1"),
    FilingRef(A23, CIK, "10-K", date(2023, 11, 3), date(2023, 9, 30), "u2"),
]


@pytest.fixture
def sample():
    facts = json.loads(Path("tests/fixtures/companyfacts_sample.json").read_text())
    return SimpleNamespace(facts=facts, filings=FILINGS, latest_accession=A24)


@pytest.fixture
def sample_second_tag(sample):
    facts = copy.deepcopy(sample.facts)
    gaap = facts["facts"]["us-gaap"]
    gaap["Revenues"] = gaap.pop("RevenueFromContractWithCustomerExcludingAssessedTax")
    return SimpleNamespace(facts=facts, filings=FILINGS)


def _extract(s, cik=CIK):
    return extract_annual_facts(s.facts, cik, fiscal_year_map(s.facts, s.filings))


def test_fiscal_year_from_period_end_not_filing_fy(sample):
    fy = fiscal_year_map(sample.facts, sample.filings)
    assert fy[date(2024, 9, 28)] == 2024 and fy[date(2023, 9, 30)] == 2023
    facts, _ = _extract(sample)
    rev = {f.fiscal_year: f.value for f in facts if f.metric == "revenue"}
    assert rev == {2023: Decimal("383285000000"), 2024: Decimal("391035000000")}


def test_latest_filed_value_wins_on_restatement(sample):
    facts, _ = _extract(sample)
    ni_2023 = next(f for f in facts if f.metric == "net_income" and f.fiscal_year == 2023)
    assert ni_2023.value == Decimal("97000000000")
    assert ni_2023.accession == sample.latest_accession


def test_quarter_length_durations_excluded(sample):
    facts, _ = _extract(sample)
    assert all(f.value != Decimal("1111") for f in facts)
    assert all(f.fiscal_period == "FY" for f in facts)


def test_instant_facts_and_per_share_units(sample):
    facts, _ = _extract(sample)
    assets = {f.fiscal_year: f.value for f in facts if f.metric == "total_assets"}
    assert assets == {2023: Decimal("352583000000"), 2024: Decimal("364980000000")}
    eps = next(f for f in facts if f.metric == "eps_diluted" and f.fiscal_year == 2024)
    assert eps.value == Decimal("6.08") and eps.unit == "USD/shares"


def test_falls_back_to_next_tag_in_priority(sample_second_tag):
    facts, _ = _extract(sample_second_tag, "0000000001")
    assert {f.xbrl_tag for f in facts if f.metric == "revenue"} == {"Revenues"}


def test_missing_metric_reported_not_raised(sample):
    _, missing = _extract(sample)
    assert "gross_profit" in missing and "revenue" not in missing


def test_tag_chosen_per_year_and_year_gaps_reported(sample):
    facts = copy.deepcopy(sample.facts)
    gaap = facts["facts"]["us-gaap"]
    rev = gaap["RevenueFromContractWithCustomerExcludingAssessedTax"]["units"]["USD"]
    gaap["Revenues"] = {"units": {"USD": [e for e in rev if e["end"] == "2023-09-30"]}}
    gaap["RevenueFromContractWithCustomerExcludingAssessedTax"]["units"]["USD"] = \
        [e for e in rev if e["end"] != "2023-09-30"]
    gaap["NetIncomeLoss"]["units"]["USD"] = [e for e in gaap["NetIncomeLoss"]["units"]["USD"] if e["end"] != "2023-09-30"]
    got, missing = extract_annual_facts(facts, CIK, fiscal_year_map(facts, FILINGS))
    tags = {f.fiscal_year: f.xbrl_tag for f in got if f.metric == "revenue"}
    assert tags == {2023: "Revenues", 2024: "RevenueFromContractWithCustomerExcludingAssessedTax"}
    assert "net_income FY2023" in missing and "net_income" not in missing


def test_total_revenues_win_over_contract_revenue(sample):
    # Walmart: net sales (contract revenue) 706,413 + membership income = total revenues 713,163
    facts = copy.deepcopy(sample.facts)
    gaap = facts["facts"]["us-gaap"]
    gaap["Revenues"] = copy.deepcopy(gaap["RevenueFromContractWithCustomerExcludingAssessedTax"])
    for p in gaap["Revenues"]["units"]["USD"]:
        p["val"] += 1_000
    rev = [f for f in _extract(SimpleNamespace(facts=facts, filings=FILINGS))[0] if f.metric == "revenue"]
    assert rev and {f.xbrl_tag for f in rev} == {"Revenues"}


def test_one_tag_covering_most_years_beats_a_higher_priority_partial_tag(sample):
    # "Revenues" (higher priority) has only FY2023; contract revenue has both years: use contract revenue for both,
    # so a year-over-year change never compares two different definitions
    facts = copy.deepcopy(sample.facts)
    gaap = facts["facts"]["us-gaap"]
    rev = gaap["RevenueFromContractWithCustomerExcludingAssessedTax"]["units"]["USD"]
    gaap["Revenues"] = {"units": {"USD": [{**e, "val": e["val"] + 1} for e in rev if e["end"] == "2023-09-30"]}}
    got, _ = extract_annual_facts(facts, CIK, fiscal_year_map(facts, FILINGS))
    assert {f.xbrl_tag for f in got if f.metric == "revenue"} == {"RevenueFromContractWithCustomerExcludingAssessedTax"}
