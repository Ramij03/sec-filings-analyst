import copy
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from filings.ingest.edgar_client import FilingRef
from filings.ingest.xbrl import align_fiscal_years, extract_annual_facts, fiscal_year_map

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
    assert ni_2023.value == Decimal("97200000000")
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


@pytest.mark.parametrize("metric, usual, other", [
    ("revenue", "Revenues", "RevenueFromContractWithCustomerIncludingAssessedTax"),  # CrowdStrike
    ("net_income", "NetIncomeLoss", "ProfitLoss"),
    ("stockholders_equity", "StockholdersEquity",
     "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")])
def test_fallback_tag_only_fills_in(sample, metric, usual, other):
    # e.g. Broadcom and Qualcomm report only the second tag; a company with both keeps the shareholders' figure
    facts = copy.deepcopy(sample.facts)
    gaap = facts["facts"]["us-gaap"]
    rev = gaap["RevenueFromContractWithCustomerExcludingAssessedTax"]
    del gaap["RevenueFromContractWithCustomerExcludingAssessedTax"]
    gaap[usual], gaap[other] = copy.deepcopy(rev), copy.deepcopy(rev)
    tags = lambda: {f.xbrl_tag for f in extract_annual_facts(facts, CIK, fiscal_year_map(facts, FILINGS))[0]  # noqa: E731
                    if f.metric == metric}
    assert tags() == {usual}
    del gaap[usual]
    assert tags() == {other}


def test_inconsistent_sec_year_labels_follow_the_filings_own_wording():
    jan = [date(2024, 1, 31), date(2025, 1, 31), date(2026, 1, 31)]
    texts = {d: f"In fiscal {d.year} revenue grew. Fiscal {d.year} margins rose from fiscal {d.year - 1}." for d in jan}
    named = dict(zip(jan, [2024, 2025, 2026]))
    assert align_fiscal_years(dict(zip(jan, [2024, 2025, 2025])), texts) == named  # Salesforce: two years labelled 2025
    even = {d: f"Fiscal&#160;{d.year} rose. " * 32 + f"Fiscal {d.year - 1} fell. " * 37 for d in jan}
    assert align_fiscal_years(dict(zip(jan, [2023, 2024, 2026])), even) == named  # CrowdStrike compares years evenly
    prior = {d: f"In fiscal {d.year - 1} revenue grew." for d in jan}  # a retailer naming years by their start
    assert align_fiscal_years(dict(zip(jan, [2023, 2024, 2026])), prior) == dict(zip(jan, [2023, 2024, 2025]))


def test_consistent_year_labels_are_kept():
    home_depot = {date(2025, 2, 2): 2024, date(2026, 2, 1): 2025}
    assert align_fiscal_years(home_depot, {d: "fiscal 2030" for d in home_depot}) == home_depot
    week_53 = {date(2023, 1, 1): 2022, date(2023, 12, 31): 2023}  # Johnson & Johnson: year end drifts over New Year
    assert align_fiscal_years(week_53, {d: "" for d in week_53}) == week_53


def test_a_single_filing_is_named_by_its_own_wording():
    end = date(2026, 1, 31)
    assert align_fiscal_years({end: 2025}, {end: "Fiscal 2026 revenue grew."}) == {end: 2026}
    assert align_fiscal_years({end: 2025}, {end: "Fiscal 2025 revenue grew."}) == {end: 2025}
    assert align_fiscal_years({end: 2025}, {end: "Revenue grew."}) == {end: 2025}  # the text never says: keep the label


@pytest.mark.parametrize("minority, tag_2024", [(1, "NetIncomeLoss"),  # figures differ: keep the shareholders' one
                                                (0, "ProfitLoss")])    # same figure (Broadcom): one tag, comparable years
def test_profit_including_minority_interests_never_replaces_the_shareholders_figure(sample, minority, tag_2024):
    facts = copy.deepcopy(sample.facts)
    gaap = facts["facts"]["us-gaap"]
    usd = gaap["NetIncomeLoss"]["units"]["USD"]
    gaap["ProfitLoss"] = {"units": {"USD": [{**e, "val": e["val"] + minority} for e in usd]}}  # every year
    gaap["NetIncomeLoss"]["units"]["USD"] = [e for e in usd if e["end"] != "2023-09-30"]
    got, _ = extract_annual_facts(facts, CIK, fiscal_year_map(facts, FILINGS))
    assert {f.fiscal_year: f.xbrl_tag for f in got if f.metric == "net_income"} == {2023: "ProfitLoss", 2024: tag_2024}


@pytest.mark.parametrize("total, partial", [
    ("RevenuesNetOfInterestExpense", "RevenueFromContractWithCustomerExcludingAssessedTax"),             # American Express
    ("RegulatedAndUnregulatedOperatingRevenue", "RevenueFromContractWithCustomerIncludingAssessedTax")])  # NextEra
def test_total_revenue_beats_the_contract_part_of_it(sample, total, partial):
    facts = copy.deepcopy(sample.facts)
    gaap = facts["facts"]["us-gaap"]
    usd = gaap.pop("RevenueFromContractWithCustomerExcludingAssessedTax")["units"]["USD"]
    gaap[partial] = {"units": {"USD": usd}}
    gaap[total] = {"units": {"USD": [{**e, "val": e["val"] * 2} for e in usd]}}
    got, _ = extract_annual_facts(facts, CIK, fiscal_year_map(facts, FILINGS))
    assert {f.xbrl_tag for f in got if f.metric == "revenue"} == {total}


def test_a_filing_without_an_sec_label_follows_the_company_s_other_years():  # S&P Global's 2024 10-K
    ends = {date(y, 12, 31): "" for y in (2023, 2024, 2025)}
    assert align_fiscal_years({date(2023, 12, 31): 2023, date(2025, 12, 31): 2025}, ends)[date(2024, 12, 31)] == 2024
    retailer = {date(2025, 2, 1): "", date(2026, 1, 31): ""}
    assert align_fiscal_years({date(2026, 1, 31): 2025}, {**retailer, date(2026, 1, 31): "fiscal 2025"}) == {
        date(2025, 2, 1): 2024, date(2026, 1, 31): 2025}
    assert align_fiscal_years({}, ends) == {}  # nothing to go by


@pytest.mark.parametrize("metric, tag", [
    ("r_and_d", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"),  # Vertex, Western Digital
    ("r_and_d", "ResearchAndDevelopmentExpenseSoftwareExcludingAcquiredInProcessCost"),  # Cadence, Take-Two
    ("operating_cash_flow", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),  # GE HealthCare
    ("long_term_debt", "LongTermDebtAndCapitalLeaseObligations"),  # Kimberly-Clark, Mondelez, CSX
])
def test_wider_or_narrower_tag_only_fills_gaps(sample, metric, tag):
    def entry(end, val, accn):
        start = {} if metric == "long_term_debt" else {"start": str(int(end[:4]) - 1) + "-10-01"}
        return {**start, "end": end, "val": val, "accn": accn, "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"}

    usual = {"r_and_d": "ResearchAndDevelopmentExpense", "long_term_debt": "LongTermDebtNoncurrent",
             "operating_cash_flow": "NetCashProvidedByUsedInOperatingActivities"}[metric]
    gaap = sample.facts["facts"]["us-gaap"]
    for t in ("ResearchAndDevelopmentExpense", "LongTermDebtNoncurrent", "LongTermDebt",
              "NetCashProvidedByUsedInOperatingActivities"):
        gaap.pop(t, None)
    both = [entry("2023-09-30", 5, A24), entry("2024-09-28", 7, A24)]
    gaap[tag] = {"units": {"USD": both}}

    def values():
        return {f.fiscal_year: (f.xbrl_tag, int(f.value)) for f in _extract(sample)[0] if f.metric == metric}

    assert values() == {2023: (tag, 5), 2024: (tag, 7)}
    gaap[usual] = {"units": {"USD": [entry("2024-09-28", 9, A24)]}}  # a different definition: the usual tag wins
    assert values() == {2023: (tag, 5), 2024: (usual, 9)}


@pytest.mark.parametrize("later, kept", [
    (365_000_000_000, 364_980_000_000),  # "$365 billion" in a later filing's text is the same figure, rounded (CSX)
    (364_000_000_000, 364_000_000_000),  # not a rounding of it: a restatement
    (364_985_000_000, 364_985_000_000)])
def test_a_later_rounded_mention_does_not_replace_the_exact_figure(sample, later, kept):
    usd = sample.facts["facts"]["us-gaap"]["Assets"]["units"]["USD"]
    exact = next(e for e in usd if e["end"] == "2024-09-28")
    usd.append({**exact, "val": later, "filed": "2025-10-31", "accn": "0000320193-25-000079"})
    assert next(f.value for f in _extract(sample)[0] if f.metric == "total_assets" and f.fiscal_year == 2024) == kept
