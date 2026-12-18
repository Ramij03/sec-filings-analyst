"""Turn SEC companyfacts JSON into one annual value per canonical metric and fiscal year."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from filings.ingest.edgar_client import FilingRef

# canonical metric -> (unit, us-gaap tags in priority order). First tag with any qualifying value wins.
METRICS: dict[str, tuple[str, list[str]]] = {
    "revenue": ("USD", ["Revenues",  # total line; contract revenue can exclude e.g. Walmart's membership income
                        "RevenueFromContractWithCustomerExcludingAssessedTax",
                        "SalesRevenueNet", "RevenuesNetOfInterestExpense"]),
    "cost_of_revenue": ("USD", ["CostOfRevenue", "CostOfGoodsAndServicesSold"]),
    "gross_profit": ("USD", ["GrossProfit"]),
    "operating_income": ("USD", ["OperatingIncomeLoss"]),
    "net_income": ("USD", ["NetIncomeLoss"]),
    "eps_diluted": ("USD/shares", ["EarningsPerShareDiluted"]),
    "r_and_d": ("USD", ["ResearchAndDevelopmentExpense"]),
    "sga": ("USD", ["SellingGeneralAndAdministrativeExpense"]),
    "total_assets": ("USD", ["Assets"]),
    "total_liabilities": ("USD", ["Liabilities"]),
    "stockholders_equity": ("USD", ["StockholdersEquity"]),
    "cash": ("USD", ["CashAndCashEquivalentsAtCarryingValue"]),
    "long_term_debt": ("USD", ["LongTermDebtNoncurrent", "LongTermDebt"]),
    "operating_cash_flow": ("USD", ["NetCashProvidedByUsedInOperatingActivities"]),
    "capex": ("USD", ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]),
}
ANNUAL_DAYS = range(350, 381)  # covers 52/53-week fiscal years


@dataclass(frozen=True)
class Fact:
    cik: str
    metric: str
    xbrl_tag: str
    value: Decimal
    unit: str
    fiscal_year: int
    fiscal_period: str
    period_end: date
    accession: str


def fiscal_year_map(company_facts: dict, filings: list[FilingRef]) -> dict[date, int]:
    """Map each 10-K's period end to its fiscal year.

    In companyfacts, `fy` belongs to the filing that reported a value (the FY2024 10-K reports
    FY2023 revenue with fy=2024), so a value's year must come from its period end instead.
    """
    fy_by_accn: dict[str, int] = {}
    for tag in companyfacts_tags(company_facts).values():
        for entries in tag.get("units", {}).values():
            for e in entries:
                if e.get("fy"):
                    fy_by_accn.setdefault(e["accn"], e["fy"])
    return {f.period_end: fy_by_accn[f.accession] for f in filings if f.accession in fy_by_accn}


def companyfacts_tags(company_facts: dict) -> dict:
    return company_facts.get("facts", {}).get("us-gaap", {})


def _qualifies(e: dict, fy_map: dict[date, int]) -> bool:
    if e.get("form") != "10-K" or date.fromisoformat(e["end"]) not in fy_map:
        return False
    if "start" in e:  # duration fact: must span a full fiscal year
        days = (date.fromisoformat(e["end"]) - date.fromisoformat(e["start"])).days
        return days in ANNUAL_DAYS
    return True  # instant (balance sheet) fact


def extract_annual_facts(company_facts: dict, cik: str, fy_map: dict[date, int]) -> tuple[list[Fact], list[str]]:
    """Return (facts, gaps). One tag per metric where possible: the tag covering the most years wins (ties: priority
    order), so changes compare like with like; a year it lacks is filled from the next tag that has it (fetch_metrics
    then refuses to compute a change across the two tags).

    Gaps: "metric" when no year has a value, "metric FY2023" when only that year is missing.
    Restatements: the latest filed value wins.
    """
    tags = companyfacts_tags(company_facts)
    facts, gaps = [], []
    for metric, (unit, candidates) in METRICS.items():
        by_tag: dict[str, dict[date, dict]] = {}
        for tag in candidates:
            for e in tags.get(tag, {}).get("units", {}).get(unit, []):
                if not _qualifies(e, fy_map):
                    continue
                end, seen = date.fromisoformat(e["end"]), by_tag.setdefault(tag, {})
                if end not in seen or e["filed"] > seen[end]["filed"]:
                    seen[end] = e
        found: dict[date, tuple[str, dict]] = {}
        for tag in sorted(by_tag, key=lambda t: (-len(by_tag[t]), candidates.index(t))):
            for end, e in by_tag[tag].items():
                found.setdefault(end, (tag, e))
        if not found:
            gaps.append(metric)
            continue
        gaps += [f"{metric} FY{fy}" for end, fy in sorted(fy_map.items(), key=lambda kv: kv[1]) if end not in found]
        for end, (tag, e) in found.items():
            facts.append(Fact(cik, metric, tag, Decimal(str(e["val"])), unit, fy_map[end], "FY", end, e["accn"]))
    return facts, gaps
