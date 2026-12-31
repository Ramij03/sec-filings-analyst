"""Turn SEC companyfacts JSON into one annual value per canonical metric and fiscal year."""
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from html import unescape

from filings.ingest.edgar_client import FilingRef

# canonical metric -> (unit, us-gaap tags in priority order). First tag with any qualifying value wins.
METRICS: dict[str, tuple[str, list[str]]] = {
    "revenue": ("USD", ["Revenues",  # total line; contract revenue can exclude e.g. Walmart's membership income
                        "RevenuesNetOfInterestExpense", "RegulatedAndUnregulatedOperatingRevenue",  # totals too
                        "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                        "RevenueFromContractWithCustomerIncludingAssessedTax"]),
    "cost_of_revenue": ("USD", ["CostOfRevenue", "CostOfGoodsAndServicesSold"]),
    "gross_profit": ("USD", ["GrossProfit"]),
    "operating_income": ("USD", ["OperatingIncomeLoss"]),
    "net_income": ("USD", ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]),
    "eps_diluted": ("USD/shares", ["EarningsPerShareDiluted"]),
    "r_and_d": ("USD", ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
                        "ResearchAndDevelopmentExpenseSoftwareExcludingAcquiredInProcessCost"]),
    "sga": ("USD", ["SellingGeneralAndAdministrativeExpense"]),
    "total_assets": ("USD", ["Assets"]),
    "total_liabilities": ("USD", ["Liabilities"]),
    "stockholders_equity": ("USD", ["StockholdersEquity",
                                    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]),
    "cash": ("USD", ["CashAndCashEquivalentsAtCarryingValue"]),
    "long_term_debt": ("USD", ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"]),
    "operating_cash_flow": ("USD", ["NetCashProvidedByUsedInOperatingActivities",
                                    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]),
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


def align_fiscal_years(fy_map: dict[date, int], texts: dict[date, str]) -> dict[date, int]:
    """One naming rule for all of a company's years. Filers sometimes mislabel `fy` (Salesforce marks both January 2025
    and January 2026 as 2025), so when the labels disagree with each other the filings' own "fiscal 2026" wording picks
    between naming a year by its end year and by the year before. Consistent labels are trusted;
    a lone label has nothing to agree with, so the wording decides there too."""
    def base(end: date) -> int:
        return (end - timedelta(days=7)).year  # 52/53-week years may end in the first days of January

    offsets = {base(end) - fy for end, fy in fy_map.items()}
    if not offsets:
        return {}
    votes = [sum(len(re.findall(rf"fiscal\s+(?:year\s+)?{base(end) - back}\b", unescape(texts.get(end, "")),
                                re.IGNORECASE)) for end in fy_map) for back in (0, 1)]
    if len(offsets) == 1 and (len(fy_map) > 1 or not any(votes)):
        back = offsets.pop()
    else:
        # every filing also discusses the prior year, so the end year needs only half its mentions (CrowdStrike 107:108,
        # Home Depot, which names years by their start, 24:632)
        back = int(votes[0] < votes[1] / 2)
    return {end: base(end) - back for end in fy_map.keys() | texts.keys()}  # also a filing the SEC gave no label


# Other definitions (minority owners' share, after preferred dividends, sales taxes, finance leases): where they differ from a usual
# tag, they only fill its gaps.
LAST_RESORT = {"ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
               "RevenueFromContractWithCustomerIncludingAssessedTax",
               "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
               "ResearchAndDevelopmentExpenseSoftwareExcludingAcquiredInProcessCost",
               "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
               "LongTermDebtAndCapitalLeaseObligations"}


def companyfacts_tags(company_facts: dict) -> dict:
    return company_facts.get("facts", {}).get("us-gaap", {})


def _qualifies(e: dict, fy_map: dict[date, int]) -> bool:
    if e.get("form") != "10-K" or date.fromisoformat(e["end"]) not in fy_map:
        return False
    if "start" in e:  # duration fact: must span a full fiscal year
        days = (date.fromisoformat(e["end"]) - date.fromisoformat(e["start"])).days
        return days in ANNUAL_DAYS
    return True  # instant (balance sheet) fact


def _rounds(later: float, exact: float) -> bool:
    """A later filing can tag "$42.2 billion" from its prose: the exact 42,212 million, rounded, not a restatement."""
    unit = 10**8
    return (later != exact and later % unit == 0 and abs(later - exact) <= unit / 2
            and abs(later - exact) <= abs(exact) * 0.005)


def extract_annual_facts(company_facts: dict, cik: str, fy_map: dict[date, int]) -> tuple[list[Fact], list[str]]:
    """Return (facts, gaps). One tag per metric where possible: the tag covering the most years wins (ties: priority
    order), so changes compare like with like; a year it lacks is filled from the next tag that has it (fetch_metrics
    then refuses to compute a change across the two tags).

    Gaps: "metric" when no year has a value, "metric FY2023" when only that year is missing.
    Restatements: the latest filed value wins, unless it is only the earlier one rounded.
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
                if end not in seen or (e["filed"] > seen[end]["filed"] and not _rounds(e["val"], seen[end]["val"])):
                    seen[end] = e

        def differs(tag: str) -> bool:
            return tag in LAST_RESORT and any(e["val"] != by_tag[usual][end]["val"] for usual in by_tag.keys() - LAST_RESORT
                                              for end, e in by_tag[tag].items() if end in by_tag[usual])

        found: dict[date, tuple[str, dict]] = {}
        for tag in sorted(by_tag, key=lambda t: (differs(t), -len(by_tag[t]), candidates.index(t))):
            for end, e in by_tag[tag].items():
                found.setdefault(end, (tag, e))
        if not found:
            gaps.append(metric)
            continue
        gaps += [f"{metric} FY{fy}" for end, fy in sorted(fy_map.items(), key=lambda kv: kv[1]) if end not in found]
        for end, (tag, e) in found.items():
            facts.append(Fact(cik, metric, tag, Decimal(str(e["val"])), unit, fy_map[end], "FY", end, e["accn"]))
    return facts, gaps
