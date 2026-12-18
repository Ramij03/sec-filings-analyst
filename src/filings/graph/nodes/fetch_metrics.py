"""fetch_metrics: exact figures from the facts table; changes and margins computed here, never by the LLM."""
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

import psycopg

from filings.db.queries import FactRow, get_facts
from filings.graph.state import DERIVED, QueryPlan

TWO_DP = Decimal("0.01")


@dataclass(frozen=True)
class CitedFact:
    id: str                  # "F1": the marker the answer cites
    ticker: str
    metric: str
    fiscal_year: int | None
    value: Decimal
    unit: str
    snippet: str             # what the generator and the judge read
    filing_url: str
    ref: str                 # "{ticker}|{metric}|{year}" or "computed|..."
    tag: str = ""            # XBRL tag of a reported value; empty for computed ones

    def row(self) -> dict:
        """What the page's tables and charts read."""
        return {"id": self.id, "ticker": self.ticker, "metric": self.metric, "fiscal_year": self.fiscal_year,
                "value": str(self.value), "unit": self.unit, "snippet": self.snippet}


@dataclass(frozen=True)
class FactBundle:
    facts: list[CitedFact]
    missing: list[tuple[str, str, int]]   # requested (ticker, metric, year) with no value
    notes: list[str] = field(default_factory=list)  # what could not be computed, and why


def _pct(x: Decimal) -> Decimal:
    return (x * 100).quantize(TWO_DP, rounding=ROUND_HALF_UP)


def _later_filing(r: FactRow) -> str:
    if r.reported_in_fy and r.reported_in_fy != r.fiscal_year:
        return f", as reported in the FY{r.reported_in_fy} 10-K (may restate the original)"
    return ""


def cite(rows: list[FactRow]) -> list[CitedFact]:
    return [CitedFact(f"F{i}", r.ticker, r.metric, r.fiscal_year, r.value, r.unit,
                      f"{r.ticker} {r.metric} FY{r.fiscal_year} (period ended {r.period_end.isoformat()}) = "
                      f"{r.value:,} {r.unit} [{r.xbrl_tag}, 10-K {r.accession}]{_later_filing(r)}",
                      r.filing_url, f"{r.ticker}|{r.metric}|{r.fiscal_year}", r.xbrl_tag)
            for i, r in enumerate(rows, 1)]


def derive(facts: list[CitedFact], plan: QueryPlan, notes: list[str] | None = None) -> list[CitedFact]:
    """Margins for requested ratio metrics, then changes between planned years; ids continue after `facts`.
    No change across two XBRL tags (different definitions): `notes` says why instead."""
    by_key = {(f.ticker, f.metric, f.fiscal_year): f for f in facts}
    out: list[CitedFact] = []

    def add(ticker, metric, year, value, unit, text, url, ref):
        out.append(CitedFact(f"F{len(facts) + len(out) + 1}", ticker, metric, year, value, unit, text, url,
                             f"computed|{ref}"))
        by_key[(ticker, metric, year)] = out[-1]

    years = sorted(plan.fiscal_years)
    for t in plan.tickers:
        for m in plan.metrics:
            if m not in DERIVED:
                continue
            num, den = DERIVED[m]
            for y in years:
                a, b = by_key.get((t, num, y)), by_key.get((t, den, y))
                if a and b and b.value:
                    v = _pct(a.value / b.value)
                    add(t, m, y, v, "%", f"{t} {m} FY{y} = {v}%, computed from {a.id} / {b.id}", b.filing_url,
                        f"{t}|{m}|{y}")
    pairs = list(zip(years, years[1:]))
    if len(years) > 2:
        pairs.append((years[0], years[-1]))
    for t in plan.tickers:
        for m in plan.metrics:
            for y0, y1 in pairs:
                a, b = by_key.get((t, m, y0)), by_key.get((t, m, y1))
                if not (a and b):
                    continue
                if a.tag and b.tag and a.tag != b.tag:
                    if notes is not None:
                        notes.append(f"{t} {m} FY{y0} and FY{y1} are reported under different XBRL tags "
                                     f"({a.tag}, {b.tag}): no change computed")
                    continue
                label, src = f"{t} {m} change FY{y0}→FY{y1}", f"computed from {a.id} and {b.id}"
                if a.unit == "%":  # change of a ratio is in percentage points
                    d = b.value - a.value
                    add(t, f"{m}_change", y1, d, "pp", f"{label} = {d:+} percentage points, {src}", b.filing_url,
                        f"{t}|{m}|{y0}-{y1}|pp")
                    continue
                d = b.value - a.value
                add(t, f"{m}_change", y1, d, a.unit, f"{label} = {d:+,} {a.unit}, {src}", b.filing_url,
                    f"{t}|{m}|{y0}-{y1}|abs")
                if a.value:
                    p = _pct(d / abs(a.value))
                    add(t, f"{m}_change_pct", y1, p, "%", f"{label} = {p:+}%, {src}", b.filing_url,
                        f"{t}|{m}|{y0}-{y1}|pct")
    return out


def fetch_metrics(plan: QueryPlan, conn: psycopg.Connection) -> FactBundle:
    base = list(dict.fromkeys(c for m in plan.metrics for c in (DERIVED.get(m) or (m,))))
    raw, notes = cite(get_facts(conn, plan.tickers, plan.fiscal_years, base)), []
    facts = raw + derive(raw, plan, notes)
    have = {(f.ticker, f.metric, f.fiscal_year) for f in facts}
    missing = [(t, m, y) for t in plan.tickers for m in plan.metrics for y in plan.fiscal_years if (t, m, y) not in have]
    return FactBundle(facts, missing, notes)
