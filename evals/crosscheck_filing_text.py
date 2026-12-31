"""Filing-text cross-check: is each golden XBRL value also printed in the company's 10-K text?

Golden numeric values come from the same XBRL facts the system reads, so the evals cannot catch ingest picking the
wrong figure. This looks for each value as the statements print it (USD in millions or thousands with separators,
e.g. 416,161 or 3,909.5; per-share as written, e.g. 6.08) in the company's ingested 10-K chunks. Not a human review: a value can be missing
from text (rounded differently, or in a part of the filing that is not chunked), so read "not found" as "check by
hand". No model calls: python -m evals.crosscheck_filing_text
"""
import re
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import psycopg

from evals.golden_schema import ExpectedValue, load_golden


def printed_forms(ev: ExpectedValue) -> list[str]:
    """Without the sign: a loss is printed in parentheses, which the search allows around any number."""
    v = abs(ev.value)
    if ev.unit == "USD/shares":
        return [f"{v:.2f}"]
    if v % 1000:
        return [f"{v:,.0f}"]
    millions = [f"{v / 10**6:,.0f}"] if v % 10**6 == 0 else [f"{v / 10**6:,.1f}"] if v % 10**5 == 0 else []
    return millions + [f"{v / 1000:,.0f}"]


def crosscheck(conn: psycopg.Connection, values: list[ExpectedValue]) -> list[dict]:
    rows = []
    for ev in values:
        forms = printed_forms(ev)
        found = bool(forms) and conn.execute(
            """select exists(select 1 from chunks ch join filings f using (accession) join companies co using (cik)
               where co.ticker = %s and ch.text ~ %s)""",
            (ev.ticker, "(^|[^0-9,.])(" + "|".join(re.escape(x) for x in forms) + ")([^0-9,]|[.][^0-9]|$)")
        ).fetchone()[0]
        rows.append({"ticker": ev.ticker, "metric": ev.metric, "fiscal_year": ev.fiscal_year, "value": str(ev.value),
                     "searched": forms, "found": found})
    return rows


def golden_values() -> list[ExpectedValue]:
    seen, out = set(), []
    for item in load_golden():
        for ev in item.expected_values:
            if (key := (ev.ticker, ev.metric, ev.fiscal_year)) not in seen:
                seen.add(key)
                out.append(ev)
    return out


def to_markdown(rows: list[dict]) -> str:
    n, hit = len(rows), sum(r["found"] for r in rows)
    lines = [f"# Filing-text cross-check\n\n{hit} of {n} golden XBRL values are printed in the company's 10-K text.\n",
             "## Not found (check by hand)\n"]
    lines += [f"- {r['ticker']} {r['metric']} FY{r['fiscal_year']} = {r['value']} (searched {r['searched']})"
              for r in rows if not r["found"]] or ["- none"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    from filings.config import load_settings

    rows = crosscheck(psycopg.connect(load_settings().database_url), golden_values())
    md = to_markdown(rows)
    out = Path("evals/reports") / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-filing-text-crosscheck.md"
    out.write_text(md)
    print(md, f"written: {out}", file=sys.stderr)
