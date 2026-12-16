"""Numeric golden questions generated from XBRL facts: objective ground truth, free to grow."""
import random
import sys

import psycopg

from evals.golden_schema import ExpectedValue, GoldenItem

LABELS = {
    "revenue": "revenue", "cost_of_revenue": "cost of revenue", "gross_profit": "gross profit",
    "operating_income": "operating income", "net_income": "net income", "eps_diluted": "diluted EPS",
    "r_and_d": "R&D expense", "sga": "SG&A expense", "total_assets": "total assets",
    "total_liabilities": "total liabilities", "stockholders_equity": "stockholders' equity",
    "cash": "cash and cash equivalents", "long_term_debt": "long-term debt",
    "operating_cash_flow": "operating cash flow", "capex": "capital expenditures",
}


def generate_numeric_questions(conn: psycopg.Connection, n: int = 60, seed: int = 7) -> list[GoldenItem]:
    rows = conn.execute(
        """select c.ticker, c.name, f.metric, f.fiscal_year, f.value, f.unit
           from facts f join companies c using (cik) order by c.ticker, f.metric, f.fiscal_year""").fetchall()
    by_key = {(t, m, y): (name, v, u) for t, name, m, y, v, u in rows}
    candidates = []
    for (ticker, metric, year), (name, value, unit) in by_key.items():
        ev = ExpectedValue(ticker=ticker, metric=metric, fiscal_year=year, value=value, unit=unit)
        candidates.append(GoldenItem(
            id=f"num-{ticker}-{metric}-{year}", kind="numeric", expected_values=[ev],
            question=f"What was {name}'s {LABELS[metric]} in fiscal {year}?"))
        if (prev := by_key.get((ticker, metric, year - 1))) is not None:
            ev_prev = ExpectedValue(ticker=ticker, metric=metric, fiscal_year=year - 1, value=prev[1], unit=unit)
            candidates.append(GoldenItem(
                id=f"chg-{ticker}-{metric}-{year - 1}-{year}", kind="numeric", expected_values=[ev_prev, ev],
                question=f"How did {name}'s {LABELS[metric]} change from fiscal {year - 1} to fiscal {year}?"))
    picked = random.Random(seed).sample(candidates, min(n, len(candidates)))
    return sorted(picked, key=lambda i: i.id)


if __name__ == "__main__":
    from filings.config import load_settings
    from filings.db.connection import connect

    conn = connect(load_settings().database_url)
    for item in generate_numeric_questions(conn, n=int(sys.argv[1]) if len(sys.argv) > 1 else 60):
        print(item.model_dump_json())
