"""Compare questions with exact answers from facts: two companies in one year, or one company across two years."""
import sys
from itertools import combinations

import psycopg

from evals.generate_numeric import short_name, spread
from filings.metrics import LABELS
from evals.golden_schema import ExpectedValue, GoldenItem


def generate_compare_numeric(conn: psycopg.Connection, n: int = 20, seed: int = 7) -> list[GoldenItem]:
    rows = conn.execute("""select c.ticker, c.name, f.metric, f.fiscal_year, f.value, f.unit
                           from facts f join companies c using (cik) order by 1, 3, 4""").fetchall()
    facts = {(t, m, y): (short_name(name), v, u) for t, name, m, y, v, u in rows}

    def ev(t, m, y):
        return ExpectedValue(ticker=t, metric=m, fiscal_year=y, value=facts[(t, m, y)][1], unit=facts[(t, m, y)][2])

    candidates = []
    by_metric_year: dict[tuple[str, int], list[str]] = {}
    for t, m, y in facts:
        by_metric_year.setdefault((m, y), []).append(t)
    for (m, y), tickers in by_metric_year.items():
        for a, b in combinations(sorted(tickers), 2):
            candidates.append(GoldenItem(
                id=f"cmp-{a}-{b}-{m}-{y}", kind="compare", expected_values=[ev(a, m, y), ev(b, m, y)],
                question=f"Compare {facts[(a, m, y)][0]}'s and {facts[(b, m, y)][0]}'s {LABELS[m]} in fiscal {y}."))
    for t, m, y in facts:
        if (t, m, y - 2) in facts:
            candidates.append(GoldenItem(
                id=f"cmp-{t}-{m}-{y - 2}-{y}", kind="compare", expected_values=[ev(t, m, y - 2), ev(t, m, y)],
                question=f"How did {facts[(t, m, y)][0]}'s {LABELS[m]} change from fiscal {y - 2} to fiscal {y}?"))
    picked = spread(candidates, n, seed)
    return sorted(picked, key=lambda i: i.id)


if __name__ == "__main__":
    from filings.config import load_settings
    from filings.db.connection import connect

    for item in generate_compare_numeric(connect(load_settings().database_url), n=int(sys.argv[1]) if len(sys.argv) > 1 else 20):
        print(item.model_dump_json())
