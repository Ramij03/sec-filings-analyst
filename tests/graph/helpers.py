"""Small builders for graph-node tests."""
from decimal import Decimal

from filings.db.queries import ChunkHit
from filings.graph.nodes.fetch_metrics import CitedFact, FactBundle


def fact(id="F1", value="391035000000", metric="revenue", year=2024, unit="USD", ref=None):
    snippet = f"ACME {metric} FY{year} (period ended {year}-09-28) = {Decimal(value):,} {unit} [us-gaap:X, 10-K 1]"
    return CitedFact(id, "ACME", metric, year, Decimal(value), unit, snippet, "https://sec.example/acme",
                     ref or f"ACME|{metric}|{year}")


def chunk(n=1, text="Revenue grew because of services.", section="7"):
    return ChunkHit(f"hash{n}", "acc1", "ACME", 2024, section, text, 0.5, "https://sec.example/acme")


def bundle(*facts, missing=()):
    return FactBundle(list(facts), list(missing))
