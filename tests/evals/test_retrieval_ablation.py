from evals.golden_schema import GoldenItem
from evals.retrieval_ablation import ROWS, retrieval_ablation
from tests.fakes import FakeEmbedder

NAMES = ["vector, no filters", "+ company/year filters", "+ section hint", "+ hybrid (full-text + RRF)", "+ rerank",
         "+ planner sub-questions (full system)"]


def items_and_plans(db):
    gold = [h for (h,) in db.execute(
        "select content_hash from chunks join filings using (accession) join companies using (cik) "
        "where ticker = %s and section = %s order by content_hash limit 1", ("AAPL", "1A"))]
    items = [GoldenItem(id=f"nar-AAPL-2024-0000000{n}", kind="narrative", question=q, gold_chunk_hashes=gold,
                        gold_sections=["1A"]) for n, q in enumerate(["supply chain risk", "risk factors Asia"])]
    plans = {i.id: {"tickers": ["AAPL"], "fiscal_years": [2024], "intent": "narrative", "sections": ["1A"]}
             for i in items}
    return items, plans


def test_ablation_rows_in_order_with_scores(seeded_db):
    items, plans = items_and_plans(seeded_db)
    rows = retrieval_ablation(items, plans, seeded_db, FakeEmbedder(), None)
    assert [r["config"] for r in rows] == NAMES == list(ROWS)
    assert all(0 <= r["recall_at_5"] <= 1 and 0 <= r["mrr"] <= 1 and r["n"] == 2 for r in rows)


def test_abstained_plans_are_skipped(seeded_db):
    items, plans = items_and_plans(seeded_db)
    plans[items[0].id] = {**plans[items[0].id], "abstain_reason": "no"}
    del plans[items[1].id]  # no plan at all: skipped too
    numeric = GoldenItem(id="num-1", kind="numeric", question="q")
    rows = retrieval_ablation(items + [numeric], plans, seeded_db, FakeEmbedder(), None)
    assert all(r["n"] == 0 for r in rows)
