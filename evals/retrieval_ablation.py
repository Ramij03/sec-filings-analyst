"""Retrieval ablation: add one retrieval feature at a time on the narrative questions.

Reuses the planner's plans from a graph eval report: the plan does not depend on retrieval
settings, so this is fair and costs no LLM calls.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import psycopg

from evals.golden_schema import GoldenItem, load_golden
from evals.scoring import mrr, recall_at_k
from filings.graph.nodes.retrieve_text import retrieve_text
from filings.graph.state import GraphConfig, QueryPlan

ROWS = {  # cumulative: each row adds one feature to the row above; the last row takes one away
    "vector, no filters": GraphConfig(filters=False, section_hint=False, hybrid=False, rerank=False,
                                      sub_questions=False),
    "+ company/year filters": GraphConfig(section_hint=False, hybrid=False, rerank=False, sub_questions=False),
    "+ section hint": GraphConfig(hybrid=False, rerank=False, sub_questions=False),
    "+ hybrid (full-text + RRF)": GraphConfig(rerank=False, sub_questions=False),
    "+ rerank": GraphConfig(sub_questions=False),
    "+ planner sub-questions (full system)": GraphConfig(),
}

def retrieval_ablation(items: list[GoldenItem], plans: dict[str, dict], conn: psycopg.Connection, embedder,
                       reranker) -> list[dict]:
    todo = [(i, QueryPlan.model_validate(plans[i.id])) for i in items
            if i.kind == "narrative" and i.id in plans and not plans[i.id].get("abstain_reason")]
    rows = []
    for name, cfg in ROWS.items():
        recalls, mrrs = [], []
        for item, plan in todo:
            got = [h.content_hash for h in retrieve_text(item.question, plan, conn, embedder, reranker, cfg)]
            recalls.append(recall_at_k(got, item.gold_chunk_hashes, 5))
            mrrs.append(mrr(got, item.gold_chunk_hashes))
        n = len(todo)
        rows.append({"config": name, "n": n, "recall_at_5": round(sum(recalls) / n, 3) if n else 0.0,
                     "mrr": round(sum(mrrs) / n, 3) if n else 0.0})
    return rows


def to_markdown(rows: list[dict], source: str) -> str:
    lines = [f"# Retrieval ablation\n\nNarrative questions, planner's plans from `{source}`.\n",
             "| config | n | recall@5 | MRR |", "|---|---|---|---|"]
    lines += [f"| {r['config']} | {r['n']} | {r['recall_at_5']:.3f} | {r['mrr']:.3f} |" for r in rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    from filings.config import load_settings
    from filings.db.connection import connect
    from filings.ingest.embed import make_embedder
    from filings.retrieval.rerank import make_reranker

    p = argparse.ArgumentParser()
    p.add_argument("--plans", required=True, help="a graph eval report (evals/reports/*-graph.json)")
    args = p.parse_args()
    report = json.loads(Path(args.plans).read_text())
    plans = {i["id"]: i["plan"] for i in report["items"] if i.get("plan")}
    settings = load_settings()
    rows = retrieval_ablation(load_golden(), plans, connect(settings.database_url), make_embedder(settings),
                              make_reranker(settings))
    md = to_markdown(rows, Path(args.plans).name)
    out = Path("evals/reports") / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-retrieval-ablation.md"
    out.write_text(md)
    print(md, f"\nwritten: {out}")


if __name__ == "__main__":
    main()
