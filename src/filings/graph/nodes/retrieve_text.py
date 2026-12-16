"""retrieve_text: hybrid search per (company, year), rerank, then a per-company quota so comparisons see both sides."""
from dataclasses import replace

import psycopg

from filings.db.queries import ChunkHit
from filings.graph.state import GraphConfig, QueryPlan
from filings.ingest.embed import Embedder
from filings.retrieval.hybrid import hybrid_search, rrf_scores
from filings.retrieval.rerank import Reranker

CANDIDATES = 20  # per target, before reranking


def retrieve_text(question: str, plan: QueryPlan, conn: psycopg.Connection, embedder: Embedder,
                  reranker: Reranker | None, cfg: GraphConfig) -> list[ChunkHit]:
    queries = [question, *plan.sub_questions]
    vecs = embedder.embed(queries)
    targets = [(t, y) for t in plan.tickers for y in plan.fiscal_years] if cfg.filters else [(None, None)]
    sections = plan.sections if cfg.section_hint else []

    # shortcut: targets run one after another on one connection; parallelize only if latency demands it.
    per_target: list[list[ChunkHit]] = []
    for ticker, year in targets:
        lists = [hybrid_search(conn, q, v, embedder.name, CANDIDATES, ticker, year, sections, use_text=cfg.hybrid)
                 for q, v in zip(queries, vecs)]
        if len(lists) == 1:
            per_target.append(lists[0])
            continue
        hits = {h.content_hash: h for hl in lists for h in hl}
        fused = rrf_scores([[h.content_hash for h in hl] for hl in lists])
        per_target.append([replace(hits[key], score=s) for key, s in list(fused.items())[:CANDIDATES]])

    if cfg.rerank and reranker is not None:
        flat = [h for hl in per_target for h in hl]
        scores = iter(reranker.score(question, [h.text for h in flat]))
        per_target = [sorted((replace(h, score=next(scores)) for h in hl), key=lambda h: -h.score) for hl in per_target]

    quota = max(2, cfg.k // len(targets))
    picked = [h for hl in per_target for h in hl[:quota]]
    rest = sorted((h for hl in per_target for h in hl[quota:]), key=lambda h: -h.score)
    picked += rest[:max(0, cfg.k - len(picked))]
    return sorted(picked, key=lambda h: -h.score)[:max(cfg.k, quota * len(targets))]
