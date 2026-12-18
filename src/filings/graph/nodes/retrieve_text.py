"""retrieve_text: vector + full-text search per (company, year), one rank fusion, rerank, then a per-company quota
so comparisons see both sides."""
import logging
from dataclasses import replace

import psycopg

from filings.db.queries import ChunkHit, text_search, text_search_targets, vector_search, vector_search_targets
from filings.graph.state import GraphConfig, QueryPlan
from filings.ingest.embed import Embedder
from filings.retrieval.hybrid import rrf_scores
from filings.retrieval.rerank import Reranker

log = logging.getLogger(__name__)
CANDIDATES = 20  # per target, before reranking

Target = tuple[str | None, int | None]


def _rankings(queries: list[str], vecs: list[list[float]], plan: QueryPlan, conn: psycopg.Connection,
              model: str, cfg: GraphConfig) -> dict[Target, list[list[ChunkHit]]]:
    """Every ranked list, split by target: for each query, vector (and full-text if hybrid) search over all sections
    and again within each hinted section. Section lists only add rank evidence, so a stub section (JPM's Item 7 just
    points to Item 15) adds a little and never empties the result."""
    sections = [None, *plan.sections] if cfg.section_hint else [None]
    if cfg.filters:
        targets: list[Target] = [(t, y) for t in plan.tickers for y in plan.fiscal_years]
        lists = [hl for q, v in zip(queries, vecs) for s in sections for hl in (
            [vector_search_targets(conn, v, CANDIDATES, plan.tickers, plan.fiscal_years, model, s)]
            + ([text_search_targets(conn, q, CANDIDATES, plan.tickers, plan.fiscal_years, model, s)]
               if cfg.hybrid else []))]
        return {t: [[h for h in hl if (h.ticker, h.fiscal_year) == t] for hl in lists] for t in targets}
    lists = [hl for q, v in zip(queries, vecs) for s in sections for hl in (
        [vector_search(conn, v, CANDIDATES, section=s, embedding_model=model)]
        + ([text_search(conn, q, CANDIDATES, section=s, embedding_model=model)] if cfg.hybrid else []))]
    return {(None, None): lists}


def _fuse(lists: list[list[ChunkHit]]) -> list[ChunkHit]:
    if len(lists) == 1:  # vector only: keep its order and similarity scores
        return lists[0][:CANDIDATES]
    hits = {h.content_hash: h for hl in lists for h in hl}
    fused = rrf_scores([[h.content_hash for h in hl] for hl in lists])
    return [replace(hits[key], score=s) for key, s in list(fused.items())[:CANDIDATES]]


def retrieve_text(question: str, plan: QueryPlan, conn: psycopg.Connection, embedder: Embedder,
                  reranker: Reranker | None, cfg: GraphConfig) -> list[ChunkHit]:
    queries = [question, *(plan.sub_questions if cfg.sub_questions else [])]
    rankings = _rankings(queries, embedder.embed(queries), plan, conn, embedder.name, cfg)
    per_target = [_fuse(lists) for lists in rankings.values()]

    if cfg.rerank and reranker is not None:
        flat = [h for hl in per_target for h in hl]
        try:
            scores = iter(reranker.score(question, [h.text for h in flat]))
        except Exception as e:  # an outage degrades to the fused order instead of failing the question
            log.warning("rerank_failed", extra={"error": type(e).__name__})
        else:
            per_target = [sorted((replace(h, score=next(scores)) for h in hl), key=lambda h: -h.score)
                          for hl in per_target]

    quota = max(2, cfg.k // len(per_target))
    picked = [h for hl in per_target for h in hl[:quota]]
    rest = sorted((h for hl in per_target for h in hl[quota:]), key=lambda h: -h.score)
    picked += rest[:max(0, cfg.k - len(picked))]
    return sorted(picked, key=lambda h: -h.score)[:max(cfg.k, quota * len(per_target))]
