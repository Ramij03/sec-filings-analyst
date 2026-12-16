"""Hybrid search: pgvector similarity + Postgres full-text, fused with reciprocal rank fusion."""
from dataclasses import replace

import psycopg

from filings.db.queries import ChunkHit, text_search, vector_search


def rrf_scores(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank), in fused order (ties keep first appearance)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda kv: -kv[1]))  # stable sort


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    return list(rrf_scores(rankings, k))


def hybrid_search(conn: psycopg.Connection, query: str, query_vec: list[float], embedding_model: str, k: int,
                  ticker: str | None = None, fiscal_year: int | None = None, sections: list[str] | tuple = (),
                  use_text: bool = True, candidates: int = 20) -> list[ChunkHit]:
    """Sections are a hint: their filtered rankings are fused with unfiltered ones, so a stub section
    (JPM's Item 7 just points to Item 15) adds a little and never empties the result."""
    lists: list[list[ChunkHit]] = []
    for section in [None, *sections]:
        lists.append(vector_search(conn, query_vec, candidates, ticker, fiscal_year, section, embedding_model))
        if use_text:
            lists.append(text_search(conn, query, candidates, ticker, fiscal_year, section, embedding_model))
    if len(lists) == 1:  # vector only: keep its order and similarity scores
        return lists[0][:k]
    hits = {h.content_hash: h for hl in lists for h in hl}
    fused = rrf_scores([[h.content_hash for h in hl] for hl in lists])
    return [replace(hits[key], score=score) for key, score in list(fused.items())[:k]]
