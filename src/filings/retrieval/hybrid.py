"""Reciprocal rank fusion: merges rankings from vector and full-text search (and several queries) into one."""


def rrf_scores(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank), in fused order (ties keep first appearance)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda kv: -kv[1]))  # stable sort


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    return list(rrf_scores(rankings, k))
