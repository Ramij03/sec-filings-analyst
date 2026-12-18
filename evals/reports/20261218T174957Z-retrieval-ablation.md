# Retrieval ablation

Narrative questions, planner's plans from `20261217T105645Z-graph.json`.

| config | n | recall@5 | MRR |
|---|---|---|---|
| vector, no filters | 40 | 0.425 | 0.357 |
| + company/year filters | 40 | 0.425 | 0.369 |
| + section hint | 40 | 0.500 | 0.386 |
| + hybrid (full-text + RRF) | 40 | 0.675 | 0.509 |
| + rerank | 40 | 0.850 | 0.711 |
| + planner sub-questions (full system) | 40 | 0.850 | 0.711 |
