# Retrieval ablation

Narrative questions, planner's plans from `20261217T105645Z-graph.json`.

| config | n | recall@5 | MRR |
|---|---|---|---|
| vector, no filters | 40 | 0.325 | 0.287 |
| + company/year filters | 40 | 0.400 | 0.320 |
| + section hint | 40 | 0.400 | 0.346 |
| + hybrid (full-text + RRF) | 40 | 0.650 | 0.411 |
| + rerank | 40 | 0.800 | 0.684 |
