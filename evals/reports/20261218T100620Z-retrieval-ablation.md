# Retrieval ablation

Narrative questions, planner's plans from `20261217T105645Z-graph.json`.

| config | n | recall@5 | MRR |
|---|---|---|---|
| vector, no filters | 40 | 0.325 | 0.259 |
| + company/year filters | 40 | 0.375 | 0.307 |
| + section hint | 40 | 0.400 | 0.313 |
| + hybrid (full-text + RRF) | 40 | 0.650 | 0.416 |
| + rerank | 40 | 0.775 | 0.674 |
| + planner sub-questions (full system) | 40 | 0.775 | 0.674 |
