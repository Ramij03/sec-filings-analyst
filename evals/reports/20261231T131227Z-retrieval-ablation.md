# Retrieval ablation

Narrative questions, planner's plans from `20261231T130931Z-graph.json`.

| config | n | recall@5 | MRR |
|---|---|---|---|
| vector, no filters | 40 | 0.450 | 0.362 |
| + company/year filters | 40 | 0.425 | 0.369 |
| + section hint | 40 | 0.525 | 0.391 |
| + hybrid (full-text + RRF) | 40 | 0.700 | 0.533 |
| + rerank | 40 | 0.875 | 0.696 |
| + planner sub-questions (full system) | 40 | 0.875 | 0.696 |
