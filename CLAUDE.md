# SEC Filings Analyst

RAG over SEC 10-K filings that answers with exact numbers and citations. Numbers come from XBRL facts through SQL,
never from the model; explanations come from retrieved filing text; every answer is checked before it is shown
(what verify covers: README).
Status, results and how to run: `README.md`. Design: `docs/superpowers/specs/`. Plans: `docs/superpowers/plans/`.

## Commands

```bash
open -a Docker && docker compose up -d       # Postgres 17 + pgvector on localhost:$DB_PORT (.env, default 5433; dbs filings, filings_test)
uv sync --extra local                         # plain `uv sync` removes the local embedding/reranker models
uv run pytest -q                              # all tests; needs the db container
uv run ask "What was Apple's revenue in fiscal 2025?"
docker compose --profile app up -d --build    # API + web page on http://localhost:8000
uv run python -m evals.run_eval --system graph --subset smoke --resume   # real models, spends quota
```

## Layout (`src/filings`)

- `ingest/` EDGAR client, XBRL facts, 10-K section chunking, embeddings
- `retrieval/` vector + BM25 hybrid search (RRF), reranker (local or Cohere)
- `graph/` LangGraph pipeline plan → fetch_metrics / retrieve_text → generate → verify → respond
- `api/` FastAPI (`/ask` SSE, `/feedback`, `/companies`, `/health`), rate limit + spend cap, static web page
- `db/` migrations and SQL; `baseline/` the naive RAG the graph is measured against; `evals/` golden set + scoring

## Rules

- The app uses real providers only; every model name comes from `.env` (`CHAT_MODEL`, `JUDGE_MODEL`,
  `EMBEDDING_MODEL`, `RERANK_MODEL`). Stand-in models exist only in `tests/fakes.py`, so tests and CI run offline.
- Test first (red, then green); run the full suite before a commit.
- Never print `.env` values. Show names only: `sed -E 's/=(.).*$/=\1…/' .env`.
- One model per role, no fallback chain; the model name picks the provider (`gemini-*`, `claude-*`, else OpenAI).
- Gemini free tier: about 500 requests per model per day, reset at midnight US Pacific. Evals resume with `--resume`.
- Changing models, prompts or retrieval changes answers: re-run the evals and update the README results.
