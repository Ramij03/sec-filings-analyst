# SEC Filings Analyst

Ask questions about public companies and get answers from their SEC 10-K filings, with **exact numbers and citations**.
Numbers come from the SEC's XBRL data through SQL, never from the language model. Explanations come from the filing text
through retrieval. Every change is measured against a golden question set.

> Status: data + baseline (Plan 1), the LangGraph system plan → fetch → answer → verify (Plan 2), and the API, guards and
> web page (Plans 3–4) are built. Full eval numbers for Plan 2 are pending (free-tier quota).
> Design: [`docs/superpowers/specs/2026-12-16-sec-filings-analyst-design.md`](docs/superpowers/specs/2026-12-16-sec-filings-analyst-design.md)

## Local setup

```bash
docker compose up -d          # Postgres 17 + pgvector on localhost:5433
uv sync --extra local        # --extra local: free local Hugging Face embeddings (torch)
cp .env.example .env          # set SEC_USER_AGENT ("<app name> <contact email>") and GEMINI_API_KEY (or OPENAI_API_KEY)
uv run pytest                 # unit + DB tests, no network, no paid APIs
```

The app and the evals use real providers only (Gemini now; OpenAI, Anthropic and Cohere by setting their keys and model
names in `.env`). The unit tests swap in stand-in models (`tests/fakes.py`) so they run offline and free, in CI too;
real-model behaviour is measured by the evals below.

## Ingest

```bash
uv run ingest --tickers AAPL MSFT NVDA AMZN GOOGL META TSLA JPM WMT CVX --years 3
```

Re-running is safe: facts are upserted and chunks are keyed by content hash, so nothing is duplicated or re-embedded.

## Ask

```bash
uv run ask "What was Apple's revenue in fiscal 2025?"     # command line
uv run uvicorn filings.api.app:create_app --factory       # API + web page on http://localhost:8000
docker compose --profile app up -d --build                # the same, in a container next to the database
```

The page streams each step (plan, figures, search, draft, check) and shows the answer only after it is verified,
with clickable sources, the XBRL figures and a "show reasoning" panel.

| Endpoint | What it does |
|---|---|
| `POST /ask` `{"question": ...}` | Server-sent events: one `node` event per finished step, then `answer` (or `error`) |
| `POST /feedback` `{"request_id", "rating": "up"\|"down", "comment"}` | Stores feedback on that answer |
| `GET /companies` | Covered companies, fiscal years, example questions |
| `GET /health` | 200 when the database is up and has chunks for the configured embedding model |

Built for a public demo that cannot run up a bill:
- **Guards before any model call:** per-IP rate limit (429), a daily spend cap that reserves each request's worst-case
  cost up front so a burst cannot overshoot it (503 with example questions), a concurrency limit (503), a request
  deadline, a question-length cap and an output-token cap.
- **Answer cache** in Postgres, keyed by the normalized question plus the model and pipeline settings, with a TTL.
  Only verified answers are cached. `uv run warm-cache` pre-answers the example questions.
- **Observability:** JSON logs with a request id on every response, one `query_log` row per question (plan, answer,
  tokens, cost, per-node timings, feedback), LangSmith tracing when `LANGSMITH_TRACING=true`.
- **Fails fast:** serving uses the model fallback chain without the eval runner's quota waits; a reranker outage
  falls back to hybrid-search order.

Deploying: [`docs/deploy.md`](docs/deploy.md).

## Evaluate

```bash
uv run python -m evals.run_eval --system baseline --subset smoke   # 5 questions per kind
uv run python -m evals.run_eval --system baseline --subset all     # full golden set
```

Reports land in `evals/reports/` as JSON and Markdown.

## Results

| System | Numeric acc. | Recall@5 | MRR | Abstain recall | False abstain | Faithfulness | p50 latency | Cost / question |
|---|---|---|---|---|---|---|---|---|
| Naive RAG baseline | 27.8% (numeric 36.7%, compare 10.0%) | 0.33 | 0.26 | 0.90 | 30.8% | 0.77 | 2.1 s | $0.00* |

150 golden questions (60 numeric, 30 compare, 40 narrative, 20 abstain) over 10 companies × 3 fiscal years.
Run 2026-12-16: chat = Gemini flash-lite fallback chain (served model per answer not recorded; the faithfulness judge
runs on the same chain), embeddings `Alibaba-NLP/gte-modernbert-base` (local),
top-5 vector search. Report: [`evals/reports/20261216T161923Z-baseline.md`](evals/reports/20261216T161923Z-baseline.md).
\* free tiers; set `PRICE_*_PER_MTOK` for paid models.

What it gets wrong: a figure from a nearby line (a cash *component* instead of total cash), the second company
in a comparison missing from the top 5 passages, and refusing when the answer was retrievable (31% false abstain).
These are the targets for the query graph (exact facts lookup, year/company filters, verification).

Narrative retrieval, measured without the LLM (40 questions, one gold passage each):
13 exact hits, 27 misses, 0 misses explained by the same paragraph in another year's filing.
Top-5 passages are always from the right company but only 60% from the right fiscal year, and even with company + year
filters the gold passage is found 15/40 times: ranking *within* a filing is the weak point (→ hybrid search + reranking).
Neighbouring passages often answer too, so single-label recall is a lower bound.
