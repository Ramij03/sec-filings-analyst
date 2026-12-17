# SEC Filings Analyst

Ask questions about public companies and get answers from their SEC 10-K filings, with **exact numbers and citations**.
Numbers come from the SEC's XBRL data through SQL, never from the language model. Explanations come from the filing text
through retrieval. Every change is measured against a golden question set.

> Status: data + baseline (Plan 1), the LangGraph system plan → fetch → answer → verify (Plan 2), and the API, guards,
> web page and container (Plans 3–4) are built and evaluated. Not yet hosted: production runs on paid model keys.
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
uv run python -m evals.run_eval --system graph --subset smoke              # 5 questions per kind
uv run python -m evals.run_eval --system graph --subset all                # full golden set (150)
uv run python -m evals.run_eval --system baseline --subset all             # naive RAG, same questions and scoring
uv run python -m evals.run_eval --system graph --no-verify --subset all    # what the verify step adds
uv run python -m evals.retrieval_ablation --plans evals/reports/<graph run>.json   # retrieval only, no LLM calls
```

Every run calls the configured models for real and resumes after a provider's daily quota with `--resume`.
Reports land in `evals/reports/` as JSON and Markdown.

The golden set (`evals/golden/`, 150 questions over 10 companies × 3 fiscal years):

| Kind | Count | Ground truth |
|---|---|---|
| numeric | 60 | exact XBRL values from the SEC (single figures and year-over-year changes) |
| compare | 30 | exact XBRL values for two companies, or one company across years |
| narrative | 40 | one real filing passage per question (question written by an LLM from that passage, paraphrased) |
| abstain | 20 | hand-written: uncovered companies, years out of range, forecasts, prices, advice, personal data, nonsense |

## Results

| System | Numeric acc. | Recall@5 | MRR | Abstain recall | False abstain | Faithfulness | p50 / p95 latency |
|---|---|---|---|---|---|---|---|
| Naive RAG baseline | 28.9% (numeric 38.3%, compare 10.0%) | 0.33 | 0.26 | 0.90 | 37.7% | 0.91 | 1.4 s / 5.9 s |
| **Query graph** | **96.7%** (numeric 98.3%, compare 93.3%) | **0.78** | **0.66** | **1.00** | **0.0%** | **0.95** | 4.4 s / 14.8 s |

Run 2026-12-17, 150 questions, 0 errors. Chat: Gemini flash-lite fallback chain (`gemini-3.5-flash-lite` first,
`gemini-3.1-flash-lite` when rate-limited); judge chain starts on a different model so it does not grade its own
answers. Embeddings `Alibaba-NLP/gte-modernbert-base` and reranker `gte-reranker-modernbert-base`, both local.
Free tiers, so cost is $0; with paid models set `PRICE_*_PER_MTOK` and the reports show cost per question.
Reports: [graph](evals/reports/20261217T105645Z-graph.md), [baseline](evals/reports/20261217T110602Z-baseline.md).

- **Numbers:** the graph reads figures from XBRL facts through SQL and computes changes and margins in code, so the
  model only writes the sentence. The 3 misses are correct answers in substance: each gave the right change and
  percentage (e.g. Alphabet cost of revenue +$29.2B, +21.9%) but not both start and end values, which the scorer requires.
- **Refusals:** every out-of-scope question is declined at the plan step, before any retrieval, and no answerable
  question was refused (the baseline refused 38% of them).
- **Verification:** every answer passed the number and citation checks; an answer that fails twice is replaced by a refusal.

Retrieval, narrative questions only, each step added on top of the previous one
([report](evals/reports/20261217T110759Z-retrieval-ablation.md)):

| Config | Recall@5 | MRR |
|---|---|---|
| vector, no filters | 0.33 | 0.29 |
| + company/year filters | 0.40 | 0.32 |
| + section hint | 0.40 | 0.35 |
| + hybrid (full-text + RRF) | 0.65 | 0.41 |
| + cross-encoder rerank | 0.80 | 0.68 |

Caveats: narrative questions are synthetic, so they can echo the passage's wording, and neighbouring passages
often answer too, so single-label recall is a lower bound. The no-verify run (what verification adds on its own)
is not in this table yet.
