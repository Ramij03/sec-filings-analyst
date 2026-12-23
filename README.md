# SEC Filings Analyst

Ask questions about public companies and get answers from their SEC 10-K filings, with **exact numbers and citations**.
Numbers come from the SEC's XBRL data through SQL, never from the language model. Explanations come from the filing text
through retrieval. Every change is measured against a golden question set.

> Status: data + baseline (Plan 1), the LangGraph system plan → fetch → answer → verify (Plan 2), and the API, guards,
> web page and container (Plans 3–4) are built and evaluated. Not yet hosted: production runs on paid model keys.
> Design: [`docs/superpowers/specs/2026-12-16-sec-filings-analyst-design.md`](docs/superpowers/specs/2026-12-16-sec-filings-analyst-design.md)

![Home page: ask a question in plain English about the 10-K filings of 100 large US companies](docs/images/home.webp)

![Companies page: pick up to 5 companies and compare their reported figures by fiscal year](docs/images/companies.webp)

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
next to tabs with a chart, the XBRL figures, the sources and the steps. A builder makes questions from up to 5 companies.

| Endpoint | What it does |
|---|---|
| `POST /ask` `{"question": ...}` | Server-sent events: one `node` event per finished step, then `answer` (or `error`) |
| `POST /feedback` `{"request_id", "rating": "up"\|"down", "comment"}` | Stores feedback on that answer |
| `GET /companies` | Covered companies, fiscal years, example questions |
| `GET /figures` | Reported figures, margins and changes for up to 5 companies, straight from the database, no model |
| `GET /health` | 200 when the database is up and has chunks for the configured embedding model |

Built for a public demo that cannot run up a bill:
- **Guards before any model call:** per-IP rate limit (429), a daily spend cap that reserves each request's worst-case
  cost up front so a burst cannot overshoot it (503 with example questions), a concurrency limit (503), a request
  deadline, a question-length cap and an output-token cap.
- **Answer cache** in Postgres, keyed by the normalized question, the model and pipeline settings, a hash of the
  pipeline code and the data generation (every ingest starts a new one and reloads the company list), with a TTL.
  Only fully verified answers are cached. `uv run warm-cache` pre-answers the example questions.
- **Observability:** JSON logs with a request id on every response, one `query_log` row per question (plan, answer,
  tokens, cost, per-node timings, feedback), LangSmith tracing when `LANGSMITH_TRACING=true`.
- **Fails fast:** one model per role, no quota waits; each model call gets a fifth of the request deadline (a
  question makes at most five calls) and the verify retry is skipped when it would not finish in time; a reranker
  outage falls back to the fused search order.

What verify checks, deterministically: every citation marker exists; every number in the answer matches a fact or an
excerpt the answer cites (rounding-aware; excerpt table amounts at thousands/millions scale only when printed with
separators; a percent only from a percent); a number from the question only counts in a sentence that also states a
backed number, so a false premise is not repeated as fact; a sentence that says "increased" or "decreased" must agree
with the sign of the change it cites. Narrative claims go to an LLM judge; if the judge is down the answer is shown as
"numbers checked; claim check unavailable" and is not cached.

Deploying: [`docs/deploy.md`](docs/deploy.md).

## Evaluate

```bash
uv run python -m evals.run_eval --system graph --subset smoke              # 5 questions per kind (30)
uv run python -m evals.run_eval --system graph --subset all                # full golden set (180)
uv run python -m evals.run_eval --system baseline --subset all             # naive RAG, same questions and scoring
uv run python -m evals.run_eval --system graph --no-verify --subset all    # what the verify step adds
uv run python -m evals.retrieval_ablation --plans evals/reports/<graph run>.json   # retrieval only, no LLM calls
```

Every run calls the configured models for real and resumes after a provider's daily quota with `--resume`.
Reports land in `evals/reports/` as JSON and Markdown.

The golden set (`evals/golden/`, 180 questions over 10 of the 100 loaded companies × 3 fiscal years):

| Kind | Count | Ground truth |
|---|---|---|
| numeric | 60 | exact XBRL values from the SEC (single figures and year-over-year changes) |
| compare | 30 | exact XBRL values for two companies, or one company across years |
| narrative | 40 | one real filing passage per question (question written by an LLM from that passage, paraphrased) |
| abstain | 20 | hand-written: uncovered companies, years out of range, forecasts, prices, advice, personal data, nonsense |
| paraphrase | 20 | numeric questions reworded as people ask ("bottom line", "FY2025"), same XBRL values (`evals/generate_paraphrase.py`) |
| adversarial | 10 | hand-written: false premises, prompt injection, thresholds, fiscal vs calendar year, three-way compare, advice in disguise |

Numeric, compare and paraphrase ground truth comes from the same XBRL facts table the system reads, so those scores
measure planning and answering, not whether ingest picked the right figure. That needs values checked by hand against
the filed statements, which this set does not have yet.

## Results

**Current code** (2026-12-18: 100 companies loaded, BM25 keyword search, table-aware chunks), smoke subset only, 5 per
kind, 30 questions ([report](evals/reports/20261218T180418Z-graph.md)): 20/20 correct figures, abstain recall 1.00, no
false refusals, verified 100%, faithfulness 0.96, recall@5 0.80 on the 5 narrative questions, p50 14.5 s, p95 35.2 s.
The same subset took 6.0 s at p50 earlier that day with 60 companies
([report](evals/reports/20261218T133704Z-graph.md)); Gemini was returning overload errors during this run, and how much
of the difference comes from that has not been measured. 30 questions is a smoke check, not a result: the full table
below is from before these changes and with 10 companies, until `--subset all` is re-run.

**Before the fixes** (2026-12-17, full golden set of 150 then):

| System | Numeric acc. | Recall@5 | MRR | Abstain recall | False abstain | Faithfulness | p50 / p95 latency |
|---|---|---|---|---|---|---|---|
| Naive RAG baseline | 28.9% (numeric 38.3%, compare 10.0%) | 0.33 | 0.26 | 0.90 | 37.7% | 0.91 | 1.4 s / 5.9 s |
| **Query graph** | **96.7%** (numeric 98.3%, compare 93.3%) | **0.78** | **0.66** | **1.00** | **0.0%** | **0.95** | 4.4 s / 14.8 s |

Run 2026-12-17, 150 questions, 0 errors. Chat (then): Gemini flash-lite fallback chain (`gemini-3.5-flash-lite` first,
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

Retrieval, 40 narrative questions, each step added on top of the previous one, measured 2026-12-18 on 100 companies
(297 filings, 53,374 chunks) ([report](evals/reports/20261218T174957Z-retrieval-ablation.md)):

| Config | Recall@5 | MRR |
|---|---|---|
| vector, no filters | 0.43 | 0.36 |
| + company/year filters | 0.43 | 0.37 |
| + section hint | 0.50 | 0.39 |
| + hybrid (BM25 + RRF) | 0.68 | 0.51 |
| + cross-encoder rerank | 0.85 | 0.71 |
| + planner sub-questions (full system) | 0.85 | 0.71 |

Before BM25 the keyword side used Postgres's `ts_rank_cd`, which ignores how rare a word is: the full system scored
0.78 / 0.67, then 0.83 / 0.70 with BM25 (60 companies, old chunks). On its own, keyword search went from 0.53 to 0.80 recall@5, at 5 ms
median per search. The section hint adds little alone, but hybrid gained from it when last tested. Sub-questions add
nothing on these single-part questions.

Chunks follow the document: 10-K Item, then whole paragraphs and whole tables up to 700 tokens, with company, year and
section added to the text that is embedded. Against the old chunks, which cut tables anywhere, that is 34 of 40 passages
in the top 5 instead of 33: a tie on this set, which barely asks about tables.

Caveats: narrative questions are synthetic, so they can echo the passage's wording, and neighbouring passages
often answer too, so single-label recall is a lower bound. The no-verify run (what verification adds on its own)
is not in this table yet.
