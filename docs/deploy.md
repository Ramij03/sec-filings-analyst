# Deploying the SEC Filings Analyst

One container (API + web page) and one managed Postgres with pgvector. No queue, no cache server, no second service.

## Before you start

- **One instance only.** The rate limit, spend budget and concurrency limit live in the process. Set the host's
  maximum instance count to 1 (Cloud Run: `--max-instances 1`; Fly.io: one machine; Render: one instance).
  Scaling out needs those three moved to Postgres first.
- **Paid providers in production.** Build the image without `EXTRAS` (no torch) and use API models:

  | Setting | Production value |
  |---|---|
  | `CHAT_MODEL` | one model; `claude-*` uses Anthropic, `gemini-*` Google, other names OpenAI (set that key) |
  | `JUDGE_MODEL` | a different model from `CHAT_MODEL` |
  | `EMBEDDING_MODEL` | `text-embedding-3-small` (`OPENAI_API_KEY`) |
  | `RERANK_MODEL` | `cohere:rerank-v5.0-fast` or another Cohere model (`COHERE_API_KEY`) |
  | `PRICE_INPUT_PER_MTOK`, `PRICE_OUTPUT_PER_MTOK` | the chat model's list prices (the spend cap is blind without them) |
  | `EXTRA_COST_PER_QUESTION_USD` | embedding + rerank cost per question |
  | `DAILY_SPEND_CAP_USD`, `MAX_COST_PER_REQUEST_USD` | your budget and the worst case of one question |

- Changing `EMBEDDING_MODEL` means re-embedding every chunk (the next `ingest` does it). `/health` returns 503 until
  chunks exist for the configured model, so a forgotten re-ingest is visible instead of silently degrading search.

## Steps

1. **Database.** Create Postgres 15+ with the `vector` extension available (Neon, Supabase and AWS RDS all offer it).
   Turn on automated backups. Note the connection string (with `sslmode=require`).
2. **Load the data** (one-off, from your machine with the production env):
   ```bash
   DATABASE_URL=<prod url> uv run ingest --tickers AAPL MSFT NVDA AMZN GOOGL META TSLA JPM WMT CVX --years 3
   ```
   `ingest` runs the migrations first. It is safe to re-run.
3. **Build and push the image** (no `EXTRAS`):
   ```bash
   docker build -t <registry>/sec-filings-analyst:<tag> . && docker push <registry>/sec-filings-analyst:<tag>
   ```
4. **Run it** with port 8000, health check path `/health`, one instance, and the env from `.env.example`
   (secrets in the host's secret store, never in the image). Set `FORWARDED_ALLOW_IPS` to the host proxy's address
   range; otherwise every client shares one IP (or can spoof one) and the per-IP limit is meaningless.
   Never set it to `*`: any client could then send a fake `X-Forwarded-For` and get a fresh rate limit per request.
   The app runs its migrations at startup.
5. **Warm the cache** so the example questions keep working when the daily budget runs out:
   ```bash
   docker run --rm --env-file prod.env <image> warm-cache
   ```
6. **Check** from a fresh browser: the page loads, an example answers with a "Verified" badge, the reasoning panel
   shows the plan and verification, and `X-Request-ID` appears on responses.

## Operating it

- **Logs** are one JSON object per line. Per question: `ask_done` with `request_id`, `cached`, `verified`,
  `abstained`, `error`, `latency_ms`, `cost_usd`, `models` (never the question). Per request: `request`.
  Warnings to alert on: `spend_alert` (80% of the daily cap), `spend_cap_inactive` (prices not set),
  `rerank_failed` (Cohere outage; answers fall back to hybrid order).
- **`query_log`** holds one row per question with the plan, answer, tokens, cost, per-node timings and feedback.
  It stores user questions: keep it private and set a retention period that fits your policy.
- **Tracing:** set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`; each question is a run named `ask` with its
  `request_id` in the metadata.
- **Kill switch:** `DAILY_SPEND_CAP_USD=0` and restart; cached answers still work.
- **New filings:** re-run `ingest`, then restart (the company list is loaded at startup).
