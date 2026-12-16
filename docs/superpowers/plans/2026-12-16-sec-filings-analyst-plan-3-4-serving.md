# SEC Filings Analyst — Plans 3+4: Serving, Guards, Web Page, Deploy

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve the Plan 2 graph as a public demo that cannot run up a bill: FastAPI with streamed progress, per-IP rate limit, daily spend cap, answer cache, timeouts, structured logs and a query log, a one-page web UI, and a container + runbook ready for a host.

**Architecture:** One container (FastAPI + uvicorn, one worker) in front of the existing graph and Postgres. Heavy dependencies (models, LLM chains, catalog) load once; each request borrows a pooled connection and compiles the graph around it. `/ask` streams node-progress events and sends the answer only after `respond`, so unverified text never reaches the user. Guards run before streaming starts so their status codes are real.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, psycopg-pool, existing LangGraph graph, vanilla HTML/JS (no build step), Docker, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-16-sec-filings-analyst-design.md` (§6.4 API, §6.5 Observability, §6.6 UI, §6.7 cost controls, §9 phases 5–6).

## Global Constraints

- One container, one uvicorn worker (each worker would load the models again). No Redis, no queue, no separate UI host.
- Never send draft text before verify: `/ask` streams `node` events and one final `answer` event.
- Serving LLM chains are built **without** `patient()` (no 30 s quota sleeps in a request); evals keep it.
- Every new setting has a default in `config.py` and a line in `.env.example`; `.env` is never edited.
- Defaults: `DAILY_SPEND_CAP_USD=5`, `MAX_COST_PER_REQUEST_USD=0.05`, `EXTRA_COST_PER_QUESTION_USD=0`, `RATE_LIMIT_PER_MINUTE=5`, `RATE_LIMIT_PER_DAY=50`, `MAX_CONCURRENT=2`, `REQUEST_TIMEOUT_S=90`, `CACHE_TTL_DAYS=30`, `MAX_OUTPUT_TOKENS=2048`, `MAX_QUESTION_CHARS=500`.
- Pinned copy (in `src/filings/api/service.py`):
  - `RATE_LIMITED = "Too many questions from your address. Please wait a minute and try again."`
  - `BUDGET_REACHED = "Today's demo budget is used up. Cached example questions still work; new questions reopen tomorrow (UTC)."`
  - `BUSY = "The analyst is busy with other questions. Please try again in a few seconds."`
  - `TIMED_OUT = "That question took too long to answer. Please try again or ask something narrower."`
  - `FAILED = "Something went wrong while answering. Please try again."`
- Questions and comments are untrusted: length-capped, never rendered as HTML, never logged (only `query_log` stores them).

## Review Focus

1. A SQL error in one request must not break later requests (shared non-autocommit connection = outage).
2. A burst of concurrent `/ask` calls must not push spend over the cap (check-then-act race).
3. An UNVERIFIED or failed answer must never be cached.
4. Answer text, citation snippets and URLs reach the browser only as text; only `https://www.sec.gov/` links are clickable.
5. A Cohere response arrives sorted by relevance; scores must be mapped back by `index` to input order.

---

### Task 1: Serving core — streamed graph events, shared deps, fail-fast chains, answer JSON

**Files:** Modify `src/filings/answer.py`, `src/filings/graph/graph.py`, `src/filings/llm.py`, `src/filings/config.py`, `pyproject.toml`. Test `tests/graph/test_graph.py`, `tests/test_llm.py`, `tests/test_answer.py`, `tests/test_config.py`.

**Interfaces — Produces:**
- `Answer.issues: list[str] = []` (verify issues of the last attempt); `answer_to_dict(a) -> dict`, `answer_from_dict(d) -> Answer` (round-trips citations).
- `graph_events(question, graph, config=None) -> Iterator[dict]`: one `{"type": "node", "node": name, "ms": int, **summary}` per finished node, then `{"type": "answer", "answer": Answer}`. Summaries: plan → `plan` dict; fetch_metrics → `facts` count, `missing` list of `"TICKER metric FYyyyy"`; retrieve_text → `chunks` list of `{ticker, fiscal_year, section}`; generate → `attempt`; verify → `issues`; respond → nothing. `graph_answer` = last event's answer (behaviour unchanged).
- `make_deps(settings, cfg, conn=None, wait=True) -> Deps`; `make_system` uses it.
- `chat_model/judge_model/structured_model(settings, wait=True)`: `wait=False` returns the chain without `patient()`.
- `_one(model, max_tokens)` passes the output cap to every provider. `Settings` gains the serving fields above.
- Dependencies: `fastapi`, `uvicorn`, `psycopg-pool`.

- [ ] Tests first: `test_events_stream_nodes_then_answer` (metric plan → node names `plan, fetch_metrics, generate, verify, respond`; no node event carries the draft text; final answer equals `graph_answer`'s text/verified), `test_answer_round_trips_through_json`, `test_serving_chain_does_not_wait` (wait=False on a chain raising RESOURCE_EXHAUSTED raises at once, sleep never called), `test_output_tokens_capped`, `test_serving_settings_defaults`. Run → FAIL.
- [ ] Implement; run the whole suite → PASS; `uv sync --extra local` keeps `sentence_transformers` importable. Commit `feat: stream graph events, shared deps, fail-fast serving chains`.

### Task 2: Serving tables and queries

**Files:** Create `src/filings/db/migrations/003_serving.sql`. Modify `src/filings/db/queries.py`. Test `tests/db/test_serving_queries.py`.

**Produces:** migration adds to `query_log`: `request_id uuid unique`, `abstained bool`, `cached bool`, `input_tokens int`, `output_tokens int`, `models text[]`, `node_ms jsonb`, `error text`, `feedback_comment text`, index on `created_at`. Queries: `cache_get(conn, key, ttl_days) -> dict | None`, `cache_put(conn, key, response: dict)` (upsert), `log_query(conn, row: dict)`, `set_feedback(conn, request_id, rating, comment) -> bool`, `spent_since(conn, since: datetime) -> float`, `has_chunks(conn, embedding_model) -> bool`.

- [ ] Tests first: cache miss/hit/expired-by-TTL/upsert, log + spent_since sums only rows since the cutoff, feedback true for a known id and false for unknown, has_chunks per model. Run → FAIL. Implement → PASS. Commit `feat: query log, answer cache and feedback queries`.

### Task 3: Guards — rate limiter and spend budget

**Files:** Create `src/filings/api/__init__.py`, `src/filings/api/guards.py`. Test `tests/api/test_guards.py`.

**Produces:**
- `RateLimiter(per_minute, per_day, now=time.monotonic)`; `.check(key) -> float | None` (seconds to wait, or None and the hit is counted). Sliding windows per key; prunes idle keys.
- `Budget(cap_usd, reserve_usd, spent_usd=0.0, today=utc_today)`; `.try_reserve() -> bool` (false when `spent + reserved + reserve > cap`), `.settle(actual_usd)` (release one reservation, add actual), `.exhausted -> bool`. Lock-protected; resets spent at UTC midnight. `shortcut:` single-instance in-memory state.

- [ ] Tests first: per-minute and per-day limits with a fake clock, keys independent; budget refuses the reservation that would cross the cap, settle frees it, rollover resets, 50 threads reserving at once never exceed `cap / reserve` grants. Run → FAIL. Implement → PASS. Commit `feat: rate limiter and spend budget`.

### Task 4: API — /health, /companies, /ask (streamed), /feedback

**Files:** Create `src/filings/api/service.py`, `src/filings/api/app.py`. Test `tests/api/test_app.py`.

**Produces:**
- `AskService(settings, pool, deps, cfg, budget, limiter)`: `catalog()`, `ready() -> (bool, reason)`, `cache_key(question)`, `start(question, request_id, client_ip) -> Started` where `Started` is either `Refused(status, detail, retry_after, examples)` or `Stream(events: Iterator[dict])`, `feedback(request_id, rating, comment) -> bool`.
- Order inside `start`: rate limit → cache hit (answer event, `cached: true`, no budget) → budget reserve (else 503 `BUDGET_REACHED` + example questions) → non-blocking semaphore (else 503 `BUSY`) → worker thread runs `graph_events` with a pooled connection, pushes events to a queue, checks the deadline between nodes, then in `finally` logs to `query_log`, caches only `verified is True and not abstained`, settles the budget, releases the semaphore. The response generator relays the queue; on deadline it sends `TIMED_OUT`, on worker error `FAILED`.
- Cost = `(in × PRICE_INPUT + out × PRICE_OUTPUT) / 1e6 + EXTRA_COST_PER_QUESTION_USD`.
- `create_app(service=None) -> FastAPI`: with no service, lifespan loads settings, runs migrations, opens the pool (`configure=register_vector`), builds deps with `wait=False`, warns when a cap is set but prices are 0. Routes: `GET /health` (200 / 503), `GET /companies` → `{companies, examples}`, `POST /ask` `{question}` (1–`MAX_QUESTION_CHARS` chars after strip) → `text/event-stream` (`event: node|answer|error`), `POST /feedback` `{request_id, rating: up|down, comment ≤ 500}` → 204 / 404. Client IP from `request.client.host` (uvicorn `--proxy-headers` decides trust).

- [ ] Tests first (test DB + fakes): health ok / 503 without chunks; companies lists seeded tickers and examples; ask streams nodes then an answer and writes one `query_log` row with cost; second identical ask is a cache hit with no LLM call; UNVERIFIED answer not cached; rate limit → 429 + Retry-After; exhausted budget → 503 with examples, cached question still served; busy → 503; slow node past the deadline → `error` event TIMED_OUT; a SQL error in one request then a normal request succeeds; feedback 204 / 404; over-long question → 422. Run → FAIL. Implement → PASS. Commit `feat: FastAPI service with streamed answers, cache, guards and query log`.

### Task 5: Observability and the burst test

**Files:** Create `src/filings/api/logs.py`. Modify `src/filings/api/app.py`, `src/filings/api/service.py`. Test `tests/api/test_logs.py`, `tests/api/test_burst.py`.

**Produces:** `JsonFormatter` (ts, level, logger, msg, plus `extra` fields); request-id middleware (uuid4 → `request.state.request_id`, `X-Request-ID` header, one access line: method, path, status, ms); service logs one `ask_done` line per request (request_id, status, cached, verified, latency_ms, cost_usd — never the question); graph config carries `run_name="ask"` and `metadata={"request_id": ...}` for LangSmith (enabled by env only).

- [ ] Tests first: formatter emits valid JSON with extra fields; every response has `X-Request-ID`; the `ask_done` record has no question text; burst — 30 concurrent asks with a fixed per-request cost and cap for 3: no 5xx other than 503, spend never above cap, no reservation left. Run → FAIL. Implement → PASS. Commit `feat: JSON logs, request ids, LangSmith metadata, burst test`.

### Task 6: Web page

**Files:** Create `src/filings/api/static/index.html`, `app.js`, `style.css`. Modify `src/filings/api/app.py`. Test `tests/api/test_web.py`.

**Produces:** `GET /` serves the page, `/static/*` the assets, every response carries a CSP (`default-src 'self'`). Page: question box + example chips from `/companies`, live progress list from `node` events, answer text with `[F#]/[C#]` markers as links to the citation list, citations (snippet + "open filing" link only for `https://www.sec.gov/`), figures table from `metrics_table`, verified/declined badge, "Show reasoning" `<details>` (plan, sections searched, verify issues, node timings, models, tokens, latency, cached), 👍/👎 feedback, messages for 429/503. All untrusted strings via `textContent`; progress region `aria-live="polite"`; works in light and dark.

- [ ] Tests first: `/` returns HTML with the form, examples container and reasoning panel; `/static/app.js` served; CSP header present; app.js contains no `innerHTML`. Run → FAIL. Implement → PASS. Check visually in the browser pane against a stub service. Commit `feat: web page with streamed progress, citations and reasoning panel`.

### Task 7: Paid reranker adapter (Cohere)

**Files:** Modify `src/filings/retrieval/rerank.py`, `.env.example`. Test `tests/retrieval/test_rerank.py`.

**Produces:** `CohereReranker(model, api_key, client=None, timeout_s=30)`; `score()` POSTs `https://api.cohere.com/v2/rerank` with `Authorization: Bearer`, body `{model, query, documents}`, maps `results[].index → relevance_score` back to input order; raises on HTTP error. `make_reranker`: `cohere:<model>` → CohereReranker with `COHERE_API_KEY` (error if missing); Hugging Face id → LocalReranker; `none` → None.

- [ ] Tests first (`httpx.MockTransport`): reordered response maps back to input order; request carries the bearer header and model; empty input makes no call; HTTP 500 raises; `cohere:` routing and missing key error. Run → FAIL. Implement → PASS. Commit `feat: Cohere reranker behind the Reranker protocol`.

### Task 8: Container, CI, cache warm-up, runbook

**Files:** Create `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`, `docs/deploy.md`. Modify `docker-compose.yml`, `src/filings/cli.py`, `pyproject.toml`, `README.md`, `.env.example`. Test `tests/test_cli.py`.

**Produces:** `Dockerfile` (python:3.12-slim + uv, `ARG EXTRAS=""` — `local` for the dev stack, non-root user, HEALTHCHECK on `/health`, `uvicorn filings.api.app:create_app --factory --proxy-headers`, one worker); compose `api` service (`EXTRAS=local`, HF cache volume, depends on db); CI (pgvector service with `POSTGRES_DB=filings_test`, `uv sync`, `pytest -q`); `warm-cache` CLI runs the example questions through the service so they are cached; `docs/deploy.md` (managed Postgres + pgvector, container host, env, `FORWARDED_ALLOW_IPS`, ingest with paid embeddings, warm cache, spend cap); README serving section.

- [ ] Tests first: `warm_cache` asks every example once and reports cached/failed counts (fake service). Run → FAIL. Implement → PASS. Verify `docker compose build api` and `docker compose up` serve `/health` and `/` locally. Commit `feat: container, CI, cache warm-up and deploy runbook`.
