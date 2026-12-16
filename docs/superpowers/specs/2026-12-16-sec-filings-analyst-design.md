# SEC Filings Analyst: Design

Date: 2026-12-16. Status: draft for approval.
Lives here for now; moves to its own repo (`sec-filings-analyst/docs/`) when that repo is scaffolded.

## 1. Intent

A portfolio project aimed at **AI engineer roles**. Users ask questions about public companies; the system answers from official SEC filings (10-K) with **exact numbers and citations**, including how things changed over time.

What a reviewer should take away: this person builds RAG that is *measured, traceable and reliable*, not a demo that chats with PDFs. The proof is an eval report with a naive baseline, per-step scores and an ablation table.

Example questions:
- "What was Apple's revenue in FY2024 vs FY2023?" (numbers)
- "What did Microsoft say drove cloud growth?" (narrative)
- "What new risks did Nvidia add in its latest 10-K?" (comparison over time)
- "Compare Amazon and Walmart operating margin over 3 years." (multi-company numbers)

## 2. Goals, non-goals, anti-goals

**Goals**
- Answer numeric, narrative and comparison questions over ~10 companies × 3 fiscal years of 10-Ks.
- Every number traceable to an XBRL fact; every claim cites a filing section.
- Says "I don't know" when the answer isn't in the data.
- Eval suite with per-node scores, a naive-RAG baseline, cost and latency.
- Public live demo that cannot run up a large bill.

**Non-goals (v1)**
- Earnings-call transcripts (not on EDGAR; licensing).
- 10-Q / quarterly data (design allows it; add after v1).
- Live ingestion of new filings, user accounts, investment advice.
- Coverage of all public companies.

**Anti-goals (failure even if it "works")**
- Any number in an answer that does not come from an XBRL fact or a cited chunk.
- A free-roaming agent path that can't be evaluated step by step.
- Infra theatre: microservices, Kubernetes, a separate vector DB, queues.
- A demo that is slow, breaks, or gets expensive when a recruiter clicks it.

## 3. Constraints

- **Stack:** Python 3.12, uv, LangChain + LangGraph (what the course repo uses), FastAPI, pytest.
- **Models:** configurable via LangChain. Defaults from the course repo: `gpt-6-luna` (chat), `text-embedding-3-small` (embeddings), `claude-sonnet-5-5` as fallback. OpenAI calls need `reasoning_effort="none"` to accept temperature or tools; Sonnet 5.5 rejects a non-default temperature.
- **SEC EDGAR (verified 2026-12-16 on sec.gov):**
  - No API key. Must send a `User-Agent` with a name and contact email, read from env var `SEC_USER_AGENT` (never hard-coded).
  - Max 10 requests/second; client throttles itself below that.
  - Endpoints: `data.sec.gov/submissions/CIK##########.json`, `data.sec.gov/api/xbrl/companyfacts/CIK##########.json` (10-digit zero-padded CIK). No CORS, so all calls are server-side.
  - XBRL API holds only standard-taxonomy facts (us-gaap, dei, ...), not company custom tags.
- **Providers:** built for paid APIs (user decision, 2026-12-16); keys added at launch via env vars. See 6.7.

## 4. Sizing

- Data: ~30 filings → roughly 10–20k chunks, a few thousand facts. Tiny; one Postgres handles it.
- Traffic: tens of users/day, spikes to a few hundred if posted on LinkedIn. ~1 request/sec peak.
- Down for an hour: no harm. Wrong number: reputational harm, the main risk. No personal data stored beyond IP-based rate limiting and question logs.

## 5. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Fixed router pipeline (classify → SQL or RAG) | Cheap, easy to eval, but looks basic. |
| B | Free LangGraph agent with tools | Shows agents, but hard to eval, slower, can skip the exact-number tool and guess. |
| **C** | **Structured LangGraph graph: plan → fetch → answer → verify** | **Chosen.** Shows multi-step reasoning and self-checking, stays deterministic, each node scorable. ~1 week more than A. |

Dropped: fine-tuning, GraphRAG, multi-agent (no gain for this problem).

## 6. Architecture

```
                ┌───────────── offline (CLI, re-runnable) ─────────────┐
 SEC EDGAR ───► │ fetch filings + companyfacts → parse → map → embed   │ ──► Postgres + pgvector
                └──────────────────────────────────────────────────────┘
                                                                              ▲
 Web UI ──► FastAPI /ask ──► LangGraph:                                       │
                              plan ─► fetch_metrics (SQL) ─┐                  │
                                   └► retrieve_text (hybrid + rerank) ─┤ ◄────┘
                                                            ▼
                                                        generate ─► verify ─► respond
                                                            ▲           │ fail (max 1 retry)
                                                            └───────────┘ then abstain
```

One deployable backend (monolith), one database, ingestion as a CLI.

### 6.1 Data model (Postgres)

- `companies(cik PK, ticker UNIQUE, name, fiscal_year_end_month)`
- `filings(accession PK, cik FK, form, fiscal_year, period_end, filed_at, url, ingested_at)`
- `facts(cik FK, metric, xbrl_tag, value NUMERIC, unit, fiscal_year, fiscal_period, period_end, accession FK, UNIQUE(cik, metric, fiscal_year, fiscal_period, unit))`
- `chunks(id, accession FK, section, chunk_index, text, embedding VECTOR, tsv TSVECTOR GENERATED, content_hash UNIQUE)`; HNSW index on `embedding`, GIN on `tsv`, btree on `(accession, section)`
- `query_log(id, question, plan JSONB, answer, verified BOOL, latency_ms, tokens, cost_usd, feedback, created_at)`
- `answer_cache(key PK, response JSONB, created_at)`; key = hash(normalized question + data version + prompt version)

Schema changes go in numbered SQL migration files.

### 6.2 Ingestion (CLI: `ingest --tickers ... --years ...`)

1. Resolve ticker → CIK; list 10-K filings from the submissions endpoint.
2. **Facts:** download companyfacts, map to canonical metrics (below), dedupe, upsert.
3. **Text:** download the primary 10-K document, strip HTML, split by Item, chunk, embed, upsert.
4. Idempotent: upsert keyed by `accession` and `content_hash`; re-running changes nothing.

**Metric mapping.** Companies tag the same metric differently (e.g. revenue appears as `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet`). A small hand-curated dictionary maps ~15 canonical metrics (revenue, gross_profit, operating_income, net_income, eps_diluted, total_assets, cash, long_term_debt, opex, r_and_d, capex, operating_cash_flow, ...) to an ordered list of us-gaap tags; first tag present wins. The planner only ever sees canonical names, never raw tags. Ratios (margins, growth) are computed in code from facts, not by the LLM.

**Duplicate facts.** The same value is re-reported in later filings. Rule: keep annual (`fp=FY`, form 10-K) values; one row per (cik, metric, fiscal_year, unit); the latest filing wins, which takes restatements.

**Fiscal periods.** "2024" means the company's fiscal year 2024 as its 10-K labels it. Caution: in companyfacts, `fy` is the fiscal year of the *filing* that reported a value (the FY2024 10-K reports FY2023 revenue with `fy=2024`), so a value's fiscal year is taken from its period end date, matched to the 10-K that ends on that date. Apple, Nvidia, Walmart and others do not end in December, so every answer shows the period end date.

**Section splitting.** Split on 10-K Item headings (1, 1A, 7, 7A, 8, ...). Item headings also appear in the table of contents; skip the TOC (take the last occurrence of each heading, or the first after the TOC block). Chunks ~500–800 tokens with small overlap, never crossing an Item boundary, each tagged with `section`.

### 6.3 Query graph (LangGraph)

1. **plan**: LLM structured output, validated with Pydantic:
   `QueryPlan{ tickers[], fiscal_years[], intent: metric|narrative|compare|out_of_scope, metrics[canonical], sections[], sub_questions[] }`.
   Tickers checked against `companies`; unknown company or out-of-range year → abstain with a helpful message. Questions asking for forecasts or advice → `out_of_scope`.
2. **fetch_metrics**: SQL over `facts` for (tickers × years × metrics); computed ratios added in code. Each value carries its accession and tag.
3. **retrieve_text**: per (ticker, year, section), run in parallel: hybrid search = pgvector similarity + Postgres full-text, fused with reciprocal rank fusion → reranker → top k. Filtering by ticker/year/section is the main quality lever.
4. **generate**: answer with inline citation ids (`[F3]` for a fact, `[C7]` for a chunk). The prompt says numbers come only from facts or cited chunks. Retrieved filing text is wrapped and treated as data, not instructions.
5. **verify**: deterministic first.
   - Every citation id exists.
   - Every number in the answer normalizes (units, %, billions, rounding tolerance) to a fact value or appears in a cited chunk.
   - Narrative claims: LLM judge checks support against cited chunks (can be turned off for cost).
   - Fail → one retry of `generate` with the failure reasons; fail again → abstain ("I can't answer that reliably from the filings") and show what was found.
6. **respond**: `{answer, citations[{id, filing_url, section, snippet}], metrics_table, plan, verified, trace_id}`.

**Comparison over time (risk diff):** for `compare` on Item 1A, split both years into paragraphs, match across years by embedding similarity: unmatched new = added, unmatched old = removed, matched but low similarity = reworded. Deterministic matching; the LLM only summarizes the result. Phase 4.

### 6.4 API and serving

- `POST /ask` (streams the answer), `POST /feedback`, `GET /health`, `GET /companies`.
- Per-IP rate limit, a global daily LLM spend cap (reads `query_log.cost_usd`; when reached → cached answers and example questions only), answer cache, request timeout.
- Every LLM call: timeout, retries with backoff, fallback model, token budget.
- No auth (public demo); secrets only in env.

### 6.5 Observability

LangSmith tracing per node; structured JSON logs with request id; per request: latency, tokens, cost, verified flag, written to `query_log`.

### 6.6 UI

Minimal web page: question box, example questions, streamed answer with clickable citations (opens the SEC filing section), a metrics table, and a "show reasoning" panel showing the plan and verify result. That panel is what an AI-engineer reviewer will look at.

### 6.7 Providers and cost controls

Built for **paid production providers**; nothing is shaped around free tiers. Every provider sits behind config (env vars), so keys are added at launch without code changes, and development can run on cheap or local stand-ins.

| Concern | Production default | Dev stand-in |
|---|---|---|
| Chat model | strongest model that passes evals within latency target; second provider as fallback | same, or cheapest model |
| Embeddings | `text-embedding-3-small` (switch to a larger model only if eval shows gain) | same |
| Reranker | paid rerank API (e.g. Cohere Rerank), behind a small `Reranker` interface | local cross-encoder |
| Database | managed Postgres with pgvector, backups on | Docker Postgres + pgvector |
| Hosting | managed container host for the API, separate host for the web UI | local |
| Tracing | LangSmith | LangSmith free / off |

Cost controls stay because they are production practice, not free-tier hacks: answer cache, per-IP rate limit, a configurable daily spend cap (alert first, then degrade to cached answers), token budgets per request, and cost per question logged and reported in evals. LLM judge in `verify` is on in production (configurable).

## 7. Evaluation (the centrepiece)

**Golden set (~150 questions, versioned JSONL in repo)**
- ~60 numeric: **generated automatically from XBRL facts** (templates × companies × metrics × years). Objective ground truth, cheap to grow.
- ~40 narrative: hand-written, each with gold `section` and gold chunk ids.
- ~30 compare: multi-year and multi-company.
- ~20 abstain: company not ingested, year not ingested, forecasts, advice, nonsense.

**Scores, per node**
| Node | Metric |
|---|---|
| plan | exact match on tickers / years / intent / metrics |
| retrieve_text | recall@k and MRR on gold chunks |
| fetch + generate | numeric exact match (with tolerance) |
| generate | faithfulness and citation precision (LLM judge, spot-checked by hand) |
| whole system | answer correctness, abstain precision/recall, p50/p95 latency, cost per question |

**Baseline and ablations**: naive RAG (fixed-size chunks, vector top-k, stuff and answer, no planner) vs full system, plus ablations: + section filter, + hybrid, + rerank, + verify. Results table goes in the README.

**Running it**: `uv run eval` writes a JSON + markdown report. CI runs unit tests and deterministic checks on every push; the LLM eval runs on demand / nightly with a small subset, and fails if a headline score drops by more than a set margin from the last saved baseline.

## 8. Repo layout

```
sec-filings-analyst/
  src/filings/
    ingest/      edgar_client.py, xbrl.py (+ metric map), sections.py, chunking.py
    retrieval/   hybrid.py, rerank.py
    graph/       state.py, nodes/ (plan, fetch_metrics, retrieve_text, generate, verify), graph.py
    api/         main.py
    db/          migrations/*.sql, queries.py
    config.py
  eval/          golden/*.jsonl, generate_numeric.py, run_eval.py, baseline.py, reports/
  tests/
  web/
  docker-compose.yml   (Postgres + pgvector for local dev)
  README.md            architecture diagram, eval table, demo GIF, decision records
```

## 9. Phases

| # | Phase | Done when |
|---|---|---|
| 0 | Spike (1–2 days): try `edgartools` vs raw EDGAR for download + section parsing; check metric map on all 10 companies | We know whether to use the library; map covers all 15 metrics × 10 companies or gaps are listed |
| 1 | Data layer: schema, ingestion CLI, 10 companies × 3 years | Counts and spot checks pass; re-run is a no-op |
| 2 | Eval first: golden set + naive baseline + eval runner | Baseline scores recorded |
| 3 | Graph C: plan, fetch, hybrid retrieval, rerank, generate, verify | Beats baseline; ablation table filled |
| 4 | Risk diff feature | Diff questions pass their eval slice |
| 5 | API hardening: rate limit, spend cap, cache, tracing, health | Load test of a burst does not exceed cap or crash |
| 6 | UI, deploy, README, demo GIF | Live link works from a fresh browser |

Rough size: 4–5 weeks part-time.

## 10. Decision records (short)

1. **Postgres + pgvector, not a dedicated vector DB.** Data is small; one DB holds facts, chunks, full-text and logs; SQL filters on ticker/year/section are first-class. Revisit at millions of chunks.
2. **Structured graph, not a free agent.** Predictable steps → per-node evals and debuggable traces. Cost: less "agentic" flash.
3. **Numbers from XBRL, never from the LLM.** The LLM explains; code fetches and computes. Cost: limited to standard-taxonomy facts.

## 11. Deliberately deferred

Queues/workers (ingestion is a batch CLI), auth/accounts, horizontal scaling, separate vector DB, 10-Q, transcripts, scheduled ingestion. Revisit if coverage grows past ~100 companies or traffic passes ~10 req/s.

## 12. Calls made by Claude (check these)

- Postgres + pgvector instead of Chroma.
- 10 companies × last 3 fiscal years, 10-K only. Proposed tickers: AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, JPM, WMT, XOM (sector mix; JPM tests bank-style statements).
- Fiscal year = XBRL `fy`; period end always shown.
- Verify: max 1 retry, then abstain.
- New separate repo, not inside the course repo.
- Spike `edgartools` before writing a custom parser.
- Paid providers in production behind config; local/cheap stand-ins only for development. Reranker default: paid rerank API.

## 13. Left to the builder

Which hosting providers, chunk size tuning, UI framework, exact prompts, rate-limit numbers, the daily spend cap value.
