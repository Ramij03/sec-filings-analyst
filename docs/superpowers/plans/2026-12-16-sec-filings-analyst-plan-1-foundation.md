# SEC Filings Analyst: Plan 1 (Foundation: data, baseline, evals) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new repo that ingests 10 companies × 3 fiscal years of 10-K filings (exact XBRL facts + section-tagged text chunks) into Postgres + pgvector, answers questions with a naive RAG baseline, and scores it with an eval runner over a golden set.

**Architecture:** Python monolith, `src/` layout. Ingestion is a re-runnable CLI: EDGAR JSON APIs → facts table; 10-K HTML → Items → chunks → embeddings → chunks table. A deliberately naive baseline (vector top-k, stuff, answer) produces the first eval report. Plan 2 builds the LangGraph system against the same `Answer` type and eval runner.

**Tech Stack:** Python 3.12, uv, psycopg 3 + pgvector, httpx, BeautifulSoup, LangChain (`langchain-openai`, `langchain-text-splitters`, tiktoken), pydantic, pytest, Docker Postgres (`pgvector/pgvector:pg17`).

**Spec:** `docs/superpowers/specs/2026-12-16-sec-filings-analyst-design.md` (moves to the new repo in Task 1).

**Plan series:** Plan 1 = spec phases 0–2 (this file). Plan 2 = phases 3–4 (query graph, risk diff). Plan 3 = phases 5–6 (API hardening, UI, deploy). Each is written after the previous one lands, using what it learned.

**Repo location:** `/Users/ramijamal/Desktop/portfolio-automations/sec-filings-analyst` (new, outside the course repo; the session needs access to that folder).

## Global Constraints

- Python `>=3.12`, managed with `uv`; run everything with `uv run`.
- SEC: every request sends `User-Agent` from env `SEC_USER_AGENT` (name + contact email); client refuses to start without it. Never hard-code it.
- SEC: max 10 requests/second; client default 8/s. Endpoints: `https://data.sec.gov/submissions/CIK##########.json`, `https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json` (10-digit zero-padded CIK). No API key.
- Chat default `gpt-6-luna`; OpenAI calls pass `reasoning_effort="none"` when they pass `temperature` or tools. Claude (`claude-sonnet-5-5`) calls pass no `temperature`.
- Embeddings `text-embedding-3-small`, dimension 1536.
- All providers and models come from env (`src/filings/config.py`); no keys in code, logs or fixtures.
- SQL is parameterized only. Schema changes only via numbered files in `src/filings/db/migrations/`.
- Stable ids: chunks are identified by `content_hash` (sha256), facts by `(cik, metric, fiscal_year, fiscal_period, unit)`. Gold labels use these, never serial ids.
- Numbers in answers are checked with `filings.numbers` (Task 8); no other number parser.
- Tests that touch Postgres use `TEST_DATABASE_URL` and run against Docker Postgres; unit tests use fixtures and fakes, never the network or a paid API.

## Review Focus

1. **Ticker input variants** ("aapl", " MSFT ", "BRK.B"): normalized to uppercase, trimmed, `.`→`-`; unknown ticker raises `EdgarError("unknown ticker: X")`. Test in Task 2.
2. **A metric a company doesn't report** (JPM has no `gross_profit`): no row, no crash, gap listed in the ingest report. Test in Task 3.
3. **EDGAR 429/5xx/timeouts mid-ingest**: retried with backoff; if a ticker still fails, it is marked failed, the others continue, and a re-run picks it up with no duplicates. Test in Task 5.
4. **Number formats in answers** ("$391.0 billion", "391,035 million", "(1,234)", "12.5%", "fiscal 2024", "[F3]"): parsed to the right value; years and citation markers are not numbers. Test in Task 8.
5. **Amended or odd filings** (10-K/A, primary document not `.htm`): excluded from text ingestion; facts still take the latest filed value. Test in Task 2.

---

### Task 0: Spike (throwaway, no tests)

Answers three questions before the parser is written. Lives in `spike/` and is deleted after its notes are written.

**Files:**
- Create: `docs/spike-notes.md` (kept), `spike/*.py` (deleted at end)

- [ ] **Step 1:** Fetch `https://www.sec.gov/files/company_tickers.json` with the User-Agent; confirm it maps ticker → CIK for all 10 tickers (AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, JPM, WMT, XOM). If it doesn't, record the alternative source.
- [ ] **Step 2:** For each ticker, download companyfacts and record which us-gaap tag (from the `METRICS` list in Task 3) supplies each of the 15 metrics for the last 3 fiscal years. Write a coverage table (ticker × metric → tag or "missing") into `docs/spike-notes.md`. Add any tag a company uses that the list lacks.
- [ ] **Step 3:** Try `edgartools` on 3 filings (AAPL, JPM, XOM latest 10-K): does it return clean text for Items 1, 1A, 7, 7A without the table of contents? Try a plain BeautifulSoup + regex split on the same 3. Record which is cleaner and its license.
- [ ] **Step 4:** Write the decision in `docs/spike-notes.md`: `split_items` implementation = edgartools wrapper OR custom; final metric tag lists; ticker→CIK source. Delete `spike/`.

---

### Task 1: Repo scaffold, local Postgres, migrations

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `docker-compose.yml`, `README.md` (stub), `src/filings/__init__.py`, `src/filings/config.py`, `src/filings/db/connection.py`, `src/filings/db/migrate.py`, `src/filings/db/migrations/001_init.sql`, `tests/conftest.py`, `tests/db/test_migrate.py`
- Move: spec, this plan and `docs/spike-notes.md` into the new repo's `docs/`

**Interfaces:**
- Produces: `load_settings() -> Settings` (fields: `database_url`, `test_database_url`, `sec_user_agent`, `chat_model`, `embedding_model`, `embedding_dim: int`, `price_input_per_mtok: float`, `price_output_per_mtok: float`); `connect(url: str) -> psycopg.Connection` (pgvector registered, autocommit off); `migrate(conn) -> list[str]` (filenames newly applied); pytest fixtures `raw_test_conn` (connection to the test DB with `public` schema dropped and recreated) and `db` (migrated connection to the test DB, tables truncated per test).

- [ ] **Step 1: Scaffold** `git init`, `uv init --package`, add deps: `psycopg[binary] pgvector httpx beautifulsoup4 lxml langchain-openai langchain-anthropic langchain-text-splitters tiktoken pydantic python-dotenv`, dev: `pytest`. `docker-compose.yml` runs `pgvector/pgvector:pg17` on 5432 with databases `filings` and `filings_test`. `.env.example` lists every `Settings` field plus `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `LANGSMITH_*` with empty values. `.gitignore` covers `.env`, `.venv`, `__pycache__`.

- [ ] **Step 2: Write the failing test** `tests/db/test_migrate.py`

```python
def test_migrate_creates_schema_and_is_idempotent(raw_test_conn):
    applied = migrate(raw_test_conn)
    assert applied == ["001_init.sql"]
    tables = {r[0] for r in raw_test_conn.execute(
        "select table_name from information_schema.tables where table_schema='public'")}
    assert {"companies", "filings", "facts", "chunks", "query_log",
            "answer_cache", "schema_migrations"} <= tables
    assert migrate(raw_test_conn) == []
```
(`raw_test_conn` = connection to a freshly dropped-and-recreated `public` schema in the test DB.)

- [ ] **Step 3: Run** `docker compose up -d && uv run pytest tests/db -v`. Expected: FAIL (`migrate` not defined).

- [ ] **Step 4: Implement** `001_init.sql` exactly per spec 6.1, plus: `create extension if not exists vector`; `chunks.embedding vector(1536)`; `chunks.tsv tsvector generated always as (to_tsvector('english', text)) stored`; HNSW index `using hnsw (embedding vector_cosine_ops)`; GIN on `tsv`; btree on `chunks(accession, section)` and `facts(cik, metric, fiscal_year)`; `filings.fiscal_year` nullable int. `migrate` applies files in name order inside one transaction each and records them in `schema_migrations(filename pk, applied_at)`. `load_settings` reads env (python-dotenv), defaults per Global Constraints, raises on missing `database_url`.

- [ ] **Step 5: Run** `uv run pytest tests/db -v`. Expected: PASS.

- [ ] **Step 6: Commit** `git add -A && git commit -m "chore: scaffold repo, local postgres, migrations"`

---

### Task 2: EDGAR client and 10-K listing

**Files:**
- Create: `src/filings/ingest/__init__.py`, `src/filings/ingest/edgar_client.py`, `tests/ingest/test_edgar_client.py`, `tests/fixtures/submissions_sample.json` (trimmed real shape: `filings.recent` arrays)

**Interfaces:**
- Produces:
  - `class EdgarError(Exception)`
  - `@dataclass(frozen=True) FilingRef(accession: str, cik: str, form: str, filed_at: date, period_end: date, url: str)`
  - `class EdgarClient(user_agent: str, max_rps: float = 8.0, http: httpx.Client | None = None, timeout_s: float = 30.0)` with `cik_for_ticker(ticker: str) -> tuple[str, str]` (cik 10-digit, company name), `submissions(cik: str) -> dict`, `company_facts(cik: str) -> dict`, `get_document(url: str) -> str`
  - `list_10k_filings(submissions: dict, cik: str, limit: int) -> list[FilingRef]` (newest first)

- [ ] **Step 1: Write failing tests** (all using `httpx.MockTransport`)

```python
def test_refuses_empty_user_agent():
    with pytest.raises(EdgarError):
        EdgarClient(user_agent="")

def test_sends_user_agent_and_pads_cik(mock_http):  # records requests
    c = EdgarClient("Test tester@example.com", http=mock_http.client)
    c.company_facts("320193")
    req = mock_http.requests[-1]
    assert req.headers["User-Agent"] == "Test tester@example.com"
    assert str(req.url) == "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"

def test_retries_503_then_succeeds(mock_http_503_once):
    c = EdgarClient("T t@example.com", http=mock_http_503_once.client)
    assert c.submissions("320193")["cik"] == "320193"
    assert mock_http_503_once.calls == 2

def test_gives_up_after_3_attempts(mock_http_always_429):
    with pytest.raises(EdgarError):
        EdgarClient("T t@example.com", http=mock_http_always_429.client).submissions("1")

@pytest.mark.parametrize("raw,cik", [("aapl", "0000320193"), (" AAPL ", "0000320193"), ("brk.b", "0001067983")])
def test_ticker_normalized(raw, cik, mock_tickers):  # mock map has AAPL and BRK-B
    assert EdgarClient("T t@example.com", http=mock_tickers.client).cik_for_ticker(raw)[0] == cik

def test_unknown_ticker(mock_tickers):
    with pytest.raises(EdgarError, match="unknown ticker: ZZZZ"):
        EdgarClient("T t@example.com", http=mock_tickers.client).cik_for_ticker("zzzz")

def test_list_10k_excludes_amendments_and_non_html():
    subs = json.loads(Path("tests/fixtures/submissions_sample.json").read_text())
    refs = list_10k_filings(subs, "0000320193", limit=3)
    assert [r.form for r in refs] == ["10-K"] * 3
    assert all(r.url.endswith((".htm", ".html")) for r in refs)
    assert refs[0].filed_at > refs[1].filed_at
    assert refs[0].url.startswith("https://www.sec.gov/Archives/edgar/data/320193/")
```
Fixture includes a `10-K/A`, a `10-Q` and a 10-K whose primary document is `.txt`.

- [ ] **Step 2: Run** `uv run pytest tests/ingest/test_edgar_client.py -v`. Expected: FAIL (import error).

- [ ] **Step 3: Implement.** Throttle with a monotonic-clock minimum interval (`1/max_rps`). Retry on 429/5xx/timeouts: 3 attempts, backoff 1s, 2s (+ jitter). Ticker map from `https://www.sec.gov/files/company_tickers.json` (or the source Task 0 recorded), cached on the instance; normalize ticker `strip().upper().replace(".", "-")`. Document URL: `https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession without dashes}/{primaryDocument}`. `period_end` from `reportDate`.

- [ ] **Step 4: Run** tests. Expected: PASS.

- [ ] **Step 5: Commit** `git commit -am "feat: EDGAR client with throttle, retries, 10-K listing"`

---

### Task 3: XBRL facts: metric map, fiscal years, dedup

**Files:**
- Create: `src/filings/ingest/xbrl.py`, `tests/ingest/test_xbrl.py`, `tests/fixtures/companyfacts_sample.json` (hand-made, real shape: `facts.us-gaap.<Tag>.units.<unit>[] {start?, end, val, accn, fy, fp, form, filed}`)

**Interfaces:**
- Consumes: `FilingRef` (Task 2)
- Produces:
  - `METRICS: dict[str, tuple[str, list[str]]]`: canonical → (unit, ordered us-gaap tags). Start from the list below, corrected by Task 0's coverage table:
    `revenue` USD [RevenueFromContractWithCustomerExcludingAssessedTax, Revenues, SalesRevenueNet, RevenuesNetOfInterestExpense]; `cost_of_revenue` USD [CostOfRevenue, CostOfGoodsAndServicesSold]; `gross_profit` USD [GrossProfit]; `operating_income` USD [OperatingIncomeLoss]; `net_income` USD [NetIncomeLoss]; `eps_diluted` USD/shares [EarningsPerShareDiluted]; `r_and_d` USD [ResearchAndDevelopmentExpense]; `sga` USD [SellingGeneralAndAdministrativeExpense]; `total_assets` USD [Assets]; `total_liabilities` USD [Liabilities]; `stockholders_equity` USD [StockholdersEquity]; `cash` USD [CashAndCashEquivalentsAtCarryingValue]; `long_term_debt` USD [LongTermDebtNoncurrent, LongTermDebt]; `operating_cash_flow` USD [NetCashProvidedByUsedInOperatingActivities]; `capex` USD [PaymentsToAcquirePropertyPlantAndEquipment]
  - `@dataclass(frozen=True) Fact(cik: str, metric: str, xbrl_tag: str, value: Decimal, unit: str, fiscal_year: int, fiscal_period: str, period_end: date, accession: str)` (`fiscal_period` always `"FY"` in Plan 1)
  - `fiscal_year_map(company_facts: dict, filings: list[FilingRef]) -> dict[date, int]`
  - `extract_annual_facts(company_facts: dict, cik: str, fy_map: dict[date, int]) -> tuple[list[Fact], list[str]]` (facts, missing metric names)

**Why the fiscal-year logic matters:** in companyfacts, `fy` is the fiscal year *of the filing that reported the value*, not of the value itself: the FY2024 10-K reports FY2023 revenue with `fy=2024`. So a value's fiscal year comes from its period end date: `fy_map[end]`, where `fy_map` maps each 10-K's `period_end` to the `fy` carried by facts with that 10-K's `accn`.

- [ ] **Step 1: Write failing tests** (fixture covers: Apple-style September year end; a value restated in a later 10-K; a Q4-only duration value inside a 10-K; a company with only the 2nd revenue tag; no GrossProfit)

```python
def test_fiscal_year_from_period_end_not_filing_fy(sample):
    fy = fiscal_year_map(sample.facts, sample.filings)
    assert fy[date(2024, 9, 28)] == 2024 and fy[date(2023, 9, 30)] == 2023
    facts, _ = extract_annual_facts(sample.facts, "0000320193", fy)
    rev = {f.fiscal_year: f.value for f in facts if f.metric == "revenue"}
    assert set(rev) == {2023, 2024}

def test_latest_filed_value_wins_on_restatement(sample):
    facts, _ = extract_annual_facts(sample.facts, "0000320193", fiscal_year_map(sample.facts, sample.filings))
    ni_2023 = next(f for f in facts if f.metric == "net_income" and f.fiscal_year == 2023)
    assert ni_2023.value == Decimal("97000000000")      # restated value in fixture
    assert ni_2023.accession == sample.latest_accession

def test_quarter_length_durations_excluded(sample):
    facts, _ = extract_annual_facts(sample.facts, "0000320193", fiscal_year_map(sample.facts, sample.filings))
    assert all(f.value != Decimal("1111") for f in facts)  # the Q4-only value in fixture

def test_falls_back_to_next_tag_in_priority(sample_second_tag):
    facts, _ = extract_annual_facts(sample_second_tag.facts, "0000000001", fiscal_year_map(sample_second_tag.facts, sample_second_tag.filings))
    assert {f.xbrl_tag for f in facts if f.metric == "revenue"} == {"Revenues"}

def test_missing_metric_reported_not_raised(sample):
    _, missing = extract_annual_facts(sample.facts, "0000320193", fiscal_year_map(sample.facts, sample.filings))
    assert "gross_profit" in missing
```

- [ ] **Step 2: Run** `uv run pytest tests/ingest/test_xbrl.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement.** For each metric, take the first tag (in order) that has any qualifying value. Qualifying: `form == "10-K"`, `end in fy_map`, and for duration facts (`start` present) `350 <= (end - start).days <= 380` (covers 52/53-week years); instant facts (no `start`) qualify on `end` alone. Group by `end`; keep the entry with the latest `filed`. Values as `Decimal(str(val))`.

- [ ] **Step 4: Run** tests. Expected: PASS.

- [ ] **Step 5: Commit** `git commit -am "feat: XBRL metric map, fiscal-year mapping, dedup"`

---

### Task 4: 10-K Item splitting and chunking

**Files:**
- Create: `src/filings/ingest/sections.py`, `src/filings/ingest/chunking.py`, `tests/ingest/test_sections.py`, `tests/ingest/test_chunking.py`, `tests/fixtures/tenk_sample.html` (TOC listing Items 1, 1A, 7 with page numbers, then the real Items; heading variants `ITEM 1A.`, `Item 7:`, `Item&nbsp;7A`)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Section(item: str, title: str, text: str)`; `item` normalized like `"1"`, `"1A"`, `"7"`, `"7A"`
  - `split_items(html: str) -> list[Section]`
  - `@dataclass(frozen=True) Chunk(section: str, index: int, text: str, content_hash: str, token_count: int)`
  - `chunk_sections(sections: list[Section], accession: str, max_tokens: int = 700, overlap: int = 80) -> list[Chunk]`

- [ ] **Step 1: Write failing tests**

```python
def test_skips_table_of_contents():
    secs = {s.item: s for s in split_items(Path("tests/fixtures/tenk_sample.html").read_text())}
    assert {"1", "1A", "7", "7A"} <= set(secs)
    assert "supply chain disruption" in secs["1A"].text      # body text in fixture
    assert len(secs["1A"].text) > 500                        # not the one-line TOC entry

def test_heading_variants_normalized():
    items = [s.item for s in split_items(Path("tests/fixtures/tenk_sample.html").read_text())]
    assert "7A" in items and "Item 7A" not in items

def test_chunks_stay_inside_sections_and_are_bounded():
    secs = [Section("1A", "Risk Factors", "word " * 3000), Section("7", "MD&A", "other " * 50)]
    chunks = chunk_sections(secs, accession="0000320193-24-000123")
    assert {c.section for c in chunks} == {"1A", "7"}
    assert all(c.token_count <= 700 for c in chunks)
    assert not any("word" in c.text and "other" in c.text for c in chunks)

def test_content_hash_stable_and_scoped_to_accession():
    s = [Section("7", "MD&A", "same text")]
    a = chunk_sections(s, "A-1")[0].content_hash
    assert a == chunk_sections(s, "A-1")[0].content_hash
    assert a != chunk_sections(s, "A-2")[0].content_hash
```

- [ ] **Step 2: Run** `uv run pytest tests/ingest/test_sections.py tests/ingest/test_chunking.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement** `split_items` per Task 0's decision (edgartools wrapper or custom). If custom: HTML → text with BeautifulSoup (drop `<script>`/`<style>`, keep table text), find headings by regex `(?im)^\s*item\s+(\d{1,2}[a-c]?)[\.\:\s]`, and for each item keep the **last** occurrence whose following text runs > 500 chars (the TOC entry is short and comes first). `chunk_sections`: `RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name="cl100k_base", chunk_size=max_tokens, chunk_overlap=overlap)` per section; `content_hash = sha256(f"{accession}|{section}|{text}")`.

- [ ] **Step 4: Run** tests. Expected: PASS.

- [ ] **Step 5: Commit** `git commit -am "feat: 10-K item splitting and section-bounded chunking"`

---

### Task 5: Storage, embedder, ingestion CLI

**Files:**
- Create: `src/filings/db/queries.py`, `src/filings/ingest/embed.py`, `src/filings/ingest/pipeline.py`, `src/filings/cli.py`, `tests/ingest/test_pipeline.py`, `tests/fakes.py`
- Modify: `pyproject.toml` (script `ingest = "filings.cli:ingest_main"`)

**Interfaces:**
- Consumes: `EdgarClient`, `list_10k_filings`, `FilingRef` (Task 2); `fiscal_year_map`, `extract_annual_facts`, `Fact` (Task 3); `split_items`, `chunk_sections`, `Chunk` (Task 4); `db` fixture, `connect` (Task 1)
- Produces:
  - `class Embedder(Protocol): def embed(self, texts: list[str]) -> list[list[float]]`; `OpenAIEmbedder(model: str, batch_size: int = 100)`
  - `queries.py`: `upsert_company(conn, cik, ticker, name, fiscal_year_end_month: int)` (month of the latest 10-K `period_end`), `upsert_filing(conn, ref: FilingRef, fiscal_year: int | None)`, `upsert_facts(conn, facts: list[Fact]) -> int`, `existing_chunk_hashes(conn, hashes: list[str]) -> set[str]`, `insert_chunks(conn, accession: str, chunks: list[Chunk], embeddings: list[list[float]]) -> int`, `@dataclass ChunkHit(content_hash, accession, ticker, fiscal_year, section, text, score: float, filing_url)`, `vector_search(conn, embedding: list[float], k: int) -> list[ChunkHit]`
  - `@dataclass IngestReport(ok: list[str], failed: dict[str, str], missing_metrics: dict[str, list[str]], filings: int, facts: int, chunks_new: int)`
  - `ingest(tickers: list[str], years: int, client: EdgarClient, embedder: Embedder, conn) -> IngestReport`
  - `tests/fakes.py`: `FakeEdgar` (serves fixtures, can fail a given ticker), `FakeEmbedder` (deterministic 1536-dim vectors from a text hash; counts calls); pytest fixture `seeded_db` in `tests/conftest.py` = `db` after `ingest(["AAPL", "JPM"], 3, FakeEdgar(), FakeEmbedder(), db)`. FakeEdgar serves the Task 2–4 fixtures for AAPL and a JPM copy (no `GrossProfit`).

- [ ] **Step 1: Write failing tests** (against the `db` fixture)

```python
def test_ingest_then_rerun_is_noop(db):
    emb = FakeEmbedder()
    r1 = ingest(["AAPL"], 3, FakeEdgar(), emb, db)
    assert r1.ok == ["AAPL"] and r1.facts > 0 and r1.chunks_new > 0
    calls = emb.calls
    r2 = ingest(["AAPL"], 3, FakeEdgar(), emb, db)
    assert r2.chunks_new == 0 and emb.calls == calls                     # no re-embedding
    assert db.execute("select count(*) from facts").fetchone()[0] == r1.facts

def test_one_ticker_failing_does_not_stop_others(db):
    r = ingest(["AAPL", "JPM"], 3, FakeEdgar(fail={"JPM": EdgarError("429")}), FakeEmbedder(), db)
    assert r.ok == ["AAPL"] and "JPM" in r.failed

def test_missing_metrics_reported(db):
    r = ingest(["AAPL"], 3, FakeEdgar(), FakeEmbedder(), db)
    assert "gross_profit" in r.missing_metrics["AAPL"]

def test_vector_search_returns_metadata(db):
    ingest(["AAPL"], 3, FakeEdgar(), FakeEmbedder(), db)
    hits = vector_search(db, FakeEmbedder().embed(["supply chain disruption"])[0], k=3)
    assert len(hits) == 3 and hits[0].ticker == "AAPL" and hits[0].section
```

- [ ] **Step 2: Run** `uv run pytest tests/ingest/test_pipeline.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement.** Per ticker, in one transaction (rolled back on error, then recorded in `failed`): resolve CIK → submissions → `list_10k_filings(limit=years)` → companyfacts → `fiscal_year_map` → `extract_annual_facts` (keep only `fiscal_year`s of the listed filings) → upsert company/filings/facts → for each filing: document → `split_items` → `chunk_sections` → drop hashes already stored → embed the rest → `insert_chunks`. `upsert_facts`: `on conflict (cik, metric, fiscal_year, fiscal_period, unit) do update` set value/tag/accession. `insert_chunks`: `on conflict (content_hash) do nothing`. Log one structured line per ticker (counts, duration). `ingest_main` parses `--tickers ... --years N`, builds real client/embedder from `load_settings()`, prints the report, exits non-zero if any ticker failed.

- [ ] **Step 4: Run** tests. Expected: PASS.

- [ ] **Step 5: Real run** `uv run ingest --tickers AAPL MSFT NVDA AMZN GOOGL META TSLA JPM WMT XOM --years 3`. Expected: exit 0; 30 filings; facts ≈ 10 × 3 × (15 − missing); chunks in the thousands. Run it again: `chunks_new == 0`.

- [ ] **Step 6: Spot check** by hand: AAPL, JPM, XOM revenue and net income for the latest fiscal year in `facts` match the income statement in the filing (open `filings.url`). Record the check in `docs/spike-notes.md`.

- [ ] **Step 7: Commit** `git commit -am "feat: ingestion pipeline, storage, CLI"`

---

### Task 6: Shared `Answer` type and naive baseline

**Files:**
- Create: `src/filings/answer.py`, `src/filings/llm.py`, `src/filings/baseline/naive.py`, `tests/baseline/test_naive.py`

**Interfaces:**
- Consumes: `vector_search`, `ChunkHit` (Task 5); `Embedder` (Task 5)
- Produces:
  - `@dataclass Citation(id: str, kind: Literal["fact", "chunk"], ref: str, filing_url: str, section: str | None, snippet: str)` (`ref` = content_hash or fact key)
  - `@dataclass Answer(text: str, citations: list[Citation], abstained: bool, retrieved_chunk_hashes: list[str], input_tokens: int, output_tokens: int, latency_ms: int)`
  - `chat_model(settings) -> BaseChatModel` (applies the Global Constraints' model rules)
  - `baseline_answer(question: str, conn, llm: BaseChatModel, embedder: Embedder, k: int = 5) -> Answer`

The baseline reuses the section-split chunks but ignores section/ticker/year metadata: vector top-k, all chunks into one prompt, answer with `[C1]..[Ck]` markers. Reusing the better chunks makes the baseline *stronger*, so the gap Plan 2 reports is conservative.

- [ ] **Step 1: Write failing tests** (seed DB via `ingest` with fakes; LLM = `FakeListChatModel(responses=["Revenue rose [C1]."])`)

```python
def test_baseline_returns_retrieved_and_cited_chunks(seeded_db):
    a = baseline_answer("How did Apple's revenue change?", seeded_db, FakeListChatModel(responses=["Revenue rose [C1]."]), FakeEmbedder(), k=5)
    assert len(a.retrieved_chunk_hashes) == 5
    assert [c.id for c in a.citations] == ["C1"] and a.citations[0].ref == a.retrieved_chunk_hashes[0]
    assert a.abstained is False and a.latency_ms >= 0

def test_baseline_prompt_contains_retrieved_chunk_text(seeded_db):
    spy = SpyChatModel(reply="ok")            # defined in tests/fakes.py; records the last prompt string
    baseline_answer("supply chain", seeded_db, spy, FakeEmbedder(), k=2)
    hits = vector_search(seeded_db, FakeEmbedder().embed(["supply chain"])[0], k=2)
    assert all(h.text[:50] in spy.last_prompt for h in hits)
```

- [ ] **Step 2: Run** `uv run pytest tests/baseline -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Citations = markers parsed from the answer (`\[C(\d+)\]`) mapped to hits; token counts from `usage_metadata` (0 if absent).
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -am "feat: Answer type and naive RAG baseline"`

---

### Task 7: Golden set

**Files:**
- Create: `eval/__init__.py`, `eval/golden_schema.py`, `eval/generate_numeric.py`, `eval/find_chunks.py`, `eval/golden/numeric.jsonl`, `eval/golden/narrative.jsonl`, `eval/golden/compare.jsonl`, `eval/golden/abstain.jsonl`, `tests/eval/test_golden.py`

**Interfaces:**
- Consumes: `facts` table, `vector_search` (Task 5)
- Produces:
  - `ExpectedValue(ticker: str, metric: str, fiscal_year: int, value: Decimal, unit: str)`
  - `GoldenItem(id: str, kind: Literal["numeric", "narrative", "compare", "abstain"], question: str, expected_values: list[ExpectedValue] = [], gold_chunk_hashes: list[str] = [], gold_sections: list[str] = [], reference_answer: str | None = None, should_abstain: bool = False)` (pydantic)
  - `load_golden(dir: Path = Path("eval/golden")) -> list[GoldenItem]`
  - `generate_numeric_questions(conn, n: int = 60, seed: int = 7) -> list[GoldenItem]`

- [ ] **Step 1: Write failing tests**

```python
def test_numeric_generation_is_deterministic_and_grounded(seeded_db):
    a = generate_numeric_questions(seeded_db, n=10, seed=7)
    assert [i.id for i in a] == [i.id for i in generate_numeric_questions(seeded_db, n=10, seed=7)]
    for item in a:
        for ev in item.expected_values:
            row = seeded_db.execute("select value from facts f join companies c using (cik) where c.ticker=%s and metric=%s and fiscal_year=%s",
                                    (ev.ticker, ev.metric, ev.fiscal_year)).fetchone()
            assert row[0] == ev.value

def test_all_golden_files_load_and_ids_unique():
    items = load_golden()
    assert len({i.id for i in items}) == len(items)
    assert all(i.should_abstain for i in items if i.kind == "abstain")
    assert all(i.gold_chunk_hashes for i in items if i.kind == "narrative")
```

- [ ] **Step 2: Run** `uv run pytest tests/eval/test_golden.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the schema and generator. Templates (single-value and two-year change), using company name and a human label per metric (`revenue` → "revenue", `eps_diluted` → "diluted EPS"); ids `num-{ticker}-{metric}-{year}`. `find_chunks.py "<query>" [--ticker T] [--year Y] [--section 1A]` prints top hits with `content_hash`, for labeling.
- [ ] **Step 4: Generate and write data.** `uv run python -m eval.generate_numeric > eval/golden/numeric.jsonl` (60). Hand-write with `find_chunks.py`: 40 narrative (each with gold hashes + sections), 30 compare (multi-year/multi-company; numeric ones carry `expected_values`, narrative ones gold hashes), 20 abstain (company not ingested, year not ingested, forecast, investment advice, nonsense). Spread across all 10 tickers.
- [ ] **Step 5: Run** tests. Expected: PASS.
- [ ] **Step 6: Commit** `git commit -am "feat: golden set (numeric generated, narrative/compare/abstain labeled)"`

---

### Task 8: Number parsing, scoring, judge, eval runner, baseline report

**Files:**
- Create: `src/filings/numbers.py`, `eval/scoring.py`, `eval/judge.py`, `eval/run_eval.py`, `tests/test_numbers.py`, `tests/eval/test_scoring.py`, `eval/reports/` (committed reports)

**Interfaces:**
- Consumes: `Answer` (Task 6), `GoldenItem`, `load_golden` (Task 7), `baseline_answer` (Task 6)
- Produces:
  - `extract_numbers(text: str) -> list[Decimal]` and `matches_any(value: Decimal, candidates: list[Decimal], rel_tol: Decimal = Decimal("0.005")) -> bool` (Plan 2's verify node uses these)
  - `recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float`, `mrr(retrieved, gold) -> float`
  - `@dataclass ItemScore(id, kind, numeric_correct: bool | None, recall_at_5: float | None, mrr: float | None, abstain_correct: bool | None, faithfulness: float | None, latency_ms: int, cost_usd: float)`
  - `score_item(item: GoldenItem, answer: Answer, cited_texts: list[str], judge: Callable | None) -> ItemScore`
  - `judge_faithfulness(answer_text: str, cited_texts: list[str], llm: BaseChatModel) -> float` (0–1, structured output)
  - `run_eval(system: Callable[[str], Answer], items: list[GoldenItem], name: str, out_dir: Path) -> dict` writing `{timestamp}-{name}.json` and `.md`
  - CLI: `uv run python -m eval.run_eval --system baseline [--subset smoke|all] [--no-judge]`

- [ ] **Step 1: Write failing tests** (`numeric_item`, `abstain_item`, `answer` are small builders at the top of `tests/eval/test_scoring.py`)

```python
@pytest.mark.parametrize("text,expected", [
    ("Revenue was $391.0 billion", [Decimal("391000000000")]),
    ("revenue of $391,035 million", [Decimal("391035000000")]),
    ("a loss of (1,234) million", [Decimal("-1234000000")]),
    ("$1.2 trillion", [Decimal("1200000000000")]),
    ("$1.2B and $350M", [Decimal("1200000000"), Decimal("350000000")]),
    ("margin was 12.5%", [Decimal("12.5")]),
    ("diluted EPS of $6.08", [Decimal("6.08")]),
    ("In fiscal 2024 revenue grew [F3] [C12]", []),
])
def test_extract_numbers(text, expected):
    assert extract_numbers(text) == expected

def test_matches_any_tolerates_rounding():
    assert matches_any(Decimal("391035000000"), [Decimal("391000000000")])
    assert not matches_any(Decimal("391035000000"), [Decimal("383000000000")])

def test_numeric_item_scored_correct_only_if_all_expected_present():
    item = numeric_item(values=[Decimal("391035000000"), Decimal("383285000000")])
    assert score_item(item, answer("from $383.3 billion to $391.0 billion"), [], None).numeric_correct
    assert not score_item(item, answer("rose to $391.0 billion"), [], None).numeric_correct

def test_recall_and_mrr():
    assert recall_at_k(["a", "b", "c"], ["c", "z"], k=5) == 0.5
    assert mrr(["a", "b", "c"], ["c"]) == pytest.approx(1 / 3)

def test_abstain_scoring():
    assert score_item(abstain_item(), answer("I can't answer that", abstained=True), [], None).abstain_correct
    assert not score_item(abstain_item(), answer("Revenue will be $500B"), [], None).abstain_correct
```

- [ ] **Step 2: Run** `uv run pytest tests/test_numbers.py tests/eval -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `extract_numbers`: strip citation markers `\[[FC]\d+\]` first; regex for optional `$`, optional `(`, digits with commas/decimal, optional `)`, optional scale word/suffix (`thousand|million|billion|trillion|K|M|B|T`); parentheses → negative; `%` keeps the percent value; skip bare 4-digit integers 1900–2100 with no `$`, scale or `%` (years). Scoring per kind: numeric/compare-with-values → all expected values `matches_any` the answer's numbers; narrative → recall@5 + MRR on `retrieved_chunk_hashes`; abstain → `answer.abstained` or text matches a small refusal pattern list; faithfulness via judge for non-abstain answers when enabled. Cost = tokens × `price_*_per_mtok`. Report: per-kind accuracy, mean recall@5, MRR, abstain precision/recall, mean faithfulness, p50/p95 latency, total and per-question cost, plus failures listed. `smoke` subset = first 5 of each kind.
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Run baseline** `uv run python -m eval.run_eval --system baseline --subset all`. Expected: report files written; numbers are whatever they are (the baseline is supposed to be weak, especially on numeric, compare and abstain).
- [ ] **Step 6: README.** Add: one-paragraph intro, local setup (`docker compose up -d`, `uv sync`, `.env`, `uv run ingest ...`, `uv run python -m eval.run_eval ...`), and a "Results" table with the baseline row filled.
- [ ] **Step 7: Commit** `git add -A && git commit -m "feat: eval runner, scoring, baseline report"`

---

## Done when (Plan 1)

- `uv run pytest` green (DB tests with Docker running).
- 10 tickers × 3 years ingested; re-run is a no-op; spot checks recorded.
- ~150 golden items committed; baseline report committed and in the README.
- Next: write Plan 2 (query graph) against `Answer`, `filings.numbers`, `vector_search` and `run_eval`.
