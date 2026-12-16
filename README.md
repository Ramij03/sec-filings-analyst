# SEC Filings Analyst

Ask questions about public companies and get answers from their SEC 10-K filings, with **exact numbers and citations**.
Numbers come from the SEC's XBRL data through SQL, never from the language model. Explanations come from the filing text
through retrieval. Every change is measured against a golden question set.

> Status: Plan 1 (data, naive baseline, evals). The LangGraph system (plan → fetch → answer → verify) is Plan 2.
> Design: [`docs/superpowers/specs/2026-12-16-sec-filings-analyst-design.md`](docs/superpowers/specs/2026-12-16-sec-filings-analyst-design.md)

## Local setup

```bash
docker compose up -d          # Postgres 17 + pgvector on localhost:5433
uv sync --extra local        # --extra local: free local Hugging Face embeddings (torch)
cp .env.example .env          # set SEC_USER_AGENT ("<app name> <contact email>") and GEMINI_API_KEY (or OPENAI_API_KEY)
uv run pytest                 # unit + DB tests, no network, no paid APIs
```

## Ingest

```bash
uv run ingest --tickers AAPL MSFT NVDA AMZN GOOGL META TSLA JPM WMT XOM --years 3
```

Re-running is safe: facts are upserted and chunks are keyed by content hash, so nothing is duplicated or re-embedded.

## Evaluate

```bash
uv run python -m evals.run_eval --system baseline --subset smoke   # 5 questions per kind
uv run python -m evals.run_eval --system baseline --subset all     # full golden set
```

Reports land in `evals/reports/` as JSON and Markdown.

## Results

| System | Numeric acc. | Recall@5 | MRR | Abstain recall | False abstain | Faithfulness | p50 latency | Cost / question |
|---|---|---|---|---|---|---|---|---|
| Naive RAG baseline | pending first real run | | | | | | | |
