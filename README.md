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
