# Spike notes (Task 0), 2026-12-16

Real SEC data for the 10 planned tickers, checked before the first ingest.

## Ticker → CIK
`https://www.sec.gov/files/company_tickers.json` works for all tickers.
**XOM** now maps to *ExxonMobil Holdings Corp* (CIK 2115436), a new holding company with no 10-K yet (only S-8 POS / 8-K);
the 10-Ks are still under Exxon Mobil Corp (CIK 34088). Decision: replace XOM with **CVX** (Chevron, CIK 93410), same sector.

## 10-K listing
`filings.recent` is not enough for heavy filers: JPM had 1 10-K in `recent` (73 older pages of ~2,000 filings each),
META had 2. Decision: page `filings.files` until enough 10-Ks are found (`ten_k_filings`).

## XBRL facts: coverage (latest 3 fiscal years)
Gaps that are real (the company does not report that line):
- GOOGL, META, WMT, AMZN: no `gross_profit`. AMZN, WMT: no `total_liabilities`. AMZN, WMT: no `r_and_d`.
- MSFT, GOOGL, META, AMZN: no single `sga` line (sales & marketing and G&A are separate).
- JPM (bank): no cost of revenue, gross profit, operating income, R&D, SG&A, capex.

Fixed: NVDA and AMZN report capex as `PaymentsToAcquireProductiveAssets` → added as fallback tag.

## Spot checks against the income statement (latest 10-K)
| Company | Metric | facts table | 10-K income statement |
|---|---|---|---|
| AAPL FY2026 | revenue | 478.8B (`RevenueFromContractWithCustomerExcludingAssessedTax`) | Total net sales $478,834M ✓ |
| JPM FY2025 | revenue | 182.4B (`Revenues`) | Total net revenue $182,447M ✓ (`RevenuesNetOfInterestExpense` has the same value) |
| CVX FY2025 | revenue | 189.0B (`Revenues`) | "Total Revenues and Other Income … 189,031" ✓ (sales and other operating revenues alone: $184,432M; no golden question asks CVX revenue) |
| CVX FY2025 | net income | 12.3B | Net income attributable to Chevron $12,299M ✓ |
| WMT FY2026 | revenue | 713.2B (`Revenues`) | Total revenues $713,163M ✓ (FY2025 680,985 ✓, FY2024 648,125 ✓) |
| WMT FY2026 | net income | 21.9B | Consolidated net income attributable to Walmart $21,893M ✓ |

Fixed by the CVX/WMT check: `RevenueFromContractWithCustomerExcludingAssessedTax` was first in priority and gave Walmart's
*net sales* (706,413, no membership income). `Revenues` (the total line) now comes first.

## Item splitting
- AAPL: all 23 Items found with clean titles; Item 1A 86k chars, Item 7 17.5k chars. Page footers ("Apple Inc. | 2026 Form 10-K | 21") remain in text: harmless.
- JPM: annual-report style. Items 7, 7A and 8 are one-line "refer to" pointers; MD&A, risk management and financial statements
  sit inside **Item 15** (~1M chars). Consequence for Plan 2: a section filter on "7" finds nothing for JPM; the planner must
  fall back to no section filter (or Item 15) when the requested section is tiny.
- edgartools not tried: the custom splitter handled both styles after the review fixes, so no new dependency.

## After the first real ingest
- **Page headers:** MSFT prints a bare "Item 1A" header on every page; the splitter kept one page per section
  (Risk Factors = 2 chunks). Fixed: consecutive headings of the same Item merge into one section. MSFT 1A is now 81k chars.
- **Where MD&A lives varies:** JPM → Item 15, CVX → Item 14 ("Financial Table of Contents"), NVDA financial statements → Item 15.
  Text is captured either way; Plan 2 must treat section filters as a hint, not a hard filter.
- **Gemini free tier:** embeddings are limited to 30k tokens/minute *and* 1,000 requests/day (each chunk counts as one).
  The full corpus is ~4,400 chunks, so about 4–5 days on the free tier.

## Real ingest (local embeddings)
- Gemini free embeddings stopped at 1,000 requests/day → switched to the free local Hugging Face model
  `Alibaba-NLP/gte-modernbert-base` (768 dims zero-padded to 1536, 8k context). Probe on the 20 longest chunks:
  max 726 model tokens (no truncation); appending text changes the vector (tail is read). ~25 chunks/s on Apple MPS.
- 10 tickers × 3 years: 30 filings, 379 facts, 5,181 chunks in ~4 minutes. Re-run: `chunks_new = 0`.
- A laptop sleeping mid-run freezes DNS lookups (no timeout applies); run long ingests under `caffeinate -i`.
- Revenue (and every other metric) uses one XBRL tag per company across all three years, so "change" questions compare like with like.
