"""Ingest tickers: SEC facts + 10-K text -> Postgres. Safe to re-run; one ticker failing never stops the rest."""
import json
import logging
import time
from dataclasses import dataclass, field

import psycopg

from filings.db import queries
from filings.ingest.chunking import chunk_sections
from filings.ingest.edgar_client import EdgarClient, ten_k_filings
from filings.ingest.embed import Embedder
from filings.ingest.sections import split_items
from filings.ingest.xbrl import align_fiscal_years, extract_annual_facts, fiscal_year_map

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    ok: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    missing_metrics: dict[str, list[str]] = field(default_factory=dict)
    warnings: dict[str, list[str]] = field(default_factory=dict)
    filings: int = 0
    facts: int = 0
    chunks_new: int = 0


def _ingest_ticker(ticker: str, years: int, client: EdgarClient, embedder: Embedder, conn):
    cik, name = client.cik_for_ticker(ticker)
    filings = ten_k_filings(client, cik, limit=years)
    if not filings:
        raise ValueError(f"no 10-K filings found for {ticker}")
    warnings = []
    if len(filings) < years:
        warnings.append(f"found {len(filings)} of {years} 10-K filings")
    company_facts = client.company_facts(cik)
    docs = {ref.accession: client.get_document(ref.url) for ref in filings}
    fy_map = align_fiscal_years(fiscal_year_map(company_facts, filings),
                                {ref.period_end: docs[ref.accession] for ref in filings})
    facts, missing = extract_annual_facts(company_facts, cik, fy_map)

    queries.upsert_company(conn, cik, ticker.strip().upper(), name, filings[0].period_end.month)
    for ref in filings:
        queries.upsert_filing(conn, ref, fy_map.get(ref.period_end))
    queries.delete_facts(conn, cik, [ref.period_end for ref in filings])  # a corrected year or tag leaves no stale row
    n_facts = queries.upsert_facts(conn, facts)

    n_chunks = 0
    for ref in filings:
        chunks = chunk_sections(split_items(docs[ref.accession]), ref.accession,
                                f"{name}, fiscal {fy_map.get(ref.period_end, ref.period_end.year)} 10-K")
        hashes = [c.content_hash for c in chunks]
        queries.delete_stale_chunks(conn, ref.accession, hashes, embedder.name)
        known = queries.existing_chunk_hashes(conn, hashes)
        new = [c for c in chunks if c.content_hash not in known]
        if new:
            vectors = embedder.embed([f"{c.context}\n{c.text}" for c in new])
            n_chunks += queries.insert_chunks(conn, ref.accession, new, vectors, embedder.name)
    unmapped = [r.accession for r in filings if r.period_end not in fy_map]
    if unmapped:
        warnings.append(f"no XBRL fiscal year for filings {unmapped}: their facts are skipped")
    return len(filings), n_facts, n_chunks, missing, warnings


def ingest(tickers: list[str], years: int, client: EdgarClient, embedder: Embedder,
           conn: psycopg.Connection) -> IngestReport:
    report = IngestReport()
    for ticker in tickers:
        key = ticker.strip().upper()
        started = time.monotonic()
        try:
            with conn.transaction():
                n_filings, n_facts, n_chunks, missing, warnings = _ingest_ticker(key, years, client, embedder, conn)
        except Exception as e:  # recorded and reported; the run continues with the next ticker
            report.failed[key] = f"{type(e).__name__}: {e}"
            log.exception(json.dumps({"event": "ingest_failed", "ticker": key}))
            continue
        report.ok.append(key)
        report.missing_metrics[key] = missing
        if warnings:
            report.warnings[key] = warnings
        report.filings += n_filings
        report.facts += n_facts
        report.chunks_new += n_chunks
        log.info(json.dumps({"event": "ingested", "ticker": key, "filings": n_filings, "facts": n_facts,
                             "chunks_new": n_chunks, "missing": missing, "warnings": warnings,
                             "seconds": round(time.monotonic() - started, 1)}))
    return report
