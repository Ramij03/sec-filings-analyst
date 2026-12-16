"""All SQL lives here. Parameterized queries only."""
from dataclasses import dataclass

from pgvector import Vector
import psycopg

from filings.ingest.chunking import Chunk
from filings.ingest.edgar_client import FilingRef
from filings.ingest.xbrl import Fact


@dataclass(frozen=True)
class ChunkHit:
    content_hash: str
    accession: str
    ticker: str
    fiscal_year: int | None
    section: str
    text: str
    score: float
    filing_url: str


def upsert_company(conn: psycopg.Connection, cik: str, ticker: str, name: str, fiscal_year_end_month: int) -> None:
    conn.execute(
        """insert into companies (cik, ticker, name, fiscal_year_end_month) values (%s, %s, %s, %s)
           on conflict (cik) do update set ticker = excluded.ticker, name = excluded.name,
           fiscal_year_end_month = excluded.fiscal_year_end_month""",
        (cik, ticker, name, fiscal_year_end_month))


def upsert_filing(conn: psycopg.Connection, ref: FilingRef, fiscal_year: int | None) -> None:
    conn.execute(
        """insert into filings (accession, cik, form, fiscal_year, period_end, filed_at, url)
           values (%s, %s, %s, %s, %s, %s, %s)
           on conflict (accession) do update set fiscal_year = excluded.fiscal_year, url = excluded.url""",
        (ref.accession, ref.cik, ref.form, fiscal_year, ref.period_end, ref.filed_at, ref.url))


def upsert_facts(conn: psycopg.Connection, facts: list[Fact]) -> int:
    with conn.cursor() as cur:
        cur.executemany(
            """insert into facts (cik, metric, xbrl_tag, value, unit, fiscal_year, fiscal_period, period_end, accession)
               values (%s, %s, %s, %s, %s, %s, %s, %s, %s)
               on conflict (cik, metric, fiscal_year, fiscal_period, unit) do update set
               xbrl_tag = excluded.xbrl_tag, value = excluded.value, period_end = excluded.period_end,
               accession = excluded.accession""",
            [(f.cik, f.metric, f.xbrl_tag, f.value, f.unit, f.fiscal_year, f.fiscal_period, f.period_end,
              f.accession) for f in facts])
    return len(facts)


def existing_chunk_hashes(conn: psycopg.Connection, hashes: list[str]) -> set[str]:
    if not hashes:
        return set()
    rows = conn.execute("select content_hash from chunks where content_hash = any(%s)", (hashes,))
    return {r[0] for r in rows}


def insert_chunks(conn: psycopg.Connection, accession: str, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
    if not chunks:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            """insert into chunks (accession, section, chunk_index, text, token_count, embedding, content_hash)
               values (%s, %s, %s, %s, %s, %s, %s) on conflict (content_hash) do nothing""",
            [(accession, c.section, c.index, c.text, c.token_count, Vector(e), c.content_hash)
             for c, e in zip(chunks, embeddings, strict=True)])
    return len(chunks)


def vector_search(conn: psycopg.Connection, embedding: list[float], k: int) -> list[ChunkHit]:
    rows = conn.execute(
        """select ch.content_hash, ch.accession, co.ticker, f.fiscal_year, ch.section, ch.text,
                  1 - (ch.embedding <=> %(e)s) as score, f.url
           from chunks ch join filings f using (accession) join companies co using (cik)
           order by ch.embedding <=> %(e)s limit %(k)s""",
        {"e": Vector(embedding), "k": k})
    return [ChunkHit(*r) for r in rows]
