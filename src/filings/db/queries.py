"""All SQL lives here. Parameterized queries only."""
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from pgvector import Vector
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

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
           on conflict (accession) do update set fiscal_year = excluded.fiscal_year, url = excluded.url,
           ingested_at = now()""",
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


def delete_facts(conn: psycopg.Connection, cik: str, period_ends: list[date]) -> None:
    conn.execute("delete from facts where cik = %s and period_end = any(%s)", (cik, period_ends))


def existing_chunk_hashes(conn: psycopg.Connection, hashes: list[str]) -> set[str]:
    if not hashes:
        return set()
    rows = conn.execute("select content_hash from chunks where content_hash = any(%s)", (hashes,))
    return {r[0] for r in rows}


def insert_chunks(conn: psycopg.Connection, accession: str, chunks: list[Chunk], embeddings: list[list[float]],
                  embedding_model: str) -> int:
    if not chunks:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            """insert into chunks (accession, section, chunk_index, text, token_count, embedding, content_hash,
                                    embedding_model)
               values (%s, %s, %s, %s, %s, %s, %s, %s) on conflict (content_hash) do nothing""",
            [(accession, c.section, c.index, c.text, c.token_count, Vector(e), c.content_hash, embedding_model)
             for c, e in zip(chunks, embeddings, strict=True)])
    return len(chunks)


def delete_stale_chunks(conn: psycopg.Connection, accession: str, keep_hashes: list[str], embedding_model: str) -> int:
    """Remove a filing's chunks the current chunker no longer produces, or that another embedding model made."""
    cur = conn.execute("delete from chunks where accession = %s and (content_hash <> all(%s) "
                       "or embedding_model is distinct from %s)", (accession, keep_hashes, embedding_model))
    return cur.rowcount


def vector_search(conn: psycopg.Connection, embedding: list[float], k: int, ticker: str | None = None,
                  fiscal_year: int | None = None, section: str | None = None,
                  embedding_model: str | None = None) -> list[ChunkHit]:
    # HNSW returns at most ef_search rows (default 40), and filters apply after the index scan;
    # widen the search and let pgvector keep scanning until k filtered rows are found.
    # One transaction: on an autocommit connection (the serving pool) local settings would end with each statement.
    with conn.transaction():
        conn.execute("select set_config('hnsw.ef_search', %s, true)", (str(min(max(40, k), 1000)),))
        conn.execute("select set_config('hnsw.iterative_scan', 'relaxed_order', true)")
        rows = _vector_rows(conn, embedding, k, ticker, fiscal_year, section, embedding_model)
    return [ChunkHit(*r) for r in rows]


def _vector_rows(conn, embedding, k, ticker, fiscal_year, section, embedding_model) -> list[tuple]:
    return conn.execute(
        """with hits as materialized (
             select ch.content_hash, ch.accession, co.ticker, f.fiscal_year, ch.section, ch.text,
                    ch.embedding <=> %(e)s as dist, f.url
             from chunks ch join filings f using (accession) join companies co using (cik)
             where (%(ticker)s::text is null or co.ticker = %(ticker)s)
               and (%(year)s::int is null or f.fiscal_year = %(year)s)
               and (%(section)s::text is null or ch.section = %(section)s)
               and (%(model)s::text is null or ch.embedding_model = %(model)s)
             order by dist limit %(k)s)
           select content_hash, accession, ticker, fiscal_year, section, text, 1 - dist, url
           from hits order by dist""",
        {"e": Vector(embedding), "k": k, "ticker": ticker, "year": fiscal_year, "section": section,
         "model": embedding_model}).fetchall()


@dataclass(frozen=True)
class CompanyInfo:
    ticker: str
    name: str
    years: list[int]     # fiscal years with an ingested 10-K
    fye_month: int       # fiscal year end month (1-12)


def catalog(conn: psycopg.Connection) -> dict[str, CompanyInfo]:
    rows = conn.execute(
        """select co.ticker, co.name, array_agg(distinct f.fiscal_year order by f.fiscal_year), co.fiscal_year_end_month
           from companies co join filings f using (cik) where f.fiscal_year is not null
           group by co.ticker, co.name, co.fiscal_year_end_month order by co.ticker""").fetchall()
    return {t: CompanyInfo(t, name, list(years), fye) for t, name, years, fye in rows}


@dataclass(frozen=True)
class FactRow:
    ticker: str
    name: str
    metric: str
    fiscal_year: int
    value: Decimal
    unit: str
    period_end: date
    accession: str
    xbrl_tag: str
    filing_url: str
    reported_in_fy: int | None = None   # fiscal year of the 10-K the value comes from (later = possibly restated)


def get_facts(conn: psycopg.Connection, tickers: list[str], years: list[int], metrics: list[str]) -> list[FactRow]:
    if not (tickers and years and metrics):
        return []
    rows = conn.execute(
        """select co.ticker, co.name, f.metric, f.fiscal_year, f.value, f.unit, f.period_end, f.accession,
                  f.xbrl_tag, coalesce(fl.url, ''), fl.fiscal_year
           from facts f join companies co using (cik) left join filings fl on fl.accession = f.accession
           where co.ticker = any(%s) and f.fiscal_year = any(%s) and f.metric = any(%s) and f.fiscal_period = 'FY'
           order by co.ticker, f.metric, f.fiscal_year""", (tickers, years, metrics)).fetchall()
    return [FactRow(*r) for r in rows]


def text_search(conn: psycopg.Connection, query: str, k: int, ticker: str | None = None,
                fiscal_year: int | None = None, section: str | None = None,
                embedding_model: str | None = None) -> list[ChunkHit]:
    """Postgres full-text search. Words are OR-ed (plainto_tsquery ANDs them, which fails on long questions)."""
    rows = conn.execute(
        """with q as (select nullif(replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '), '')::tsquery as tq)
           select ch.content_hash, ch.accession, co.ticker, f.fiscal_year, ch.section, ch.text,
                  ts_rank_cd(ch.tsv, q.tq), f.url
           from q, chunks ch join filings f using (accession) join companies co using (cik)
           where q.tq is not null and ch.tsv @@ q.tq
             and (%(ticker)s::text is null or co.ticker = %(ticker)s)
             and (%(year)s::int is null or f.fiscal_year = %(year)s)
             and (%(section)s::text is null or ch.section = %(section)s)
             and (%(model)s::text is null or ch.embedding_model = %(model)s)
           order by 7 desc, ch.content_hash limit %(k)s""",
        {"q": query, "k": k, "ticker": ticker, "year": fiscal_year, "section": section, "model": embedding_model})
    return [ChunkHit(*r) for r in rows]


# Per-target search: the plan's companies × years in one query, the best k of each (company, year).
# Exact, not HNSW: the filtered set is a few filings (hundreds of chunks), so a scan is fast and loses nothing.
_TARGET_FILTER = """co.ticker = any(%(tickers)s) and f.fiscal_year = any(%(years)s)
                and (%(section)s::text is null or ch.section = %(section)s)
                and (%(model)s::text is null or ch.embedding_model = %(model)s)"""


def vector_search_targets(conn: psycopg.Connection, embedding: list[float], k: int, tickers: list[str],
                          years: list[int], embedding_model: str | None = None,
                          section: str | None = None) -> list[ChunkHit]:
    rows = conn.execute(
        f"""select content_hash, accession, ticker, fiscal_year, section, text, 1 - dist, url from (
              select ch.content_hash, ch.accession, co.ticker, f.fiscal_year, ch.section, ch.text,
                     ch.embedding <=> %(e)s as dist, f.url,
                     row_number() over (partition by co.ticker, f.fiscal_year
                                        order by ch.embedding <=> %(e)s, ch.content_hash) as rn
              from chunks ch join filings f using (accession) join companies co using (cik)
              where {_TARGET_FILTER}) t
           where rn <= %(k)s order by dist, content_hash""",
        {"e": Vector(embedding), "k": k, "tickers": tickers, "years": years, "model": embedding_model,
         "section": section})
    return [ChunkHit(*r) for r in rows]


def text_search_targets(conn: psycopg.Connection, query: str, k: int, tickers: list[str], years: list[int],
                        embedding_model: str | None = None, section: str | None = None) -> list[ChunkHit]:
    """BM25 (k1 = 1.2, b = 0.75) over the words of the query, any of which may match. Word rarity and average length are
    taken within each (company, year): that is the set being ranked, and it is small enough to score in full."""
    rows = conn.execute(
        f"""with q as (select tsvector_to_array(to_tsvector('english', %(q)s)) as words),
           docs as (
             select ch.content_hash, ch.accession, co.ticker, f.fiscal_year, ch.section, ch.text, f.url, ch.tsv,
                    ch.token_count / avg(ch.token_count) over target as rel_len, count(*) over target as n
             from chunks ch join filings f using (accession) join companies co using (cik)
             where {_TARGET_FILTER}
             window target as (partition by co.ticker, f.fiscal_year)),
           matches as (
             select d.content_hash, d.rel_len, d.n, cardinality(w.positions) as tf,
                    count(*) over (partition by d.ticker, d.fiscal_year, w.lexeme) as df
             from q, docs d, unnest(d.tsv) w where w.lexeme = any(q.words)),
           scores as (
             select content_hash, sum(ln(1 + (n - df + 0.5) / (df + 0.5))
                                      * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * rel_len))) as score
             from matches group by content_hash)
           select content_hash, accession, ticker, fiscal_year, section, text, score::float8, url from (
             select d.*, s.score, row_number() over (partition by d.ticker, d.fiscal_year
                                                     order by s.score desc, d.content_hash) as rn
             from scores s join docs d using (content_hash)) t
           where rn <= %(k)s order by score desc, content_hash""",
        {"q": query, "k": k, "tickers": tickers, "years": years, "model": embedding_model, "section": section})
    return [ChunkHit(*r) for r in rows]


# --- serving: answer cache, query log, feedback, readiness ---

def cache_get(conn: psycopg.Connection, key: str, ttl_days: int) -> dict | None:
    row = conn.execute("select response from answer_cache where key = %s"
                       " and created_at > now() - make_interval(days => %s)", (key, ttl_days)).fetchone()
    return row[0] if row else None


def cache_put(conn: psycopg.Connection, key: str, response: dict) -> None:
    conn.execute("insert into answer_cache (key, response) values (%s, %s) on conflict (key)"
                 " do update set response = excluded.response, created_at = now()", (key, Jsonb(response)))


LOG_COLUMNS = ("request_id", "question", "plan", "answer", "verified", "abstained", "cached", "latency_ms", "tokens",
               "input_tokens", "output_tokens", "cost_usd", "models", "node_ms", "error")
_JSON_COLUMNS = ("plan", "node_ms")


def log_query(conn: psycopg.Connection, row: dict) -> None:
    cols = [c for c in LOG_COLUMNS if c in row]  # allowlisted names only
    vals = [Jsonb(row[c]) if c in _JSON_COLUMNS and row[c] is not None else row[c] for c in cols]
    conn.execute(sql.SQL("insert into query_log ({}) values ({})").format(
        sql.SQL(", ").join(map(sql.Identifier, cols)), sql.SQL(", ").join(sql.Placeholder() * len(cols))), vals)


def set_feedback(conn: psycopg.Connection, request_id: str, rating: str, comment: str) -> bool:
    cur = conn.execute("update query_log set feedback = %s, feedback_comment = %s where request_id = %s",
                       (rating, comment, request_id))
    return cur.rowcount == 1


def spent_since(conn: psycopg.Connection, since: datetime) -> float:
    return float(conn.execute("select coalesce(sum(cost_usd), 0) from query_log where created_at >= %s",
                              (since,)).fetchone()[0])


def data_stamp(conn: psycopg.Connection) -> str:
    """Changes on every ingest run (each one re-stamps its filings): cached answers and the catalog follow it."""
    return conn.execute("select coalesce(max(ingested_at)::text, '') from filings").fetchone()[0]


def has_chunks(conn: psycopg.Connection, embedding_model: str) -> bool:
    """Search compares only vectors from the configured model: none means text search alone (not ready)."""
    return conn.execute("select exists(select 1 from chunks where embedding_model = %s)",
                        (embedding_model,)).fetchone()[0]
