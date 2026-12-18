"""Serves /ask: guards first (so their status codes are real), then the graph in a worker thread.

The worker owns everything that must happen exactly once per request (query_log row, cache write, budget
settle, semaphore release), so a slow or vanished client can never leak a reservation.
"""
import hashlib
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timezone
from typing import Iterator

import psycopg
from pgvector.psycopg import register_vector
from langchain_core.callbacks import UsageMetadataCallbackHandler
from psycopg_pool import ConnectionPool

from filings.answer import Answer, answer_to_dict
from filings.api.guards import Budget, RateLimiter
from filings.config import Settings
from filings.db import queries as q
from filings.graph.graph import Deps, build_graph, graph_events, with_catalog
from filings.graph.nodes.fetch_metrics import fetch_metrics
from filings.graph.state import DERIVED, MAX_COMPANIES, GraphConfig, QueryPlan
from filings.ingest.xbrl import METRICS
from filings.llm import serving_call_timeout

log = logging.getLogger(__name__)

# Part of every cache key, with a hash of the code below: bump it for a change outside those modules (e.g. data
# cleaning) that should stop old cached answers from being served (they would otherwise live for CACHE_TTL_DAYS).
PIPELINE_VERSION = "2026-12-18"
# Any edit to these modules (prompts, retrieval, checks) changes the hash, so a deploy never serves stale answers.
PIPELINE_MODULES = ("filings.graph.graph", "filings.graph.state", "filings.graph.nodes.plan",
                    "filings.graph.nodes.fetch_metrics", "filings.graph.nodes.retrieve_text",
                    "filings.graph.nodes.generate", "filings.graph.nodes.verify", "filings.numbers", "filings.judge",
                    "filings.db.queries", "filings.retrieval.hybrid", "filings.retrieval.rerank")


def pipeline_code_hash() -> str:
    import importlib
    import inspect
    return hashlib.sha256("".join(inspect.getsource(importlib.import_module(m)) for m in PIPELINE_MODULES)
                          .encode()).hexdigest()[:16]

RATE_LIMITED = "Too many questions from your address. Please wait a minute and try again."
BUDGET_REACHED = ("Today's demo budget is used up. Cached example questions still work; "
                  "new questions reopen tomorrow (UTC).")
BUSY = "The analyst is busy with other questions. Please try again in a few seconds."
HEARTBEAT_S = 15.0  # an SSE comment this often keeps proxies with ~60 s idle cut-offs from dropping a slow step
TIMED_OUT = "That question took too long to answer. Please try again or ask something narrower."
FAILED = "Something went wrong while answering. Please try again."

EXAMPLES = [
    "What was Apple's revenue in fiscal 2025?",
    "Compare Microsoft's and Alphabet's net income in fiscal 2025.",
    "How did NVIDIA's gross margin change from fiscal 2024 to fiscal 2025?",
    "What supply chain risks does Tesla describe in its 2025 10-K?",
    "How did JPMorgan Chase's net income change in fiscal 2025?",
    "Should I buy Tesla stock?",
]


@dataclass(frozen=True)
class Refused:
    status: int
    detail: str
    retry_after: int | None = None
    examples: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Stream:
    events: Iterator[dict]


def configure_conn(conn: psycopg.Connection) -> None:
    """Pool hook: vector type on every connection; commit so the pool gets it back idle."""
    register_vector(conn)
    conn.commit()


def make_pool(url: str, max_size: int) -> ConnectionPool:
    """Autocommit: the graph only reads, so no transaction stays open while models run; writes use explicit
    transactions. check= replaces connections the database dropped."""
    return ConnectionPool(url, min_size=1, max_size=max_size, kwargs={"autocommit": True}, configure=configure_conn,
                          check=ConnectionPool.check_connection, open=True)


def utc_midnight() -> datetime:
    return datetime.combine(datetime.now(timezone.utc).date(), dtime(), tzinfo=timezone.utc)


class AskService:
    def __init__(self, settings: Settings, pool: ConnectionPool, deps: Deps, cfg: GraphConfig,
                 budget: Budget, limiter: RateLimiter, examples: list[str] = EXAMPLES):
        self.s, self.pool, self.cfg = settings, pool, cfg
        self.retry_s = 2 * serving_call_timeout(settings)  # a retry is one more draft + judge call
        self.deps = deps  # compiles the graph once
        self._stamp = self._read_stamp()
        self.budget, self.limiter, self.examples = budget, limiter, examples
        # cached answers cost nothing: a looser limit, still bounding query_log writes per client
        self.cache_limiter = RateLimiter(limiter.per_minute * 10, limiter.per_day * 10, now=limiter.now)
        self.sem = threading.BoundedSemaphore(settings.max_concurrent)
        # a cached answer is only reused by the same models, settings and pipeline code
        self.version = hashlib.sha256("|".join([
            PIPELINE_VERSION, pipeline_code_hash(), settings.chat_model, settings.judge_model, settings.embedding_model,
            settings.rerank_model, str(settings.verify_judge), str(settings.max_output_tokens), repr(cfg),
        ]).encode()).hexdigest()[:16]

    @property
    def deps(self) -> Deps:
        return self._deps

    @deps.setter
    def deps(self, deps: Deps) -> None:
        self._deps, self.graph = deps, build_graph(deps, self.cfg, retry_s=self.retry_s)

    def _read_stamp(self) -> str:
        try:
            with self.pool.connection() as conn:
                return q.data_stamp(conn)
        except Exception:
            log.exception("data_stamp_failed")
            return ""

    def _refresh(self) -> None:
        """After an ingest: re-read the catalog (new companies and years) and start a fresh cache generation."""
        stamp = self._read_stamp()
        if stamp and stamp != self._stamp:
            with self.pool.connection() as conn:
                self.deps = with_catalog(self.deps, conn)
            self._stamp = stamp
            log.info("data_changed", extra={"stamp": stamp})

    def catalog(self) -> list[dict]:
        self._refresh()
        return [{"ticker": c.ticker, "name": c.name, "years": c.years} for c in self.deps.catalog.values()]

    def figures(self, tickers: list[str], metric: str, start: int, end: int) -> list[dict] | None:
        """Reported values, margins and changes straight from the facts table: no model, so no budget or rate limit.
        None: a company, metric or number of companies this does not cover."""
        catalog = self.deps.catalog
        if (not 1 <= len(tickers) <= MAX_COMPANIES or any(t not in catalog for t in tickers)
                or metric not in {*METRICS, *DERIVED}):
            return None
        years = sorted({y for t in tickers for y in catalog[t].years if start <= y <= end})
        plan = QueryPlan(tickers=list(dict.fromkeys(tickers)), fiscal_years=years, intent="metric", metrics=[metric])
        with self.pool.connection() as conn:
            return [f.row() for f in fetch_metrics(plan, conn).facts]

    def ready(self) -> tuple[bool, str]:
        try:
            with self.pool.connection() as conn:
                ok = q.has_chunks(conn, self.deps.embedder.name)
        except Exception:
            log.exception("health_db_failed")
            return False, "database unavailable"
        return (True, "ok") if ok else (False, f"no chunks embedded with {self.deps.embedder.name}; run ingest")

    def cache_key(self, question: str) -> str:
        norm = " ".join(question.lower().split()).rstrip("?!. ")
        return hashlib.sha256(f"{self.version}|{self._stamp}|{norm}".encode()).hexdigest()  # stamp: data generation

    def feedback(self, request_id: str, rating: str, comment: str) -> bool:
        with self.pool.connection() as conn:
            return q.set_feedback(conn, request_id, rating, comment)

    def start(self, question: str, request_id: str, client: str) -> Refused | Stream:
        self._refresh()
        key = self.cache_key(question)
        if (d := self._lookup(key)) is not None:
            if (wait := self.cache_limiter.check(client)) is not None:
                return Refused(429, RATE_LIMITED, retry_after=math.ceil(wait))
            return Stream(iter([self._serve_cached(d, question, request_id)]))
        if (wait := self.limiter.check(client)) is not None:
            return Refused(429, RATE_LIMITED, retry_after=math.ceil(wait))
        if not self.budget.try_reserve():
            self.limiter.refund(client)  # refused before any work: do not count it
            return Refused(503, BUDGET_REACHED, examples=self.examples)
        if not self.sem.acquire(blocking=False):
            self.budget.settle(0.0)
            self.limiter.refund(client)
            return Refused(503, BUSY, retry_after=10)
        out, cancel = queue.Queue(), threading.Event()
        threading.Thread(target=self._run, args=(question, request_id, key, out, cancel), daemon=True).start()
        return Stream(self._relay(out, cancel))

    def _lookup(self, key: str) -> dict | None:
        try:
            with self.pool.connection() as conn:
                return q.cache_get(conn, key, self.s.cache_ttl_days)
        except Exception:
            log.exception("cache_read_failed")  # a broken cache must not block answering
            return None

    def _serve_cached(self, d: dict, question: str, request_id: str) -> dict:
        try:
            with self.pool.connection() as conn:
                q.log_query(conn, {"request_id": request_id, "question": question, "cached": True, "cost_usd": 0,
                                   "latency_ms": 0, "answer": d["text"], "plan": d["plan"], "verified": d["verified"],
                                   "abstained": d["abstained"]})
        except Exception:
            log.exception("query_log_failed", extra={"request_id": request_id})
        log.info("ask_done", extra={"request_id": request_id, "cached": True, "verified": d["verified"],
                                    "abstained": d["abstained"], "error": None, "latency_ms": 0, "cost_usd": 0.0})
        return {"type": "answer", "request_id": request_id, "cached": True, "answer": d}

    def _relay(self, out: queue.Queue, cancel: threading.Event) -> Iterator[dict]:
        deadline = time.monotonic() + self.s.request_timeout_s
        try:
            while True:
                left = deadline - time.monotonic()
                try:
                    ev = out.get(timeout=max(0.0, min(left, HEARTBEAT_S)))
                except queue.Empty:
                    if left > HEARTBEAT_S:
                        yield {"type": "ping"}
                        continue
                    yield {"type": "error", "detail": TIMED_OUT}
                    return
                if ev is None:
                    return
                yield ev
        finally:
            cancel.set()  # deadline passed or client left: the worker stops at the next node

    def _run(self, question: str, rid: str, key: str, out: queue.Queue, cancel: threading.Event) -> None:
        started, answer, error, node_ms = time.monotonic(), None, None, {}
        usage, graph = UsageMetadataCallbackHandler(), self.graph
        try:
            with self.pool.connection() as conn:
                config = {"run_name": "ask", "metadata": {"request_id": rid}}  # LangSmith, when enabled by env
                for ev in graph_events(question, graph, conn, config, usage,
                                       deadline=started + self.s.request_timeout_s):
                    if ev["type"] == "node":
                        node_ms[ev["node"]] = node_ms.get(ev["node"], 0) + ev["ms"]
                        out.put(ev)
                    else:
                        answer = ev["answer"]
                        out.put({"type": "answer", "request_id": rid, "cached": False,
                                 "answer": answer_to_dict(answer)})
                    if cancel.is_set() and answer is None:
                        error = "timeout"
                        break
        except Exception as e:
            error = type(e).__name__
            log.exception("ask_failed", extra={"request_id": rid})
            out.put({"type": "error", "detail": FAILED})
        finally:
            self._finish(rid, question, key, answer, error, started, node_ms, usage)
            out.put(None)

    def cost(self, a: Answer | None, usage: UsageMetadataCallbackHandler | None = None) -> float:
        if a is not None:
            tin, tout = a.input_tokens, a.output_tokens
        else:  # failed or cut short: the tokens the finished model calls reported
            u = list(usage.usage_metadata.values()) if usage else []
            tin, tout = sum(x.get("input_tokens", 0) for x in u), sum(x.get("output_tokens", 0) for x in u)
        # shortcut: one price pair for every model in the fallback chain; per-model prices when fallbacks differ.
        return ((tin * self.s.price_input_per_mtok + tout * self.s.price_output_per_mtok) / 1e6
                + self.s.extra_cost_per_question_usd)

    def _finish(self, rid, question, key, answer: Answer | None, error, started, node_ms, usage=None) -> None:
        cost = self.cost(answer, usage)
        if cost > self.budget.reserve:
            log.warning("cost_over_reservation", extra={"request_id": rid, "cost_usd": cost,
                                                        "reserve_usd": self.budget.reserve})
        row = {"request_id": rid, "question": question, "cached": False, "cost_usd": cost, "error": error,
               "latency_ms": int((time.monotonic() - started) * 1000), "node_ms": node_ms}
        if answer is not None:
            row |= {"plan": answer.plan, "answer": answer.text, "verified": answer.verified,
                    "abstained": answer.abstained, "input_tokens": answer.input_tokens,
                    "output_tokens": answer.output_tokens, "tokens": answer.input_tokens + answer.output_tokens,
                    "models": answer.models}
        try:
            with self.pool.connection() as conn, conn.transaction():
                q.log_query(conn, row)
                if (answer is not None and error is None and answer.verified is True and not answer.abstained
                        and not answer.notes):
                    q.cache_put(conn, key, answer_to_dict(answer))  # only fully verified answers are reused
        except Exception:
            log.exception("query_log_failed", extra={"request_id": rid})
        finally:
            self.budget.settle(cost)
            self.sem.release()
            # never the question text: it is user input and lives only in query_log
            log.info("ask_done", extra={k: row.get(k) for k in ("request_id", "cached", "verified", "abstained",
                                                                 "error", "latency_ms", "cost_usd", "models")})
