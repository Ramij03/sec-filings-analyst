"""Builds an AskService over the test database with fake models."""
import json

from psycopg_pool import ConnectionPool

from filings.api.guards import Budget, RateLimiter
from filings.api.service import AskService, configure_conn
from filings.config import Settings
from filings.db.queries import catalog
from filings.graph.graph import Deps
from filings.graph.state import GraphConfig, QueryPlan
from tests.conftest import TEST_DB
from tests.fakes import FakeEmbedder, ScriptedChat, fake_planner

GOOD = "Apple's revenue in fiscal 2024 (ended September 28, 2024) was $391.0 billion [F1]."
BAD = "Apple's revenue in fiscal 2024 was $999 billion [F1]."
SETTINGS = Settings("db", "", "", "fake-model", "fake-embedder", 1536, 1.0, 2.0, rerank_model="none",
                    verify_judge=False)


def metric_plan(**kw):
    return QueryPlan(**{"tickers": ["AAPL"], "fiscal_years": [2024], "intent": "metric", "metrics": ["revenue"], **kw})


def open_pool() -> ConnectionPool:
    return ConnectionPool(TEST_DB, min_size=1, max_size=4, configure=configure_conn, open=True)


def make_service(conn, pool, responses=(GOOD,), planner=None, settings=SETTINGS, embedder=None,
                 budget=None, limiter=None):
    llm = ScriptedChat(responses=list(responses))
    deps = Deps(None, llm, planner or fake_planner(metric_plan()), embedder or FakeEmbedder(), None, None,
                catalog(conn))
    svc = AskService(settings, pool, deps, GraphConfig(rerank=False),
                     budget or Budget(10.0, 0.05), limiter or RateLimiter(100, 1000))
    return svc, llm


def events(resp) -> list[dict]:
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
