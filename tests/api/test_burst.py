"""Spec phase 5: a burst of requests must not exceed the daily cap or crash the service."""
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from fastapi.testclient import TestClient

from filings.api.app import create_app
from filings.api.guards import Budget
from tests.api.helpers import SETTINGS, make_service, open_pool


def test_burst_never_exceeds_the_spend_cap(seeded_db):
    seeded_db.commit()
    pool = open_pool()
    settings = replace(SETTINGS, extra_cost_per_question_usd=0.5, max_concurrent=4)
    svc, _ = make_service(seeded_db, pool, settings=settings, budget=Budget(cap_usd=3.0, reserve_usd=0.6))
    with TestClient(create_app(svc)) as c, ThreadPoolExecutor(30) as ex:
        statuses = list(ex.map(lambda i: c.post("/ask", json={"question": f"question {i}"}).status_code, range(30)))
    end = time.monotonic() + 5
    while svc.budget.in_flight and time.monotonic() < end:
        time.sleep(0.02)
    logged = seeded_db.execute("select coalesce(sum(cost_usd), 0)::float from query_log").fetchone()[0]
    pool.close()
    assert set(statuses) <= {200, 503} and 200 in statuses
    assert svc.budget.in_flight == 0 and svc.budget.spent <= 3.0 and logged <= 3.0
