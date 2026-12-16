import time
import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from filings.api.app import create_app
from filings.api.guards import Budget, RateLimiter
from filings.api.service import BUDGET_REACHED, BUSY, FAILED, RATE_LIMITED, TIMED_OUT
from tests.api.helpers import BAD, GOOD, SETTINGS, events, make_service, metric_plan, open_pool
from tests.fakes import FakeEmbedder


@pytest.fixture
def pool(seeded_db):
    seeded_db.commit()
    p = open_pool()
    yield p
    p.close()


def client_for(svc):
    return TestClient(create_app(svc))


def wait_idle(svc, s=5.0):
    end = time.monotonic() + s
    while svc.budget.in_flight and time.monotonic() < end:
        time.sleep(0.02)


def test_health_ok_and_503_without_chunks(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool)
    assert client_for(svc).get("/health").json() == {"status": "ok"}
    other = FakeEmbedder()
    other.name = "text-embedding-3-small"
    svc, _ = make_service(seeded_db, pool, embedder=other)
    r = client_for(svc).get("/health")
    assert r.status_code == 503 and "text-embedding-3-small" in r.json()["reason"]


def test_companies_lists_tickers_and_examples(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool)
    body = client_for(svc).get("/companies").json()
    assert {c["ticker"] for c in body["companies"]} == {"AAPL", "JPM"} and body["examples"]
    assert all(isinstance(y, int) for c in body["companies"] for y in c["years"])


def test_ask_streams_nodes_then_answer_and_logs_cost(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool)
    r = client_for(svc).post("/ask", json={"question": "What was Apple's revenue in fiscal 2024?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = events(r)
    assert [e["node"] for e in ev[:-1]] == ["plan", "fetch_metrics", "generate", "verify", "respond"]
    final = ev[-1]
    assert final["type"] == "answer" and final["cached"] is False and final["answer"]["text"] == GOOD
    row = seeded_db.execute("select request_id::text, cached, verified, cost_usd::float, input_tokens, node_ms ? 'plan', error"
                            " from query_log").fetchall()
    assert row == [(final["request_id"], False, True, pytest.approx(0.00002), 10, True, None)]


def test_identical_question_is_served_from_cache(seeded_db, pool):
    svc, llm = make_service(seeded_db, pool)
    c = client_for(svc)
    c.post("/ask", json={"question": "Apple revenue fiscal 2024?"})
    ev = events(c.post("/ask", json={"question": "  apple REVENUE   fiscal 2024 "}))
    assert len(ev) == 1 and ev[0]["cached"] is True and ev[0]["answer"]["text"] == GOOD and llm.calls == 1
    assert seeded_db.execute("select cached, cost_usd::float from query_log order by id").fetchall() == [
        (False, pytest.approx(0.00002)), (True, 0)]


def test_unverified_answer_is_not_cached(seeded_db, pool):
    svc, llm = make_service(seeded_db, pool, responses=[BAD])
    c = client_for(svc)
    assert events(c.post("/ask", json={"question": "q"}))[-1]["answer"]["verified"] is False
    c.post("/ask", json={"question": "q"})
    assert llm.calls == 4 and seeded_db.execute("select count(*) from answer_cache").fetchone()[0] == 0


def test_rate_limited_returns_429(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool, limiter=RateLimiter(1, 100))
    c = client_for(svc)
    c.post("/ask", json={"question": "q1"})
    r = c.post("/ask", json={"question": "q2"})
    assert r.status_code == 429 and r.json()["detail"] == RATE_LIMITED and int(r.headers["Retry-After"]) > 0


def test_budget_reached_serves_cache_and_examples(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool)
    c = client_for(svc)
    c.post("/ask", json={"question": "cached one"})
    svc.budget = Budget(0.0, 0.05)
    assert events(c.post("/ask", json={"question": "cached one"}))[0]["cached"] is True
    r = c.post("/ask", json={"question": "new one"})
    assert r.status_code == 503 and r.json()["detail"] == BUDGET_REACHED and r.json()["examples"]


def test_busy_returns_503_and_frees_the_reservation(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool)
    for _ in range(SETTINGS.max_concurrent):
        svc.sem.acquire()
    r = client_for(svc).post("/ask", json={"question": "q"})
    assert r.status_code == 503 and r.json()["detail"] == BUSY and svc.budget.in_flight == 0


def test_slow_answer_times_out(seeded_db, pool):
    from dataclasses import replace
    slow = RunnableLambda(lambda m: time.sleep(1.0) or {"raw": AIMessage(""), "parsed": metric_plan(),
                                                         "parsing_error": None})
    svc, _ = make_service(seeded_db, pool, planner=slow, settings=replace(SETTINGS, request_timeout_s=0.3))
    ev = events(client_for(svc).post("/ask", json={"question": "q"}))
    assert ev == [{"type": "error", "detail": TIMED_OUT}]
    wait_idle(svc)
    assert seeded_db.execute("select error, cost_usd::float from query_log").fetchall() == [("timeout", pytest.approx(0.05))]


def test_sql_error_does_not_break_the_next_request(seeded_db, pool, monkeypatch):
    import filings.graph.graph as g
    real, calls = g.fetch_metrics, []

    def flaky(plan, conn):
        calls.append(1)
        if len(calls) == 1:
            conn.execute("select * from no_such_table")
        return real(plan, conn)

    monkeypatch.setattr(g, "fetch_metrics", flaky)
    svc, _ = make_service(seeded_db, pool)
    c = client_for(svc)
    assert events(c.post("/ask", json={"question": "q1"}))[-1] == {"type": "error", "detail": FAILED}
    assert events(c.post("/ask", json={"question": "q2"}))[-1]["answer"]["verified"] is True
    assert seeded_db.execute("select error from query_log order by id").fetchall() == [("UndefinedTable",), (None,)]


def test_feedback(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool)
    c = client_for(svc)
    rid = events(c.post("/ask", json={"question": "q"}))[-1]["request_id"]
    assert c.post("/feedback", json={"request_id": rid, "rating": "up", "comment": "great"}).status_code == 204
    assert c.post("/feedback", json={"request_id": str(uuid.uuid4()), "rating": "up"}).status_code == 404
    assert c.post("/feedback", json={"request_id": rid, "rating": "meh"}).status_code == 422
    assert c.post("/feedback", json={"request_id": rid, "rating": "up", "comment": "x" * 501}).status_code == 422


def test_question_length_is_validated(seeded_db, pool):
    svc, llm = make_service(seeded_db, pool)
    c = client_for(svc)
    assert c.post("/ask", json={"question": "   "}).status_code == 422
    assert c.post("/ask", json={"question": "x" * 501}).status_code == 422
    assert llm.calls == 0
