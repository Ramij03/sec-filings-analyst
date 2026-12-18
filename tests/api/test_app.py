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


def test_new_ingest_invalidates_cache_and_reloads_catalog(seeded_db, pool):
    svc, llm = make_service(seeded_db, pool, responses=[GOOD, GOOD])
    c = client_for(svc)
    c.post("/ask", json={"question": "q"})
    seeded_db.execute("update filings set ingested_at = now() + interval '1 minute'")  # what a re-ingest does
    seeded_db.execute("insert into companies values ('0000789019', 'MSFT', 'Microsoft', 6)")
    seeded_db.execute("insert into filings select '0000789019-24-1', '0000789019', '10-K', 2024, period_end, filed_at,"
                      " url from filings limit 1")
    seeded_db.commit()
    ev = events(c.post("/ask", json={"question": "q"}))
    assert ev[-1]["cached"] is False and llm.calls == 2 and "MSFT" in svc.deps.catalog


def test_answer_with_unavailable_judge_is_not_cached(seeded_db, pool):
    from dataclasses import replace
    from langchain_core.runnables import RunnableLambda

    def boom(msgs):
        raise TimeoutError("judge down")
    planner = RunnableLambda(lambda m: {"raw": AIMessage(""), "parsing_error": None,
                                        "parsed": metric_plan(intent="narrative", metrics=[])})
    svc, _ = make_service(seeded_db, pool, responses=["Supply risk [C1]."], planner=planner)
    svc.deps = replace(svc.deps, judge=RunnableLambda(boom))
    final = events(client_for(svc).post("/ask", json={"question": "q"}))[-1]["answer"]
    assert final["verified"] is True and final["notes"] == ["claim check unavailable"]
    wait_idle(svc)
    assert seeded_db.execute("select count(*) from answer_cache").fetchone()[0] == 0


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
    # the planner reported no tokens before the cut-off, so nothing is charged
    assert seeded_db.execute("select error, cost_usd::float from query_log").fetchall() == [("timeout", 0.0)]


def test_slow_step_sends_keepalive_comments_and_still_answers(seeded_db, pool, monkeypatch):
    import filings.api.service as service
    monkeypatch.setattr(service, "HEARTBEAT_S", 0.05)  # proxies cut streams that stay silent too long
    slow = RunnableLambda(lambda m: time.sleep(0.3) or {"raw": AIMessage(""), "parsed": metric_plan(),
                                                         "parsing_error": None})
    svc, _ = make_service(seeded_db, pool, planner=slow)
    r = client_for(svc).post("/ask", json={"question": "q"})
    assert ": ping" in r.text.splitlines()
    assert events(r)[-1]["type"] == "answer"
    wait_idle(svc)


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


def test_cached_answers_do_not_use_up_the_rate_limit(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool, limiter=RateLimiter(1, 100))
    c = client_for(svc)
    c.post("/ask", json={"question": "q"})
    for _ in range(3):
        assert events(c.post("/ask", json={"question": "q"}))[0]["cached"] is True
    assert c.post("/ask", json={"question": "q2"}).status_code == 429


def test_busy_refusal_does_not_use_up_the_rate_limit(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool, limiter=RateLimiter(1, 100))
    c = client_for(svc)
    for _ in range(SETTINGS.max_concurrent):
        svc.sem.acquire()
    assert c.post("/ask", json={"question": "q"}).status_code == 503
    for _ in range(SETTINGS.max_concurrent):
        svc.sem.release()
    assert c.post("/ask", json={"question": "q"}).status_code == 200


def test_cache_key_changes_with_judge_model_and_pipeline_version(seeded_db, pool, monkeypatch):
    from dataclasses import replace
    import filings.api.service as service_mod
    a, _ = make_service(seeded_db, pool)
    b, _ = make_service(seeded_db, pool, settings=replace(SETTINGS, judge_model="another-judge"))
    assert a.cache_key("q") != b.cache_key("q")
    monkeypatch.setattr(service_mod, "PIPELINE_VERSION", "next")
    c, _ = make_service(seeded_db, pool)
    assert a.cache_key("q") != c.cache_key("q")


def test_no_transaction_is_held_while_models_run(seeded_db, pool):
    import psycopg
    from tests.conftest import TEST_DB
    from tests.fakes import ScriptedChat

    seen, fixture_pid = [], seeded_db.info.backend_pid  # the test's own connection is not the service's

    class Watching(ScriptedChat):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            with psycopg.connect(TEST_DB, autocommit=True) as c:
                seen.append(c.execute("select count(*) from pg_stat_activity where datname = current_database()"
                                      " and state like 'idle in transaction%%' and pid <> %s",
                                      (fixture_pid,)).fetchone()[0])
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    svc, _ = make_service(seeded_db, pool)
    svc.deps = replace_llm(svc.deps, Watching(responses=[GOOD]))
    assert events(client_for(svc).post("/ask", json={"question": "q"}))[-1]["answer"]["verified"] is True
    assert seen == [0]


def replace_llm(deps, llm):
    from dataclasses import replace
    return replace(deps, llm=llm)


def test_failed_request_is_charged_what_it_used(seeded_db, pool, monkeypatch):
    import filings.graph.graph as g

    def broken(*a, **k):
        raise RuntimeError("verify broke")

    monkeypatch.setattr(g, "verify_answer", broken)
    svc, _ = make_service(seeded_db, pool)
    assert events(client_for(svc).post("/ask", json={"question": "q"}))[-1] == {"type": "error", "detail": FAILED}
    assert seeded_db.execute("select error, cost_usd::float from query_log").fetchall() == [
        ("RuntimeError", pytest.approx(0.00002))]  # the one generate call (10 in, 5 out), not the reservation
    assert svc.budget.spent == pytest.approx(0.00002)


def test_cost_above_the_reservation_is_logged(seeded_db, pool, caplog):
    import logging
    from dataclasses import replace
    svc, _ = make_service(seeded_db, pool, settings=replace(SETTINGS, extra_cost_per_question_usd=0.2),
                          budget=Budget(10.0, 0.05))
    with caplog.at_level(logging.WARNING, logger="filings.api.service"):
        client_for(svc).post("/ask", json={"question": "q"})
    assert "cost_over_reservation" in caplog.text


def test_nul_bytes_are_rejected(seeded_db, pool):
    svc, llm = make_service(seeded_db, pool)
    c = client_for(svc)
    assert c.post("/ask", json={"question": "revenue\x00?"}).status_code == 422
    rid = events(c.post("/ask", json={"question": "q"}))[-1]["request_id"]
    assert c.post("/feedback", json={"request_id": rid, "rating": "up", "comment": "a\x00b"}).status_code == 422


def test_cache_key_changes_with_pipeline_code(seeded_db, pool, monkeypatch):
    import filings.api.service as service_mod
    a, _ = make_service(seeded_db, pool)
    monkeypatch.setattr(service_mod, "pipeline_code_hash", lambda: "edited")
    b, _ = make_service(seeded_db, pool)
    assert a.cache_key("q") != b.cache_key("q")


def test_companies_shows_newly_ingested_data_before_anyone_asks(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool)
    c = client_for(svc)
    seeded_db.execute("update filings set ingested_at = now() + interval '1 minute'")
    seeded_db.execute("insert into companies values ('0000789019', 'MSFT', 'Microsoft', 6)")
    seeded_db.execute("insert into filings select '0000789019-24-1', '0000789019', '10-K', 2024, period_end, filed_at,"
                      " url from filings limit 1")
    seeded_db.commit()
    assert "MSFT" in {x["ticker"] for x in c.get("/companies").json()["companies"]}


def test_figures_are_exact_and_need_no_model(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool)
    c = client_for(svc)
    rows = c.get("/figures?ticker=AAPL&ticker=JPM&metric=net_margin&start=2023&end=2024").json()["rows"]
    margins = [(r["ticker"], r["fiscal_year"]) for r in rows if r["metric"] == "net_margin"]
    assert margins == [("AAPL", 2023), ("AAPL", 2024), ("JPM", 2023), ("JPM", 2024)]
    assert {"net_income", "revenue"} <= {r["metric"] for r in rows} and svc.budget.in_flight == 0


@pytest.mark.parametrize("query", ["ticker=ZZZZ&metric=revenue", "ticker=AAPL&metric=nonsense", "metric=revenue",
                                   "&".join(["ticker=AAPL"] * 6) + "&metric=revenue"])
def test_figures_rejects_what_it_does_not_cover(seeded_db, pool, query):
    svc, _ = make_service(seeded_db, pool)
    assert client_for(svc).get(f"/figures?{query}").status_code == 422
