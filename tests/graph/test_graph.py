from filings.db.queries import catalog
from filings.graph.graph import Deps, build_graph, graph_answer
from filings.graph.state import OUT_OF_SCOPE, UNVERIFIED, GraphConfig, QueryPlan
from tests.fakes import FakeEmbedder, ScriptedChat, fake_planner

GOOD = "Apple's revenue in fiscal 2024 (ended September 28, 2024) was $391.0 billion [F1]."
BAD = "Apple's revenue in fiscal 2024 was $999 billion [F1]."


def ask(db, plan, responses, cfg=GraphConfig(rerank=False)):
    llm = ScriptedChat(responses=responses)
    deps = Deps(llm, fake_planner(plan), FakeEmbedder(), None, None, catalog(db))
    return graph_answer("question", build_graph(deps, cfg), db), llm


def metric_plan(**kw):
    return QueryPlan(**{"tickers": ["AAPL"], "fiscal_years": [2024], "intent": "metric", "metrics": ["revenue"], **kw})


def test_metric_question_answers_from_facts_without_text(seeded_db):
    a, llm = ask(seeded_db, metric_plan(), [GOOD])
    assert a.verified is True and not a.abstained and a.text == GOOD
    assert a.retrieved_chunk_hashes == [] and [c.id for c in a.citations] == ["F1"] and llm.calls == 1
    assert a.plan["tickers"] == ["AAPL"] and a.metrics_table and a.metrics_table[0]["id"] == "F1"


def test_failed_verify_retries_once_then_abstains(seeded_db):
    a, llm = ask(seeded_db, metric_plan(), [BAD, BAD])
    assert a.abstained and a.text == UNVERIFIED and a.verified is False and llm.calls == 2
    assert a.metrics_table  # what was found is still shown


def test_retry_with_issues_can_succeed(seeded_db):
    a, llm = ask(seeded_db, metric_plan(), [BAD, GOOD])
    assert a.verified is True and not a.abstained and a.text == GOOD
    assert "unsupported number: $999 billion" in llm.prompts[1]


def test_plan_abstention_makes_no_llm_call(seeded_db):
    a, llm = ask(seeded_db, QueryPlan(tickers=[], fiscal_years=[], intent="out_of_scope"), ["unused"])
    assert a.abstained and a.text == OUT_OF_SCOPE and llm.calls == 0 and a.plan["abstain_reason"] == OUT_OF_SCOPE


def test_verify_off_returns_first_draft(seeded_db):
    a, llm = ask(seeded_db, metric_plan(), [BAD], GraphConfig(rerank=False, verify=False))
    assert a.text == BAD and a.verified is None and not a.abstained and llm.calls == 1


def test_narrative_and_missing_metrics_search_text(seeded_db):
    a, _ = ask(seeded_db, QueryPlan(tickers=["AAPL"], fiscal_years=[2024], intent="narrative"), ["Supply risk [C1]."])
    assert 0 < len(a.retrieved_chunk_hashes) <= 8
    b, _ = ask(seeded_db, metric_plan(metrics=["gross_profit"]), ["Not reported [C1]."])
    assert b.retrieved_chunk_hashes  # a missing fact falls back to the text


def test_tokens_and_served_models_recorded(seeded_db):
    a, _ = ask(seeded_db, metric_plan(), [BAD, GOOD])
    assert (a.input_tokens, a.output_tokens) == (20, 10) and a.models == ["fake-model"] and a.latency_ms >= 0


from filings.graph.graph import graph_events  # noqa: E402


def test_events_stream_nodes_then_answer(seeded_db):
    deps = Deps(ScriptedChat(responses=[GOOD]), fake_planner(metric_plan()), FakeEmbedder(), None, None,
                catalog(seeded_db))
    events = list(graph_events("question", build_graph(deps, GraphConfig(rerank=False)), seeded_db))
    assert [e["node"] for e in events if e["type"] == "node"] == ["plan", "fetch_metrics", "generate", "verify", "respond"]
    assert events[0]["plan"]["tickers"] == ["AAPL"] and events[1]["facts"] >= 1 and events[3]["issues"] == []
    assert all(e["ms"] >= 0 for e in events[:-1])
    assert not any(GOOD in str(e) for e in events[:-1])  # the draft is never streamed before verify
    final = events[-1]
    assert final["type"] == "answer" and final["answer"].text == GOOD and final["answer"].verified is True


def test_answer_keeps_last_verify_issues(seeded_db):
    a, _ = ask(seeded_db, metric_plan(), [BAD, BAD])
    assert a.issues == ["unsupported number: $999 billion"]


def test_retry_is_skipped_when_the_deadline_is_too_close(seeded_db):
    import time
    llm = ScriptedChat(responses=[BAD, GOOD])
    deps = Deps(llm, fake_planner(metric_plan()), FakeEmbedder(), None, None, catalog(seeded_db))
    graph = build_graph(deps, GraphConfig(rerank=False), retry_s=30)
    *_, final = graph_events("question", graph, seeded_db, deadline=time.monotonic() + 10)
    assert final["answer"].abstained and llm.calls == 1


def test_judge_outage_note_reaches_the_answer(seeded_db):
    from langchain_core.runnables import RunnableLambda

    def boom(msgs):
        raise TimeoutError("judge down")
    plan = QueryPlan(tickers=["AAPL"], fiscal_years=[2024], intent="narrative")
    deps = Deps(ScriptedChat(responses=["Supply risk [C1]."]), fake_planner(plan), FakeEmbedder(), None,
                RunnableLambda(boom), catalog(seeded_db))
    a = graph_answer("question", build_graph(deps, GraphConfig(rerank=False)), seeded_db)
    assert a.verified is True and a.notes == ["claim check unavailable"]
