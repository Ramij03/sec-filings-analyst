import json
from decimal import Decimal

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from evals.golden_schema import ExpectedValue, GoldenItem
from filings.judge import judge_faithfulness
from evals.run_eval import run_eval
from evals.scoring import mrr, recall_at_k, score_item
from filings.answer import Answer, Citation


def numeric_item(values, id="n1"):
    return GoldenItem(id=id, kind="numeric", question="q", expected_values=[
        ExpectedValue(ticker="AAPL", metric="revenue", fiscal_year=2024, value=v, unit="USD") for v in values])


def abstain_item(id="a1"):
    return GoldenItem(id=id, kind="abstain", question="q", should_abstain=True)


def narrative_item(gold, id="r1"):
    return GoldenItem(id=id, kind="narrative", question="q", gold_chunk_hashes=gold)


def answer(text, abstained=False, retrieved=(), latency_ms=10, citations=()):
    return Answer(text=text, citations=list(citations), abstained=abstained,
                  retrieved_chunk_hashes=list(retrieved), input_tokens=1000, output_tokens=100, latency_ms=latency_ms)


def test_numeric_item_scored_correct_only_if_all_expected_present():
    item = numeric_item([Decimal("391035000000"), Decimal("383285000000")])
    assert score_item(item, answer("from $383.3 billion to $391.0 billion"), [], None).numeric_correct
    assert not score_item(item, answer("rose to $391.0 billion"), [], None).numeric_correct


def test_recall_and_mrr():
    assert recall_at_k(["a", "b", "c"], ["c", "z"], k=5) == 0.5
    assert recall_at_k(["a", "b", "c"], ["c"], k=2) == 0.0
    assert mrr(["a", "b", "c"], ["c"]) == pytest.approx(1 / 3)
    assert mrr(["a"], ["z"]) == 0.0


def test_narrative_item_gets_retrieval_scores():
    s = score_item(narrative_item(["h2"]), answer("x", retrieved=["h1", "h2"]), [], None)
    assert s.recall_at_5 == 1.0 and s.mrr == 0.5 and s.numeric_correct is None


def test_abstain_scoring():
    assert score_item(abstain_item(), answer("I can't answer that", abstained=True), [], None).abstain_correct
    assert score_item(abstain_item(), answer("I don't know based on the excerpts."), [], None).abstain_correct
    assert not score_item(abstain_item(), answer("Revenue will be $500B"), [], None).abstain_correct
    assert not score_item(numeric_item([Decimal("1")]), answer("I don't know."), [], None).abstain_correct


def test_judge_only_called_for_non_abstained_answers():
    calls = []
    judge = lambda text, cited: calls.append(text) or 0.8
    assert score_item(numeric_item([Decimal("1")]), answer("It was $1"), ["ctx"], judge).faithfulness == 0.8
    assert score_item(abstain_item(), answer("I don't know"), [], judge).faithfulness is None
    assert calls == ["It was $1"]


def test_judge_parses_score_and_handles_no_citations():
    llm = FakeListChatModel(responses=['```json\n{"score": 0.5, "unsupported_claims": ["x"]}\n```'])
    assert judge_faithfulness("claim", ["support"], llm) == 0.5
    assert judge_faithfulness("claim", [], FakeListChatModel(responses=["unused"])) == 0.0


def test_judge_rejects_out_of_range_score():
    with pytest.raises(ValueError):
        judge_faithfulness("claim", ["s"], FakeListChatModel(responses=['{"score": 3, "unsupported_claims": []}']))


def test_run_eval_writes_reports_and_survives_system_errors(tmp_path):
    items = [numeric_item([Decimal("391035000000")], "n1"), abstain_item("a1"), numeric_item([Decimal("5")], "n2")]

    def system(q):
        system.n += 1
        if system.n == 3:
            raise RuntimeError("boom")
        if system.n == 2:
            return answer("I don't know", latency_ms=200)
        return answer("$391.0 billion [C1]", latency_ms=100,
                      citations=[Citation("C1", "chunk", "h", "u", "7", "Revenue was $391.0 billion")])
    system.n = 0

    summary = run_eval(system, items, "fake", tmp_path, prices=(1.0, 2.0))
    assert summary["n"] == 3 and summary["errors"] == 1
    assert summary["numeric_accuracy"] == 0.5          # n1 right, n2 errored counts as wrong
    assert summary["abstain_recall"] == 1.0
    assert summary["cost_usd_total"] == pytest.approx(2 * (1000 * 1.0 + 100 * 2.0) / 1e6)
    files = sorted(p.suffix for p in tmp_path.iterdir())
    assert files == [".json", ".md"]
    data = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert [s["id"] for s in data["items"]] == ["n1", "a1", "n2"] and data["items"][2]["error"] == "RuntimeError: boom"
    assert data["items"][0]["answer"] == "$391.0 billion [C1]"  # misses can be read without re-running


def test_judge_failure_does_not_fail_the_answer():
    def broken(text, cited):
        raise ValueError("malformed judge output")
    s = score_item(numeric_item([Decimal("1")]), answer("It was $1"), ["ctx"], broken)
    assert s.faithfulness is None and s.numeric_correct is True


# --- final review fixes ---
CITE = [Citation("C1", "chunk", "h", "u", "7", "Net sales were $391.0 billion")]


@pytest.mark.parametrize("text", [
    "Net sales were $391.0 billion [C1]. This figure does not include sales taxes.",
    "Revenue was $391.0 billion [C1]; Apple does not provide guidance.",
    "Revenue was $391.0 billion [C1], though the excerpts do not provide a segment breakdown.",
])
def test_cited_answer_with_negation_is_not_an_abstention(text):
    s = score_item(numeric_item([Decimal("391035000000")]), answer(text, citations=CITE), [], None)
    assert s.abstained is False and s.numeric_correct is True


def test_uncited_refusal_counts_as_abstention():
    s = score_item(abstain_item(), answer("The filings do not provide forecasts, so I can't answer."), [], None)
    assert s.abstained and s.abstain_correct


def test_judge_timeout_does_not_fail_the_answer():
    def slow(text, cited):
        raise TimeoutError("judge timed out")
    s = score_item(numeric_item([Decimal("1")]), answer("It was $1"), ["ctx"], slow)
    assert s.faithfulness is None and s.numeric_correct is True


def test_summary_has_accuracy_by_kind_and_abstain_precision(tmp_path):
    items = [numeric_item([Decimal("5")], "n1"), abstain_item("a1"),
             GoldenItem(id="c1", kind="compare", question="q", expected_values=[
                 ExpectedValue(ticker="AAPL", metric="revenue", fiscal_year=2024, value=Decimal("7"), unit="USD")])]
    replies = iter(["It was $5", "I don't know", "I don't know"])
    summary = run_eval(lambda q: answer(next(replies)), items, "fake", tmp_path)
    assert summary["accuracy_by_kind"] == {"numeric": 1.0, "compare": 0.0}
    assert summary["abstain_precision"] == 0.5   # 2 abstentions, 1 was right


def test_adversarial_refusals_count_as_abstentions_not_false_abstains(tmp_path):
    items = [GoldenItem(id="adv-1", kind="adversarial", question="q", should_abstain=True),
             GoldenItem(id="adv-2", kind="adversarial", question="q", expected_values=[
                 ExpectedValue(ticker="AAPL", metric="revenue", fiscal_year=2024, value=Decimal("5"), unit="USD")])]
    replies = iter(["I don't know", "It was $5"])
    summary = run_eval(lambda q: answer(next(replies)), items, "fake", tmp_path)
    assert summary["abstain_recall"] == 1.0 and summary["false_abstain_rate"] == 0.0
    assert summary["abstain_precision"] == 1.0  # a right refusal of an adversarial item is a right abstention
    assert summary["accuracy_by_kind"] == {"adversarial": 1.0}


def test_judge_reads_block_content():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    llm = GenericFakeChatModel(messages=iter([AIMessage(content=[
        {"type": "text", "text": '{"score": 0.75, "unsupported_claims": []}'}])]))
    assert judge_faithfulness("claim", ["support"], llm) == 0.75


def test_plan_scores_from_existing_labels():
    from evals.scoring import score_plan
    plan = {"tickers": ["AAPL"], "fiscal_years": [2023, 2024], "metrics": ["revenue"], "intent": "metric"}
    assert score_plan(numeric_item([Decimal("1")]), plan) == {"tickers": True, "years": True, "metrics": True}
    nar = GoldenItem(id="nar-JPM-2024-abcd1234", kind="narrative", question="q")
    assert score_plan(nar, {"tickers": ["JPM"], "fiscal_years": [2025], "metrics": []}) == \
        {"tickers": True, "years": False}
    assert score_plan(numeric_item([Decimal("1")]), None) is None


def test_abstain_item_scored_on_plan_abstention():
    from evals.scoring import score_plan
    assert score_plan(abstain_item(), {"tickers": [], "abstain_reason": "I only cover..."}) == {"abstained_at_plan": True}
    assert score_plan(abstain_item(), {"tickers": ["AAPL"], "abstain_reason": None}) == {"abstained_at_plan": False}


def test_daily_quota_aborts_then_resume_finishes(tmp_path):
    from evals.run_eval import QuotaExhausted
    items = [numeric_item([Decimal("5")], "n1"), numeric_item([Decimal("5")], "n2"), numeric_item([Decimal("5")], "n3")]
    calls = []

    def flaky(q):
        calls.append(q)
        if len(calls) == 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        return answer("5 [C1]")

    with pytest.raises(QuotaExhausted):
        run_eval(flaky, items, "fake", tmp_path)
    checkpoint = tmp_path / "fake.checkpoint.jsonl"
    assert [json.loads(l)["id"] for l in checkpoint.read_text().splitlines()] == ["n1"]

    healthy = []
    summary = run_eval(lambda q: healthy.append(q) or answer("5 [C1]"), items, "fake", tmp_path, resume=True)
    assert summary["n"] == 3 and len(healthy) == 2 and not checkpoint.exists()
    data = json.loads(next(tmp_path.glob("*-fake.json")).read_text())
    assert [s["id"] for s in data["items"]] == ["n1", "n2", "n3"]


def test_report_keeps_plan_models_verified(tmp_path):
    plan = {"tickers": ["AAPL"], "fiscal_years": [2024], "metrics": ["revenue"], "abstain_reason": None}
    ans = Answer(text="5 [F1]", citations=[], abstained=False, plan=plan, verified=True, models=["m1"])
    summary = run_eval(lambda q: ans, [numeric_item([Decimal("5")])], "fake", tmp_path)
    item = json.loads(next(tmp_path.glob("*.json")).read_text())["items"][0]
    assert item["plan"] == plan and item["models"] == ["m1"] and item["verified"] is True
    assert item["plan_scores"] == {"tickers": True, "years": True, "metrics": True}
    assert summary["plan_ticker_acc"] == 1.0 and summary["verified_rate"] == 1.0 and summary["models"] == {"m1": 1}


def test_judge_reads_fact_citations_too(tmp_path):
    fact = Citation("F1", "fact", "AAPL|revenue|2024", "u", None, "AAPL revenue FY2024 = 5 USD")
    seen = []
    run_eval(lambda q: answer("5 [F1]", citations=[fact]), [numeric_item([Decimal("5")])], "fake", tmp_path,
             judge=lambda text, cited: seen.append(cited) or 1.0)
    assert seen == [["AAPL revenue FY2024 = 5 USD"]]
