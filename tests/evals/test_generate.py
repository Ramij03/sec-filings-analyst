import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from evals.generate_compare import generate_compare_numeric
from evals.generate_narrative import generate_narrative_questions

QA = json.dumps({"question": "What supply risk did Apple describe for fiscal 2024?",
                 "answer": "Concentrated suppliers in Asia."})


def _fact(db, ticker, metric, year):
    return db.execute("select value from facts f join companies c using (cik) "
                      "where c.ticker=%s and metric=%s and fiscal_year=%s", (ticker, metric, year)).fetchone()[0]


def test_compare_numeric_grounded_and_multi_company(seeded_db):
    items = generate_compare_numeric(seeded_db, n=6, seed=7)
    assert items and all(i.kind == "compare" and len(i.expected_values) == 2 for i in items)
    assert any(len({ev.ticker for ev in i.expected_values}) == 2 for i in items)
    for i in items:
        for ev in i.expected_values:
            assert _fact(seeded_db, ev.ticker, ev.metric, ev.fiscal_year) == ev.value


def test_narrative_items_point_at_their_source_chunk(seeded_db):
    llm = FakeListChatModel(responses=[QA] * 10)
    items = generate_narrative_questions(seeded_db, llm, n=4, seed=7, min_tokens=0)
    assert len(items) == 4 and all(i.kind == "narrative" and len(i.gold_chunk_hashes) == 1 for i in items)
    hashes = [i.gold_chunk_hashes[0] for i in items]
    rows = seeded_db.execute("select content_hash, section from chunks where content_hash = any(%s)", (hashes,)).fetchall()
    assert {r[0] for r in rows} == set(hashes)
    assert all(i.gold_sections == [dict(rows)[i.gold_chunk_hashes[0]]] for i in items)
    assert items[0].reference_answer == "Concentrated suppliers in Asia."
    assert {i.id.split("-")[1] for i in items} == {"AAPL", "JPM"}  # spread across companies


def test_narrative_skips_unparseable_llm_output(seeded_db):
    llm = FakeListChatModel(responses=["not json", QA, QA, QA, QA])
    items = generate_narrative_questions(seeded_db, llm, n=2, seed=7, min_tokens=0)
    assert len(items) == 2


def test_short_names_read_like_a_person_would_write_them():
    from evals.generate_numeric import short_name
    assert [short_name(n) for n in ("AMAZON COM INC", "Apple Inc.", "Meta Platforms, Inc.", "CHEVRON CORP",
                                    "JPMORGAN CHASE & CO", "Walmart Inc.")] == \
        ["Amazon", "Apple", "Meta Platforms", "Chevron", "Jpmorgan Chase", "Walmart"]


def test_numeric_questions_cover_every_company(seeded_db):
    from evals.generate_numeric import generate_numeric_questions
    items = generate_numeric_questions(seeded_db, n=4, seed=7)
    assert {i.expected_values[0].ticker for i in items} == {"AAPL", "JPM"}
    assert all("Inc." not in i.question for i in items)


def test_compare_questions_cover_every_company(seeded_db):
    for seed in range(5):
        items = generate_compare_numeric(seeded_db, n=2, seed=seed)
        assert {ev.ticker for i in items for ev in i.expected_values} == {"AAPL", "JPM"}


def test_paraphrases_keep_ground_truth_and_avoid_planner_labels():
    from evals.generate_paraphrase import generate_paraphrases
    from evals.golden_schema import GoldenItem, ExpectedValue
    from filings.metrics import LABELS
    ev = lambda y: ExpectedValue(ticker="AAPL", metric="net_income", fiscal_year=y, value="1", unit="USD")  # noqa: E731
    items = [GoldenItem(id="num-a", kind="numeric", question="What was Apple's net income in fiscal 2025?",
                        expected_values=[ev(2025)]),
             GoldenItem(id="chg-a", kind="numeric", question="How did Apple's net income change from fiscal 2024 "
                        "to fiscal 2025?", expected_values=[ev(2024), ev(2025)])]
    out = generate_paraphrases(items, every=1)
    assert [i.question for i in out] == ["What did Apple report as its bottom line for FY2025?",
                                         "By how much did Apple's bottom line move between FY2024 and FY2025?"]
    assert all(i.kind == "paraphrase" and i.id.startswith("para-") for i in out)
    assert [i.expected_values for i in out] == [i.expected_values for i in items]
    assert not any(LABELS["net_income"] in i.question for i in out)
