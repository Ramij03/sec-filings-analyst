from decimal import Decimal

from evals.generate_numeric import generate_numeric_questions
from evals.golden_schema import load_golden


def _fact(db, ev):
    return db.execute(
        "select value from facts f join companies c using (cik) where c.ticker=%s and metric=%s and fiscal_year=%s",
        (ev.ticker, ev.metric, ev.fiscal_year)).fetchone()[0]


def test_numeric_generation_is_deterministic_and_grounded(seeded_db):
    a = generate_numeric_questions(seeded_db, n=10, seed=7)
    assert len(a) == 10
    assert [i.id for i in a] == [i.id for i in generate_numeric_questions(seeded_db, n=10, seed=7)]
    for item in a:
        assert item.kind == "numeric" and item.expected_values
        for ev in item.expected_values:
            assert _fact(seeded_db, ev) == ev.value


def test_change_questions_carry_both_years(seeded_db):
    items = generate_numeric_questions(seeded_db, n=1000, seed=7)
    change = [i for i in items if i.id.startswith("chg-")]
    assert change and all({ev.fiscal_year for ev in i.expected_values} == {2023, 2024} for i in change)
    assert any("fiscal 2023 to fiscal 2024" in i.question for i in change)


def test_decimal_values_survive_jsonl_round_trip(seeded_db, tmp_path):
    items = generate_numeric_questions(seeded_db, n=5, seed=7)
    (tmp_path / "numeric.jsonl").write_text("\n".join(i.model_dump_json() for i in items) + "\n")
    loaded = load_golden(tmp_path)
    assert [ev.value for i in loaded for ev in i.expected_values] == \
           [ev.value for i in items for ev in i.expected_values]
    assert all(isinstance(ev.value, Decimal) for i in loaded for ev in i.expected_values)


def test_all_golden_files_load_and_ids_unique():
    items = load_golden()
    assert items, "golden set is empty"
    assert len({i.id for i in items}) == len(items)
    assert all(i.should_abstain for i in items if i.kind == "abstain")
    assert all(i.gold_chunk_hashes for i in items if i.kind == "narrative")
