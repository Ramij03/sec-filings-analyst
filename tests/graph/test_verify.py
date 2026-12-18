import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from filings.graph.nodes.generate import parse_citations
from filings.graph.nodes.verify import verify_answer
from tests.graph.helpers import bundle, chunk, fact


def check(text, b, chunks=(), judge=None):
    chunks = list(chunks)
    return verify_answer(text, parse_citations(text, b, chunks), b, chunks, judge)


def test_compliant_answer_passes():
    assert check("Apple's revenue in fiscal 2024, ended September 28, 2024, was $391.0 billion [F1].", bundle(fact())) == []


def test_invented_number_flagged():
    assert check("Revenue was $400 billion [F1].", bundle(fact())) == ["unsupported number: $400 billion"]


def test_excerpt_number_in_millions_supports_answer():
    assert check("Net revenue was $182.4 billion [C1].", bundle(), [chunk(text="Total net revenue 182,447")]) == []


def test_number_only_in_uncited_excerpt_is_flagged():
    chunks = [chunk(1, "Total 5,000"), chunk(2, "Total net revenue 182,447")]
    assert check("Net revenue was $182.4 billion [C1].", bundle(), chunks) == ["unsupported number: $182.4 billion"]


def test_unknown_citation_flagged():
    assert check("Revenue was $391.0 billion [F1] [F7].", bundle(fact())) == ["unknown citation [F7]"]


def test_numbers_without_citations_flagged():
    assert check("Revenue was $391.0 billion.", bundle(fact())) == ["answer has numbers but cites nothing"]


def test_computed_change_passes():
    b = bundle(fact("F1", "100"), fact("F2", "110", year=2025), fact("F3", "10.00", metric="revenue_change_pct", unit="%",
                                                                       ref="computed|x"))
    assert check("Revenue rose 10.00% [F3] to $110 [F2].", b) == []


def _judge(reply):
    return RunnableLambda(lambda msgs: AIMessage(reply))


def test_low_judge_score_flags_claims():
    j = _judge('{"score": 0.2, "unsupported_claims": ["growth came from Mars"]}')
    assert check("Growth came from Mars [C1].", bundle(), [chunk()], judge=j) == ["judge: growth came from Mars"]


def test_judge_error_is_ignored_and_judge_skipped_without_chunk_citations():
    def boom(msgs):
        raise TimeoutError("judge timed out")
    assert check("Drivers were services [C1].", bundle(), [chunk()], judge=RunnableLambda(boom)) == []
    calls = []
    j = RunnableLambda(lambda m: calls.append(1) or AIMessage('{"score": 0.0, "unsupported_claims": ["x"]}'))
    assert check("Revenue was $391.0 billion [F1].", bundle(fact()), judge=j) == [] and calls == []


def test_grouped_markers_count_as_citations():
    b = bundle(fact("F1", "100"), fact("F2", "110", year=2025))
    assert check("Revenue went from $100 to $110 [F1, F2].", b) == []
    assert check("Revenue was $110 [F2, F9].", b) == ["unknown citation [F9]"]


def test_uncited_fact_does_not_back_a_number():  # review I2
    b = bundle(fact("F1", "21400000000", metric="net_income", year=2023),
               fact("F2", "17700000000", metric="net_income", year=2024))
    assert check("Net income was $17.7 billion in fiscal 2024 [F1].", b) == ["unsupported number: $17.7 billion"]


def test_answer_citing_nothing_is_flagged():  # review I4
    assert check("Apple's main risk is supplier concentration.", bundle(), [chunk()]) == ["answer cites nothing"]


def test_numbers_from_the_question_are_allowed():  # review I5
    b, text = bundle(fact()), "No: revenue was $391.0 billion [F1], below $400 billion."
    assert verify_answer(text, parse_citations(text, b, []), b, [], None,
                         question="Was Apple's revenue above $400 billion in fiscal 2024?") == []


def test_question_number_alone_is_not_verified():
    b, text = bundle(fact()), "Yes, Apple's revenue was $900 billion [F1]."
    assert verify_answer(text, parse_citations(text, b, []), b, [], None,
                         question="Apple's revenue was $900 billion in fiscal 2024, right?") == \
        ["unsupported number: $900 billion"]


def _change_bundle(value="-3708000000", pct="-17.35"):
    return bundle(fact("F1", value, metric="revenue_change", ref="computed|a"),
                  fact("F2", pct, metric="revenue_change_pct", unit="%", ref="computed|b"))


def test_wrong_direction_word_is_flagged():
    assert check("Revenue increased $3.7 billion, or 17.35% [F1, F2].", _change_bundle()) == \
        ["wrong direction: says increase but the cited change is negative"]
    assert check("Revenue fell $3.7 billion [F1].", _change_bundle(value="3708000000")) == \
        ["wrong direction: says decrease but the cited change is positive"]


def test_right_direction_and_mixed_sentences_pass():
    assert check("Revenue decreased $3.7 billion, or 17.35% [F1, F2].", _change_bundle()) == []
    b = bundle(fact("F1", "-3708000000", metric="revenue_change", ref="computed|a"),
               fact("F2", "500000000", metric="sga_change", ref="computed|b"))
    assert check("Revenue fell $3.7 billion [F1] while SG&A rose $0.5 billion [F2].", b) == []


def test_judge_outage_is_reported_as_a_note():
    def boom(msgs):
        raise TimeoutError("judge timed out")
    notes = []
    text, b, chunks = "Drivers were services [C1].", bundle(), [chunk()]
    assert verify_answer(text, parse_citations(text, b, chunks), b, chunks, RunnableLambda(boom), notes=notes) == []
    assert notes == ["claim check unavailable"]


def test_each_sentence_with_a_number_carries_its_own_citation():
    b = bundle(fact("F1", "100"), fact("F2", "110", year=2025))
    assert check("Revenue was $100 in fiscal 2024 [F1]. It reached $110 in fiscal 2025.", b) == \
        ["number without a citation in its sentence: $110", "unsupported number: $110"]
    assert check("Revenue was $110 in fiscal 2025 [F2]. That is $110 in total.", b) == \
        ["number without a citation in its sentence: $110"]
    assert check("Revenue was $100 in fiscal 2024 [F1]. It reached $110 in fiscal 2025 [F2].", b) == []


def test_abbreviations_do_not_split_sentences():
    b = bundle(fact("F1", "100"))
    assert check("U.S. revenue was $100 [F1].", b) == []


def test_loss_wording_is_not_read_as_a_wrong_direction():
    b = bundle(fact("F1", "500000000", metric="net_income_change", ref="computed|a"))
    assert check("The net loss decreased by $0.5 billion [F1].", b) == []
    assert check("Net income decreased by $0.5 billion [F1].", b) != []


def test_mentioning_a_loss_does_not_excuse_a_wrong_revenue_direction():
    b = bundle(fact("F1", "-2000000000", metric="revenue_change", ref="computed|a"))
    assert check("Revenue increased by $2.0 billion [F1] despite the loss of a customer.", b) != []
