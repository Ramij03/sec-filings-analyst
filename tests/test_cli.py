from filings.answer import Answer
from filings.cli import format_answer


def test_unverified_answer_still_shows_what_was_found():  # spec: show what was found on abstention
    a = Answer("I can't answer that reliably from the filings.", [], True, verified=False,
               metrics_table=[{"id": "F1", "snippet": "AAPL revenue FY2024 = 391,035,000,000 USD"}])
    out = format_answer(a)
    assert "can't answer" in out and "AAPL revenue FY2024 = 391,035,000,000 USD" in out and "verified: False" in out
