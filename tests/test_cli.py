from filings.answer import Answer
from filings.cli import format_answer


def test_unverified_answer_still_shows_what_was_found():  # spec: show what was found on abstention
    a = Answer("I can't answer that reliably from the filings.", [], True, verified=False,
               metrics_table=[{"id": "F1", "snippet": "AAPL revenue FY2024 = 391,035,000,000 USD"}])
    out = format_answer(a)
    assert "can't answer" in out and "AAPL revenue FY2024 = 391,035,000,000 USD" in out and "verified: False" in out


from filings.api.service import Refused, Stream  # noqa: E402
from filings.cli import warm_cache  # noqa: E402


class ScriptedService:
    """start() replays one scripted outcome per question."""

    def __init__(self, outcomes):
        self.outcomes, self.asked = outcomes, []

    def start(self, question, request_id, client):
        self.asked.append(question)
        o = self.outcomes[question]
        if o == "refused":
            return Refused(503, "busy")
        if o == "error":
            return Stream(iter([{"type": "error", "detail": "x"}]))
        answer = {"verified": o != "unverified", "abstained": o in ("declined", "unverified")}
        return Stream(iter([{"type": "node", "node": "plan"},
                            {"type": "answer", "cached": o == "hit", "answer": answer}]))


def test_warm_cache_asks_each_question_once_and_counts_outcomes():
    outcomes = {"a": "verified", "b": "hit", "c": "declined", "d": "unverified", "e": "error", "f": "refused"}
    svc = ScriptedService(outcomes)
    assert warm_cache(svc, list(outcomes)) == {"cached_now": 1, "already_cached": 1, "not_cacheable": 2, "failed": 2}
    assert svc.asked == list(outcomes)
