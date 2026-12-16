import logging
import threading
from datetime import date

from filings.api.guards import Budget, RateLimiter


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_rate_limit_per_minute_and_keys_are_independent():
    clock = Clock()
    rl = RateLimiter(per_minute=2, per_day=10, now=clock)
    assert rl.check("a") is None and rl.check("a") is None
    assert 59 < rl.check("a") <= 60
    assert rl.check("b") is None
    clock.t += 61
    assert rl.check("a") is None


def test_rate_limit_per_day():
    clock = Clock()
    rl = RateLimiter(per_minute=100, per_day=3, now=clock)
    for _ in range(3):
        assert rl.check("a") is None
        clock.t += 120
    assert rl.check("a") > 0
    clock.t += 86_400
    assert rl.check("a") is None


def test_budget_refuses_the_reservation_that_would_cross_the_cap():
    b = Budget(cap_usd=1.0, reserve_usd=0.4)
    assert b.try_reserve() and b.try_reserve() and not b.try_reserve()
    b.settle(0.1)
    assert b.spent == 0.1 and b.try_reserve()  # 0.1 spent + 2 × 0.4 reserved ≤ 1.0


def test_budget_resets_at_utc_midnight():
    days = [date(2026, 12, 16)]
    b = Budget(cap_usd=1.0, reserve_usd=0.2, spent_usd=0.9, today=lambda: days[0])
    assert b.exhausted and not b.try_reserve()
    days[0] = date(2026, 12, 17)
    assert not b.exhausted and b.try_reserve()


def test_concurrent_reservations_never_exceed_the_cap():
    b = Budget(cap_usd=1.0, reserve_usd=0.1)
    results, start = [], threading.Barrier(50)

    def go():
        start.wait()
        results.append(b.try_reserve())

    threads = [threading.Thread(target=go) for _ in range(50)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count(True) == 10


def test_budget_warns_once_at_80_percent(caplog):
    b = Budget(cap_usd=1.0, reserve_usd=0.05)
    with caplog.at_level(logging.WARNING, logger="filings.api.guards"):
        for _ in range(3):
            b.try_reserve()
            b.settle(0.3)
    assert [r.message for r in caplog.records] == ["spend_alert"]
