"""Guards for the public demo: a per-client rate limit and a daily spend budget.

shortcut: both keep in-process state (per instance, reset on restart; spend is reloaded from query_log at startup).
Move them to Postgres or Redis before running more than one instance.
"""
import logging
import threading
import time
from collections import deque
from datetime import date, datetime, timezone

log = logging.getLogger(__name__)
MINUTE, DAY = 60.0, 86_400.0


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


class RateLimiter:
    """Sliding one-minute and one-day windows per client key."""
    MAX_KEYS = 10_000  # prune idle clients past this many

    def __init__(self, per_minute: int, per_day: int, now=time.monotonic):
        self.per_minute, self.per_day, self.now = per_minute, per_day, now
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """None: allowed (and counted). Otherwise the seconds to wait."""
        with self._lock:
            t = self.now()
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= t - DAY:
                hits.popleft()
            recent = [h for h in hits if h > t - MINUTE]
            if len(recent) >= self.per_minute:
                return recent[0] + MINUTE - t
            if len(hits) >= self.per_day:
                return hits[0] + DAY - t
            hits.append(t)
            if len(self._hits) > self.MAX_KEYS:
                for k in [k for k, h in self._hits.items() if not h or h[-1] <= t - DAY]:
                    del self._hits[k]
            return None

    def refund(self, key: str) -> None:
        """Un-count the last allowed hit (the request was refused before doing any work)."""
        with self._lock:
            if hits := self._hits.get(key):
                hits.pop()


class Budget:
    """Daily spend cap. Each request reserves the most it may cost before it starts, so a burst of
    concurrent requests cannot jointly overshoot; settle() swaps the reservation for the real cost."""
    ALERT_AT = 0.8

    def __init__(self, cap_usd: float, reserve_usd: float, spent_usd: float = 0.0, today=utc_today):
        self.cap, self.reserve, self.spent, self.today = cap_usd, reserve_usd, spent_usd, today
        self.day, self.in_flight, self._alerted = today(), 0, False
        self._lock = threading.Lock()

    def _roll(self) -> None:
        if (d := self.today()) != self.day:
            self.day, self.spent, self._alerted = d, 0.0, False

    def try_reserve(self) -> bool:
        with self._lock:
            self._roll()
            if self.spent + (self.in_flight + 1) * self.reserve > self.cap:
                return False
            self.in_flight += 1
            return True

    def settle(self, actual_usd: float) -> None:
        with self._lock:
            self._roll()
            self.in_flight = max(0, self.in_flight - 1)
            self.spent += actual_usd
            if not self._alerted and self.spent >= self.ALERT_AT * self.cap:
                self._alerted = True
                log.warning("spend_alert", extra={"spent_usd": round(self.spent, 6), "cap_usd": self.cap})

    @property
    def exhausted(self) -> bool:
        with self._lock:
            self._roll()
            return self.spent + self.reserve > self.cap
