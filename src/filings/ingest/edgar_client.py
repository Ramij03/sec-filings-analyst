"""Minimal SEC EDGAR client: identifies itself, throttles below the fair-access limit, retries transient errors."""
import logging
import random
import time
from dataclasses import dataclass
from datetime import date

import httpx

log = logging.getLogger(__name__)
_sleep = time.sleep  # patched in tests

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
DATA_URL = "https://data.sec.gov"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"
RETRYABLE = {429, 500, 502, 503, 504}
ATTEMPTS = 3


class EdgarError(Exception):
    pass


@dataclass(frozen=True)
class FilingRef:
    accession: str
    cik: str
    form: str
    filed_at: date
    period_end: date
    url: str


def _pad(cik: str) -> str:
    return str(int(cik)).zfill(10)


class EdgarClient:
    def __init__(self, user_agent: str, max_rps: float = 8.0, http: httpx.Client | None = None,
                 timeout_s: float = 30.0):
        if not user_agent.strip():
            raise EdgarError("SEC_USER_AGENT is empty: SEC requires '<app name> <contact email>'")
        self._headers = {"User-Agent": user_agent}
        self._http = http or httpx.Client(timeout=timeout_s, follow_redirects=True)
        self._min_interval = 1.0 / max_rps
        self._last = 0.0
        self._tickers: dict[str, tuple[str, str]] | None = None

    def _get(self, url: str) -> httpx.Response:
        for attempt in range(1, ATTEMPTS + 1):
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                _sleep(wait)
            self._last = time.monotonic()
            try:
                resp = self._http.get(url, headers=self._headers)
            except httpx.TransportError as e:  # timeouts, connection resets
                err = f"{type(e).__name__}: {e}"
            else:
                if resp.status_code == 200:
                    return resp
                if resp.status_code not in RETRYABLE:
                    raise EdgarError(f"GET {url} -> {resp.status_code}")
                err = f"HTTP {resp.status_code}"
            log.warning("edgar retry", extra={"url": url, "attempt": attempt, "error": err})
            if attempt < ATTEMPTS:
                _sleep(2 ** (attempt - 1) + random.random() * 0.5)
        raise EdgarError(f"GET {url} failed after {ATTEMPTS} attempts: {err}")

    def cik_for_ticker(self, ticker: str) -> tuple[str, str]:
        """Return (10-digit CIK, company name)."""
        if self._tickers is None:
            rows = self._get(TICKERS_URL).json().values()
            self._tickers = {r["ticker"].upper(): (_pad(r["cik_str"]), r["title"]) for r in rows}
        key = ticker.strip().upper().replace(".", "-")
        if key not in self._tickers:
            raise EdgarError(f"unknown ticker: {key}")
        return self._tickers[key]

    def submissions(self, cik: str) -> dict:
        return self._get(f"{DATA_URL}/submissions/CIK{_pad(cik)}.json").json()

    def company_facts(self, cik: str) -> dict:
        return self._get(f"{DATA_URL}/api/xbrl/companyfacts/CIK{_pad(cik)}.json").json()

    def get_document(self, url: str) -> str:
        return self._get(url).text


def list_10k_filings(submissions: dict, cik: str, limit: int) -> list[FilingRef]:
    """Newest-first original 10-Ks with an HTML primary document (amendments and .txt filings skipped)."""
    recent = submissions["filings"]["recent"]
    refs = []
    for acc, filed, period, form, doc in zip(recent["accessionNumber"], recent["filingDate"],
                                             recent["reportDate"], recent["form"], recent["primaryDocument"]):
        if form != "10-K" or not doc.lower().endswith((".htm", ".html")) or not period:
            continue
        url = f"{ARCHIVES_URL}/{int(cik)}/{acc.replace('-', '')}/{doc}"
        refs.append(FilingRef(acc, _pad(cik), form, date.fromisoformat(filed), date.fromisoformat(period), url))
    refs.sort(key=lambda r: r.filed_at, reverse=True)
    return refs[:limit]


def _ten_ks_in(page: dict, cik: str) -> list[FilingRef]:
    return list_10k_filings({"filings": {"recent": page}}, cik, limit=10**6)


def ten_k_filings(client: EdgarClient, cik: str, limit: int) -> list[FilingRef]:
    """Newest-first 10-Ks, reading older submission pages only until `limit` are found.

    Heavy filers (banks) push 10-Ks out of the "recent" block within months.
    """
    subs = client.submissions(cik)
    refs = _ten_ks_in(subs["filings"]["recent"], cik)
    for f in subs["filings"].get("files", []):
        if len(refs) >= limit:
            break
        refs += _ten_ks_in(client._get(f"{DATA_URL}/submissions/{f['name']}").json(), cik)
    refs.sort(key=lambda r: r.filed_at, reverse=True)
    return refs[:limit]
