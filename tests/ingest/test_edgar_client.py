import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from filings.ingest import edgar_client
from filings.ingest.edgar_client import EdgarClient, EdgarError, list_10k_filings

UA = "Test App tester@example.com"
TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
           "1": {"cik_str": 1067983, "ticker": "BRK-B", "title": "Berkshire Hathaway Inc"}}


class Recorder:
    """httpx client backed by a handler; records every request."""

    def __init__(self, handler):
        self.requests = []

        def wrapped(request):
            self.requests.append(request)
            return handler(request, len(self.requests))

        self.client = httpx.Client(transport=httpx.MockTransport(wrapped))

    @property
    def calls(self):
        return len(self.requests)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(edgar_client, "_sleep", lambda s: None)


def ok_json(_req, _n):
    return httpx.Response(200, json={"cik": "320193"})


def test_refuses_empty_user_agent():
    with pytest.raises(EdgarError):
        EdgarClient(user_agent="")


def test_sends_user_agent_and_pads_cik():
    rec = Recorder(ok_json)
    EdgarClient(UA, http=rec.client).company_facts("320193")
    req = rec.requests[-1]
    assert req.headers["User-Agent"] == UA
    assert str(req.url) == "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"


def test_retries_503_then_succeeds():
    rec = Recorder(lambda req, n: httpx.Response(503) if n == 1 else ok_json(req, n))
    assert EdgarClient(UA, http=rec.client).submissions("320193")["cik"] == "320193"
    assert rec.calls == 2


def test_retries_timeout_then_succeeds():
    def handler(req, n):
        if n == 1:
            raise httpx.ReadTimeout("slow", request=req)
        return ok_json(req, n)
    rec = Recorder(handler)
    assert EdgarClient(UA, http=rec.client).submissions("320193")["cik"] == "320193"


def test_gives_up_after_3_attempts():
    rec = Recorder(lambda req, n: httpx.Response(429))
    with pytest.raises(EdgarError):
        EdgarClient(UA, http=rec.client).submissions("1")
    assert rec.calls == 3


def test_does_not_retry_404():
    rec = Recorder(lambda req, n: httpx.Response(404))
    with pytest.raises(EdgarError):
        EdgarClient(UA, http=rec.client).submissions("1")
    assert rec.calls == 1


@pytest.mark.parametrize("raw,cik", [("aapl", "0000320193"), (" AAPL ", "0000320193"), ("brk.b", "0001067983")])
def test_ticker_normalized(raw, cik):
    rec = Recorder(lambda req, n: httpx.Response(200, json=TICKERS))
    assert EdgarClient(UA, http=rec.client).cik_for_ticker(raw)[0] == cik


def test_ticker_map_fetched_once():
    rec = Recorder(lambda req, n: httpx.Response(200, json=TICKERS))
    c = EdgarClient(UA, http=rec.client)
    c.cik_for_ticker("AAPL")
    c.cik_for_ticker("BRK.B")
    assert rec.calls == 1


def test_unknown_ticker():
    rec = Recorder(lambda req, n: httpx.Response(200, json=TICKERS))
    with pytest.raises(EdgarError, match="unknown ticker: ZZZZ"):
        EdgarClient(UA, http=rec.client).cik_for_ticker("zzzz")


def test_throttle_spaces_requests(monkeypatch):
    slept = []
    monkeypatch.setattr(edgar_client, "_sleep", slept.append)
    rec = Recorder(ok_json)
    c = EdgarClient(UA, max_rps=5, http=rec.client)
    c.submissions("1")
    c.submissions("1")
    assert slept and max(slept) <= 0.2 and max(slept) > 0.1


def test_list_10k_excludes_amendments_and_non_html():
    subs = json.loads(Path("tests/fixtures/submissions_sample.json").read_text())
    refs = list_10k_filings(subs, "0000320193", limit=3)
    assert [r.form for r in refs] == ["10-K"] * 3
    assert all(r.url.endswith((".htm", ".html")) for r in refs)
    assert refs[0].filed_at > refs[1].filed_at
    assert refs[0].url == ("https://www.sec.gov/Archives/edgar/data/320193/"
                           "000032019324000123/aapl-20240928.htm")
    assert refs[0].period_end == date(2024, 9, 28)
    assert [r.accession for r in refs] == ["0000320193-24-000123", "0000320193-23-000106", "0000320193-21-000105"]


def _page(acc, form, filed, period, doc):
    return {"accessionNumber": [acc], "filingDate": [filed], "reportDate": [period], "form": [form],
            "primaryDocument": [doc]}


def test_ten_k_filings_pages_older_submissions_until_enough():
    from filings.ingest.edgar_client import ten_k_filings
    recent = {"cik": "19617", "filings": {
        "recent": _page("0000019617-26-000010", "10-K", "2026-02-14", "2025-12-31", "jpm-2025.htm"),
        "files": [{"name": "CIK0000019617-submissions-001.json"}, {"name": "CIK0000019617-submissions-002.json"},
                  {"name": "CIK0000019617-submissions-003.json"}]}}
    pages = {
        "/submissions/CIK0000019617.json": recent,
        "/submissions/CIK0000019617-submissions-001.json": _page("0000019617-25-000005", "424B2", "2025-03-01", "", "x.htm"),
        "/submissions/CIK0000019617-submissions-002.json": _page("0000019617-25-000009", "10-K", "2025-02-14", "2024-12-31", "jpm-2024.htm"),
        "/submissions/CIK0000019617-submissions-003.json": _page("0000019617-24-000009", "10-K", "2024-02-14", "2023-12-31", "jpm-2023.htm"),
    }
    rec = Recorder(lambda req, n: httpx.Response(200, json=pages[req.url.path]))
    refs = ten_k_filings(EdgarClient(UA, http=rec.client), "19617", limit=2)
    assert [r.period_end.year for r in refs] == [2025, 2024]
    assert rec.calls == 3  # stopped before page 003
