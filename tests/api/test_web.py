import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import filings.api.app as app_mod
from filings.api.app import create_app

STATIC = Path(app_mod.__file__).parent / "static"


class NoService:
    """The page and its assets need no database or models."""


@pytest.fixture
def client():
    return TestClient(create_app(NoService()))


def test_page_has_form_examples_progress_and_reasoning(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    for marker in ('id="ask-form"', 'id="examples"', 'id="progress"', 'aria-live="polite"', 'id="reasoning"',
                   'id="citations"', 'id="figures"', 'src="/static/app.js"'):
        assert marker in r.text


def test_assets_are_served(client):
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").headers["content-type"].startswith("text/css")


def test_security_headers(client):
    h = client.get("/").headers
    assert "default-src 'self'" in h["content-security-policy"] and "frame-ancestors 'none'" in h["content-security-policy"]
    assert h["x-content-type-options"] == "nosniff"
    assert "content-security-policy" not in client.get("/docs").headers  # Swagger UI loads its assets from a CDN


def test_untrusted_text_is_never_parsed_as_html():
    js = (STATIC / "app.js").read_text()
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in js
    assert "https:\\/\\/www\\.sec\\.gov\\/" in js  # only SEC links become clickable


def test_page_and_assets_revalidate_so_deploys_take_effect(client):
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page script")
def test_question_builder_and_chart_logic():
    script = (STATIC / "app.js").read_text() + """
    const fact = (metric, value) => ({ metric, value, unit: "USD" });
    console.log(JSON.stringify({
      names: [["BAC", "BANK OF AMERICA CORP /DE/"], ["IBM", "INTERNATIONAL BUSINESS MACHINES CORP"], ["T", "AT&T INC."],
        ["TJX", "TJX COMPANIES INC /DE/"], ["MMM", "3M CO"], ["LLY", "ELI LILLY & Co"]].map(([t, n]) => shortName(t, n)),
      change_up: overallChange([{ ticker: "A", metric: "revenue_change_pct", value: "5", unit: "%" },
        { ticker: "A", metric: "revenue_change_pct", value: "-12.34", unit: "%" }], "A", "revenue"),
      years: sharedYears([{ years: [2024, 2025, 2026] }, { years: [2023, 2024, 2025] }]),
      none: sharedYears([{ years: [2023] }, { years: [2026] }]),
      change: buildQuestion(["NVDA"], "revenue", 2024, 2025),
      compare: buildQuestion(["AAPL", "MSFT", "NVDA"], "net income", 2025, 2025),
      spans: barSpans([100, 50, -100]), zeros: barSpans([0, 0]),
      charted: [...chartable([fact("revenue", "5"), fact("revenue_change", "1"), fact("revenue_change_pct", "2")]).keys()],
      money: [compact("391035000000", "USD"), compact("-1500000", "USD"), compact("6.08", "USD/shares"), compact("72.72", "%")],
    }));"""
    run = subprocess.run(["node", "-e", "const document = { addEventListener() {} };" + script],
                         capture_output=True, text=True, check=True)
    out = json.loads(run.stdout)
    assert out["names"] == ["Bank of America", "IBM", "AT&T", "TJX Companies", "3M", "Eli Lilly"]
    assert out["change_up"] == {"text": "\u25bc 12.3%", "up": False}  # the last one covers the whole range
    assert out["years"] == [2024, 2025] and out["none"] == []
    assert out["change"] == "How did NVDA revenue change from fiscal 2024 to fiscal 2025?"
    assert out["compare"] == "Compare AAPL, MSFT and NVDA net income in fiscal 2025."
    assert out["spans"] == [{"start": 50, "width": 50}, {"start": 50, "width": 25}, {"start": 0, "width": 50}]
    assert out["zeros"] == [{"start": 0, "width": 0}] * 2
    assert out["charted"] == ["revenue"]
    assert out["money"] == ["$391.0B", "\u2212$1.5M", "$6.08", "72.72%"]
