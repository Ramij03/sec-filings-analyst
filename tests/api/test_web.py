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
