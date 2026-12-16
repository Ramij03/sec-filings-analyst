import io
import json
import logging
import uuid

import pytest
from fastapi.testclient import TestClient

from filings.api.app import create_app
from filings.api.logs import JsonFormatter
from tests.api.helpers import events, make_service, open_pool


@pytest.fixture
def pool(seeded_db):
    seeded_db.commit()
    p = open_pool()
    yield p
    p.close()


def test_json_formatter_includes_extra_fields():
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(JsonFormatter())
    lg = logging.getLogger("test.json")
    lg.addHandler(h)
    lg.propagate = False
    lg.warning("hello", extra={"request_id": "r1", "cost_usd": 0.5})
    d = json.loads(buf.getvalue())
    assert d["msg"] == "hello" and d["level"] == "WARNING" and d["request_id"] == "r1" and d["cost_usd"] == 0.5
    assert d["logger"] == "test.json" and "ts" in d


def test_every_response_has_a_request_id(seeded_db, pool):
    svc, _ = make_service(seeded_db, pool)
    c = TestClient(create_app(svc))
    assert uuid.UUID(c.get("/companies").headers["X-Request-ID"])
    r = c.post("/ask", json={"question": "q"})
    assert events(r)[-1]["request_id"] == r.headers["X-Request-ID"]


def test_ask_done_is_logged_without_the_question(seeded_db, pool, caplog):
    svc, _ = make_service(seeded_db, pool)
    with caplog.at_level(logging.INFO, logger="filings.api.service"):
        TestClient(create_app(svc)).post("/ask", json={"question": "my secret question"})
    done = [r for r in caplog.records if r.getMessage() == "ask_done"]
    assert len(done) == 1 and done[0].verified is True and done[0].cached is False and done[0].cost_usd > 0
    assert "secret" not in JsonFormatter().format(done[0])
