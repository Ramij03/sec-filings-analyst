import uuid
from datetime import datetime, timedelta, timezone

from filings.db.queries import cache_get, cache_put, has_chunks, log_query, set_feedback, spent_since


def test_cache_miss_hit_upsert_and_ttl(db):
    assert cache_get(db, "k", 30) is None
    cache_put(db, "k", {"text": "one"})
    cache_put(db, "k", {"text": "two"})
    assert cache_get(db, "k", 30) == {"text": "two"}
    db.execute("update answer_cache set created_at = now() - interval '31 days'")
    assert cache_get(db, "k", 30) is None


def test_log_query_and_spent_since(db):
    old, new = str(uuid.uuid4()), str(uuid.uuid4())
    log_query(db, {"request_id": old, "question": "q1", "cost_usd": 0.5, "plan": {"tickers": ["AAPL"]},
                   "models": ["m"], "node_ms": {"plan": 3}, "cached": False})
    log_query(db, {"request_id": new, "question": "q2", "cost_usd": 0.25, "error": None})
    db.execute("update query_log set created_at = now() - interval '2 days' where request_id = %s", (old,))
    since = datetime.now(timezone.utc) - timedelta(days=1)
    assert spent_since(db, since) == 0.25
    assert spent_since(db, since - timedelta(days=5)) == 0.75
    row = db.execute("select plan, models, node_ms from query_log where request_id = %s", (old,)).fetchone()
    assert row == ({"tickers": ["AAPL"]}, ["m"], {"plan": 3})


def test_feedback_only_for_known_request(db):
    rid = str(uuid.uuid4())
    log_query(db, {"request_id": rid, "question": "q"})
    assert set_feedback(db, rid, "up", "nice") is True
    assert db.execute("select feedback, feedback_comment from query_log").fetchone() == ("up", "nice")
    assert set_feedback(db, str(uuid.uuid4()), "down", "") is False


def test_has_chunks_per_embedding_model(seeded_db):
    assert has_chunks(seeded_db, "fake-embedder") is True
    assert has_chunks(seeded_db, "text-embedding-3-small") is False
