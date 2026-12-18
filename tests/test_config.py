from filings import config
import pytest

from filings.answer import Answer

REQUIRED = {"CHAT_MODEL": "gemini-x", "EMBEDDING_MODEL": "emb-x", "RERANK_MODEL": "rr-x"}


def _load(monkeypatch, **env):
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)  # the real .env must not leak in
    for k in ("JUDGE_MODEL", "RERANK_MODEL", "VERIFY_JUDGE", "CHAT_MODEL", "EMBEDDING_MODEL", "DAILY_SPEND_CAP_USD",
              "RATE_LIMIT_PER_MINUTE", "MAX_CONCURRENT"):
        monkeypatch.delenv(k, raising=False)
    for k, v in {"DATABASE_URL": "postgresql://x", **REQUIRED}.items():
        monkeypatch.setenv(k, v)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return config.load_settings()


def test_judge_model_defaults_to_chat_model(monkeypatch):
    s = _load(monkeypatch, CHAT_MODEL="m1")
    assert s.judge_model == "m1"


@pytest.mark.parametrize("name", ["CHAT_MODEL", "JUDGE_MODEL"])
def test_model_lists_are_rejected(monkeypatch, name):
    with pytest.raises(RuntimeError, match=name):
        _load(monkeypatch, **{name: "m1,m2"})


@pytest.mark.parametrize("missing", sorted(REQUIRED))
def test_model_names_must_come_from_env(monkeypatch, missing):
    # no model is hard-coded: a missing name fails at startup instead of silently using some default model
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("DATABASE_URL", "postgresql://x")
    for k, v in REQUIRED.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv(missing)
    with pytest.raises(RuntimeError, match=missing):
        config.load_settings()


def test_rerank_and_verify_judge_defaults_and_overrides(monkeypatch):
    s = _load(monkeypatch)
    assert s.rerank_model == "rr-x" and s.verify_judge is True
    s = _load(monkeypatch, RERANK_MODEL="none", VERIFY_JUDGE="false")
    assert s.rerank_model == "none" and s.verify_judge is False


def test_answer_new_fields_default_empty():
    a = Answer(text="t", citations=[], abstained=False)
    assert a.plan is None and a.verified is None and a.metrics_table == [] and a.models == []


def test_serving_settings_defaults_and_overrides(monkeypatch):
    s = _load(monkeypatch)
    assert (s.daily_spend_cap_usd, s.max_cost_per_request_usd, s.extra_cost_per_question_usd) == (5.0, 0.05, 0.0)
    assert (s.rate_limit_per_minute, s.rate_limit_per_day, s.max_concurrent) == (5, 50, 2)
    assert (s.request_timeout_s, s.cache_ttl_days, s.max_output_tokens, s.max_question_chars) == (90.0, 30, 2048, 500)
    s = _load(monkeypatch, DAILY_SPEND_CAP_USD="1.5", RATE_LIMIT_PER_MINUTE="2", MAX_CONCURRENT="4")
    assert (s.daily_spend_cap_usd, s.rate_limit_per_minute, s.max_concurrent) == (1.5, 2, 4)
