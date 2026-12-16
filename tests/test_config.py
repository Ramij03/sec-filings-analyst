from filings import config
from filings.answer import Answer


def _load(monkeypatch, **env):
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)  # the real .env must not leak in
    for k in ("JUDGE_MODEL", "RERANK_MODEL", "VERIFY_JUDGE", "CHAT_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://x")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return config.load_settings()


def test_judge_model_defaults_to_chat_model(monkeypatch):
    s = _load(monkeypatch, CHAT_MODEL="m1,m2")
    assert s.judge_model == "m1,m2"


def test_rerank_and_verify_judge_defaults_and_overrides(monkeypatch):
    s = _load(monkeypatch)
    assert s.rerank_model == "Alibaba-NLP/gte-reranker-modernbert-base" and s.verify_judge is True
    s = _load(monkeypatch, RERANK_MODEL="none", VERIFY_JUDGE="false")
    assert s.rerank_model == "none" and s.verify_judge is False


def test_answer_new_fields_default_empty():
    a = Answer(text="t", citations=[], abstained=False)
    assert a.plan is None and a.verified is None and a.metrics_table == [] and a.models == []
