import pytest
from dataclasses import replace

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from filings.config import Settings
from filings.llm import build_chain

BASE = Settings("db", "", "", "gpt-6-luna", "text-embedding-3-small", 1536, 0.0, 0.0)


def test_openai_model_gets_reasoning_effort_none(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    llm = build_chain(BASE)
    assert isinstance(llm, ChatOpenAI) and llm.reasoning_effort == "none" and llm.temperature == 0


def test_claude_model_gets_no_temperature(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm = build_chain(replace(BASE, chat_model="claude-sonnet-5-5"))
    assert isinstance(llm, ChatAnthropic) and llm.temperature is None


from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402

from filings.llm import with_fallbacks  # noqa: E402

GEMINI_CHAIN = "gemini-3.5-flash-lite, gemini-3.1-flash-lite ,gemini-2.5-flash-lite"


class QuotaExhausted(FakeListChatModel):
    def _call(self, *args, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")


def test_next_model_answers_when_first_is_out_of_quota():
    llm = with_fallbacks([QuotaExhausted(responses=["x"]), FakeListChatModel(responses=["from backup"])])
    assert llm.invoke("hi").content == "from backup"


def test_gemini_chain_in_configured_order(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    llm = build_chain(replace(BASE, chat_model=GEMINI_CHAIN))
    models = [llm.runnable, *llm.fallbacks]
    assert all(isinstance(m, ChatGoogleGenerativeAI) for m in models)
    assert [m.model.removeprefix("models/") for m in models] == \
        ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]
    assert all(m.max_retries <= 1 for m in models)  # out of quota: move on instead of retrying


def test_single_model_is_not_wrapped(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    assert isinstance(build_chain(replace(BASE, chat_model="gemini-3.5-flash-lite")), ChatGoogleGenerativeAI)


from filings.llm import patient  # noqa: E402


class FailsThenAnswers(FakeListChatModel):
    fails: int = 2
    message: str = "429 RESOURCE_EXHAUSTED"

    def _call(self, *args, **kwargs):
        if self.fails:
            self.fails -= 1
            raise RuntimeError(self.message)
        return super()._call(*args, **kwargs)


def test_patient_waits_out_quota_then_answers():
    slept = []
    llm = patient(FailsThenAnswers(responses=["ok"]), wait_s=30, sleep=slept.append)
    assert llm.invoke("hi").content == "ok" and slept == [30, 30]


def test_patient_does_not_retry_other_errors():
    slept = []
    llm = patient(FailsThenAnswers(responses=["ok"], message="400 INVALID_ARGUMENT"), sleep=slept.append)
    with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
        llm.invoke("hi")
    assert slept == []


def test_patient_does_not_wait_on_daily_quota():
    slept = []
    msg = "429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    with pytest.raises(RuntimeError, match="PerDay"):
        patient(FailsThenAnswers(responses=["ok"], message=msg), sleep=slept.append).invoke("hi")
    assert slept == []


def test_structured_model_builds_one_structured_runnable_per_model(monkeypatch):
    from pydantic import BaseModel
    from filings import llm as llm_mod

    class Schema(BaseModel):
        word: str

    calls = []

    class Fake(FakeListChatModel):
        def with_structured_output(self, schema, include_raw=False, **kw):
            calls.append((self.responses[0], schema, include_raw))
            return FakeListChatModel(responses=["x"])

    monkeypatch.setattr(llm_mod, "_one", lambda m, **kw: Fake(responses=[m]))
    llm_mod.structured_model(replace(BASE, chat_model="m1, m2"), Schema)
    assert calls == [("m1", Schema, True), ("m2", Schema, True)]


def test_judge_model_chain_built_from_judge_setting(monkeypatch):
    from filings import llm as llm_mod
    built = []
    monkeypatch.setattr(llm_mod, "_one", lambda m, **kw: built.append(m) or FakeListChatModel(responses=["ok"]))
    llm_mod.judge_model(replace(BASE, chat_model="a", judge_model="j1,j2"))
    assert built == ["j1", "j2"]


def test_serving_chain_does_not_wait(monkeypatch):
    from filings import llm as llm_mod
    monkeypatch.setattr(llm_mod, "_one", lambda m, **kw: QuotaExhausted(responses=["x"]))
    monkeypatch.setattr(llm_mod, "patient", lambda llm, **kw: pytest.fail("serving chains must not wait"))
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        llm_mod.chat_model(BASE, serving=True).invoke("hi")
    llm_mod.judge_model(BASE, serving=True)


def test_serving_models_are_capped_and_give_up_fast(monkeypatch):
    from filings.llm import chat_model
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(k, "test")
    s = replace(BASE, max_output_tokens=321, request_timeout_s=60)
    gpt = chat_model(s, serving=True)
    assert (gpt.max_tokens, gpt.request_timeout, gpt.max_retries) == (321, 20, 0)
    claude = chat_model(replace(s, chat_model="claude-sonnet-5-5"), serving=True)
    assert (claude.max_tokens, claude.default_request_timeout, claude.max_retries) == (321, 20, 0)
    gemini = chat_model(replace(s, chat_model="gemini-3.5-flash-lite"), serving=True)
    assert (gemini.max_output_tokens, gemini.timeout, gemini.max_retries) == (321, 20, 0)


def test_eval_chain_keeps_plan_2_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    llm = build_chain(replace(BASE, max_output_tokens=321))
    assert llm.max_tokens is None and llm.request_timeout == 60 and llm.max_retries == 3
