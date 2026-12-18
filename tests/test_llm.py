from dataclasses import replace

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

from filings.config import Settings
from filings.llm import _model


def build_chain(settings):
    return _model(settings.chat_model, settings, serving=False)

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


class QuotaExhausted(FakeListChatModel):
    def _call(self, *args, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")


def test_gemini_model_is_one_plain_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    llm = build_chain(replace(BASE, chat_model="gemini-3.5-flash-lite"))
    assert isinstance(llm, ChatGoogleGenerativeAI) and llm.model.removeprefix("models/") == "gemini-3.5-flash-lite"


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


def test_structured_model_wraps_the_chat_model(monkeypatch):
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
    llm_mod.structured_model(replace(BASE, chat_model="m1"), Schema)
    assert calls == [("m1", Schema, True)]


def test_judge_model_built_from_judge_setting(monkeypatch):
    from filings import llm as llm_mod
    built = []
    monkeypatch.setattr(llm_mod, "_one", lambda m, **kw: built.append(m) or FakeListChatModel(responses=["ok"]))
    llm_mod.judge_model(replace(BASE, chat_model="a", judge_model="j1"))
    assert built == ["j1"]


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
    gpt = _model(s.chat_model, s, serving=True)
    assert (gpt.max_tokens, gpt.request_timeout, gpt.max_retries) == (321, 12, 0)
    claude = _model(replace(s, chat_model="claude-sonnet-5-5").chat_model, replace(s, chat_model="claude-sonnet-5-5"), serving=True)
    assert (claude.max_tokens, claude.default_request_timeout, claude.max_retries) == (321, 12, 0)
    gemini = _model(replace(s, chat_model="gemini-3.5-flash-lite").chat_model, replace(s, chat_model="gemini-3.5-flash-lite"), serving=True)
    assert (gemini.max_output_tokens, gemini.timeout, gemini.max_retries) == (321, 12, 0)


def test_eval_chain_keeps_plan_2_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    llm = build_chain(replace(BASE, max_output_tokens=321))
    assert llm.max_tokens is None and llm.request_timeout == 60 and llm.max_retries == 3


def test_serving_retries_an_overloaded_model_briefly_and_nothing_else():
    from filings.llm import brisk

    def failing(errors):
        calls, waits = [], []

        def call(inp):
            calls.append(inp)
            if errors:
                raise RuntimeError(errors.pop(0))
            return "ok"
        return brisk(RunnableLambda(call), sleep=waits.append), calls, waits

    busy = "503 UNAVAILABLE. This model is currently experiencing high demand"
    llm, calls, waits = failing([busy, busy])
    assert llm.invoke("q") == "ok" and len(calls) == 3 and sum(waits) <= 3
    for errors, tries in (([busy] * 3, 3), (["read timeout"], 1), (["429 RESOURCE_EXHAUSTED"], 1)):
        llm, calls, _ = failing(errors)
        with pytest.raises(RuntimeError):
            llm.invoke("q")
        assert len(calls) == tries


def test_serving_does_not_retry_once_the_failed_call_was_slow():
    from filings.llm import brisk
    calls, now = [], [0.0]

    def slow(inp):
        calls.append(inp)
        now[0] += 11
        raise RuntimeError("503 UNAVAILABLE")
    with pytest.raises(RuntimeError):
        brisk(RunnableLambda(slow), sleep=lambda s: None, clock=lambda: now[0]).invoke("q")
    assert len(calls) == 1
