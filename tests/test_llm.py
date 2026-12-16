from dataclasses import replace

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from filings.config import Settings
from filings.llm import chat_model

BASE = Settings("db", "", "", "gpt-6-luna", "text-embedding-3-small", 1536, 0.0, 0.0)


def test_openai_model_gets_reasoning_effort_none(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    llm = chat_model(BASE)
    assert isinstance(llm, ChatOpenAI) and llm.reasoning_effort == "none" and llm.temperature == 0


def test_claude_model_gets_no_temperature(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm = chat_model(replace(BASE, chat_model="claude-sonnet-5-5"))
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
    llm = chat_model(replace(BASE, chat_model=GEMINI_CHAIN))
    models = [llm.runnable, *llm.fallbacks]
    assert all(isinstance(m, ChatGoogleGenerativeAI) for m in models)
    assert [m.model.removeprefix("models/") for m in models] == \
        ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]
    assert all(m.max_retries <= 1 for m in models)  # out of quota: move on instead of retrying


def test_single_model_is_not_wrapped(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    assert isinstance(chat_model(replace(BASE, chat_model="gemini-3.5-flash-lite")), ChatGoogleGenerativeAI)
