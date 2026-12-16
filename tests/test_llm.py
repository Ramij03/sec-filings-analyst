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
