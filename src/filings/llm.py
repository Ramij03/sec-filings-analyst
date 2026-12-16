import os

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from filings.config import Settings

TIMEOUT_S = 60
RETRIES = 3


def _one(model: str) -> BaseChatModel:
    if model.startswith("gemini"):
        # max_retries=1: when a free-tier quota is hit, fall through to the next model instead of waiting.
        return ChatGoogleGenerativeAI(model=model, temperature=0, timeout=TIMEOUT_S, max_retries=1,
                                      google_api_key=os.environ.get("GEMINI_API_KEY"))
    if model.startswith("claude"):
        # Claude Sonnet 5.5 rejects a non-default temperature.
        return ChatAnthropic(model=model, timeout=TIMEOUT_S, max_retries=RETRIES)
    # gpt-6 models need reasoning_effort="none" to accept temperature or tools.
    return ChatOpenAI(model=model, temperature=0, reasoning_effort="none", timeout=TIMEOUT_S, max_retries=RETRIES)


def with_fallbacks(models: list[BaseChatModel]) -> Runnable:
    """First model answers; on any error (quota, outage) the next one in the list tries."""
    return models[0] if len(models) == 1 else models[0].with_fallbacks(models[1:])


def chat_model(settings: Settings) -> Runnable:
    """CHAT_MODEL may list several models, comma-separated, in fallback order."""
    return with_fallbacks([_one(m.strip()) for m in settings.chat_model.split(",") if m.strip()])
