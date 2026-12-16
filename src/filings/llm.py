from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from filings.config import Settings

TIMEOUT_S = 60
RETRIES = 3


def chat_model(settings: Settings) -> BaseChatModel:
    if settings.chat_model.startswith("claude"):
        # Claude Sonnet 5.5 rejects a non-default temperature.
        return ChatAnthropic(model=settings.chat_model, timeout=TIMEOUT_S, max_retries=RETRIES)
    # gpt-6 models need reasoning_effort="none" to accept temperature or tools.
    return ChatOpenAI(model=settings.chat_model, temperature=0, reasoning_effort="none",
                      timeout=TIMEOUT_S, max_retries=RETRIES)
