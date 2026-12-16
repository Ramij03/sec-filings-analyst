import os
import time

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from filings.config import Settings

TIMEOUT_S = 60
RETRIES = 3


def _one(model: str, max_tokens: int | None = None, timeout: float = TIMEOUT_S, retries: int = RETRIES) -> BaseChatModel:
    """max_tokens caps each reply (serving's per-request token budget); None keeps the provider default."""
    cap = {} if max_tokens is None else {"max_tokens": max_tokens}
    if model.startswith("gemini"):
        # max_retries<=1: when a free-tier quota is hit, fall through to the next model instead of waiting.
        return ChatGoogleGenerativeAI(model=model, temperature=0, timeout=timeout, max_retries=min(retries, 1),
                                      google_api_key=os.environ.get("GEMINI_API_KEY"),
                                      **({} if max_tokens is None else {"max_output_tokens": max_tokens}))
    if model.startswith("claude"):
        # Claude Sonnet 5.5 rejects a non-default temperature.
        return ChatAnthropic(model=model, timeout=timeout, max_retries=retries, **cap)
    # gpt-6 models need reasoning_effort="none" to accept temperature or tools.
    return ChatOpenAI(model=model, temperature=0, reasoning_effort="none", timeout=timeout, max_retries=retries, **cap)


def with_fallbacks(models: list[BaseChatModel]) -> Runnable:
    """First model answers; on any error (quota, outage) the next one in the list tries."""
    return models[0] if len(models) == 1 else models[0].with_fallbacks(models[1:])


def patient(llm: Runnable, retries: int = 6, wait_s: float = 30, sleep=time.sleep) -> Runnable:
    """When every model in the chain is out of quota, wait for the per-minute window and try again."""
    def call(inp, config=None):
        for attempt in range(retries):
            try:
                return llm.invoke(inp, config)
            except Exception as e:
                # a per-day cap will not reset by waiting a minute: fail fast
                if "RESOURCE_EXHAUSTED" not in str(e) or "PerDay" in str(e) or attempt == retries - 1:
                    raise
                sleep(wait_s)
    return RunnableLambda(call)


def _names(models: str) -> list[str]:
    """Model settings may list several models, comma-separated, in fallback order."""
    return [m.strip() for m in models.split(",") if m.strip()]


def _chain(models: str, settings: Settings, serving: bool = False) -> list[BaseChatModel]:
    """Serving: capped replies, a third of the request deadline per call and no retries (the fallback chain is the
    retry), so a slow provider cannot hold a request slot long after the user saw a timeout."""
    kw = dict(max_tokens=settings.max_output_tokens, timeout=max(5.0, settings.request_timeout_s / 3), retries=0) \
        if serving else {}
    return [_one(m, **kw) for m in _names(models)]


def build_chain(settings: Settings, serving: bool = False) -> Runnable:
    return with_fallbacks(_chain(settings.chat_model, settings, serving))


def _maybe_patient(llm: Runnable, serving: bool) -> Runnable:
    """Serving fails fast; evals wait out per-minute quota windows."""
    return llm if serving else patient(llm)


def chat_model(settings: Settings, serving: bool = False) -> Runnable:
    return _maybe_patient(build_chain(settings, serving), serving)


def judge_model(settings: Settings, serving: bool = False) -> Runnable:
    """A separate chain so the judge need not be the model whose answers it grades."""
    return _maybe_patient(with_fallbacks(_chain(settings.judge_model or settings.chat_model, settings, serving)), serving)


def structured_model(settings: Settings, schema: type[BaseModel], serving: bool = False) -> Runnable:
    """Chat chain whose output is {"raw": AIMessage, "parsed": schema | None, "parsing_error": ...}.

    Structured output is applied per model, before the fallbacks: the patient() wrapper has no
    with_structured_output, and include_raw keeps token usage and the served model name.
    """
    return _maybe_patient(with_fallbacks([m.with_structured_output(schema, include_raw=True)
                                          for m in _chain(settings.chat_model, settings, serving)]), serving)
