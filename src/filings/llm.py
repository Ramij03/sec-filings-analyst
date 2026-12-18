"""One chat model per role, named in .env. The provider follows the name: gemini-* (Google), claude-* (Anthropic),
anything else OpenAI. Switching provider = set CHAT_MODEL / JUDGE_MODEL and that provider's API key."""
import os
import time
from collections.abc import Callable

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from filings.config import Settings

TIMEOUT_S = 60
RETRIES = 3
MAX_LLM_CALLS = 5  # per question at most: plan, draft, judge, redraft, judge


def _one(model: str, max_tokens: int | None = None, timeout: float = TIMEOUT_S, retries: int = RETRIES) -> BaseChatModel:
    """max_tokens caps each reply (serving's per-request token budget); None keeps the provider default."""
    cap = {} if max_tokens is None else {"max_tokens": max_tokens}
    if model.startswith("gemini"):
        return ChatGoogleGenerativeAI(model=model, temperature=0, timeout=timeout, max_retries=retries,
                                      google_api_key=os.environ.get("GEMINI_API_KEY"),
                                      **({} if max_tokens is None else {"max_output_tokens": max_tokens}))
    if model.startswith("claude"):
        # Claude Sonnet 5.5 rejects a non-default temperature.
        return ChatAnthropic(model=model, timeout=timeout, max_retries=retries, **cap)
    # gpt-6 models need reasoning_effort="none" to accept temperature or tools.
    return ChatOpenAI(model=model, temperature=0, reasoning_effort="none", timeout=timeout, max_retries=retries, **cap)


def _retrying(llm: Runnable, when: Callable[[str], bool], waits: list[float], sleep,
              within_s: float = float("inf"), clock=time.monotonic) -> Runnable:
    """Call again after each wait while `when(error text)` holds and less than within_s has passed; any other error is
    raised at once."""
    def call(inp, config=None):
        started = clock()
        for wait in [*waits, None]:
            try:
                return llm.invoke(inp, config)
            except Exception as e:
                if wait is None or not when(str(e)) or clock() - started > within_s:
                    raise
                sleep(wait)
    return RunnableLambda(call)


def patient(llm: Runnable, retries: int = 6, wait_s: float = 30, sleep=time.sleep) -> Runnable:
    """Evals only: when the free-tier per-minute quota is hit, wait for the window and try again.
    A per-day cap will not reset by waiting a minute: fail fast."""
    return _retrying(llm, lambda e: "RESOURCE_EXHAUSTED" in e and "PerDay" not in e, [wait_s] * (retries - 1), sleep)


def brisk(llm: Runnable, sleep=time.sleep, clock=time.monotonic) -> Runnable:
    """Serving: an overloaded provider answers 503 (Anthropic 529) within a second or so, and often works moments later.
    Timeouts and slow failures are not retried: they have already used up the call's share of the deadline."""
    return _retrying(llm, lambda e: any(x in e for x in ("503", "529", "UNAVAILABLE", "overloaded")), [0.5, 1.5], sleep,
                     within_s=4, clock=clock)


def serving_call_timeout(settings: Settings) -> float:
    """Each call's share of the request deadline, so the most calls a question makes still fit inside it."""
    return max(5.0, settings.request_timeout_s / MAX_LLM_CALLS)


def _model(name: str, settings: Settings, serving: bool) -> BaseChatModel:
    """Serving: capped replies, a deadline share per call and no client retries, so a slow provider cannot hold a
    request slot long after the user saw a timeout."""
    if serving:
        return _one(name, max_tokens=settings.max_output_tokens, timeout=serving_call_timeout(settings), retries=0)
    return _one(name)


def _with_retries(llm: Runnable, serving: bool) -> Runnable:
    """Serving retries only a briefly overloaded provider; evals wait out per-minute quota windows."""
    return brisk(llm) if serving else patient(llm)


def chat_model(settings: Settings, serving: bool = False) -> Runnable:
    return _with_retries(_model(settings.chat_model, settings, serving), serving)


def judge_model(settings: Settings, serving: bool = False) -> Runnable:
    """Its own setting, so the judge need not be the model whose answers it grades."""
    return _with_retries(_model(settings.judge_model or settings.chat_model, settings, serving), serving)


def structured_model(settings: Settings, schema: type[BaseModel], serving: bool = False) -> Runnable:
    """Output is {"raw": AIMessage, "parsed": schema | None, "parsing_error": ...}; include_raw keeps token usage."""
    return _with_retries(_model(settings.chat_model, settings, serving).with_structured_output(schema, include_raw=True),
                          serving)
