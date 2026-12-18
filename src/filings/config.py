import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    database_url: str
    test_database_url: str
    sec_user_agent: str
    chat_model: str
    embedding_model: str
    embedding_dim: int
    price_input_per_mtok: float
    price_output_per_mtok: float
    judge_model: str = ""  # empty: use chat_model
    rerank_model: str = "none"  # "none" disables reranking
    verify_judge: bool = True
    # serving (API) guards
    daily_spend_cap_usd: float = 5.0
    max_cost_per_request_usd: float = 0.05     # reserved per request so a burst cannot overshoot the cap
    extra_cost_per_question_usd: float = 0.0   # paid embedding + rerank calls, which token counts miss
    rate_limit_per_minute: int = 5
    rate_limit_per_day: int = 50
    max_concurrent: int = 2
    request_timeout_s: float = 90.0
    cache_ttl_days: int = 30
    max_output_tokens: int = 2048
    max_question_chars: int = 500


def load_settings() -> Settings:
    load_dotenv()
    env = os.environ
    for name in ("DATABASE_URL", "CHAT_MODEL", "EMBEDDING_MODEL", "RERANK_MODEL"):  # no model is hard-coded
        if not env.get(name):
            raise RuntimeError(f"{name} is not set (see .env.example)")
    for name in ("CHAT_MODEL", "JUDGE_MODEL"):
        if "," in env.get(name, ""):
            raise RuntimeError(f"{name} names one model (fallback chains were removed); keep a single model name")
    return Settings(
        database_url=env["DATABASE_URL"],
        test_database_url=env.get("TEST_DATABASE_URL", ""),
        sec_user_agent=env.get("SEC_USER_AGENT", ""),
        chat_model=env["CHAT_MODEL"],
        embedding_model=env["EMBEDDING_MODEL"],
        embedding_dim=int(env.get("EMBEDDING_DIM", "1536")),
        price_input_per_mtok=float(env.get("PRICE_INPUT_PER_MTOK", "0")),
        price_output_per_mtok=float(env.get("PRICE_OUTPUT_PER_MTOK", "0")),
        judge_model=env.get("JUDGE_MODEL") or env["CHAT_MODEL"],
        rerank_model=env["RERANK_MODEL"],
        verify_judge=env.get("VERIFY_JUDGE", "true").strip().lower() not in ("false", "0", "no", "off"),
        daily_spend_cap_usd=float(env.get("DAILY_SPEND_CAP_USD", "5")),
        max_cost_per_request_usd=float(env.get("MAX_COST_PER_REQUEST_USD", "0.05")),
        extra_cost_per_question_usd=float(env.get("EXTRA_COST_PER_QUESTION_USD", "0")),
        rate_limit_per_minute=int(env.get("RATE_LIMIT_PER_MINUTE", "5")),
        rate_limit_per_day=int(env.get("RATE_LIMIT_PER_DAY", "50")),
        max_concurrent=int(env.get("MAX_CONCURRENT", "2")),
        request_timeout_s=float(env.get("REQUEST_TIMEOUT_S", "90")),
        cache_ttl_days=int(env.get("CACHE_TTL_DAYS", "30")),
        max_output_tokens=int(env.get("MAX_OUTPUT_TOKENS", "2048")),
        max_question_chars=int(env.get("MAX_QUESTION_CHARS", "500")),
    )
