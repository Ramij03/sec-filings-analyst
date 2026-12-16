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
    rerank_model: str = "Alibaba-NLP/gte-reranker-modernbert-base"  # "none" disables reranking
    verify_judge: bool = True


def load_settings() -> Settings:
    load_dotenv()
    env = os.environ
    if not env.get("DATABASE_URL"):
        raise RuntimeError("DATABASE_URL is not set (see .env.example)")
    return Settings(
        database_url=env["DATABASE_URL"],
        test_database_url=env.get("TEST_DATABASE_URL", ""),
        sec_user_agent=env.get("SEC_USER_AGENT", ""),
        chat_model=env.get("CHAT_MODEL", "gpt-6-luna"),
        embedding_model=env.get("EMBEDDING_MODEL", "text-embedding-3-small"),
        embedding_dim=int(env.get("EMBEDDING_DIM", "1536")),
        price_input_per_mtok=float(env.get("PRICE_INPUT_PER_MTOK", "0")),
        price_output_per_mtok=float(env.get("PRICE_OUTPUT_PER_MTOK", "0")),
        judge_model=env.get("JUDGE_MODEL") or env.get("CHAT_MODEL", "gpt-6-luna"),
        rerank_model=env.get("RERANK_MODEL", "Alibaba-NLP/gte-reranker-modernbert-base"),
        verify_judge=env.get("VERIFY_JUDGE", "true").strip().lower() not in ("false", "0", "no", "off"),
    )
