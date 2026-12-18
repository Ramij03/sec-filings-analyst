"""Types and user-facing copy shared by the query graph's nodes."""
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from filings.ingest.xbrl import METRICS

# Ratios are computed in code from facts, never by the LLM: name -> (numerator, denominator).
DERIVED = {"gross_margin": ("gross_profit", "revenue"),
           "operating_margin": ("operating_income", "revenue"),
           "net_margin": ("net_income", "revenue")}
Metric = Literal[tuple([*METRICS, *DERIVED])]

OUT_OF_SCOPE = ("I answer questions about what companies reported in their 10-K filings. "
                "I can't give forecasts, investment advice or stock prices.")
UNKNOWN_COMPANY = "I don't have 10-K filings for {missing}. I cover: {names}."
NO_COMPANY = "Which company do you mean? I cover: {names}."
MAX_COMPANIES = 5  # each adds passages to rerank and read; app.js has the same limit
TOO_MANY = f"I can compare up to {MAX_COMPANIES} companies at a time. Please ask about fewer."
YEAR_RANGE = "{ticker} filings available: FY{first}–FY{last}."
UNPARSEABLE = "I couldn't work out what to look up for that question."
UNVERIFIED = "I can't answer that reliably from the filings."


class QueryPlan(BaseModel):
    tickers: list[str] = Field(description="Tickers of the companies the question is about")
    fiscal_years: list[int] = Field(description="Explicit fiscal years; empty if the question names none")
    intent: Literal["metric", "narrative", "compare", "out_of_scope"]
    metrics: list[Metric] = Field(default_factory=list, description="Canonical metric names needed")
    sections: list[str] = Field(default_factory=list, description="10-K items likely to hold the answer, e.g. 1A, 7")
    sub_questions: list[str] = Field(default_factory=list, description="At most 3 search queries for multi-part questions")
    abstain_reason: str | None = Field(default=None, description="Leave empty")

    @field_validator("sub_questions")
    @classmethod
    def _at_most_three(cls, v: list[str]) -> list[str]:
        return v[:3]  # trim rather than reject: a 4th query is not worth an abstention


@dataclass(frozen=True)
class GraphConfig:
    """Each flag switches one capability, so an ablation is just a config."""
    filters: bool = True        # restrict text search to the plan's companies and years
    section_hint: bool = True   # also rank within the plan's 10-K sections (a hint, never a hard filter)
    hybrid: bool = True         # add Postgres full-text search, fused with RRF
    sub_questions: bool = True  # also search the planner's sub-questions (multi-part questions)
    rerank: bool = True         # cross-encoder rerank of the fused candidates
    verify: bool = True         # deterministic number/citation checks, one retry, then abstain
    verify_judge: bool = True   # LLM check of narrative claims inside verify
    k: int = 8                  # excerpts passed to generate
