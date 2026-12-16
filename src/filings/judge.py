"""LLM judge: how much of an answer is supported by the excerpts it cites (0-1)."""
import re

from langchain_core.runnables import Runnable
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

PROMPT = ("You check answers for faithfulness. Given an ANSWER and the EXCERPTS it cites, list every claim in the "
          "answer that the excerpts do not support, then give a score from 0 to 1: the share of the answer's claims "
          "that are supported. Reply with JSON only: {\"score\": <0-1>, \"unsupported_claims\": [...]}")


class Verdict(BaseModel):
    score: float = Field(ge=0, le=1)
    unsupported_claims: list[str] = []


def judge_verdict(answer_text: str, cited_texts: list[str], llm: Runnable) -> Verdict:
    if not cited_texts:
        return Verdict(score=0.0)  # nothing cited, so nothing supports the answer
    excerpts = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(cited_texts, 1))
    reply = llm.invoke([SystemMessage(PROMPT), HumanMessage(f"EXCERPTS:\n{excerpts}\n\nANSWER:\n{answer_text}")])
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.text.strip())
    return Verdict.model_validate_json(raw)  # raises ValueError on malformed or out-of-range output


def judge_faithfulness(answer_text: str, cited_texts: list[str], llm: Runnable) -> float:
    return judge_verdict(answer_text, cited_texts, llm).score
