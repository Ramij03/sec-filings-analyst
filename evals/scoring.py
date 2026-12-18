import re
from dataclasses import dataclass, field
from typing import Callable

from evals.golden_schema import GoldenItem
from filings.answer import Answer
from filings.numbers import extract_numbers, matches_any

REFUSAL = re.compile(
    r"\b(don'?t know|do not know|can'?t answer|cannot answer|unable to (answer|determine|find)|"
    r"(does|do) not (contain|include|provide)|(doesn'?t|don'?t) (contain|include|provide)|"
    r"no (information|data) (about|on|for)|not (available|included|covered) in|outside (the )?scope|"
    r"not (provide|give) (investment|financial) advice|can'?t (predict|provide))\b", re.IGNORECASE)

Judge = Callable[[str, list[str]], float]


@dataclass
class ItemScore:
    id: str
    kind: str
    abstained: bool
    numeric_correct: bool | None
    recall_at_5: float | None
    mrr: float | None
    abstain_correct: bool
    faithfulness: float | None
    latency_ms: int
    cost_usd: float = 0.0
    error: str | None = None
    answer: str = ""
    plan: dict | None = None
    plan_scores: dict | None = None
    models: list[str] = field(default_factory=list)
    verified: bool | None = None
    should_abstain: bool = False


def recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    return len(set(retrieved[:k]) & set(gold)) / len(gold) if gold else 0.0


def mrr(retrieved: list[str], gold: list[str]) -> float:
    return next((1 / rank for rank, h in enumerate(retrieved, 1) if h in set(gold)), 0.0)


def _safe_judge(judge: Judge, text: str, cited: list[str]) -> float | None:
    try:
        return judge(text, cited)
    except Exception:  # malformed output, timeout, rate limit: no faithfulness score, the answer still counts
        return None


NARRATIVE_ID = re.compile(r"^nar-(.+)-(\d{4})-[0-9a-f]{8}$")  # format written by evals/generate_narrative.py


def score_plan(item: GoldenItem, plan: dict | None) -> dict[str, bool] | None:
    """Plan-node accuracy from labels the golden set already has; intent is not scored (it doesn't map 1:1 to kind)."""
    if plan is None:
        return None
    if item.should_abstain:
        return {"abstained_at_plan": plan.get("abstain_reason") is not None}
    tickers, years = set(plan.get("tickers") or []), set(plan.get("fiscal_years") or [])
    if item.expected_values:
        return {"tickers": tickers == {ev.ticker for ev in item.expected_values},
                "years": years >= {ev.fiscal_year for ev in item.expected_values},
                "metrics": set(plan.get("metrics") or []) >= {ev.metric for ev in item.expected_values}}
    if m := NARRATIVE_ID.match(item.id):
        return {"tickers": tickers == {m[1]}, "years": int(m[2]) in years}
    return None


def score_item(item: GoldenItem, answer: Answer, cited_texts: list[str], judge: Judge | None) -> ItemScore:
    # A refusal phrase only means "abstained" when nothing is cited: cited answers often say
    # things like "this figure does not include sales taxes".
    abstained = answer.abstained or (not answer.citations and bool(REFUSAL.search(answer.text)))
    numeric = None
    if item.expected_values:
        stated = extract_numbers(answer.text)
        numeric = not answer.abstained and all(matches_any(ev.value, stated) for ev in item.expected_values)
    gold = item.gold_chunk_hashes
    return ItemScore(
        id=item.id, kind=item.kind, abstained=abstained, numeric_correct=numeric, answer=answer.text,
        recall_at_5=recall_at_k(answer.retrieved_chunk_hashes, gold, 5) if gold else None,
        mrr=mrr(answer.retrieved_chunk_hashes, gold) if gold else None,
        abstain_correct=abstained == item.should_abstain,
        faithfulness=_safe_judge(judge, answer.text, cited_texts) if judge and not abstained else None,
        latency_ms=answer.latency_ms, plan=answer.plan, plan_scores=score_plan(item, answer.plan),
        models=list(answer.models), verified=answer.verified, should_abstain=item.should_abstain)
