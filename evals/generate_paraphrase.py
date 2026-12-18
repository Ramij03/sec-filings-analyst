"""Paraphrased numeric questions: the same ground truth as numeric.jsonl, worded the way people ask (not with the
metric labels the planner prompt lists). Deterministic, no LLM, no database: python -m evals.generate_paraphrase"""
import re

from evals.golden_schema import GOLDEN_DIR, GoldenItem, load_golden

PHRASES = {  # how people say it, never the planner's label
    "revenue": "total sales", "cost_of_revenue": "cost of sales", "gross_profit": "gross income",
    "operating_income": "operating profit", "net_income": "bottom line", "eps_diluted": "diluted earnings per share",
    "r_and_d": "research and development spending", "sga": "selling, general and administrative costs",
    "total_assets": "asset base", "total_liabilities": "total obligations",
    "stockholders_equity": "shareholders' equity", "cash": "cash on hand", "long_term_debt": "long-term borrowings",
    "operating_cash_flow": "cash generated from operations", "capex": "capital spending",
}
NAME = re.compile(r"^(?:What was|How did) (.+?)'s ")


def paraphrase(item: GoldenItem) -> GoldenItem:
    name, evs = NAME.match(item.question)[1], item.expected_values
    phrase = PHRASES[evs[0].metric]
    if len(evs) == 1:
        q = f"What did {name} report as its {phrase} for FY{evs[0].fiscal_year}?"
    else:
        q = f"By how much did {name}'s {phrase} move between FY{evs[0].fiscal_year} and FY{evs[1].fiscal_year}?"
    return item.model_copy(update={"id": f"para-{item.id}", "kind": "paraphrase", "question": q})


def generate_paraphrases(items: list[GoldenItem], every: int = 3) -> list[GoldenItem]:
    return [paraphrase(i) for i in [i for i in items if i.kind == "numeric"][::every]]


if __name__ == "__main__":
    out = generate_paraphrases(load_golden())
    (GOLDEN_DIR / "paraphrase.jsonl").write_text("".join(i.model_dump_json() + "\n" for i in out))
    print(f"wrote {len(out)} questions")
