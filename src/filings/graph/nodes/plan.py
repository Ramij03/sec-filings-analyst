"""plan: one structured LLM call, then deterministic checks against what is actually ingested."""
import calendar
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from filings.db.queries import CompanyInfo
from filings.graph.state import (DERIVED, MAX_COMPANIES, NO_COMPANY, OUT_OF_SCOPE, TOO_MANY, UNKNOWN_COMPANY,
                                 UNPARSEABLE, YEAR_RANGE, QueryPlan)
from filings.metrics import LABELS

SECTIONS = "1 business, 1A risk factors, 7 MD&A (results and what drove them), 7A market risk, 8 financial statements"

FISCAL_YEAR = re.compile(r"\b(?:fiscal(?:\s+year)?|FY)\s*((?:19|20)\d\d)\b", re.IGNORECASE)


def planner_prompt(catalog: dict[str, CompanyInfo]) -> str:
    companies = "\n".join(f"{c.ticker} — {c.name} — FY{min(c.years)}–FY{max(c.years)} "
                          f"(fiscal year ends {calendar.month_name[c.fye_month]})" for c in catalog.values())
    metrics = ", ".join([f"{m} ({label})" for m, label in LABELS.items()] +
                        [f"{m} ({a} / {b})" for m, (a, b) in DERIVED.items()])
    return f"""You plan how to answer a question about public companies from their annual 10-K filings.

Companies and fiscal years available:
{companies}

Metrics (use these exact names): {metrics}
10-K sections: {SECTIONS}

Rules:
- tickers: the companies the question is about. Users write names ("Apple", "Google", "Facebook"); map them to the tickers above. If the question is about a company not listed, put its usual ticker anyway, or its name if it has none (OPENAI).
- fiscal_years: explicit years only. "latest" or "most recent": leave fiscal_years empty (the newest year every company has is used). For growth or change "in fiscal Y", also include the year before (Y-1 and Y). "last three years" = the newest three. If the question names no year, leave it empty.
- intent: metric (figures for one company and year), compare (figures across companies or years), narrative (explanations, drivers, risks, strategy, and operating details such as production volumes, segments, taxes or headcount), out_of_scope (only forecasts, investment advice, stock prices or personal information).
- A company not listed is not out_of_scope: put its ticker or name; the system tells the user which companies are covered.
- metrics: every canonical metric needed; empty for narrative questions.
- sections: the 10-K items most likely to hold the answer.
- sub_questions: up to 3 short search queries, only if the question has several distinct parts."""


def validate_plan(plan: QueryPlan, catalog: dict[str, CompanyInfo]) -> QueryPlan:
    listed = [f"{c.name} ({t})" for t, c in sorted(catalog.items())]
    names = ", ".join(listed[:10]) + (f" and {len(listed) - 10} more" if len(listed) > 10 else "")
    p = plan.model_copy(update={"tickers": list(dict.fromkeys(t.strip().upper() for t in plan.tickers if t.strip())),
                                "abstain_reason": None})  # only code sets this; a model-written "N/A" must not reach users

    def abstain(reason: str) -> QueryPlan:
        return p.model_copy(update={"abstain_reason": reason})

    missing = [t for t in p.tickers if t not in catalog]
    if missing:  # before out_of_scope: the planner may tag an uncovered company out_of_scope
        return abstain(UNKNOWN_COMPANY.format(missing=", ".join(missing), names=names))
    if p.intent == "out_of_scope":
        return abstain(OUT_OF_SCOPE)
    if not p.tickers:
        return abstain(NO_COMPANY.format(names=names))
    if len(p.tickers) > MAX_COMPANIES:
        return abstain(TOO_MANY)
    years = sorted(set(p.fiscal_years))
    if not years:  # latest year every requested company has
        common = set.intersection(*(set(catalog[t].years) for t in p.tickers))
        years = [max(common) if common else min(max(catalog[t].years) for t in p.tickers)]
    for t in p.tickers:
        if any(y not in catalog[t].years for y in years):
            c = catalog[t]
            return abstain(YEAR_RANGE.format(ticker=t, first=min(c.years), last=max(c.years)))
    return p.model_copy(update={"fiscal_years": years})


def plan_question(question: str, planner: Runnable, catalog: dict[str, CompanyInfo]) -> QueryPlan:
    out = planner.invoke([SystemMessage(planner_prompt(catalog)), HumanMessage(question)])
    parsed = out.get("parsed") if isinstance(out, dict) else None
    if parsed is None or out.get("parsing_error") is not None:
        return QueryPlan(tickers=[], fiscal_years=[], intent="out_of_scope", abstain_reason=UNPARSEABLE)
    if not parsed.fiscal_years:  # the model sometimes drops a year it has no filing for: never answer with the latest instead
        years = [int(y) for y in FISCAL_YEAR.findall(question)]
        parsed = parsed.model_copy(update={"fiscal_years": years})
    return validate_plan(parsed, catalog)
