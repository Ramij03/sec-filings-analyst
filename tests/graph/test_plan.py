from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from filings.db.queries import CompanyInfo, catalog
from filings.graph.nodes.plan import plan_question, planner_prompt, validate_plan
from filings.graph.state import OUT_OF_SCOPE, UNPARSEABLE, QueryPlan

CATALOG = {"AAPL": CompanyInfo("AAPL", "Apple Inc.", [2024, 2025, 2026], 9),
           "AMZN": CompanyInfo("AMZN", "Amazon", [2023, 2024, 2025], 12)}


def plan(**kw):
    return QueryPlan(**{"tickers": ["AAPL"], "fiscal_years": [2025], "intent": "metric", **kw})


def planner(parsed, error=None):
    return RunnableLambda(lambda msgs: {"raw": AIMessage(""), "parsed": parsed, "parsing_error": error})


def test_planner_prompt_lists_companies_years_and_metrics():
    p = planner_prompt(CATALOG)
    assert "AAPL — Apple Inc. — FY2024–FY2026 (fiscal year ends September)" in p
    assert "revenue" in p and "operating_margin" in p and "1A" in p


def test_tickers_normalized_and_unknown_company_abstains():
    assert validate_plan(plan(tickers=["aapl "]), CATALOG).tickers == ["AAPL"]
    out = validate_plan(plan(tickers=["COST"]), CATALOG)
    assert out.abstain_reason.startswith("I don't have 10-K filings for COST. I cover:") and "Apple Inc. (AAPL)" in out.abstain_reason


def test_unknown_company_wins_over_out_of_scope():
    # the planner sometimes tags an uncovered company (e.g. a new listing) out_of_scope; the user must hear "not covered"
    out = validate_plan(plan(tickers=["ANTHROPIC"], intent="out_of_scope"), CATALOG)
    assert out.abstain_reason.startswith("I don't have 10-K filings for ANTHROPIC.")
    assert validate_plan(plan(tickers=[], intent="out_of_scope"), CATALOG).abstain_reason == OUT_OF_SCOPE


def test_no_company_abstains_with_list():
    assert validate_plan(plan(tickers=[]), CATALOG).abstain_reason.startswith("Which company do you mean? I cover:")


def test_missing_years_default_to_latest_common_year():
    assert validate_plan(plan(tickers=["AAPL", "AMZN"], fiscal_years=[]), CATALOG).fiscal_years == [2025]
    assert validate_plan(plan(fiscal_years=[]), CATALOG).fiscal_years == [2026]


def test_year_outside_company_range_abstains():
    out = validate_plan(plan(tickers=["AMZN"], fiscal_years=[2026]), CATALOG)
    assert out.abstain_reason == "AMZN filings available: FY2023–FY2025."


def test_valid_plan_has_no_abstain_reason():
    assert validate_plan(plan(), CATALOG).abstain_reason is None


def test_out_of_scope_and_unparseable_use_pinned_copy():
    assert plan_question("Will Apple stock go up?", planner(plan(intent="out_of_scope")), CATALOG).abstain_reason == OUT_OF_SCOPE
    assert plan_question("??", planner(None, ValueError("bad json")), CATALOG).abstain_reason == UNPARSEABLE


def test_extra_sub_questions_are_trimmed_not_rejected():
    assert len(plan(sub_questions=["a", "b", "c", "d"]).sub_questions) == 3


def test_catalog_from_db(seeded_db):
    cat = catalog(seeded_db)
    years = {t: sorted(y for (y,) in seeded_db.execute(
        "select distinct fiscal_year from filings join companies using (cik) where ticker=%s and fiscal_year is not null", (t,)))
        for t in ("AAPL", "JPM")}
    assert set(cat) == {"AAPL", "JPM"} and all(cat[t].years == years[t] for t in cat)


def test_prompt_keeps_out_of_scope_narrow():
    p = planner_prompt(CATALOG)
    assert "not listed is not out_of_scope" in p and "operating details" in p


def test_model_written_abstain_reason_is_ignored():  # review minor, re-graded
    assert validate_plan(plan(abstain_reason="N/A"), CATALOG).abstain_reason is None


def test_prompt_year_rules_for_latest_and_growth():  # review I7
    p = planner_prompt(CATALOG)
    assert '"latest" or "most recent": leave fiscal_years empty' in p and "also include the year before" in p


def test_not_covered_message_stays_short_with_many_companies():
    many = {f"T{i:02}": CompanyInfo(f"T{i:02}", f"Company {i}", [2024], 12) for i in range(60)}
    reason = validate_plan(plan(tickers=["COST"]), many).abstain_reason
    assert reason.endswith("Company 9 (T09) and 50 more.") and "T10" not in reason


def test_too_many_companies_is_refused_with_the_limit():
    many = {f"T{i}": CompanyInfo(f"T{i}", f"Company {i}", [2025], 12) for i in range(8)}
    assert validate_plan(plan(tickers=list(many)[:5]), many).abstain_reason is None
    assert "up to 5 companies" in validate_plan(plan(tickers=list(many)[:6]), many).abstain_reason
def test_a_fiscal_year_the_planner_dropped_is_not_replaced_by_the_latest():
    q = "What did Apple say about cloud growth in its {} 10-K?"
    for year in ("fiscal 2015", "fiscal year 2015", "FY2015", "FY 2015"):
        out = plan_question(q.format(year), planner(plan(fiscal_years=[])), CATALOG)
        assert out.abstain_reason == "AAPL filings available: FY2024–FY2026."
    assert plan_question(q.format("fiscal 2025"), planner(plan(fiscal_years=[])), CATALOG).fiscal_years == [2025]
    assert plan_question(q.format("latest"), planner(plan(fiscal_years=[])), CATALOG).fiscal_years == [2026]
    # years the planner did name are its call: "the year before fiscal 2026"
    assert plan_question(q.format("year before fiscal 2026"), planner(plan(fiscal_years=[2025])), CATALOG).fiscal_years == [2025]
