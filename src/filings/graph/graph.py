"""The query graph: plan → fetch_metrics → (retrieve_text) → generate → verify → respond.

Compiled once; each run gets its database connection (and optional deadline) through config["configurable"]."""
import time
from dataclasses import dataclass, replace
from typing import Callable, Iterator, TypedDict

import psycopg
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.graph import END, START, StateGraph

from filings.answer import Answer, Citation
from filings.config import Settings
from filings.db.queries import ChunkHit, CompanyInfo
from filings.graph.nodes.fetch_metrics import FactBundle, fetch_metrics
from filings.graph.nodes.generate import generate
from filings.graph.nodes.plan import plan_question
from filings.graph.nodes.retrieve_text import retrieve_text
from filings.graph.nodes.verify import verify_answer
from filings.graph.state import UNVERIFIED, GraphConfig, QueryPlan
from filings.ingest.embed import Embedder
from filings.retrieval.rerank import Reranker

MAX_ATTEMPTS = 2  # first draft + one retry with the verify issues, then abstain
MAX_LLM_CALLS = 5  # plan, draft, judge, redraft, judge: serving sizes each call's timeout so all fit the deadline


@dataclass(frozen=True)
class Deps:
    llm: Runnable
    planner: Runnable
    embedder: Embedder
    reranker: Reranker | None
    judge: Runnable | None
    catalog: dict[str, CompanyInfo]


class GraphState(TypedDict, total=False):
    question: str
    plan: QueryPlan
    bundle: FactBundle
    chunks: list[ChunkHit]
    text: str
    citations: list[Citation]
    issues: list[str]
    notes: list[str]
    attempts: int
    abstained: bool
    verified: bool | None


def _conn(config: RunnableConfig) -> psycopg.Connection:
    return config["configurable"]["conn"]


def build_graph(deps: Deps, cfg: GraphConfig, retry_s: float = 0.0):
    """retry_s: time a retry needs (redraft + judge); it is skipped when less remains before the run's deadline."""
    def plan(s: GraphState) -> GraphState:
        return {"plan": plan_question(s["question"], deps.planner, deps.catalog),
                "bundle": FactBundle([], []), "chunks": [], "issues": [], "notes": [], "attempts": 0}

    def fetch(s: GraphState, config: RunnableConfig) -> GraphState:
        return {"bundle": fetch_metrics(s["plan"], _conn(config))}

    def retrieve(s: GraphState, config: RunnableConfig) -> GraphState:
        return {"chunks": retrieve_text(s["question"], s["plan"], _conn(config), deps.embedder, deps.reranker, cfg)}

    def gen(s: GraphState) -> GraphState:
        text, cits = generate(s["question"], s["bundle"], s["chunks"], deps.llm, s["issues"] or None)
        return {"text": text, "citations": cits, "attempts": s["attempts"] + 1}

    def verify(s: GraphState) -> GraphState:
        judge, notes = deps.judge if cfg.verify_judge else None, []
        issues = verify_answer(s["text"], s["citations"], s["bundle"], s["chunks"], judge, s["question"], notes)
        return {"issues": issues, "notes": notes}

    def respond(s: GraphState) -> GraphState:
        if s["plan"].abstain_reason:
            return {"text": s["plan"].abstain_reason, "citations": [], "abstained": True, "verified": None}
        if not cfg.verify:
            return {"abstained": False, "verified": None}
        if s["issues"]:
            return {"text": UNVERIFIED, "citations": [], "abstained": True, "verified": False}
        return {"abstained": False, "verified": True}

    def after_plan(s: GraphState) -> str:
        return "respond" if s["plan"].abstain_reason else "fetch_metrics"

    def after_fetch(s: GraphState) -> str:
        p, b = s["plan"], s["bundle"]
        return "retrieve_text" if p.intent == "narrative" or not p.metrics or b.missing else "generate"

    def after_verify(s: GraphState, config: RunnableConfig) -> str:
        deadline = config["configurable"].get("deadline")
        time_left = deadline is None or time.monotonic() + retry_s < deadline
        return "generate" if s["issues"] and s["attempts"] < MAX_ATTEMPTS and time_left else "respond"

    g = StateGraph(GraphState)
    for name, fn in [("plan", plan), ("fetch_metrics", fetch), ("retrieve_text", retrieve), ("generate", gen),
                     ("verify", verify), ("respond", respond)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", after_plan, ["respond", "fetch_metrics"])
    g.add_conditional_edges("fetch_metrics", after_fetch, ["retrieve_text", "generate"])
    g.add_edge("retrieve_text", "generate")
    g.add_conditional_edges("generate", lambda s: "verify" if cfg.verify else "respond", ["verify", "respond"])
    g.add_conditional_edges("verify", after_verify, ["generate", "respond"])
    g.add_edge("respond", END)
    return g.compile()


def _summary(node: str, update: dict) -> dict:
    """What the UI's reasoning panel shows for a finished node; never the draft text (it is not verified yet)."""
    if node == "plan":
        return {"plan": update["plan"].model_dump()}
    if node == "fetch_metrics":
        b = update["bundle"]
        return {"facts": len(b.facts), "missing": [f"{t} {m} FY{y}" for t, m, y in b.missing]}
    if node == "retrieve_text":
        return {"chunks": [{"ticker": c.ticker, "fiscal_year": c.fiscal_year, "section": c.section}
                           for c in update["chunks"]]}
    if node == "generate":
        return {"attempt": update["attempts"]}
    if node == "verify":
        return {"issues": update["issues"]}
    return {}


def graph_events(question: str, graph, conn: psycopg.Connection, config: dict | None = None,
                 usage: UsageMetadataCallbackHandler | None = None, deadline: float | None = None) -> Iterator[dict]:
    """One event per finished node, then the answer. Only `respond` decides what text the user sees.
    Pass `usage` to read the tokens spent so far if the run is cut short; `deadline` (time.monotonic) skips a retry
    that would not finish in time."""
    started, usage = time.monotonic(), usage or UsageMetadataCallbackHandler()
    cfg = {**(config or {}), "callbacks": [usage], "configurable": {"conn": conn, "deadline": deadline}}
    last, s = started, {}
    for mode, chunk in graph.stream({"question": question}, config=cfg, stream_mode=["updates", "values"]):
        if mode == "values":
            s = chunk
            continue
        for node, update in chunk.items():
            now = time.monotonic()
            yield {"type": "node", "node": node, "ms": int((now - last) * 1000), **_summary(node, update or {})}
            last = now
    yield {"type": "answer", "answer": _answer(s, usage, started)}


def graph_answer(question: str, graph, conn: psycopg.Connection) -> Answer:
    *_, final = graph_events(question, graph, conn)
    return final["answer"]


def _answer(s: GraphState, usage: UsageMetadataCallbackHandler, started: float) -> Answer:
    tokens = usage.usage_metadata  # {served model name: usage}
    facts = s["bundle"].facts
    return Answer(
        text=s["text"], citations=s["citations"], abstained=s["abstained"],
        retrieved_chunk_hashes=[h.content_hash for h in s["chunks"]],
        input_tokens=sum(u.get("input_tokens", 0) for u in tokens.values()),
        output_tokens=sum(u.get("output_tokens", 0) for u in tokens.values()),
        latency_ms=int((time.monotonic() - started) * 1000),
        plan=s["plan"].model_dump(), verified=s["verified"],
        metrics_table=[{"id": f.id, "ticker": f.ticker, "metric": f.metric, "fiscal_year": f.fiscal_year,
                        "value": str(f.value), "unit": f.unit, "snippet": f.snippet} for f in facts],
        models=sorted(tokens), issues=list(s.get("issues") or []), notes=list(s.get("notes") or []))


def make_deps(settings: Settings, cfg: GraphConfig, conn: psycopg.Connection, serving: bool = False) -> Deps:
    """Load models once; `conn` only reads the catalog. Each run passes its own connection to the graph."""
    from filings.db.queries import catalog
    from filings.ingest.embed import make_embedder
    from filings.llm import chat_model, judge_model, structured_model
    from filings.retrieval.rerank import make_reranker

    return Deps(chat_model(settings, serving), structured_model(settings, QueryPlan, serving),
                make_embedder(settings), make_reranker(settings) if cfg.rerank else None,
                judge_model(settings, serving) if settings.verify_judge and cfg.verify_judge else None, catalog(conn))


def with_catalog(deps: Deps, conn: psycopg.Connection) -> Deps:
    """Deps with the catalog re-read (after an ingest added companies or years)."""
    from filings.db.queries import catalog
    return replace(deps, catalog=catalog(conn))


def make_system(settings: Settings, cfg: GraphConfig = GraphConfig()) -> Callable[[str], Answer]:
    """Wire the real dependencies once; shared by `ask` and the eval runner."""
    from filings.db.connection import connect

    conn = connect(settings.database_url)
    graph = build_graph(make_deps(settings, cfg, conn), cfg)
    return lambda question: graph_answer(question, graph, conn)
