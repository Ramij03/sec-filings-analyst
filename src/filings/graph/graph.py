"""The query graph: plan → fetch_metrics → (retrieve_text) → generate → verify → respond."""
import time
from dataclasses import dataclass
from typing import Callable, TypedDict

import psycopg
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables import Runnable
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


@dataclass(frozen=True)
class Deps:
    conn: psycopg.Connection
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
    attempts: int
    abstained: bool
    verified: bool | None


def build_graph(deps: Deps, cfg: GraphConfig):
    def plan(s: GraphState) -> GraphState:
        return {"plan": plan_question(s["question"], deps.planner, deps.catalog),
                "bundle": FactBundle([], []), "chunks": [], "issues": [], "attempts": 0}

    def fetch(s: GraphState) -> GraphState:
        return {"bundle": fetch_metrics(s["plan"], deps.conn)}

    def retrieve(s: GraphState) -> GraphState:
        return {"chunks": retrieve_text(s["question"], s["plan"], deps.conn, deps.embedder, deps.reranker, cfg)}

    def gen(s: GraphState) -> GraphState:
        text, cits = generate(s["question"], s["bundle"], s["chunks"], deps.llm, s["issues"] or None)
        return {"text": text, "citations": cits, "attempts": s["attempts"] + 1}

    def verify(s: GraphState) -> GraphState:
        judge = deps.judge if cfg.verify_judge else None
        return {"issues": verify_answer(s["text"], s["citations"], s["bundle"], s["chunks"], judge, s["question"])}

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

    def after_verify(s: GraphState) -> str:
        return "generate" if s["issues"] and s["attempts"] < MAX_ATTEMPTS else "respond"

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


def graph_answer(question: str, graph) -> Answer:
    started, usage = time.monotonic(), UsageMetadataCallbackHandler()
    s = graph.invoke({"question": question}, config={"callbacks": [usage]})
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
        models=sorted(tokens))


def make_system(settings: Settings, cfg: GraphConfig = GraphConfig()) -> Callable[[str], Answer]:
    """Wire the real dependencies once; shared by `ask` and the eval runner."""
    from filings.db.connection import connect
    from filings.db.queries import catalog
    from filings.ingest.embed import make_embedder
    from filings.llm import chat_model, judge_model, structured_model
    from filings.retrieval.rerank import make_reranker

    conn = connect(settings.database_url)
    deps = Deps(conn, chat_model(settings), structured_model(settings, QueryPlan), make_embedder(settings),
                make_reranker(settings) if cfg.rerank else None,
                judge_model(settings) if settings.verify_judge and cfg.verify_judge else None, catalog(conn))
    graph = build_graph(deps, cfg)
    return lambda question: graph_answer(question, graph)
