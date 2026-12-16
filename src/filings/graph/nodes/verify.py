"""verify: deterministic checks first (citations exist, every number is backed), then an optional LLM judge."""
import logging

from langchain_core.runnables import Runnable

from filings.answer import Citation
from filings.db.queries import ChunkHit
from filings.graph.nodes.fetch_metrics import FactBundle
from filings.graph.nodes.generate import markers
from filings.judge import judge_verdict
from filings.numbers import quantities, supported, supported_by_text

log = logging.getLogger(__name__)
JUDGE_MIN_SCORE = 0.5


def verify_answer(text: str, citations: list[Citation], bundle: FactBundle, chunks: list[ChunkHit],
                  judge: Runnable | None, question: str = "") -> list[str]:
    """Returns the problems found; an empty list means the answer is verified.
    A number must be backed by a fact or excerpt the answer cites (or be echoed from the question)."""
    issues: list[str] = []
    known = {c.id for c in citations}
    for marker in markers(text):
        if marker not in known:
            issues.append(f"unknown citation [{marker}]")

    qs = quantities(text)
    cited_texts = [c.snippet for c in citations if c.kind == "chunk"]
    if not citations:
        if qs:
            issues.append("answer has numbers but cites nothing")
        elif bundle.facts or chunks:
            issues.append("answer cites nothing")
    else:
        fact_values = [f.value for f in bundle.facts if f.id in known]
        for q in qs:
            if not (supported(q, fact_values) or any(supported_by_text(q, t) for t in [*cited_texts, question] if t)):
                issues.append(f"unsupported number: {q.raw}")

    if judge is not None and cited_texts:  # narrative claims need excerpts; fact-only answers are fully checked above
        try:
            verdict = judge_verdict(text, [c.snippet for c in citations], judge)
        except Exception as e:  # a judge failure must not turn a checked answer into an abstention
            log.warning("verify judge failed: %s", e)
        else:
            if verdict.score < JUDGE_MIN_SCORE:
                issues += [f"judge: {c}" for c in verdict.unsupported_claims] or ["judge: claims not supported by citations"]
    return issues
