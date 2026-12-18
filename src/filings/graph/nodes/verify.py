"""verify: deterministic checks first (citations exist, every number is backed, change direction), then an optional
LLM judge."""
import logging
import re

from langchain_core.runnables import Runnable

from filings.answer import Citation
from filings.db.queries import ChunkHit
from filings.graph.nodes.fetch_metrics import CitedFact, FactBundle
from filings.graph.nodes.generate import markers
from filings.judge import judge_verdict
from filings.numbers import Quantity, quantities, supported, supported_by_text

log = logging.getLogger(__name__)
JUDGE_MIN_SCORE = 0.5
JUDGE_UNAVAILABLE = "claim check unavailable"
SENTENCE = re.compile(r"(?<![A-Z]\.[A-Z]\.)(?<=[.!?;])\s+|\n+")  # "U.S. revenue" stays one sentence
UP = re.compile(r"\b(?:increas\w*|rose|rise[sn]?|grew|grow(?:s|th)?|up|higher|gain\w*|improv\w*)\b", re.IGNORECASE)
DOWN = re.compile(r"\b(?:decreas\w*|fell|fall(?:s|en)?|declin\w*|drop\w*|down|lower|shrank|reduc\w*)\b", re.IGNORECASE)
LOSS = re.compile(r"\bloss(?:es)?\b", re.IGNORECASE)
CAN_BE_A_LOSS = ("net_income", "operating_income", "eps_diluted", "net_margin", "operating_margin")


def _is_change(f: CitedFact) -> bool:
    return f.metric.endswith(("_change", "_change_pct"))


def _direction_issue(sentence: str, qs: list[Quantity], facts: list[CitedFact]) -> str | None:
    """A sentence with one direction word family must agree with the sign of the change facts its numbers match.
    shortcut: in a sentence about a loss, changes of profit metrics are not checked, because "the net loss decreased" is
    a positive change; parse what the direction word applies to if wrong directions about losses show up in evals."""
    if LOSS.search(sentence):
        facts = [f for f in facts if not (_is_change(f) and f.metric.startswith(CAN_BE_A_LOSS))]
    up, down = bool(UP.search(sentence)), bool(DOWN.search(sentence))
    if up == down:  # no direction, or "revenue rose while costs fell": not checked
        return None
    signs = set()
    for q in qs:
        matched = [f for f in facts if supported(q, [f.value])]
        if matched and all(_is_change(f) for f in matched):
            signs |= {f.value > 0 for f in matched if f.value}
    if up and signs == {False}:
        return "wrong direction: says increase but the cited change is negative"
    if down and signs == {True}:
        return "wrong direction: says decrease but the cited change is positive"
    return None


def verify_answer(text: str, citations: list[Citation], bundle: FactBundle, chunks: list[ChunkHit],
                  judge: Runnable | None, question: str = "", notes: list[str] | None = None) -> list[str]:
    """Returns the problems found; an empty list means the answer is verified.
    A sentence that states a number cites in that sentence; the number must be backed by a fact or excerpt the answer
    cites. A number echoed from the question is allowed only
    in a sentence that also states a backed number ("No: revenue was $391.0 billion, below $400 billion"), so a
    false premise cannot pass as verified. `notes` collects checks that could not run."""
    issues: list[str] = []
    known = {c.id for c in citations}
    for marker in markers(text):
        if marker not in known:
            issues.append(f"unknown citation [{marker}]")

    cited_texts = [c.snippet for c in citations if c.kind == "chunk"]
    cited_facts = [f for f in bundle.facts if f.id in known]
    if not citations:
        if quantities(text):
            issues.append("answer has numbers but cites nothing")
        elif bundle.facts or chunks:
            issues.append("answer cites nothing")
    else:
        values = [f.value for f in cited_facts]
        for sentence in SENTENCE.split(text):
            qs = quantities(sentence)
            if qs and not markers(sentence):
                issues.append(f"number without a citation in its sentence: {qs[0].raw}")
            backed = [supported(q, values) or any(supported_by_text(q, t) for t in cited_texts) for q in qs]
            for q, ok in zip(qs, backed):
                if not (ok or (any(backed) and question and supported_by_text(q, question))):
                    issues.append(f"unsupported number: {q.raw}")
            if issue := _direction_issue(sentence, qs, cited_facts):
                issues.append(issue)

    if judge is not None and cited_texts:  # narrative claims need excerpts; fact-only answers are fully checked above
        try:
            verdict = judge_verdict(text, [c.snippet for c in citations], judge)
        except Exception as e:  # a judge failure must not turn a checked answer into an abstention
            log.warning("verify judge failed: %s", e)
            if notes is not None:
                notes.append(JUDGE_UNAVAILABLE)
        else:
            if verdict.score < JUDGE_MIN_SCORE:
                issues += [f"judge: {c}" for c in verdict.unsupported_claims] or ["judge: claims not supported by citations"]
    return issues
