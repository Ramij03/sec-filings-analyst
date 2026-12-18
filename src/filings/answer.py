"""The one answer shape every system (baseline, graph) returns and the eval runner scores."""
from dataclasses import asdict, dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Citation:
    id: str                      # marker used in the answer text, e.g. "C1" or "F3"
    kind: Literal["fact", "chunk"]
    ref: str                     # chunk content_hash, or fact key
    filing_url: str
    section: str | None
    snippet: str                 # full chunk text for chunk citations (the judge reads it)


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]
    abstained: bool
    retrieved_chunk_hashes: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    plan: dict | None = None            # graph only: the validated QueryPlan
    verified: bool | None = None        # graph only: passed verify (None = not checked)
    metrics_table: list[dict] = field(default_factory=list)
    models: list[str] = field(default_factory=list)  # models that actually served the calls
    issues: list[str] = field(default_factory=list)  # graph only: verify issues of the last attempt
    notes: list[str] = field(default_factory=list)   # graph only: checks that could not run (e.g. judge outage)


def answer_to_dict(a: Answer) -> dict:
    return asdict(a)


def answer_from_dict(d: dict) -> Answer:
    return Answer(**{**d, "citations": [Citation(**c) for c in d["citations"]]})
