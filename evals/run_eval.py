"""Run a system over the golden set, score every item, write a JSON + Markdown report."""
import argparse
import json
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from evals.golden_schema import GoldenItem, load_golden
from evals.scoring import ItemScore, Judge, score_item
from filings.answer import Answer

REPORTS_DIR = Path(__file__).parent / "reports"


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def _pct(xs: list[int], q: float) -> int | None:
    return sorted(xs)[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def summarize(scores: list[ItemScore]) -> dict:
    ok = [s for s in scores if s.error is None]
    abstain = [s for s in scores if s.kind == "abstain"]
    answerable = [s for s in scores if s.kind != "abstain"]
    return {
        "n": len(scores),
        "errors": len(scores) - len(ok),
        "numeric_accuracy": _mean(bool(s.numeric_correct) for s in scores if s.numeric_correct is not None),
        "accuracy_by_kind": {k: _mean(bool(s.numeric_correct) for s in scores
                                      if s.kind == k and s.numeric_correct is not None)
                             for k in dict.fromkeys(s.kind for s in scores if s.numeric_correct is not None)},
        "recall_at_5": _mean(s.recall_at_5 for s in scores),
        "mrr": _mean(s.mrr for s in scores),
        "abstain_recall": _mean(s.abstain_correct for s in abstain),
        "abstain_precision": _mean(s.kind == "abstain" for s in scores if s.abstained),
        "false_abstain_rate": _mean(s.abstained for s in answerable),
        "faithfulness": _mean(s.faithfulness for s in scores),
        "latency_p50_ms": _pct([s.latency_ms for s in ok], 0.5),
        "latency_p95_ms": _pct([s.latency_ms for s in ok], 0.95),
        "cost_usd_total": round(sum(s.cost_usd for s in scores), 6),
        "cost_usd_per_question": round(sum(s.cost_usd for s in scores) / len(scores), 6) if scores else 0.0,
    }


def run_eval(system: Callable[[str], Answer], items: list[GoldenItem], name: str, out_dir: Path = REPORTS_DIR,
             judge: Judge | None = None, prices: tuple[float, float] = (0.0, 0.0)) -> dict:
    scores = []
    for item in items:
        started = time.monotonic()
        try:
            ans = system(item.question)
            s = score_item(item, ans, [c.snippet for c in ans.citations if c.kind == "chunk"], judge)
            s.cost_usd = (ans.input_tokens * prices[0] + ans.output_tokens * prices[1]) / 1e6
        except Exception as e:  # one failing question must not stop the run; it is scored as wrong
            s = ItemScore(item.id, item.kind, abstained=False, numeric_correct=False if item.expected_values else None,
                          recall_at_5=0.0 if item.gold_chunk_hashes else None,
                          mrr=0.0 if item.gold_chunk_hashes else None, abstain_correct=False, faithfulness=None,
                          latency_ms=int((time.monotonic() - started) * 1000), error=f"{type(e).__name__}: {e}")
        scores.append(s)

    summary = summarize(scores)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{name}"
    (out_dir / f"{stem}.json").write_text(json.dumps(
        {"system": name, "summary": summary, "items": [asdict(s) for s in scores]}, indent=2))
    (out_dir / f"{stem}.md").write_text(_markdown(name, summary, scores))
    return summary


def _markdown(name: str, summary: dict, scores: list[ItemScore]) -> str:
    rows = "\n".join(f"| {k} | {v} |" for k, v in summary.items() if not isinstance(v, dict))
    rows += "".join(f"\n| accuracy ({k}) | {v} |" for k, v in summary["accuracy_by_kind"].items())
    wrong = [s for s in scores if s.error or s.numeric_correct is False or not s.abstain_correct]
    fails = "\n".join(f"- `{s.id}` ({s.kind}): {s.error or 'wrong'}" for s in wrong) or "- none"
    return f"# Eval report: {name}\n\n| metric | value |\n|---|---|\n{rows}\n\n## Failures\n\n{fails}\n"


def main() -> None:
    from filings.baseline.naive import baseline_answer
    from filings.config import load_settings
    from filings.db.connection import connect
    from filings.ingest.embed import OpenAIEmbedder
    from filings.llm import chat_model
    from evals.judge import judge_faithfulness

    p = argparse.ArgumentParser()
    p.add_argument("--system", choices=["baseline"], default="baseline")
    p.add_argument("--subset", choices=["smoke", "all"], default="smoke")
    p.add_argument("--no-judge", action="store_true")
    args = p.parse_args()

    settings = load_settings()
    conn, llm, emb = connect(settings.database_url), chat_model(settings), OpenAIEmbedder(settings.embedding_model)
    items = load_golden()
    if args.subset == "smoke":  # first 5 of each kind: cheap check before a full run
        items = [i for kind in ("numeric", "narrative", "compare", "abstain")
                 for i in [x for x in items if x.kind == kind][:5]]
    judge = None if args.no_judge else (lambda text, cited: judge_faithfulness(text, cited, llm))
    summary = run_eval(lambda q: baseline_answer(q, conn, llm, emb), items, args.system, judge=judge,
                       prices=(settings.price_input_per_mtok, settings.price_output_per_mtok))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
