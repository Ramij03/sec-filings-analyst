"""Run a system over the golden set, score every item, write a JSON + Markdown report."""
import argparse
import json
import statistics
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from evals.golden_schema import GoldenItem, load_golden
from evals.scoring import ItemScore, Judge, score_item
from filings.answer import Answer

REPORTS_DIR = Path(__file__).parent / "reports"


class QuotaExhausted(RuntimeError):
    """A provider's per-day cap: scoring the rest as wrong would silently tank the run. Re-run with --resume."""


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def _pct(xs: list[int], q: float) -> int | None:
    return sorted(xs)[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def summarize(scores: list[ItemScore]) -> dict:
    ok = [s for s in scores if s.error is None]
    abstain = [s for s in scores if s.kind == "abstain" or (s.kind == "adversarial" and s.should_abstain)]
    answerable = [s for s in scores if s not in abstain]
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
        "abstain_precision": _mean(s.should_abstain for s in scores if s.abstained),
        "false_abstain_rate": _mean(s.abstained for s in answerable),
        "faithfulness": _mean(s.faithfulness for s in scores),
        "plan_ticker_acc": _mean(s.plan_scores["tickers"] for s in scores if s.plan_scores and "tickers" in s.plan_scores),
        "plan_year_acc": _mean(s.plan_scores["years"] for s in scores if s.plan_scores and "years" in s.plan_scores),
        "plan_metric_acc": _mean(s.plan_scores["metrics"] for s in scores if s.plan_scores and "metrics" in s.plan_scores),
        "abstained_at_plan_rate": _mean(s.plan_scores["abstained_at_plan"] for s in scores
                                        if s.plan_scores and "abstained_at_plan" in s.plan_scores),
        "verified_rate": _mean(s.verified for s in scores if s.verified is not None),
        "models": dict(Counter(m for s in scores for m in s.models)),
        "latency_p50_ms": _pct([s.latency_ms for s in ok], 0.5),
        "latency_p95_ms": _pct([s.latency_ms for s in ok], 0.95),
        "cost_usd_total": round(sum(s.cost_usd for s in scores), 6),
        "cost_usd_per_question": round(sum(s.cost_usd for s in scores) / len(scores), 6) if scores else 0.0,
    }


def run_eval(system: Callable[[str], Answer], items: list[GoldenItem], name: str, out_dir: Path = REPORTS_DIR,
             judge: Judge | None = None, prices: tuple[float, float] = (0.0, 0.0), resume: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / f"{name}.checkpoint.jsonl"
    done: dict[str, ItemScore] = {}
    if resume and checkpoint.exists():
        done = {d["id"]: ItemScore(**d) for d in map(json.loads, checkpoint.read_text().splitlines())}
    elif checkpoint.exists():
        checkpoint.unlink()
    scores = []
    for item in items:
        if item.id in done:
            scores.append(done[item.id])
            continue
        started = time.monotonic()
        try:
            ans = system(item.question)
            s = score_item(item, ans, [c.snippet for c in ans.citations], judge)  # facts are cited sources too
            s.cost_usd = (ans.input_tokens * prices[0] + ans.output_tokens * prices[1]) / 1e6
        except Exception as e:  # one failing question must not stop the run; it is scored as wrong
            if "RESOURCE_EXHAUSTED" in str(e) and "PerDay" in str(e):
                raise QuotaExhausted(f"daily quota hit at {item.id}; re-run with --resume") from e
            s = ItemScore(item.id, item.kind, abstained=False, numeric_correct=False if item.expected_values else None,
                          recall_at_5=0.0 if item.gold_chunk_hashes else None,
                          mrr=0.0 if item.gold_chunk_hashes else None, abstain_correct=False, faithfulness=None,
                          latency_ms=int((time.monotonic() - started) * 1000), error=f"{type(e).__name__}: {e}",
                          should_abstain=item.should_abstain)
        scores.append(s)
        with checkpoint.open("a") as f:
            f.write(json.dumps(asdict(s)) + "\n")

    summary = summarize(scores)
    stem = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{name}"
    (out_dir / f"{stem}.json").write_text(json.dumps(
        {"system": name, "summary": summary, "items": [asdict(s) for s in scores]}, indent=2))
    (out_dir / f"{stem}.md").write_text(_markdown(name, summary, scores))
    checkpoint.unlink(missing_ok=True)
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
    from filings.ingest.embed import make_embedder
    from filings.graph.graph import make_system
    from filings.graph.state import GraphConfig
    from filings.judge import judge_faithfulness
    from filings.llm import chat_model, judge_model

    p = argparse.ArgumentParser()
    p.add_argument("--system", choices=["baseline", "graph"], default="baseline")
    p.add_argument("--no-verify", action="store_true", help="graph only: skip verify (ablation)")
    p.add_argument("--subset", choices=["smoke", "all"], default="smoke")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue a run stopped by a daily quota")
    args = p.parse_args()

    settings = load_settings()
    items = load_golden()
    if args.subset == "smoke":  # first 5 of each kind: cheap check before a full run
        items = [i for kind in ("numeric", "narrative", "compare", "abstain", "paraphrase", "adversarial")
                 for i in [x for x in items if x.kind == kind][:5]]
    judge_llm = None if args.no_judge else judge_model(settings)
    judge = None if judge_llm is None else (lambda text, cited: judge_faithfulness(text, cited, judge_llm))
    if args.system == "graph":
        system, name = make_system(settings, GraphConfig(verify=not args.no_verify)), \
            "graph-no-verify" if args.no_verify else "graph"
    else:
        conn, llm, emb = connect(settings.database_url), chat_model(settings), make_embedder(settings)
        system, name = (lambda q: baseline_answer(q, conn, llm, emb)), "baseline"
    summary = run_eval(system, items, name, judge=judge,
                       prices=(settings.price_input_per_mtok, settings.price_output_per_mtok), resume=args.resume)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
