import argparse
import json
import logging
import sys
import uuid
from dataclasses import asdict

from filings.config import load_settings
from filings.db.connection import connect
from filings.db.migrate import migrate
from filings.ingest.edgar_client import EdgarClient
from filings.ingest.embed import make_embedder
from filings.ingest.pipeline import ingest


def ingest_main() -> None:
    parser = argparse.ArgumentParser(description="Ingest 10-K filings and XBRL facts for tickers.")
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--years", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = load_settings()
    conn = connect(settings.database_url, register_vector=False)
    migrate(conn)
    conn.close()
    conn = connect(settings.database_url)
    report = ingest(args.tickers, args.years, EdgarClient(settings.sec_user_agent),
                    make_embedder(settings), conn)
    conn.commit()  # each ticker commits itself; this guards against an implicit outer transaction
    conn.close()
    print(json.dumps(asdict(report), indent=2))
    sys.exit(1 if report.failed else 0)


def ask_main() -> None:
    from filings.graph.graph import make_system

    parser = argparse.ArgumentParser(description="Ask a question about the ingested 10-K filings.")
    parser.add_argument("question")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    print(format_answer(make_system(load_settings())(args.question)))


def format_answer(a) -> str:
    lines = [a.text, ""]
    for c in a.citations:
        lines.append(f"[{c.id}] {c.snippet[:200]}{'…' if len(c.snippet) > 200 else ''}\n     {c.filing_url}")
    if a.abstained and a.metrics_table:  # an unverified answer still shows what was found
        lines += ["Found in the filings:"] + [f"  [{f['id']}] {f['snippet']}" for f in a.metrics_table]
    lines.append(f"\nverified: {a.verified} | plan: {json.dumps(a.plan)} | models: {', '.join(a.models)} | {a.latency_ms} ms")
    return "\n".join(lines)


def warm_cache(service, questions: list[str]) -> dict:
    """Ask each question once so verified answers land in the cache (they keep working when the budget runs out)."""
    from filings.api.service import Refused

    counts = {"cached_now": 0, "already_cached": 0, "not_cacheable": 0, "failed": 0}
    for i, q in enumerate(questions):
        started = service.start(q, str(uuid.uuid4()), f"warm-cache-{i}")
        last = {} if isinstance(started, Refused) else ([{}] + list(started.events))[-1]
        if last.get("type") != "answer":
            counts["failed"] += 1
        elif last["cached"]:
            counts["already_cached"] += 1
        elif last["answer"]["verified"] is True and not last["answer"]["abstained"]:
            counts["cached_now"] += 1
        else:
            counts["not_cacheable"] += 1  # declines and unverified answers are never cached
    return counts


def warm_cache_main() -> None:
    from filings.api.app import build_service

    logging.basicConfig(level=logging.WARNING)
    service, pool = build_service()
    try:
        print(json.dumps(warm_cache(service, service.examples), indent=2))
    finally:
        pool.close()
