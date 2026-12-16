"""Narrative questions written by an LLM from a sampled chunk; that chunk is the gold label.

Synthetic questions are easier than real ones (they echo the chunk's wording), so the prompt asks for
paraphrase. Spot-check a sample by hand before trusting the scores.
"""
import json
import random
import re
import sys

import psycopg
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from evals.golden_schema import GoldenItem

PROMPT = ("You write evaluation questions for a system that answers questions from SEC 10-K filings. "
          "Given one excerpt, write ONE question an analyst would ask that this excerpt fully answers. "
          "Name the company and the fiscal year in the question. Use your own words: do not copy distinctive "
          "phrases from the excerpt, and never mention 'the excerpt'. Then give a one-sentence answer. "
          'Reply with JSON only: {"question": "...", "answer": "..."}')
SECTIONS = ("1A", "7", "1")


def _sample(conn: psycopg.Connection, n: int, seed: int, min_tokens: int) -> list[tuple]:
    rows = conn.execute(
        """select co.ticker, co.name, f.fiscal_year, ch.section, ch.content_hash, ch.text
           from chunks ch join filings f using (accession) join companies co using (cik)
           where ch.section = any(%s) and ch.token_count >= %s and f.fiscal_year is not null
           order by co.ticker, ch.content_hash""", (list(SECTIONS), min_tokens)).fetchall()
    by_ticker: dict[str, list[tuple]] = {}
    for r in rows:
        by_ticker.setdefault(r[0], []).append(r)
    rng = random.Random(seed)
    for pool in by_ticker.values():
        rng.shuffle(pool)
    out = []  # round-robin across companies so every company is covered
    while len(out) < n and any(by_ticker.values()):
        for pool in by_ticker.values():
            if pool and len(out) < n:
                out.append(pool.pop())
    return out


def generate_narrative_questions(conn: psycopg.Connection, llm: Runnable, n: int = 40, seed: int = 7,
                                 min_tokens: int = 300, max_attempts_factor: int = 2) -> list[GoldenItem]:
    items = []
    for ticker, name, year, section, h, text in _sample(conn, n * max_attempts_factor, seed, min_tokens):
        if len(items) == n:
            break
        reply = llm.invoke([SystemMessage(PROMPT),
                            HumanMessage(f"Company: {name} ({ticker}), fiscal {year}, Item {section}\n\n{text}")])
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.text.strip())
        try:
            qa = json.loads(raw)
            question, answer = qa["question"].strip(), qa["answer"].strip()
        except (ValueError, KeyError, AttributeError):
            continue  # unusable output: take the next sampled chunk
        items.append(GoldenItem(id=f"nar-{ticker}-{year}-{h[:8]}", kind="narrative", question=question,
                                gold_chunk_hashes=[h], gold_sections=[section], reference_answer=answer))
    return items


if __name__ == "__main__":
    from filings.config import load_settings
    from filings.db.connection import connect
    from filings.llm import chat_model

    s = load_settings()
    for item in generate_narrative_questions(connect(s.database_url), chat_model(s),
                                             n=int(sys.argv[1]) if len(sys.argv) > 1 else 40):
        print(item.model_dump_json())
