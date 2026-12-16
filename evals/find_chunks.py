"""Labeling helper: print the chunks closest to a query, with their content_hash, to use as gold labels."""
import argparse

from filings.config import load_settings
from filings.db.connection import connect
from filings.db.queries import vector_search
from filings.ingest.embed import OpenAIEmbedder

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--ticker")
    p.add_argument("--year", type=int)
    p.add_argument("--section")
    p.add_argument("-k", type=int, default=8)
    a = p.parse_args()
    s = load_settings()
    hits = vector_search(connect(s.database_url), OpenAIEmbedder(s.embedding_model).embed([a.query])[0], k=a.k * 20)
    # shortcut: filters applied after a wide vector search; fine for a labeling tool, Plan 2 adds SQL filters.
    hits = [h for h in hits if (not a.ticker or h.ticker == a.ticker.upper())
            and (not a.year or h.fiscal_year == a.year) and (not a.section or h.section == a.section.upper())]
    for h in hits[:a.k]:
        print(f"{h.content_hash}  {h.ticker} FY{h.fiscal_year} Item {h.section}  score={h.score:.3f}\n"
              f"    {h.text[:300]!r}\n")
