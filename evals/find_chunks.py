"""Labeling helper: print the chunks closest to a query, with their content_hash, to use as gold labels."""
import argparse

from filings.config import load_settings
from filings.db.connection import connect
from filings.db.queries import vector_search
from filings.ingest.embed import make_embedder

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--ticker")
    p.add_argument("--year", type=int)
    p.add_argument("--section")
    p.add_argument("-k", type=int, default=8)
    a = p.parse_args()
    s = load_settings()
    emb = make_embedder(s)
    hits = vector_search(connect(s.database_url), emb.embed([a.query])[0], k=a.k, embedding_model=emb.name,
                         ticker=a.ticker.upper() if a.ticker else None, fiscal_year=a.year,
                         section=a.section.upper() if a.section else None)
    for h in hits:
        print(f"{h.content_hash}  {h.ticker} FY{h.fiscal_year} Item {h.section}  score={h.score:.3f}\n"
              f"    {h.text[:300]!r}\n")
