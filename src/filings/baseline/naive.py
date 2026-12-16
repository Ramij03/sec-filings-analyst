"""Deliberately naive RAG: vector top-k over all chunks, no filters, no planner, no verification.

It reuses the section-split chunks, which makes it stronger than fixed-size chunking,
so the gap reported against it is conservative.
"""
import time

import psycopg
from langchain_core.runnables import Runnable
from langchain_core.messages import HumanMessage, SystemMessage

from filings.graph.nodes.generate import markers
from filings.answer import Answer, Citation
from filings.db.queries import vector_search
from filings.ingest.embed import Embedder

SYSTEM = ("You answer questions about public companies using only the provided excerpts from SEC 10-K filings. "
          "Cite every claim with the excerpt marker, e.g. [C1]. "
          "If the excerpts do not contain the answer, say you don't know.")


def baseline_answer(question: str, conn: psycopg.Connection, llm: Runnable, embedder: Embedder,
                    k: int = 5) -> Answer:
    started = time.monotonic()
    hits = vector_search(conn, embedder.embed([question])[0], k=k, embedding_model=embedder.name)
    context = "\n\n".join(f"[C{i}] ({h.ticker} FY{h.fiscal_year}, Item {h.section})\n{h.text}"
                          for i, h in enumerate(hits, 1))
    reply = llm.invoke([SystemMessage(SYSTEM), HumanMessage(f"Excerpts:\n{context}\n\nQuestion: {question}")])
    text = reply.text  # joins text blocks; Gemini replies are block lists, not strings

    citations, seen = [], set()
    for n in (int(m[1:]) for m in markers(text) if m[0] == "C"):  # same parser as the graph
        if n in seen or not 1 <= n <= len(hits):
            continue
        seen.add(n)
        h = hits[n - 1]
        citations.append(Citation(f"C{n}", "chunk", h.content_hash, h.filing_url, h.section, h.text))
    usage = getattr(reply, "usage_metadata", None) or {}
    return Answer(text=text, citations=citations, abstained=False,
                  retrieved_chunk_hashes=[h.content_hash for h in hits],
                  input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
                  latency_ms=int((time.monotonic() - started) * 1000))
