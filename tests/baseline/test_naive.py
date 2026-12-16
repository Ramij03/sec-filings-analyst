from langchain_core.language_models.fake_chat_models import FakeListChatModel

from filings.baseline.naive import baseline_answer
from filings.db.queries import vector_search
from tests.fakes import FakeEmbedder, SpyChatModel


def test_baseline_returns_retrieved_and_cited_chunks(seeded_db):
    a = baseline_answer("How did Apple's revenue change?", seeded_db,
                        FakeListChatModel(responses=["Revenue rose [C1]. Margins held [C1][C9]."]), FakeEmbedder(), k=5)
    assert len(a.retrieved_chunk_hashes) == 5
    assert [c.id for c in a.citations] == ["C1"]  # duplicates collapsed, out-of-range C9 dropped
    assert a.citations[0].ref == a.retrieved_chunk_hashes[0] and a.citations[0].kind == "chunk"
    assert a.citations[0].filing_url.startswith("https://www.sec.gov/Archives/")
    assert a.abstained is False and a.latency_ms >= 0


def test_baseline_prompt_contains_retrieved_chunk_text(seeded_db):
    spy = SpyChatModel(responses=["ok"])
    baseline_answer("supply chain", seeded_db, spy, FakeEmbedder(), k=2)
    hits = vector_search(seeded_db, FakeEmbedder().embed(["supply chain"])[0], k=2)
    assert all(h.text[:50] in spy.last_prompt for h in hits)
    assert "supply chain" in spy.last_prompt


from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402


def test_block_content_replies_are_read_as_text(seeded_db):
    """Gemini returns content as a list of blocks, not a string."""
    llm = GenericFakeChatModel(messages=iter([AIMessage(content=[{"type": "text", "text": "Revenue rose [C1]."}])]))
    a = baseline_answer("q", seeded_db, llm, FakeEmbedder(), k=3)
    assert a.text == "Revenue rose [C1]." and [c.id for c in a.citations] == ["C1"]


def test_grouped_markers_are_cited(seeded_db):
    a = baseline_answer("q", seeded_db, FakeListChatModel(responses=["Risks [C1, C2] and [C3,C9]."]), FakeEmbedder(), k=5)
    assert [c.id for c in a.citations] == ["C1", "C2", "C3"]
