"""Test doubles: SEC served from fixtures, deterministic embeddings, chat model that records prompts."""
import hashlib
import json
import random
from pathlib import Path

from filings.ingest.edgar_client import EdgarError

FIX = Path(__file__).parent / "fixtures"
COMPANIES = {"AAPL": ("0000320193", "Apple Inc."), "JPM": ("0000019617", "JPMorgan Chase & Co.")}


def _as_jpm(text: str) -> str:
    return text.replace("0000320193", "0000019617").replace("320193", "19617").replace("aapl", "jpm")


class FakeEdgar:
    def __init__(self, fail: dict[str, Exception] | None = None, doc_extra: str = "", extra_paragraphs: int = 0):
        self.fail = fail or {}
        self.doc_extra, self.extra_paragraphs = doc_extra, extra_paragraphs

    def _load(self, name: str, cik: str) -> dict:
        text = (FIX / name).read_text()
        return json.loads(_as_jpm(text) if cik == COMPANIES["JPM"][0] else text)

    def cik_for_ticker(self, ticker: str) -> tuple[str, str]:
        key = ticker.strip().upper()
        if key not in COMPANIES:
            raise EdgarError(f"unknown ticker: {key}")
        return COMPANIES[key]

    def submissions(self, cik: str) -> dict:
        for ticker, (c, _) in COMPANIES.items():
            if c == cik and ticker in self.fail:
                raise self.fail[ticker]
        return self._load("submissions_sample.json", cik)

    def company_facts(self, cik: str) -> dict:
        return self._load("companyfacts_sample.json", cik)

    def get_document(self, url: str) -> str:
        html = (FIX / "tenk_sample.html").read_text()
        extra = self.doc_extra + "".join(
            f"<p>Paragraph {i}: " + " ".join(f"word{i}x{j}" for j in range(60)) + "</p>"
            for i in range(self.extra_paragraphs))
        if extra:  # add text to the end of every body section (each section's last <p> gets it)
            html = html.replace("</p>\n<div>", f" {extra}</p>\n<div>").replace("</p>\n</body>", f" {extra}</p>\n</body>")
        return html


class FakeEmbedder:
    name = "fake-embedder"

    def __init__(self, dim: int = 1536):
        self.dim, self.calls = dim, 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        out = []
        for t in texts:
            rng = random.Random(hashlib.sha256(t.encode()).hexdigest())
            out.append([rng.uniform(-1, 1) for _ in range(self.dim)])
        return out


from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402


class SpyChatModel(FakeListChatModel):
    """FakeListChatModel that remembers the last prompt it was sent."""
    last_prompt: str = ""

    def _call(self, messages, stop=None, run_manager=None, **kwargs):
        self.last_prompt = "\n".join(str(m.content) for m in messages)
        return super()._call(messages, stop=stop, run_manager=run_manager, **kwargs)


class FakeReranker:
    """Scores a text by how often it contains `keyword`."""
    name = "fake-reranker"

    def __init__(self, keyword: str = "supply"):
        self.keyword, self.calls = keyword, 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls += 1
        return [float(t.lower().count(self.keyword)) for t in texts]


class ScriptedChat(FakeListChatModel):
    """Fake chat model that counts calls, keeps prompts and reports usage like a real provider."""
    calls: int = 0
    prompts: list[str] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        self.prompts = [*self.prompts, "\n".join(str(m.content) for m in messages)]
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        msg = result.generations[0].message
        msg.usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        msg.response_metadata = {"model_name": "fake-model"}
        return result


def fake_planner(plan):
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    return RunnableLambda(lambda msgs: {"raw": AIMessage(""), "parsed": plan, "parsing_error": None})
