from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

GOLDEN_DIR = Path(__file__).parent / "golden"


class ExpectedValue(BaseModel):
    ticker: str
    metric: str
    fiscal_year: int
    value: Decimal
    unit: str


class GoldenItem(BaseModel):
    id: str
    kind: Literal["numeric", "narrative", "compare", "abstain", "paraphrase", "adversarial"]
    question: str
    expected_values: list[ExpectedValue] = []
    gold_chunk_hashes: list[str] = []
    gold_sections: list[str] = []
    reference_answer: str | None = None
    should_abstain: bool = False


def load_golden(dir: Path = GOLDEN_DIR) -> list[GoldenItem]:
    items = []
    for path in sorted(dir.glob("*.jsonl")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if line.strip():
                try:
                    items.append(GoldenItem.model_validate_json(line))
                except ValueError as e:
                    raise ValueError(f"{path.name}:{n}: {e}") from e
    return items
