"""Find the numbers an answer states, scaled to plain values, so they can be checked against facts."""
import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

CITATION = re.compile(r"\[[FC]\d+\]")
NUMBER = re.compile(
    r"(?<![\w.])"                       # not glued to a word: skips Q4, FY2024, 1A
    r"(?P<neg>-)?(?P<dollar>\$)?(?P<open>\()?\$?"
    r"(?>(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?)"   # atomic: never backtrack to a shorter number
    r"(?P<close>\))?"
    r"(?:\s*(?P<word>(?i:thousand|million|billion|trillion|bn|mn|tn))\b|(?P<suffix>[KMBT])|\s*(?P<pct>%))?"
    r"(?![\w-])"                        # skips 10-K
)
SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12,
         "mn": 10**6, "bn": 10**9, "tn": 10**12,
         "K": 10**3, "M": 10**6, "B": 10**9, "T": 10**12}


# Dates and document labels are not amounts: answers must state period ends ("ended September 28, 2024").
MONTH_DATE = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}\b(?:,\s*\d{4})?")
LABELS = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:Items?|Notes?)\s+\d+[A-C]?\b|\bPart\s+[IVX]+\b"
                    r"|\bQ[1-4]\b|\bFY\s?\d{4}\b|\bfiscal\s+(?:year\s+)?\d{4}\b", re.IGNORECASE)
REL_TOL = Decimal("0.005")


@dataclass(frozen=True)
class Quantity:
    value: Decimal       # plain value: mantissa * scale, sign applied
    mantissa: Decimal    # as written, e.g. 391.0 in "$391.0 billion"
    decimals: int        # digits after the point as written: sets the rounding tolerance
    scale: int
    percent: bool
    raw: str


def quantities(text: str) -> list[Quantity]:
    text = LABELS.sub(" ", MONTH_DATE.sub(" ", CITATION.sub(" ", text)))
    out = []
    for m in NUMBER.finditer(text):
        word = m["word"] or m["suffix"]
        bare = not (m["dollar"] or word or m["pct"] or "," in m["int"] or m["frac"])
        if bare and len(m["int"]) == 4 and 1900 <= int(m["int"]) <= 2100:
            continue  # a year, not an amount
        mantissa = Decimal(m["int"].replace(",", "") + (m["frac"] or ""))
        if m["neg"] or (m["open"] and m["close"]):
            mantissa = -mantissa
        scale = SCALE[word.lower() if m["word"] else word] if word else 1
        out.append(Quantity(mantissa * scale, mantissa, len(m["frac"]) - 1 if m["frac"] else 0, scale,
                            bool(m["pct"]), m.group(0).strip()))
    return out


def extract_numbers(text: str) -> list[Decimal]:
    return [q.value for q in quantities(text)]


def supported(q: Quantity, candidates: Iterable[Decimal]) -> bool:
    """True if a candidate rounds to the number as written ("$391 billion" <= 391,035,000,000; "7%" <= 7.24)."""
    tol = Decimal("0.5") * Decimal(10) ** -q.decimals
    return any(abs(c / q.scale - q.mantissa) <= tol or abs(c - q.value) <= REL_TOL * abs(q.value) for c in candidates)


def supported_by_text(q: Quantity, text: str) -> bool:
    """Filing tables print amounts in thousands or millions: try each scale."""
    return supported(q, [n * s for n in extract_numbers(text) for s in (1, 10**3, 10**6, 10**9)])


def matches_any(value: Decimal, candidates: list[Decimal], rel_tol: Decimal = Decimal("0.005")) -> bool:
    return any(abs(c - value) <= rel_tol * abs(value) for c in candidates)
