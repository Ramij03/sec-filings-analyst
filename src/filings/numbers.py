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
    r"(?:\s*(?P<word>(?i:thousand|million|billion|trillion|bn|mn|tn))\b|(?P<suffix>[KMBT])|\s*(?P<pct>%|(?i:percent)\b)"
    r"|\s*(?P<unit>(?i:pp|bps|x))\b)?"   # percentage points, basis points, multiples
    r"(?![\w-])"                        # skips 10-K
)
SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12,
         "mn": 10**6, "bn": 10**9, "tn": 10**12,
         "K": 10**3, "M": 10**6, "B": 10**9, "T": 10**12}


# Dates and document labels are not amounts: answers must state period ends ("ended September 28, 2024").
MONTH = (r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
         r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\b\.?")  # whole words: "Decreased 12%" keeps its 12
MONTH_DATE = re.compile(rf"\b{MONTH}\s+\d{{1,2}}\b(?:,\s*\d{{4}})?|\b\d{{1,2}}\s+{MONTH}(?:,?\s+\d{{4}})?")
LABELS = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\bPart\s+[IVX]+\b"
                    r"|\b(?:Items?|Notes?)\s+\d+[A-C]?(?:\s*(?:,|and|&|through|-|–)\s*\d+[A-C]?)*\b"
                    r"|\bQ[1-4]\b|\bFY\s?\d{4}\b|\bfiscal\s+(?:year\s+)?\d{4}\b|\b\d{2,3}[\s-]+weeks?\b"
                    r"|^\s*(?:[-*•]\s*)?\d{1,2}[.)](?=\s)",  # numbered-list markers
                    re.IGNORECASE | re.MULTILINE)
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
        bare = not (m["dollar"] or word or m["pct"] or m["unit"] or "," in m["int"] or m["frac"])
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
    # shortcut: magnitudes only, so "a decrease of $3.7 billion" matches a -3.7e9 change fact; the direction
    # word is not checked — add a sign check if wrong-direction answers show up in evals.
    tol, m, v = Decimal("0.5") * Decimal(10) ** -q.decimals, abs(q.mantissa), abs(q.value)
    return any(abs(abs(c) / q.scale - m) <= tol or abs(abs(c) - v) <= REL_TOL * v for c in candidates)


def supported_by_text(q: Quantity, text: str) -> bool:
    """A percent needs a percent; only table amounts (bare whole numbers of 3+ digits or with separators, e.g. "845",
    "182,447") are tried at thousands/millions/billions scale, so "5 years" cannot back "$5 billion"."""
    candidates = []
    for t in quantities(text):
        if t.percent != q.percent:
            continue
        table = t.scale == 1 and not t.percent and ("," in t.raw or (t.decimals == 0 and abs(t.mantissa) >= 100))
        candidates += [t.value * s for s in ((1, 10**3, 10**6, 10**9) if table else (1,))]
    return supported(q, candidates)


def matches_any(value: Decimal, candidates: list[Decimal], rel_tol: Decimal = Decimal("0.005")) -> bool:
    return any(abs(c - value) <= rel_tol * abs(value) for c in candidates)
