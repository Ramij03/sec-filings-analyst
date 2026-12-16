"""Find the numbers an answer states, scaled to plain values, so they can be checked against facts."""
import re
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


def extract_numbers(text: str) -> list[Decimal]:
    out = []
    for m in NUMBER.finditer(CITATION.sub(" ", text)):
        scale = m["word"] or m["suffix"]
        bare = not (m["dollar"] or scale or m["pct"] or "," in m["int"] or m["frac"])
        if bare and len(m["int"]) == 4 and 1900 <= int(m["int"]) <= 2100:
            continue  # a year, not an amount
        value = Decimal(m["int"].replace(",", "") + (m["frac"] or ""))
        if scale:
            value *= SCALE[scale.lower() if m["word"] else scale]
        if m["neg"] or (m["open"] and m["close"]):
            value = -value
        out.append(value)
    return out


def matches_any(value: Decimal, candidates: list[Decimal], rel_tol: Decimal = Decimal("0.005")) -> bool:
    return any(abs(c - value) <= rel_tol * abs(value) for c in candidates)
