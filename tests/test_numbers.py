from decimal import Decimal

import pytest

from filings.numbers import extract_numbers, matches_any


@pytest.mark.parametrize("text,expected", [
    ("Revenue was $391.0 billion", [Decimal("391000000000")]),
    ("revenue of $391,035 million", [Decimal("391035000000")]),
    ("a loss of (1,234) million", [Decimal("-1234000000")]),
    ("$1.2 trillion", [Decimal("1200000000000")]),
    ("$1.2B and $350M", [Decimal("1200000000"), Decimal("350000000")]),
    ("margin was 12.5%", [Decimal("12.5")]),
    ("diluted EPS of $6.08.", [Decimal("6.08")]),
    ("fell -3.5% year over year", [Decimal("-3.5")]),
    ("In fiscal 2024 revenue grew [F3] [C12]", []),
    ("per its 10-K, Item 1A and Q4 results for FY2024", []),
    ("cash of $2,024 million", [Decimal("2024000000")]),
])
def test_extract_numbers(text, expected):
    assert extract_numbers(text) == expected


def test_matches_any_tolerates_rounding():
    assert matches_any(Decimal("391035000000"), [Decimal("391000000000")])
    assert not matches_any(Decimal("391035000000"), [Decimal("383000000000")])
    assert not matches_any(Decimal("391035000000"), [Decimal("391000000")])  # wrong scale
    assert matches_any(Decimal("0"), [Decimal("0")]) and not matches_any(Decimal("0"), [Decimal("1")])


@pytest.mark.parametrize("text,expected", [
    ("revenue of $1.2bn", [Decimal("1200000000")]),
    ("$350mn in fees", [Decimal("350000000")]),
    ("trading at 1.5x sales", []),
    ("up 2.0pp", []),
    ("1,234x", []),
])
def test_no_backtracking_into_wrong_values(text, expected):
    assert extract_numbers(text) == expected
