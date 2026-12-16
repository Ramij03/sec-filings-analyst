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


from filings.numbers import quantities, supported, supported_by_text  # noqa: E402


def q(text):
    (only,) = quantities(text)
    return only


def test_dates_items_and_fiscal_labels_are_not_quantities():
    assert quantities("In fiscal 2024, ended September 28, 2024 (Item 7, Note 4, Q1 2025, 2024-09-28), FY2023, "
                      "Sep. 27, Item 1A, Part II, fiscal year 2025") == []


def test_quantity_keeps_precision_and_scale():
    b = q("$391.0 billion")
    assert (b.mantissa, b.decimals, b.scale, b.percent, b.value) == \
        (Decimal("391.0"), 1, 10**9, False, Decimal("391000000000"))
    p = q("7%")
    assert p.percent and p.decimals == 0
    assert q("(1,234) million").value == Decimal("-1234000000")


def test_supported_is_rounding_aware():
    assert supported(q("$391 billion"), [Decimal("391035000000")])
    assert supported(q("7%"), [Decimal("7.24")])
    assert supported(q("7.2%"), [Decimal("7.24")])
    assert supported(q("$6.08"), [Decimal("6.08")])
    assert not supported(q("7.3%"), [Decimal("7.24")])
    assert not supported(q("$400 billion"), [Decimal("391035000000")])


def test_excerpt_in_millions_supports_scaled_answer():
    assert supported_by_text(q("$184.4 billion"), "Sales and other operating revenues 184,432")
    assert not supported_by_text(q("$184.4 billion"), "Total 19,100")
