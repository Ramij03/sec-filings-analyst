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
    ("trading at 1.5x sales", [Decimal("1.5")]),  # whole value with its unit, never a partial "1" or "1,23"
    ("up 2.0pp", [Decimal("2.0")]),
    ("1,234x", [Decimal("1234")]),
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


def test_declines_are_supported_by_signed_change_facts():  # review I1
    facts = [Decimal("-3708000000"), Decimal("-17.35"), Decimal("-5.30"), Decimal("-1200000000")]
    for text in ["a decrease of $3.7 billion, or 17.35%", "down $3.7 billion", "−17.35%", "–5.3%", "($1.2 billion)"]:
        qs = quantities(text)
        assert qs and all(supported(q, facts) for q in qs), text


def test_month_like_words_do_not_hide_numbers():  # review I3
    assert [q.raw for q in quantities("Decreased 12% while Marketing 5 and Augmented 7.5%")] == ["12%", "5", "7.5%"]


def test_unit_suffixes_are_quantities():  # review I3
    assert [q.raw for q in quantities("up 1.2pp, 50 bps and 3.5x")] == ["1.2pp", "50 bps", "3.5x"]


def test_lists_item_ranges_day_first_dates_and_weeks_are_not_quantities():  # review I5
    text = ("1. Supply chain\n2) Demand\nSee Items 7 and 8, Notes 4 and 5. "
            "Fiscal year ended 28 September 2024, a 52 weeks period.")
    assert quantities(text) == []


def test_small_excerpt_numbers_are_not_scaled_into_amounts():
    assert not supported_by_text(q("$5 billion"), "over the next 5 years")
    assert not supported_by_text(q("$5.2 billion"), "we operate 5 segments")
    assert supported_by_text(q("$5 billion"), "a $5 billion buyback")
    assert supported_by_text(q("$5.2 billion"), "Total 5,213")  # table in millions


def test_percent_needs_a_percent_in_the_excerpt():
    assert not supported_by_text(q("7%"), "for 7 consecutive years")
    assert supported_by_text(q("7%"), "sales grew 7 percent")
    assert supported_by_text(q("7%"), "sales grew 7%")


def test_bare_table_amounts_of_three_digits_scale():
    assert supported_by_text(q("$845 million"), "Research and development 845 812")
    assert not supported_by_text(q("$84 million"), "operations in 84 countries")
