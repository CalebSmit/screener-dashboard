"""The number check (plan/second-opinion/BUILD-SPEC.md 8.2)."""

from second_opinion import numbers


def _vals(text):
    return [(n.value, n.unit, n.scaled) for n in numbers.numbers_in(text)]


def test_years_quarter_labels_and_small_integers_are_ignored():
    assert numbers.numbers_in("In 2025, Q3 results beat the first 3 quarters of 2026 and the fourth quarter") == []
    assert numbers.numbers_in("one of 9 sites, 2 plants") == []
    # ...but only as bare labels: a unit, a currency, a comma or a decimal makes it a number.
    assert _vals("2,026 customers") == [(2026.0, "count", False)]
    assert _vals("$2025") == [(2025.0, "usd", False)]
    assert _vals("3%") == [(3.0, "pct", False)]
    assert _vals("3.0 turns") == [(3.0, "count", False)]
    assert _vals("12 sites and 1989") == [(12.0, "count", False), (1989.0, "count", False)]


def test_units_are_scaled_and_classed():
    assert _vals("$3.2 billion") == [(3.2e9, "usd", True)]
    assert _vals("3,200.0 million") == [(3.2e9, "count", True)]
    assert _vals("1,344.0 million USD") == [(1.344e9, "usd", True)]
    assert _vals("40 thousand dollars") == [(4e4, "usd", True)]
    assert _vals("25 bps and 30 basis points") == [(25.0, "bps", False), (30.0, "bps", False)]
    assert _vals("8.3 percent, 9 per cent, 11.1%") == [(8.3, "pct", False), (9.0, "pct", False), (11.1, "pct", False)]
    assert _vals("spent $148, then 310,000, more") == [(148.0, "usd", False), (310000.0, "count", False)]


def test_money_matches_money_written_either_way():
    assert numbers.check("Debt was $3.2 billion.", "Long-term debt was 3,200.0 million at year end.").ok
    assert numbers.check("Debt was 3,200.0 million USD.", "Long-term debt was $3.2 billion.").ok
    assert numbers.check("Revenue was 1,344.0 million USD.", "", "Revenue, quarter: 1,344.0 million USD.").ok
    # An unscaled count never matches a dollar amount.
    r = numbers.check("It paid $450.", "It serves 450 customers.")
    assert not r.ok and r.unmatched == ["$450"]


def test_half_a_percent_tolerance():
    assert numbers.TOLERANCE == 0.005
    assert numbers.check("about $1,000 million", "1,004 million USD").ok
    assert not numbers.check("about $1,000 million", "1,006 million USD").ok


def test_percent_sign_and_the_word_percent_are_one_unit():
    assert numbers.check("Net income rose 8.3%.", "an increase of 8.3 percent").ok
    assert numbers.check("Net income rose 8.3 percent.", "an increase of 8.3%").ok


def test_a_percentage_never_matches_a_count_or_a_dollar_amount():
    r = numbers.check("Revenue rose 12%.", "It has 12 plants and paid $12 a share, or 12 million.")
    assert not r.ok and r.unmatched == ["12%"]
    assert not numbers.check("It has 12 plants.", "Revenue rose 12%.").ok
    assert not numbers.check("a 25 bps rise", "a 25% rise").ok
    assert numbers.check("a 25 bps rise", "rose 25 basis points").ok


def test_a_number_found_only_in_another_source_fails():
    cited = "The commission opened a review of the response in October 2025."
    other = "Storm restoration cost $148 million."
    assert numbers.check("Restoration cost $148 million.", other).ok
    r = numbers.check("Restoration cost $148 million.", cited)
    assert not r.ok and r.unmatched == ["$148 million"]
    # The computed-facts source is the one other place a number may come from.
    assert numbers.check("Restoration cost $148 million.", cited, "Storm cost: 148.0 million USD.").ok


def test_every_token_must_match_and_a_text_with_no_numbers_passes():
    r = numbers.check("Revenue of $9,870 million rose 6.1% and 7.4%.", "Operating revenues were $9,870 million, up 6.1%.")
    assert not r.ok and r.unmatched == ["7.4%"]
    assert numbers.check("Results improved in 2025.", "").ok
    assert numbers.RETRY_HINT == "State only numbers that appear in your quote or in the computed facts."


def test_a_forms_name_is_not_a_figure():
    assert numbers.numbers_in("The next 10-Q or 10-K, or an 8-K, shows it.") == []
    assert numbers.check("Operating margin falls below 18.0% in the next 10-Q.", "a margin of 18.0%").ok
    assert [n.value for n in numbers.numbers_in("10 plants and 10-year notes")] == [10.0, 10.0]
    assert numbers.numbers_in("the 10-K", keep_ignored=True)[0].value == 10.0          # the pool keeps everything
