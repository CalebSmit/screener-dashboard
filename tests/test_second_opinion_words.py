"""The second opinion's advice-word list (plan/second-opinion/BUILD-SPEC.md 8.3)."""

import pytest

import stock_summary
from second_opinion import words


def test_base_is_the_screeners_own_list_unedited():
    assert words.BASE is stock_summary.BANNED_TERMS


@pytest.mark.parametrize("term", stock_summary.BANNED_TERMS)
def test_every_base_term_hits(term):
    assert term in words.find_banned(f"x {term} x")


@pytest.mark.parametrize("term", words.ADDITIONS)
def test_every_addition_hits(term):
    assert term in words.find_banned(f"x {term} x")
    assert term in words.find_banned(f"X {term.upper()} X")


@pytest.mark.parametrize("phrase", [
    "average selling prices rose in the quarter",
    "selling, general and administrative expense fell",
    "its credit rating was affirmed by a rating agency",
    "a valuation allowance was recorded against deferred tax assets",
    "the loan portfolio grew and the product portfolio widened",
    "assets held for sale at the average selling price",
])
def test_accounting_phrases_do_not_hit(phrase):
    assert words.find_banned(phrase) == []


def test_exceptions_relax_additions_only():
    assert words.find_banned("They will sell the division") == ["sell"]
    # "selling price" excuses "selling"; the BASE word beside it is still a hit.
    assert words.find_banned("They will sell; the selling price rose.") == ["sell"]
    assert words.find_banned("Selling the division raised cash.") == ["selling"]
    assert words.find_banned("Its rating was cut.") == ["rating"]
    # BASE hits come first, then ADDITIONS, each in the order found.
    assert words.find_banned("Analysts see upside; we think it is cheap.") == ["we think", "cheap", "analysts", "upside"]
    assert words.find_banned("") == [] and words.find_banned(None) == []


def test_data_names_are_masked_first():
    names = ["Best Buy Co., Inc.", "BBY"]
    assert words.find_banned("Best Buy Co., Inc. reported higher sales") == ["buy"]
    assert words.find_banned("Best Buy Co., Inc. reported higher sales", data_names=names) == []
    # A real advice word beside a masked name still hits.
    assert words.find_banned("Best Buy Co., Inc. is a buy", data_names=names) == ["buy"]


def test_every_hit_word_has_a_retry_hint():
    for term in list(stock_summary.BANNED_TERMS) + list(words.ADDITIONS):
        hits = words.find_banned(f"x {term} x")
        assert hits, term
        for hit in hits:
            assert words.hint_for(hit).strip(), hit
    assert set(words.RETRY_HINTS) == {t.lower() for t in stock_summary.BANNED_TERMS} | set(words.ADDITIONS)
    assert words.hint_for("SELL") == words.RETRY_HINTS["sell"]
    with pytest.raises(KeyError):
        words.hint_for("fine")


def test_the_share_count_is_not_the_share_price():
    assert words.find_banned("B2: diluted shares fell 2.2% to 350.0 million.") == []
    assert words.find_banned("Average shares rose after the acquisition; outstanding shares fell later.") == []
    assert words.find_banned("The shares fell after the report.") == ["shares fell"]
    assert words.find_banned("Its shares rose on the news.") == ["shares rose"]
    assert words.find_banned("Diluted shares fell, and the shares fell too.") == ["shares fell"]
