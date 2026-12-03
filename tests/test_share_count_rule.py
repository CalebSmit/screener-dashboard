"""How many shares a company had: the research engine's rule, one fixture per cause (2026-12-02).

WHY THIS EXISTS. ``pit_record.market_fields`` builds every point-in-time market value as price x a
share count read from the filings, and until 2026-12-02 the count was "the more recently dated of
the balance-sheet count and the cover-page count". ``research/2026-11-19-engine-share-counts.md``
followed that choice to the filed fact for every absurd value and found four causes, and measured
that **1,992 name-months (3.06%) carried a market value more than 10% off, 473 by more than 10x**:

* **a stale tag** - Simon Property's balance-sheet count of 8,000, dated 2012, was "the latest"
  in every month to 2026;
* **a units slip downward** - Stryker's balance sheet says 383 beside a cover page that says
  382,672,989;
* **the same slip upward** - Garmin at $9.6 quadrillion;
* **a logic error** - the split basis was taken from the month-end, not from the day the count
  was filed, so NVIDIA read $304bn in June 2024 between $2,697bn and $2,928bn.

The rule built is that note's version 3, whose numbers were fixed there before any of this was
written: three sources, a 460-day staleness bound, a vote, net income / EPS as referee where the
vote fails, a $50M backstop, and every count and EPS put on the day's share basis by the splits
after its own **filing**. The fixtures below are the note's own examples, with the filed values
where the note gives them and round stand-ins (marked) where it gives only the shape.

What must not happen here: a number in the rule being changed to make a result come out. The
constants are pinned to the note; change the note first.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pit_record as pr  # noqa: E402

BS, COVER = "CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"
WBASIC, WDIL = "WeightedAverageNumberOfSharesOutstandingBasic", "WeightedAverageNumberOfDilutedSharesOutstanding"
NI, EPS = "NetIncomeLoss", "EarningsPerShareDiluted"


def _f(rows, ticker="AAA"):
    return pd.DataFrame(
        [{"ticker": ticker, "concept": c, "start": pd.Timestamp(s) if s else pd.NaT,
          "end": pd.Timestamp(e), "filed": pd.Timestamp(fd), "form": form, "fp": None, "val": float(v)}
         for c, s, e, fd, form, v in rows])


def _splits(*pairs, ticker="AAA"):
    return pd.DataFrame({"ticker": [ticker] * len(pairs), "date": pd.to_datetime([d for d, _ in pairs]),
                         "ratio": [float(r) for _, r in pairs]})


def _count(rows, as_of, price=None, splits=None, ticker="AAA"):
    F = pr.Filed(_f(rows, ticker), ticker, as_of, splits=splits)
    return pr.share_count(F, ticker, (lambda c: price * c) if price else None)


# --------------------------------------------------------------------------- the numbers
def test_the_rules_numbers_are_the_notes():
    """Fixed in research/2026-11-19-engine-share-counts.md section 4 before the build; each was
    chosen once and not swept. Change the note, and say why, before changing one here."""
    assert (pr.STALE_DAYS, pr.AGREE, pr.REFEREE, pr.MIN_REFEREE_EPS, pr.MIN_MARKET_VALUE) == (460, 1.5, 3.0, 0.10, 50e6)
    assert pr.EQUIVALENT_UNITS == {"BRK-B": 1500.0}
    assert pr.WAVG_FOR_COUNT[0].endswith("Basic"), "basic first, diluted where basic is absent"
    note = (ROOT / "research" / "2026-11-19-engine-share-counts.md").read_text(encoding="utf-8")
    for said in ("460 days", "within 1.5x", "within 3x", "|EPS| >= 0.10", "$50M"):
        assert said in note, said


# --------------------------------------------------------------------------- cause 1: a stale tag
def test_a_tag_the_filer_stopped_using_is_not_the_latest_count():
    """Simon Property: a balance-sheet count of 8,000 dated 2012-12-31 and nothing since under
    that tag, beside a weighted average of some 310 million (a stand-in for its ~303-326m)."""
    rows = [(BS, None, "2012-12-31", "2013-02-28", "10-K", 8000),
            (WBASIC, "2024-01-01", "2024-12-31", "2025-02-20", "10-K", 310e6)]
    F = pr.Filed(_f(rows), "AAA", "2025-06-30")
    assert F.latest_instant("shares_out")[0] == 8000.0, "the premise: the old rule's pick"
    assert _count(rows, "2025-06-30", price=150.0) == (310e6, "alone")


def test_the_staleness_bound_is_460_days_on_the_period_end():
    rows = [(BS, None, "2024-01-01", "2024-02-15", "10-K", 200e6)]
    assert _count(rows, "2025-04-05")[0] == 200e6            # 460 days after
    assert np.isnan(_count(rows, "2025-04-06")[0])           # 461


# --------------------------------------------------------------------------- cause 2: a slip downward
def test_a_count_filed_without_its_scaling_loses_the_vote():
    """Stryker, 2014: balance sheet 383, cover page 382,672,989, same date (as filed). The old
    rule gave a tie to the balance sheet. The weighted average is a stand-in."""
    rows = [(BS, None, "2014-12-31", "2015-02-12", "10-K", 383),
            (COVER, None, "2014-12-31", "2015-02-12", "10-K", 382672989),
            (WBASIC, "2014-01-01", "2014-12-31", "2015-02-12", "10-K", 378.6e6)]
    assert _count(rows, "2015-03-31", price=92.0) == (382672989.0, "vote")


# --------------------------------------------------------------------------- cause 3: a slip upward
def test_a_count_a_thousand_times_too_large_loses_the_vote_too():
    """The shape of Garmin, Packaging Corp and nine others (stand-in values): the later-dated
    instant is in the wrong unit, and the first check, which looked only for small values, could
    not see it."""
    rows = [(COVER, None, "2016-10-28", "2016-11-02", "10-Q", 188.6e9),
            (BS, None, "2016-09-24", "2016-11-02", "10-Q", 188.5e6),
            (WBASIC, "2016-06-26", "2016-09-24", "2016-11-02", "10-Q", 188.9e6)]
    count, how = _count(rows, "2016-12-31", price=48.0)
    assert (count, how) == (188.5e6, "vote")
    assert count * 48.0 < 4e12


# --------------------------------------------------------------------------- where a vote cannot say
CONOCO = [(NI, "2015-01-01", "2015-03-31", "2015-05-05", "10-Q", 272e6),
          (EPS, "2015-01-01", "2015-03-31", "2015-05-05", "10-Q", 0.22)]


def test_two_sources_that_disagree_are_settled_by_net_income_over_eps():
    """ConocoPhillips: its weighted average is filed in thousands for 97 months. Two sources, one
    slipped - a vote of two cannot say which, and version 1 of the rule turned all 97 correct
    months into "unknown". Net income / EPS carries no share-unit scaling (stand-in values)."""
    right_instant = CONOCO + [(BS, None, "2015-03-31", "2015-05-05", "10-Q", 1.240e9),
                              (WBASIC, "2015-01-01", "2015-03-31", "2015-05-05", "10-Q", 1.241e6)]
    assert _count(right_instant, "2015-06-30", price=60.0) == (1.240e9, "referee-chose")
    right_average = CONOCO + [(BS, None, "2015-03-31", "2015-05-05", "10-Q", 1.240e6),
                              (WBASIC, "2015-01-01", "2015-03-31", "2015-05-05", "10-Q", 1.241e9)]
    assert _count(right_average, "2015-06-30", price=60.0) == (1.241e9, "referee-chose")


def test_two_sources_that_disagree_and_no_referee_are_unknown():
    rows = [(BS, None, "2015-03-31", "2015-05-05", "10-Q", 1.240e9),
            (WBASIC, "2015-01-01", "2015-03-31", "2015-05-05", "10-Q", 1.241e6)]
    count, how = _count(rows, "2015-06-30", price=60.0)
    assert np.isnan(count) and how == "disagree"


def test_two_counts_that_agree_and_are_both_wrong_fall_to_the_referee():
    """Garmin's two instants agree with each other and are both in thousands (stand-ins): the vote
    is satisfied, the market value it implies is under the backstop, and only then does the
    referee decide. No source is within 3x of it, so the referee's own figure is the count."""
    rows = [(BS, None, "2016-12-31", "2017-02-22", "10-K", 188500),
            (COVER, None, "2017-02-17", "2017-02-22", "10-K", 188700),
            (NI, "2016-01-01", "2016-12-31", "2017-02-22", "10-K", 510.8e6),
            (EPS, "2016-01-01", "2016-12-31", "2017-02-22", "10-K", 2.70)]
    count, how = _count(rows, "2017-03-31", price=51.0)
    assert how == "referee" and count == pytest.approx(510.8e6 / 2.70)


def test_the_referee_needs_an_eps_of_at_least_ten_cents():
    """Below that, rounding to the cent moves net income / EPS too far to referee anything."""
    rows = [(BS, None, "2016-12-31", "2017-02-22", "10-K", 188500),
            (NI, "2016-01-01", "2016-12-31", "2017-02-22", "10-K", 15e6),
            (EPS, "2016-01-01", "2016-12-31", "2017-02-22", "10-K", 0.08)]
    count, how = _count(rows, "2017-03-31", price=51.0)
    assert np.isnan(count) and how == "under-floor"


# --------------------------------------------------------------------------- the backstop
def test_a_market_value_under_fifty_million_is_unknown_never_a_small_company():
    """LabCorp, 2012: a cover-page count of 97 (as filed), and nothing to referee with here."""
    rows = [(COVER, None, "2012-02-20", "2012-02-24", "10-K", 97)]
    count, how = _count(rows, "2012-03-31", price=90.0)
    assert np.isnan(count) and how == "under-floor"
    assert _count(rows, "2012-03-31")[0] == 97.0, "with no price there is nothing to test against"


def test_the_record_carries_no_market_value_where_the_count_is_unknown():
    rows = [("Assets", None, "2012-12-31", "2012-02-24", "10-K", 5e9),
            (NI, "2011-01-01", "2011-12-31", "2012-02-24", "10-K", 500e6),
            (COVER, None, "2012-02-20", "2012-02-24", "10-K", 97),
            ("StockholdersEquity", None, "2011-12-31", "2012-02-24", "10-K", 2.5e9)]
    rec = pr.record_as_of({"Ticker": "AAA"}, _f(rows), "2012-03-31", price=90.0)
    for k in ("sharesOutstanding", "marketCap", "enterpriseValue", "bookValue", "priceToBook"):
        assert np.isnan(rec[k]), k


# --------------------------------------------------------------------------- cause 4: the split basis
NVDA_SPLIT = (("2024-06-07", 10),)
NVDA = [(BS, None, "2024-04-28", "2024-05-29", "10-Q", 2.46e9),
        (WBASIC, "2024-01-29", "2024-04-28", "2024-05-29", "10-Q", 2.462e9)]
NVDA_AUG = NVDA + [(BS, None, "2024-07-28", "2024-08-28", "10-Q", 24.53e9),
                   (WBASIC, "2024-01-29", "2024-07-28", "2024-08-28", "10-Q", 24.6e9)]


def test_a_count_filed_before_a_split_is_put_on_the_basis_of_the_day_it_is_read():
    """NVIDIA: the count was filed 29 May 2024, the 10-for-1 split was 7 June, the next 10-Q came
    on 28 August (stand-in counts). Read in June and July the May count must be multiplied by
    ten; read in May, or once the August filing is in, it must not."""
    sp = _splits(*NVDA_SPLIT)
    assert _count(NVDA, "2024-05-31", splits=sp)[0] == 2.46e9
    assert _count(NVDA, "2024-06-30", splits=sp)[0] == pytest.approx(24.6e9)
    assert _count(NVDA, "2024-07-31", splits=sp)[0] == pytest.approx(24.6e9)
    assert _count(NVDA_AUG, "2024-08-31", splits=sp)[0] == 24.53e9
    assert _count(NVDA, "2024-06-30")[0] == 2.46e9, "without the splits a fact is left as filed"


def test_the_market_value_does_not_fall_by_ten_for_the_months_between_split_and_filing():
    """The same months through the record, at a split-adjusted price (so ``split`` is 1: no split
    is dated after the month-end)."""
    sp = _splits(*NVDA_SPLIT)
    base = [("Assets", None, "2024-04-28", "2024-05-29", "10-Q", 77e9),
            (NI, "2023-01-30", "2024-01-28", "2024-02-21", "10-K", 29.8e9)]
    caps = {}
    for as_of, rows, price in (("2024-05-31", NVDA, 109.6), ("2024-06-30", NVDA, 123.5),
                               ("2024-08-31", NVDA_AUG, 119.4)):
        split = pr.split_after(sp, "AAA", as_of)
        caps[as_of] = pr.record_as_of({"Ticker": "AAA"}, _f(base + rows), as_of, price=price,
                                      split=split, splits=sp)["marketCap"]
    assert caps["2024-05-31"] == pytest.approx(2.46e9 * 10 * 109.6)       # price is on today's basis
    assert caps["2024-06-30"] == pytest.approx(24.6e9 * 123.5)
    assert caps["2024-08-31"] == pytest.approx(24.53e9 * 119.4)
    assert max(caps.values()) / min(caps.values()) < 1.2, caps


def test_a_trailing_eps_is_not_built_from_two_share_bases():
    """The same fault inside one number: a trailing twelve months is the last fiscal year plus this
    year-to-date less last year's - and here the fiscal year was filed before the split, the two
    year-to-dates after it (the comparative is restated in the later filing)."""
    rows = [(EPS, "2023-01-30", "2024-01-28", "2024-02-21", "10-K", 11.93),
            (EPS, "2024-01-29", "2024-07-28", "2024-08-28", "10-Q", 1.27),
            (EPS, "2023-01-30", "2023-07-30", "2024-08-28", "10-Q", 0.33)]
    q0 = pd.Timestamp("2024-07-28")
    mixed = pr.Filed(_f(rows), "AAA", "2024-08-31").ttm("eps", q0)
    assert mixed == pytest.approx(11.93 + 1.27 - 0.33), "the premise: as filed, the bases are mixed"
    one = pr.Filed(_f(rows), "AAA", "2024-08-31", splits=_splits(*NVDA_SPLIT)).ttm("eps", q0)
    assert one == pytest.approx(11.93 / 10 + 1.27 - 0.33)


def test_only_share_counts_and_per_share_figures_are_converted():
    rows = NVDA + [(NI, "2024-01-29", "2024-04-28", "2024-05-29", "10-Q", 14.88e9),
                   (EPS, "2024-01-29", "2024-04-28", "2024-05-29", "10-Q", 5.98),
                   ("Assets", None, "2024-04-28", "2024-05-29", "10-Q", 77e9)]
    F = pr.Filed(_f(rows), "AAA", "2024-06-30", splits=_splits(*NVDA_SPLIT))
    by = {c: (float(g["raw"].iloc[0]), float(g["val"].iloc[0])) for c, g in F._by.items()}
    assert by[NI] == (14.88e9, 14.88e9) and by["Assets"] == (77e9, 77e9)
    assert by[BS] == (2.46e9, pytest.approx(24.6e9)) and by[EPS] == (5.98, pytest.approx(0.598))
    assert pr.SHARE_COUNT_CONCEPTS == set(pr.C["shares_out"] + pr.C["cover_shares"] + pr.C["diluted_shares"]
                                          + (pr.LISTED_LINE,))     # the class-level count, 2026-12-03
    assert pr.PER_SHARE_CONCEPTS == set(pr.C["eps"])


def test_the_referee_is_on_the_days_basis_as_well():
    """Net income / EPS from a filing made before the split, read after it."""
    rows = [(NI, "2024-01-29", "2024-04-28", "2024-05-29", "10-Q", 14.88e9),
            (EPS, "2024-01-29", "2024-04-28", "2024-05-29", "10-Q", 5.98)]
    assert pr.Filed(_f(rows), "AAA", "2024-06-30").referee_count() == pytest.approx(14.88e9 / 5.98)
    assert pr.Filed(_f(rows), "AAA", "2024-06-30", splits=_splits(*NVDA_SPLIT)).referee_count() == \
        pytest.approx(14.88e9 / 5.98 * 10)


# --------------------------------------------------------------------------- the declared exception
def test_berkshire_is_counted_in_the_class_that_is_scored():
    """Its count is filed in Class A equivalents; the line scored is Class B, 1,500 to one. The
    backstop is tested on the converted count, at the Class B price."""
    rows = [(BS, None, "2012-12-31", "2013-03-01", "10-K", 1.643e6)]
    count, how = _count(rows, "2013-03-31", price=104.0, ticker="BRK-B")
    assert (count, how) == (1.643e6 * 1500, "alone")
    assert _count(rows, "2013-03-31", price=104.0)[0] == 1.643e6, "and nobody else is"


# --------------------------------------------------------------------------- the wiring
def test_the_backtest_hands_the_record_the_companys_own_splits():
    """Without them every fact is left as filed and the split fault is back, silently."""
    src = (ROOT / "backtest_v2.py").read_text(encoding="utf-8")
    call = src[src.index("rec = pr.record_as_of("):]
    call = call[:call.index("\n    if not np.isfinite")]
    assert re.search(r"splits=own_splits\)", call), call
    assert 'own_splits = inputs.splits[inputs.splits["ticker"] == ticker]' in src


def test_the_old_rule_is_gone_from_the_market_fields():
    src = (ROOT / "pit_record.py").read_text(encoding="utf-8")
    body = src[src.index("def market_fields("):src.index("def record_as_of(")]
    assert "share_count(F, ticker" in body
    assert "latest_instant" not in body and 'stmt.get("sharesBS"' not in body
