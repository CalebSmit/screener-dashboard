"""Visa's and Berkshire's share count in the research engine, from their filings' per-class facts.

WHY THIS EXISTS - 2026-12-03. The engine's share-count rule (``tests/test_share_count_rule.py``)
reads three concepts from the SEC's ``companyfacts``, which carries only facts with no dimension.
Visa and Berkshire tag their counts per share class, so the rule had nothing usable for either:
after 2026-12-02 Visa had no market value in all 176 months and Berkshire in 123 (and the values
they had before were wrong by 4x and 2,500x). ``research/2026-11-19-engine-share-counts.md``
section 9 is the design and seven criteria (e-k), written and second-read **before** any of this.

What is built:

* a side file of one fact per filing, ``pit_record.LISTED_LINE`` - the listed line's own count -
  written by ``research/measurements/2026-12-03-class-share-facts.py`` from each filing's XBRL
  instance and joined in ``backtest_v2._load_facts``;
* **Berkshire:** cover class A x 1,500 + cover class B (``berkshire_listed_line``);
* **Visa:** class A's diluted weighted average, which assumes every other class converted, for the
  shortest period ending on the newest period end (``as_converted_average``);
* ``share_count`` takes that fact where one dated within 460 days exists, for these two tickers by
  name, and does **not** apply the 1,500-to-1 unit to it.

Criterion k asks that a fixture hold the filed facts verbatim for three filings of each company
and reproduce the count the record uses; those are ``VISA_FILED`` and ``BERKSHIRE_FILED`` below,
copied from the instances named beside them.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import backtest_v2 as b2  # noqa: E402
import pit_record as pr  # noqa: E402
import v2_experiments as X  # noqa: E402

BS = "CommonStockSharesOutstanding"

# --------------------------------------------------------------------------- the filed facts (criterion k)
# (filed, form, instance, [(start, end, class A diluted weighted average)], the count the record uses)
VISA_FILED = [
    ("2015-01-29", "10-Q", "v-20141231.xml",
     [("2013-10-01", "2013-12-31", 639000000.0), ("2014-10-01", "2014-12-31", 619000000.0)], 619000000.0),
    ("2015-04-30", "10-Q", "v-20150331.xml",
     [("2013-10-01", "2014-03-31", 2544000000.0), ("2014-01-01", "2014-03-31", 2534000000.0),
      ("2014-10-01", "2015-03-31", 2469000000.0), ("2015-01-01", "2015-03-31", 2460000000.0)], 2460000000.0),
    ("2016-11-15", "10-K", "v-20160930.xml",
     [("2013-10-01", "2014-09-30", 2523000000.0), ("2014-10-01", "2015-09-30", 2457000000.0),
      ("2015-10-01", "2016-09-30", 2414000000.0)], 2414000000.0),
    ("2026-07-29", "10-Q", "v-20260630_htm.xml",
     [("2024-10-01", "2025-06-30", 1973000000.0), ("2025-04-01", "2025-06-30", 1959000000.0),
      ("2025-10-01", "2026-06-30", 1916000000.0), ("2026-04-01", "2026-06-30", 1898000000.0)], 1898000000.0),
]
# (filed, form, instance, cover class A, cover class B, cover date, the count the record uses)
BERKSHIRE_FILED = [
    ("2011-11-04", "10-Q", "brka-20110930.xml", 939280.0, 1067219118.0, "2011-10-28", 2476139118.0),
    ("2019-02-25", "10-K", "brka-20181231.xml", 725807.0, 1372751831.0, "2019-02-14", 2461462331.0),
    ("2026-11-09", "10-Q", "brka-20260930_htm.xml", 480476.0, 1403805594.0, "2026-10-28", 2124519594.0),
]


@pytest.mark.parametrize("filed,form,instance,averages,used", VISA_FILED)
def test_visa_the_filed_averages_give_the_count_the_record_uses(filed, form, instance, averages, used):
    start, end, value = pr.as_converted_average(averages)
    assert value == used
    assert end == max(pd.Timestamp(e) for _, e, _ in averages)
    days = (end - start).days
    assert (89 <= days <= 92) if form == "10-Q" else (360 <= days <= 366), f"{form}: a {days}-day period"


@pytest.mark.parametrize("filed,form,instance,a,b,cover_date,used", BERKSHIRE_FILED)
def test_berkshire_the_filed_cover_counts_give_the_count_the_record_uses(filed, form, instance, a, b, cover_date, used):
    assert pr.berkshire_listed_line(a, b) == used == a * 1500 + b


def test_berkshires_newest_filing_is_the_live_pages_count_to_the_share():
    """Note section 9b: on the 2026-12-01 run the live page's market value / price for BRK-B was
    2,124.5 million, and cover B + cover A x 1,500 is 2,124,519,594."""
    *_, used = BERKSHIRE_FILED[-1]
    assert round(used / 1e6, 1) == 2124.5


# --------------------------------------------------------------------------- which period (section 9e)
def test_a_10q_gives_the_quarter_never_the_year_to_date():
    """Both end on the same date and they differ (June 2026: 1,898M against 1,916M); the year to
    date lags by up to four and a half months more."""
    q, ytd = ("2026-04-01", "2026-06-30", 1898e6), ("2025-10-01", "2026-06-30", 1916e6)
    assert pr.as_converted_average([ytd, q])[2] == 1898e6
    assert pr.as_converted_average([q, ytd])[2] == 1898e6, "whatever order the instance lists them in"


def test_last_years_comparatives_are_never_the_count():
    prior_q, this_ytd = ("2025-04-01", "2025-06-30", 1959e6), ("2025-10-01", "2026-06-30", 1916e6)
    assert pr.as_converted_average([prior_q, this_ytd])[2] == 1916e6, "the newest period end decides first"


def test_a_fact_listed_twice_is_one_fact_and_nothing_is_none():
    """Since 2019 each fact appears twice in Visa's instance with the same value."""
    q = ("2026-04-01", "2026-06-30", 1898e6)
    assert pr.as_converted_average([q, q])[2] == 1898e6
    assert pr.as_converted_average([]) is None
    assert pr.as_converted_average([("2026-04-01", "2026-06-30", 0.0)]) is None


# --------------------------------------------------------------------------- the count in the record
def _facts(rows, ticker):
    return pd.DataFrame(
        [{"ticker": ticker, "concept": c, "start": pd.Timestamp(s) if s else pd.NaT, "end": pd.Timestamp(e),
          "filed": pd.Timestamp(fd), "form": form, "fp": None, "val": float(v)} for c, s, e, fd, form, v in rows])


def _count(rows, ticker, as_of, price=None, splits=None):
    F = pr.Filed(_facts(rows, ticker), ticker, as_of, splits=splits)
    return pr.share_count(F, ticker, (lambda c: price * c) if price else None)


def test_berkshires_listed_line_count_is_not_multiplied_by_1500_again():
    """The old path took a count in Class A equivalents and multiplied it; the listed-line fact is
    already in Class B shares. Both facts present: the listed line wins and is used as it is."""
    filed, form, _, a, b, cover_date, used = BERKSHIRE_FILED[1]
    rows = [(pr.LISTED_LINE, None, cover_date, filed, form, used),
            (BS, None, "2018-12-31", filed, form, 1642269.0)]          # a class A equivalent count (stand-in)
    assert _count(rows, "BRK-B", "2019-03-31", price=200.0) == (used, "listed-line")
    assert _count(rows[1:], "BRK-B", "2019-03-31", price=200.0) == (1642269.0 * 1500, "alone"), \
        "and with no side file the rule of 2026-12-02 stands"


def test_it_is_these_two_companies_by_name():
    """Alphabet, Fox, News Corp and Brown-Forman list each class separately - a different
    question, not opened here. A listed-line fact on any other ticker is not read."""
    assert pr.CLASS_LEVEL_TICKERS == ("V", "BRK-B")
    rows = [(pr.LISTED_LINE, None, "2019-02-14", "2019-02-25", "10-K", 9e9),
            (BS, None, "2018-12-31", "2019-02-25", "10-K", 3e9)]
    assert _count(rows, "AAA", "2019-03-31", price=50.0) == (3e9, "alone")


def test_a_listed_line_count_older_than_460_days_is_not_used():
    rows = [(pr.LISTED_LINE, None, "2019-02-14", "2019-02-25", "10-K", 2461462331.0)]
    assert _count(rows, "BRK-B", "2020-05-19", price=180.0)[1] == "listed-line"      # 460 days
    count, how = _count(rows, "BRK-B", "2020-05-20", price=180.0)                    # 461
    assert np.isnan(count) and how == "none"


def test_the_backstop_still_applies_to_it():
    rows = [(pr.LISTED_LINE, "2026-04-01", "2026-06-30", "2026-07-29", "10-Q", 1898.0)]   # a units slip
    count, how = _count(rows, "V", "2026-08-31", price=340.0)
    assert np.isnan(count) and how == "under-floor"


def test_visas_split_is_applied_once():
    """Section 9e, point 3. The quarter to December 2014 was filed in January 2015 on the old
    basis (619M); the 4-for-1 split was 19 March; the quarter to March 2015 was filed in April
    already on the new basis (2,460M). Read after the split the January figure is multiplied by
    four; the April figure is not multiplied again."""
    sp = pd.DataFrame({"ticker": ["V"], "date": pd.to_datetime(["2015-03-19"]), "ratio": [4.0]})
    jan = [(pr.LISTED_LINE, "2014-10-01", "2014-12-31", "2015-01-29", "10-Q", 619000000.0)]
    apr = jan + [(pr.LISTED_LINE, "2015-01-01", "2015-03-31", "2015-04-30", "10-Q", 2460000000.0)]
    assert _count(jan, "V", "2015-02-28", splits=sp)[0] == 619000000.0
    assert _count(jan, "V", "2015-03-31", splits=sp)[0] == pytest.approx(2476000000.0)
    assert _count(apr, "V", "2015-04-30", splits=sp)[0] == 2460000000.0
    # on one share basis the three months read 2,476M, 2,476M, 2,460M: no jump at the split
    today = [_count(r, "V", d, splits=sp)[0] * pr.split_after(sp, "V", d)
             for r, d in ((jan, "2015-02-28"), (jan, "2015-03-31"), (apr, "2015-04-30"))]
    assert max(today) / min(today) < 1.01, today


def test_the_listed_line_is_a_share_count_for_the_filing_basis():
    assert pr.LISTED_LINE in pr.SHARE_COUNT_CONCEPTS
    assert pr.LISTED_LINE not in {c for cs in pr.C.values() for c in cs}, \
        "it is not a companyfacts concept and must not be asked of the weekly download"


# --------------------------------------------------------------------------- the side file's join
def _write(root: Path, name: str, rows):
    p = root / "data" / "sec" / "pit"
    p.mkdir(parents=True, exist_ok=True)
    cols = ["ticker", "concept", "start", "end", "filed", "form", "fp", "val"]
    pd.DataFrame(rows, columns=cols).to_parquet(p / name, index=False)


BASE = [("AAA", "Assets", pd.NaT, pd.Timestamp("2025-09-30"), pd.Timestamp("2025-11-03"), "10-Q", None, 5e9)]


def test_no_side_file_is_no_class_level_facts_and_never_an_error(tmp_path):
    _write(tmp_path, "facts.parquet", BASE)
    got = b2._load_facts(tmp_path)
    assert len(got) == 1 and pr.LISTED_LINE not in set(got["concept"])


def test_only_the_two_companies_listed_line_rows_are_admitted(tmp_path):
    """Criterion j by construction: a stray row in the side file - another company, or another
    concept for one of the two - cannot reach the engine."""
    when = (pd.NaT, pd.Timestamp("2026-10-28"), pd.Timestamp("2026-11-09"), "10-Q", None)
    _write(tmp_path, "facts.parquet", BASE)
    _write(tmp_path, "facts_class.parquet", [
        ("BRK-B", pr.LISTED_LINE, *when, 2124519594.0),
        ("V", pr.LISTED_LINE, pd.Timestamp("2026-04-01"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-29"), "10-Q", None, 1898e6),
        ("AAA", pr.LISTED_LINE, *when, 9e9),                       # not one of the two
        ("V", "Assets", *when, 1.0),                                # not the concept
        ("BRK-B", "NetIncomeLoss", *when, 1.0)])
    got = b2._load_facts(tmp_path)
    added = got[got["concept"] == pr.LISTED_LINE]
    assert sorted(added["ticker"]) == ["BRK-B", "V"] and len(got) == 3
    assert got[got["ticker"] == "AAA"]["concept"].tolist() == ["Assets"]
    assert list(got.columns) == ["ticker", "concept", "start", "end", "filed", "form", "fp", "val"]


def test_the_ledger_records_which_class_file_the_months_were_built_from():
    assert X.DATA_SOURCES["sec_facts_class"] == b2.CLASS_FACTS.as_posix() == "data/sec/pit/facts_class.parquet"
    assert "sec_facts_class" not in X.SOURCES_READ_AT_RUN, "read when the months are built, like the filings"


# --------------------------------------------------------------------------- the script that writes it
def _script():
    p = ROOT / "research" / "measurements" / "2026-12-03-class-share-facts.py"
    spec = importlib.util.spec_from_file_location("class_share_facts", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_script_reads_cover_counts_on_the_class_axis_alone():
    """A cover fact with no class, or on a second axis as well, is not a class count."""
    S = _script()
    axis = "us-gaap:StatementClassOfStockAxis="
    got = {"cover": [
        {"members": [axis + "us-gaap:CommonClassAMember"], "date": "2026-10-28", "value": 480476.0},
        {"members": [axis + "us-gaap:CommonClassBMember"], "date": "2026-10-28", "value": 1403805594.0},
        {"members": [], "date": "2026-10-28", "value": 1.0},
        {"members": [axis + "us-gaap:CommonClassAMember", "x:OtherAxis=x:M"], "date": "2026-10-28", "value": 2.0}],
        "class_a_diluted_average": []}
    assert S.cover_by_class(got) == {"A": (480476.0, "2026-10-28"), "B": (1403805594.0, "2026-10-28")}
    (start, end, val, used), why = S.row_for("BRK-B", got)
    assert (start, end, val, why) == (None, "2026-10-28", 2124519594.0, "")
    assert used == {"cover_class_a": 480476.0, "cover_class_b": 1403805594.0, "cover_date": "2026-10-28"}


def test_the_script_says_why_a_filing_gave_no_count():
    S = _script()
    empty = {"cover": [], "class_a_diluted_average": []}
    assert S.row_for("BRK-B", empty) == (None, "cover classes []")
    assert S.row_for("V", empty) == (None, "no class A diluted average")
    q = [{"start": "2026-04-01", "end": "2026-06-30", "value": 1898e6}] * 2 + \
        [{"start": "2025-10-01", "end": "2026-06-30", "value": 1916e6}]
    (start, end, val, _), _why = S.row_for("V", {"cover": [], "class_a_diluted_average": q})
    assert (str(start.date()), str(end.date()), val) == ("2026-04-01", "2026-06-30", 1898e6)


def test_the_script_writes_the_concept_and_the_two_tickers_the_engine_admits():
    S = _script()
    assert set(S.CIKS) == set(pr.CLASS_LEVEL_TICKERS)
    assert S.OUT == ROOT / b2.CLASS_FACTS and S.COLUMNS == ["ticker", "concept", "start", "end", "filed", "form", "fp", "val"]
