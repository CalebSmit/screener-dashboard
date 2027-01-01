"""The filed fiscal year read is the year of the run's other annual lines (2026-12-30, 13:00).

`research/2026-12-30-filed-and-yahoo-fiscal-years.md`, decided in its section "Decided". While the
revenue switch is on, Beneish, Piotroski's gross-margin and asset-turnover signals, operating leverage
and the fragment guard put a *filed* fiscal-year revenue beside *Yahoo's* fiscal-year lines. On the
2026-12-30 run 18 stocks had the two on different years: 17 (A ... SNPS) whose newer 10-K is filed
while Yahoo's annual statement is still on the year before, and CLX the other way (the SEC's record
omits its fiscal-2026 10-K). The fetch now records the date of Yahoo's annual column
(`_stmt_date_annual`), and the reader reads that year's filed revenue - or none, where no 10-K
reports it.

Every record, fact and date is stated in the test (CLAUDE.md row "premise->red").
"""
from __future__ import annotations

import ast
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import filed_revenue as fr  # noqa: E402

AS_OF = "2026-12-30"


def _facts(ticker="T", years=(2026, 2025, 2024, 2023, 2022), rev0=200.0, fy_end_md="10-31"):
    """10-K revenue and net income for each fiscal year ending ``<year>-<fy_end_md>``, each 10% below
    the next, filed two months after the year end; and a 10-Q quarter after the newest year."""
    rows, rev = [], rev0
    for y in years:
        end = pd.Timestamp(f"{y}-{fy_end_md}")
        start = end - pd.Timedelta(days=364)
        for concept, val in (("Revenues", rev), ("NetIncomeLoss", rev / 10)):
            rows.append({"ticker": ticker, "concept": concept, "start": str(start.date()),
                         "end": str(end.date()), "val": val, "form": "10-K",
                         "filed": str((end + pd.Timedelta(days=55)).date())})
        rev = round(rev / 1.1, 6)
    return pd.DataFrame(rows)


def test_no_date_or_the_same_year_reads_the_latest_filed_year_as_before():
    f = _facts()
    base = fr.revenue_fields(f, AS_OF)
    assert base["totalRevenue_annual"] == 200.0 and base["_fy_read"] == "2026-10-31"
    for end in (None, "2026-10-31", "2026-11-01", "2026-10-25"):     # within TOL: the same year
        assert fr.revenue_fields(f, AS_OF, end) == base


def test_a_year_behind_reads_the_filed_figures_for_that_year():
    """A ... SNPS on 2026-12-30: the 10-K for the year ending 2026-10-31 is filed, Yahoo's annual
    lines still end 2025-10-31. Every fiscal-year field moves back a year, together."""
    f = _facts()
    base, got = fr.revenue_fields(f, AS_OF), fr.revenue_fields(f, AS_OF, "2025-10-31")
    assert got["_fy_read"] == "2025-10-31" and got["_fy_filed_latest"] == "2026-10-31"
    assert got["totalRevenue_annual"] == base["totalRevenue_annual_prior"]
    # every fiscal-year field is what the filings gave before the newer 10-K arrived
    before = fr.revenue_fields(f[f["end"] < "2026-01-01"], AS_OF)
    for k in ("totalRevenue_annual", "totalRevenue_annual_prior", "totalRevenue_prior",
              "totalRevenue_3yr_ago", "_beneish_revenue", "_beneish_revenue_p"):
        assert got[k] == before[k], k
    # the twelve months are the latest quarter's, whatever year the annual lines are on
    assert got["totalRevenue"] == base["totalRevenue"]


def test_a_year_no_10k_reports_leaves_the_fiscal_year_fields_empty():
    """CLX on 2026-12-30: Yahoo's annual lines end 2026-06-30 and the filings' newest 10-K year
    ends 2025-06-30. No filed revenue is set beside another year's lines."""
    f = _facts(years=(2025, 2024, 2023, 2022), fy_end_md="06-30")
    got = fr.revenue_fields(f, AS_OF, "2026-06-30")
    assert got["_fy_read"] is None and got["_fy_filed_latest"] == "2025-06-30"
    for k in ("totalRevenue_annual", "totalRevenue_annual_prior", "totalRevenue_3yr_ago",
              "_beneish_revenue", "_beneish_revenue_p"):
        assert k not in got or not np.isfinite(got[k]), k


def test_wire_records_both_populations_and_scores_only_through_the_usual_fields():
    facts = pd.concat([_facts("NEW"), _facts("SAME"), _facts("OLD", years=(2025, 2024, 2023, 2022),
                                                              fy_end_md="06-30"),
                       _facts("NODATE")])
    recs = [{"Ticker": t, "totalRevenue": np.nan, "totalRevenue_annual": np.nan, "_gp_a0": 1.0}
            for t in ("NEW", "SAME", "OLD", "NODATE")]
    recs[0]["_stmt_date_annual"] = "2025-10-31"
    recs[1]["_stmt_date_annual"] = "2026-10-31"
    recs[2]["_stmt_date_annual"] = "2026-06-30"
    out, st = fr.wire(recs, AS_OF, facts=facts)
    assert st["source"] == "sec"
    assert st["other_year"] == {"NEW": ["2025-10-31", "2026-10-31"]}
    assert list(st["no_year"]) == ["OLD"] and st["no_year"]["OLD"][:2] == ["2026-06-30", "2025-06-30"]
    by = {r["Ticker"]: r for r in out}
    assert by["SAME"]["totalRevenue_annual"] == by["NODATE"]["totalRevenue_annual"] == 200.0
    assert by["NEW"]["totalRevenue_annual"] == by["SAME"]["totalRevenue_annual_prior"]
    assert not np.isfinite(by["OLD"]["totalRevenue_annual"])
    assert not any(k.startswith("_fy_") for r in out for k in r)    # bookkeeping never reaches a record


def test_the_page_says_which_year_and_why():
    st = {"active": True, "source": "sec", "as_of": AS_OF,
          "other_year": {"NEW": ["2025-10-31", "2026-10-31"], "NOTTM": ["2025-10-31", "2026-10-31"]},
          "no_year": {"OLD": ["2026-06-30", "2025-06-30", False], "OLDT": ["2026-06-30", "2025-06-30", True]}}
    filed = pd.DataFrame([
        {"Ticker": "NEW", "totalRevenue": 10.0, "totalRevenue_annual": 9.0},
        {"Ticker": "NOTTM", "totalRevenue": np.nan, "totalRevenue_annual": 9.0},
        {"Ticker": "OLD", "totalRevenue": np.nan, "totalRevenue_annual": np.nan},
        {"Ticker": "OLDT", "totalRevenue": 10.0, "totalRevenue_annual": np.nan},
    ])
    left = fr.page_state(st, filed)["left_out"]
    year = fr.OTHER_YEAR_NOTE.format(read="2025-10-31", latest="2026-10-31")
    assert left["NEW"] == year
    assert left["NOTTM"] == fr._NO_TWELVE_LEAD + " " + year
    # CLX's case: not the generic "no revenue for its twelve months or fiscal year" - the reason
    assert left["OLD"] == fr._NO_TWELVE_LEAD + " " + fr.NO_YEAR_NOTE.format(end="2026-06-30")
    assert left["OLDT"] == fr.NO_YEAR_NOTE.format(end="2026-06-30")
    # the sentence that says a fiscal year is read "the latest full one" is never printed for them
    assert "latest full one" not in " ".join(left.values())
    for s in left.values():
        assert len(s.split()) <= 70, s
        # the published-page test accepts every sentence this can write, and nothing else
        assert fr.is_page_sentence(s), s
    assert not fr.is_page_sentence("Revenue is fine.")
    assert not fr.is_page_sentence(fr.NO_YEAR_NOTE)                 # an unformatted template


def test_the_annual_date_is_provenance_never_a_metric_input():
    """compute_metrics may not read a raw field without a point-in-time class, and this one is not a
    metric input at all: it decides which filed year is read, before compute_metrics runs."""
    import factor_engine as fe
    import inspect
    import pit_record as pr
    src = textwrap.dedent(inspect.getsource(fe.compute_metrics))
    assert "_stmt_date_annual" not in src
    assert not any("_stmt_date_annual" in fields for fields in pr.FIELD_CLASSES.values())
    fetch = Path(fe.__file__).read_text(encoding="utf-8")
    assert 'rec["_stmt_date_annual"]' in fetch
    ast.parse(fetch)


def test_the_switch_moved_the_methodology_version():
    assert fr.VERSION_TAG == "revenue:sec-filings:4"
