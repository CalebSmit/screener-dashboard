"""The filed twelve months beside a fiscal year that was scored (``sec_crosscheck.filed_twelve_months``).

2026-11-30: 23 stocks are scored on their last fiscal year because the source never published one
quarter. Reading the source's trailing statement instead was refused
(``research/2026-11-30-a-hole-in-the-quarterly-series.md`` section 10): where it disagrees with four
summed quarters, the filings back the quarters. The page said those stocks were a period behind and
not by how much - Amazon is scored on $77.7bn of net income against $134.8bn filed. What is pinned
here: the arithmetic, the like-for-like guard, what is left out, and that no score reads it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate_dashboard as g  # noqa: E402
import sec_crosscheck as X  # noqa: E402

T = pd.Timestamp
RUN = "2026-11-30"
NI, OCF = "NetIncomeLoss", "NetCashProvidedByUsedInOperatingActivities"


def _f(concept, start, end, filed, val, form="10-Q"):
    return dict(ticker="A", concept=concept, start=T(start), end=T(end), filed=T(filed), form=form,
                fp="FY" if form == "10-K" else "Q3", val=float(val))


def _facts():
    rows = []
    for c, fy, ytd, prior in ((NI, 1000, 900, 700), (OCF, 2000, 1500, 1600)):
        rows += [_f(c, "2025-01-01", "2025-12-31", "2026-02-10", fy, "10-K"),
                 _f(c, "2026-01-01", "2026-09-30", "2026-10-30", ytd),
                 _f(c, "2025-01-01", "2025-09-30", "2025-10-30", prior)]
    return pd.DataFrame(rows)


def _payload(**over):
    det = dict(inp=dict(netIncome=1000.0, operatingCashFlow=2000.0), raw={}, pct={},
               asof={"is": "2025-12-31", "cf": "2025-12-31", "bs": "2026-09-30"},
               flags=dict(annual_instead="income statement and cash-flow statement"))
    det.update(over)
    return {"kpis": {"run_timestamp": RUN}, "stock_detail": {"A": det}}


def test_the_filed_twelve_months_is_the_filers_own_identity():
    # fiscal year + year to date - the same months a year earlier
    assert X.filed_twelve_months(_payload(), _facts()) == {
        "A": {"end": "2026-09-30", "ni": [1000.0, 1200.0], "ocf": [2000.0, 1900.0]}}


def test_a_line_that_is_not_the_one_used_is_left_out():
    """A concept that does not give the run's own figure for the run's own period is another
    line; its later figure beside ours would differ by definition as well as by date."""
    p = _payload(inp=dict(netIncome=1050.0, operatingCashFlow=2000.0))
    assert X.filed_twelve_months(p, _facts())["A"].get("ni") is None
    assert "ocf" in X.filed_twelve_months(p, _facts())["A"]
    # the next concept in order is tried: ProfitLoss is the line that matches here
    extra = _facts()[lambda d: d["concept"] == NI].assign(concept="ProfitLoss")
    extra["val"] = [1050.0, 950.0, 720.0]
    both = pd.concat([_facts(), extra], ignore_index=True)
    assert X.filed_twelve_months(p, both)["A"]["ni"] == [1050.0, 1280.0]


def test_only_a_replaced_statement_and_only_filings_made_by_the_run_date():
    one = X.filed_twelve_months(_payload(flags=dict(annual_instead="cash-flow statement")), _facts())
    assert set(one["A"]) == {"end", "ocf"}
    for flags in (dict(), dict(annual_instead=None),
                  dict(annual_instead="income statement", q_rejected="a derived quarter")):
        assert X.filed_twelve_months(_payload(flags=flags), _facts()) == {}
    # the 10-Q was filed on 2026-10-30: a run before it cannot know it
    assert X.filed_twelve_months(_payload(), _facts(), today="2026-10-29") == {}
    # no comparable year-to-date a year earlier: no twelve months, so nothing is said
    f = _facts()
    assert X.filed_twelve_months(_payload(), f[f["end"] != T("2025-09-30")]) == {}


def test_it_reaches_no_score():
    det = _payload()["stock_detail"]
    g._attach_filing_check(det, facts=_facts(), run_date=RUN)
    assert det["A"]["filed12"]["ni"] == [1000.0, 1200.0]
    assert det["A"]["inp"] == dict(netIncome=1000.0, operatingCashFlow=2000.0)   # nothing replaced
    assert det["A"]["raw"] == {} and det["A"]["pct"] == {}
    for name in ("factor_engine.py", "calc_trace.py", "portfolio_constructor.py"):
        src = (ROOT / name).read_text(encoding="utf-8", errors="replace")
        assert "filed12" not in src and "filed_twelve_months" not in src, name


def test_the_methodology_page_says_so():
    import run_screener
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    text = run_screener.build_screener_overview(cfg)
    assert "prints the filed net income and operating cash flow beside the fiscal-year figures used" in text
    assert "no filing enters a score" in text
