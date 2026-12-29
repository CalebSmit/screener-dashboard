"""Computed facts (plan/second-opinion/BUILD-SPEC.md 4.5), on a small facts table written here."""

import pandas as pd
import pytest

import filed_revenue
import sec_fundamentals
from second_opinion import facts, numbers, words

T = "TST"
M = 1e6
Q3, Q3P, Q2, Q2P = "2026-09-30", "2025-09-30", "2026-06-30", "2025-06-30"
F3, F2, F3P, F2P, FK25, FK24, F3PP = ("2026-11-05", "2026-08-06", "2025-11-06", "2025-08-07", "2026-02-19",
                                      "2025-02-20", "2024-11-07")


def _rows():
    r = []

    def add(concept, start, end, filed, form, val, unit=M):
        r.append({"ticker": T, "concept": concept, "start": start, "end": end, "filed": filed, "form": form,
                  "fp": "", "val": val * unit})
    # Revenue: quarters reported directly, plus the year-to-date and fiscal-year totals.
    add("Revenues", "2026-07-01", Q3, F3, "10-Q", 1344.0)
    add("Revenues", "2025-07-01", Q3P, F3P, "10-Q", 1210.1)
    add("Revenues", "2026-01-01", Q3, F3, "10-Q", 3900)
    add("Revenues", "2025-01-01", Q3P, F3P, "10-Q", 3500)
    add("Revenues", "2024-01-01", "2024-09-30", F3PP, "10-Q", 3200)
    add("Revenues", "2025-01-01", "2025-12-31", FK25, "10-K", 4800)
    add("Revenues", "2024-01-01", "2024-12-31", FK24, "10-K", 4400)
    add("Revenues", "2026-01-01", Q2, F2, "10-Q", 2556)
    add("Revenues", "2026-04-01", Q2, F2, "10-Q", 1300)
    add("Revenues", "2025-04-01", Q2P, F2P, "10-Q", 1200)
    add("Revenues", "2025-01-01", Q2P, F2P, "10-Q", 2289.9)
    # Operating income: year-to-date only, so the quarter is derived by differencing.
    for start, end, filed, form, val in (("2026-01-01", Q3, F3, "10-Q", 600), ("2026-01-01", Q2, F2, "10-Q", 380),
                                         ("2025-01-01", Q3P, F3P, "10-Q", 500), ("2025-01-01", Q2P, F2P, "10-Q", 330),
                                         ("2025-01-01", "2025-12-31", FK25, "10-K", 700),
                                         ("2024-01-01", "2024-12-31", FK24, "10-K", 640),
                                         ("2024-01-01", "2024-09-30", F3PP, "10-Q", 450)):
        add("OperatingIncomeLoss", start, end, filed, form, val)
    add("NetIncomeLoss", "2026-07-01", Q3, F3, "10-Q", 150)
    add("NetIncomeLoss", "2025-07-01", Q3P, F3P, "10-Q", 120)
    add("NetIncomeLoss", "2026-01-01", Q3, F3, "10-Q", 420)
    add("NetIncomeLoss", "2025-01-01", Q3P, F3P, "10-Q", 360)
    add("NetIncomeLoss", "2025-01-01", "2025-12-31", FK25, "10-K", 500)
    add("NetIncomeLoss", "2026-01-01", Q2, F2, "10-Q", 270)
    for concept, a, b, c in (("NetCashProvidedByUsedInOperatingActivities", 700, 610, 900),
                             ("PaymentsToAcquirePropertyPlantAndEquipment", 200, 180, 260)):
        add(concept, "2026-01-01", Q3, F3, "10-Q", a)
        add(concept, "2025-01-01", Q3P, F3P, "10-Q", b)
        add(concept, "2025-01-01", "2025-12-31", FK25, "10-K", c)
    for concept, val in (("CashAndCashEquivalentsAtCarryingValue", 300), ("LongTermDebtNoncurrent", 1000),
                         ("LongTermDebtCurrent", 50), ("CommercialPaper", 25), ("Assets", 10000)):
        add(concept, None, Q3, F3, "10-Q", val)
    add("Assets", None, Q3P, F3P, "10-Q", 9000)
    add("WeightedAverageNumberOfDilutedSharesOutstanding", "2026-07-01", Q3, F3, "10-Q", 100.0)
    add("WeightedAverageNumberOfDilutedSharesOutstanding", "2025-07-01", Q3P, F3P, "10-Q", 102.0)
    add("WeightedAverageNumberOfDilutedSharesOutstanding", "2026-01-01", Q3, F3, "10-Q", 101.0)
    add("NetIncomeLoss", "2026-07-01", Q3, "2026-11-20", "8-K", 999)            # not a periodic form: ignored
    return r


@pytest.fixture()
def df():
    d = pd.DataFrame(_rows())
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c])
    return d


def test_the_lines_match_hand_computed_values(df):
    fx = facts.compute(T, "2026-12-29", df)
    assert fx.period_end == Q3
    assert fx.lines == [
        "Revenue, quarter ended 2026-09-30: 1,344.0 million USD. Same quarter a year earlier: 1,210.1 million USD. "
        "Change: +11.1%.",
        # four quarters: 3,900 + 4,800 - 3,500; the prior four: 3,500 + 4,400 - 3,200
        "Revenue, four quarters to 2026-09-30: 5,200.0 million USD. Prior four quarters: 4,700.0 million USD. "
        "Change: +10.6%.",
        # the quarter from year-to-date figures: 600 - 380, and 500 - 330
        "Operating income, quarter ended 2026-09-30: 220.0 million USD. Same quarter a year earlier: 170.0 million USD. "
        "Change: +29.4%.",
        "Operating income, four quarters to 2026-09-30: 800.0 million USD. Prior four quarters: 690.0 million USD. "
        "Change: +15.9%.",
        "Net income, quarter ended 2026-09-30: 150.0 million USD. Same quarter a year earlier: 120.0 million USD. "
        "Change: +25.0%.",
        "Net income, four quarters to 2026-09-30: 560.0 million USD.",          # no prior four in the facts: left out
        "Operating cash flow, year to date to 2026-09-30: 700.0 million USD. Four quarters to 2026-09-30: "
        "990.0 million USD.",
        "Capital expenditure, four quarters to 2026-09-30: 280.0 million USD.",
        "Free cash flow (operating cash flow minus capital expenditure), four quarters to 2026-09-30: "
        "710.0 million USD.",
        "Cash, at 2026-09-30: 300.0 million USD.",
        "Debt, at 2026-09-30: 1,075.0 million USD.",
        "Net debt (debt minus cash), at 2026-09-30: 775.0 million USD.",
        "Diluted shares, quarter ended 2026-09-30: 100.0 million. Same quarter a year earlier: 102.0 million. "
        "Change: -2.0%.",
        "Operating margin, quarter ended 2026-09-30: 16.4%. Same quarter a year earlier: 14.0%.",
        # (560 - 990) / ((10,000 + 9,000) / 2) = -4.53%; 990 / 560 = 1.77
        "Accruals, four quarters to 2026-09-30: net income minus operating cash flow was -4.5% of average total assets.",
        "Cash conversion, four quarters to 2026-09-30: operating cash flow was 1.77 times net income.",
    ]
    assert fx.text == "\n".join(fx.lines)
    assert fx.earnings_quality == {"period_end": Q3, "accruals_to_assets": -0.0453, "cash_conversion": 1.77,
                                   "note": None}
    assert fx.data_gaps == ["code: no dividends paid in the filed facts for the period to 2026-09-30"]
    for line in fx.lines:                                  # quotable and number-checkable like any source
        assert numbers.check(line, fx.text).ok, line
        assert words.find_banned(line) == [], line
    assert fx.values["rev_fy"] == 4800 * M and fx.values["net_debt"] == 775 * M


def test_as_of_filter_uses_the_filing_date(df):
    fx = facts.compute(T, "2026-11-04", df)                # the day before the third-quarter 10-Q was filed
    assert fx.period_end == Q2
    assert fx.lines[0].startswith("Revenue, quarter ended 2026-06-30: 1,300.0 million USD. "
                                  "Same quarter a year earlier: 1,200.0 million USD. Change: +8.3%.")
    assert not [ln for ln in fx.lines if "2026-09-30" in ln]
    assert facts.compute(T, F3, df).period_end == Q3       # on the filing date it counts
    assert facts.PERIODIC_FORMS == sec_fundamentals.PERIODIC_FORMS


def test_a_missing_concept_gives_no_line_and_a_data_gap(df):
    fx = facts.compute(T, "2026-12-29", df[df["concept"] != "OperatingIncomeLoss"])
    assert not [ln for ln in fx.lines if ln.startswith(("Operating income", "Operating margin"))]
    assert "code: no operating income in the filed facts for the period to 2026-09-30" in fx.data_gaps
    none = facts.compute(T, "2026-12-29", df[df["ticker"] == "ZZZ"])
    assert none.lines == [] and none.text == "" and none.data_gaps == [
        "code: no filed facts for this company in the facts cache"]
    lossy = df.copy()
    lossy.loc[lossy["concept"] == "NetIncomeLoss", "val"] *= -1
    fx = facts.compute(T, "2026-12-29", lossy)
    assert "Cash conversion, four quarters to 2026-09-30: not meaningful: net income at or below zero." in fx.lines
    assert fx.earnings_quality["cash_conversion"] is None and fx.earnings_quality["note"] == facts.NOT_MEANINGFUL
    assert not [ln for ln in fx.lines if ln.startswith("Net income, quarter") and "Change" in ln]   # no change on a loss


def test_debt_does_not_count_the_current_portion_twice(df):
    total = df.copy()
    total.loc[total["concept"] == "LongTermDebtNoncurrent", "concept"] = "LongTermDebt"      # 1,000 includes the 50
    fx = facts.compute(T, "2026-12-29", total)
    assert "Debt, at 2026-09-30: 1,025.0 million USD." in fx.lines                           # 1,000 + 25, not 1,075
    none = df[~df["concept"].isin(["LongTermDebtNoncurrent", "LongTermDebt"])]
    fx = facts.compute(T, "2026-12-29", none)
    assert not [ln for ln in fx.lines if "ebt" in ln.split(",")[0]]                          # a part is never the whole
    assert "code: no debt in the filed facts for the period to 2026-09-30" in fx.data_gaps


def test_revenue_family_is_imported(df, monkeypatch):
    assert facts.REVENUE is filed_revenue.REVENUE          # identity, not a copy
    seen = []
    real = filed_revenue.revenue_fields

    def spy(f, as_of):
        seen.append(as_of)
        return real(f, as_of)
    monkeypatch.setattr(filed_revenue, "revenue_fields", spy)
    fx = facts.compute(T, "2026-12-29", df)
    assert len(seen) == 1 and fx.values["rev_fy"] == 4800 * M      # the fiscal year goes through the screener's reader
    # Where the two readings of four quarters differ, the line is left out and said.
    monkeypatch.setattr(filed_revenue, "revenue_fields", lambda f, a: {"totalRevenue": 9999 * M})
    fx = facts.compute(T, "2026-12-29", df)
    assert not [ln for ln in fx.lines if ln.startswith("Revenue, four quarters")]
    assert "code: revenue for four quarters left out (two readings of the filings differ)" in fx.data_gaps


def test_left_out_revenue_writes_no_revenue_line(df):
    reason = "The run's reading of its filings finds no revenue for its latest twelve months."
    published = {"kpis": {"revenue_source": {"left_out": {T: reason, "OTH": "x"}}}}
    fx = facts.compute(T, "2026-12-29", df, published=published)
    assert not [ln for ln in fx.lines if ln.startswith(("Revenue", "Operating margin"))]
    assert fx.data_gaps[0] == f"code: the screener left revenue empty for this company: {reason}"
    assert [ln for ln in fx.lines if ln.startswith("Operating income, quarter")]             # the rest stands
    other = facts.compute(T, "2026-12-29", df, published={"kpis": {"revenue_source": {"left_out": {"OTH": "x"}}}})
    assert other.lines[0].startswith("Revenue, quarter ended")


def test_xchk_gap_line(df):
    published = {"stock_detail": {T: {"xchk": {"rev": 0.004, "ni": 0.12, "ocf": -0.009, "ta": 0.0, "eq": -0.031}}}}
    fx = facts.compute(T, "2026-12-29", df, published=published)
    want = ["The screener's own net income input differs from the filed figure by 12.0%.",
            "The screener's own equity input differs from the filed figure by 3.1%."]
    assert fx.lines[-2:] == want and fx.xchk_note == " ".join(want)
    quiet = facts.compute(T, "2026-12-29", df, published={"stock_detail": {T: {"xchk": {"ni": 0.009, "rev": 0.0}}}})
    assert quiet.xchk_note is None and not [ln for ln in quiet.lines if "screener" in ln]


def test_read_published_is_read_only(tmp_path):
    p = tmp_path / "dashboard_data.js"
    p.write_text('window.SCREENER_DATA = {"kpis": {"run_timestamp": "x"}};\n', encoding="utf-8")
    before = p.read_bytes()
    assert facts.read_published(tmp_path) == {"kpis": {"run_timestamp": "x"}}
    assert p.read_bytes() == before and facts.read_published(tmp_path / "absent") == {}
