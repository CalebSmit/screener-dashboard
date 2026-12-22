"""filed_revenue.py - the production reader for revenue from the SEC filings (step 1 of 3).

research/2026-12-08-revenue-from-the-filings.md, ACCEPTED 2026-12-09 (section 9.5). The reader must
read the filings by exactly the rule the measurement did, without importing the backtest code that
measured it; and its fragment guard must be the one that passed its pre-written criterion.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import filed_revenue as fr  # noqa: E402

GUARD_JSON = ROOT / "research" / "measurements" / "2026-12-09-filed-revenue-fragment-guard-fiscal-year.json"
AS_OF = pd.Timestamp("2026-12-07")


def _fact(concept, start, end, val, form="10-Q", filed=None):
    return {"ticker": "TST", "concept": concept, "start": start, "end": end, "val": float(val),
            "form": form, "filed": filed or (pd.Timestamp(end) + pd.Timedelta(days=40)).strftime("%Y-%m-%d")}


def _company():
    """A calendar-year filer: FY2024 and FY2025 10-Ks, 2026 nine-month year-to-date in a 10-Q."""
    rows = []
    for y, rev, ni in ((2023, 800, 80), (2024, 900, 90), (2025, 1000, 100)):
        rows.append(_fact("Revenues", f"{y}-01-01", f"{y}-12-31", rev, "10-K", f"{y + 1}-02-20"))
        rows.append(_fact("NetIncomeLoss", f"{y}-01-01", f"{y}-12-31", ni, "10-K", f"{y + 1}-02-20"))
    for y, ytd, q3 in ((2025, 740, 260), (2026, 840, 300)):
        rows.append(_fact("Revenues", f"{y}-01-01", f"{y}-09-30", ytd))
        rows.append(_fact("Revenues", f"{y}-07-01", f"{y}-09-30", q3))
        rows.append(_fact("NetIncomeLoss", f"{y}-01-01", f"{y}-09-30", ytd / 10))
    return pd.DataFrame(rows)


def test_trailing_twelve_months_from_year_to_dates():
    r = fr.revenue_fields(_company(), "2026-12-01")
    assert r["totalRevenue"] == pytest.approx(840 + 1000 - 740)
    assert r["totalRevenue_annual"] == 1000 and r["totalRevenue_annual_prior"] == 900
    assert np.isnan(r["totalRevenue_3yr_ago"])        # FY2022 was never filed here
    assert (r["_rev_q0"], r["_rev_q4"]) == (300, 260)
    assert (r["_rev_q0_date"], r["_rev_q4_date"]) == ("2026-09-30", "2025-09-30")
    assert r["_beneish_revenue"] == 1000 and r["_beneish_revenue_p"] == 900


def test_nothing_filed_after_the_day_is_seen():
    r = fr.revenue_fields(_company(), "2026-11-01")     # the 2026 10-Q was filed 2026-11-09
    assert r["totalRevenue"] == 1000                     # FY2025 is the latest period filed by then
    assert "_rev_q0" not in r                            # Q4 2024 cannot be formed: no 2024 nine months


def test_the_largest_revenue_tag_wins_and_a_10k_beats_a_later_10q():
    f = _company()
    extra = pd.DataFrame([
        _fact("RevenueFromContractWithCustomerExcludingAssessedTax", "2025-01-01", "2025-12-31", 950, "10-K", "2026-02-20"),
        _fact("Revenues", "2025-01-01", "2025-12-31", 400, "10-Q", "2026-05-01"),  # a mis-tagged later 10-Q
    ])
    r = fr.revenue_fields(pd.concat([f, extra], ignore_index=True), "2026-12-01")
    assert r["totalRevenue_annual"] == 1000


def test_the_guard_refuses_revenue_below_a_fiscal_year_profit_line():
    filed = {"totalRevenue_annual": 13e6, "totalRevenue_annual_prior": 7e6}
    assert fr.fragment_guard({"_gp_a0": 9.7e8, "_ni_a0": 1e8}, filed)
    assert fr.fragment_guard({"_gp_a1": 9.4e8}, filed)
    assert not fr.fragment_guard({"_gp_a0": 1e6, "_ni_a1": -5e8}, filed)
    # trailing lines are not referees: the first guard's error (note section 9.2)
    assert not fr.fragment_guard({"grossProfit": 9e9, "ebit": 9e9, "pretaxIncome": 9e9}, filed)


def test_the_guard_is_the_one_that_passed():
    tree = ast.parse(GUARD_JSON.with_suffix(".py").read_text(encoding="utf-8"))
    consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name) and t.id in ("NOW_LINES", "PRIOR_LINES")}
    assert consts == {"NOW_LINES": fr.GUARD_NOW, "PRIOR_LINES": fr.GUARD_PRIOR}


def test_the_switch_is_all_or_nothing():
    """Condition 1: every stock from the filings when most of the universe has no Yahoo revenue."""
    have, none = {"totalRevenue": 5.0, "totalRevenue_annual": 5.0}, {"totalRevenue": np.nan}
    assert fr.switch_state([have, none, none])["active"]
    assert not fr.switch_state([have, have, none])["active"]
    assert not fr.switch_state([have, none])["active"]          # exactly half is not "most"
    assert not fr.switch_state([])["active"]


def test_apply_filed_empties_a_guarded_or_missing_stock_and_never_keeps_yahoos():
    recs = [{"Ticker": "OK", "totalRevenue": 7.0, "_gp_a0": 10.0},
            {"Ticker": "FRAG", "totalRevenue": 7.0, "_gp_a0": 10.0},
            {"Ticker": "GONE", "totalRevenue": 7.0, "totalRevenue_annual": 7.0}]
    filed = {"OK": {"totalRevenue": 100.0, "totalRevenue_annual": 100.0, "_beneish_revenue": 100.0,
                    "_rev_q0_date": "2026-09-30"},
             "FRAG": {"totalRevenue": 1.0, "totalRevenue_annual": 1.0}}
    out, rep = fr.apply_filed(recs, filed)
    ok, frag, gone = out
    assert ok["totalRevenue"] == 100.0 and ok["_beneish_revenue"] == 100.0 and ok["_rev_q0_date"] == "2026-09-30"
    assert np.isnan(ok["_rev_q0"]) and ok["_rev_q4_date"] is None
    assert list(rep["guarded"]) == ["FRAG"] and rep["no_filing"] == ["GONE"]
    for r in (frag, gone):
        assert all(np.isnan(r[k]) for k in fr.FIELDS + tuple(fr.BENEISH) if not k.endswith("_date"))
    assert recs[0]["totalRevenue"] == 7.0                       # the input records are not mutated


def _write(df, path):
    out = df.copy()
    for c in ("start", "end", "filed"):
        out[c] = out[c].astype(str)
    out.assign(fp=None).to_parquet(path)


def test_a_reorganised_company_reads_its_predecessor_registrants_10ks(tmp_path):
    """2026-12-22: ExxonMobil Holdings Corp files from August 2026 under a new CIK, so the facts cache
    (fetched by today's CIK) held its 10-Qs but none of Exxon Mobil Corp's 10-Ks - quarters, no fiscal
    year, no twelve-month revenue. The predecessor side file the backtest joins carries them."""
    full = _company()
    is_10k = full["form"] == "10-K"
    _write(full[~is_10k], tmp_path / "facts.parquet")         # the new registrant: 10-Qs only
    _write(full[is_10k], tmp_path / "pred.parquet")           # the old one: every 10-K
    alone = fr.load_facts(tmp_path / "facts.parquet", predecessor=tmp_path / "absent.parquet")
    assert len(alone) == (~is_10k).sum()                      # an absent side file is no error
    (tmp_path / "broken.parquet").write_bytes(b"not a parquet file")
    assert len(fr.load_facts(tmp_path / "facts.parquet", predecessor=tmp_path / "broken.parquet")) == len(alone)
    assert np.isnan(fr.revenue_fields(alone, "2026-12-01").get("totalRevenue", np.nan))   # the premise
    joined = fr.load_facts(tmp_path / "facts.parquet", predecessor=tmp_path / "pred.parquet")
    r = fr.revenue_fields(joined, "2026-12-01")
    assert r["totalRevenue"] == pytest.approx(840 + 1000 - 740)
    assert r["totalRevenue_annual"] == 1000 and r["totalRevenue_annual_prior"] == 900
    assert fr.revenue_fields(joined, "2026-12-01") == fr.revenue_fields(full, "2026-12-01")


def test_the_side_file_is_the_one_the_backtest_joins():
    """One predecessor file for both readers, so the run and the backtest cannot disagree about whose
    filings a company has. Read by path, never by importing backtest_v2 (test below)."""
    src = (ROOT / "backtest_v2.py").read_text(encoding="utf-8")
    assert 'PREDECESSOR_FACTS = Path("data") / "sec" / "pit" / "facts_predecessor.parquet"' in src
    assert fr.PREDECESSOR_PATH == ROOT / "data" / "sec" / "pit" / "facts_predecessor.parquet"


def test_reader_imports_no_backtest_code():
    tree = ast.parse((ROOT / "filed_revenue.py").read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not names & {"pit_record", "backtest_v2", "backtest", "backtest_v2_returns", "lookahead", "factor_lab"}


def test_tags_match_the_measurement():
    import pit_record
    assert fr.REVENUE == pit_record.C["revenue"]
    assert fr.NET_INCOME == pit_record.C["net_income"] and fr.OCF == pit_record.C["ocf"]
    assert fr.FORMS == pit_record.FORMS and fr.TOL == pit_record.TOL and fr.YEAR == pit_record.YEAR


@pytest.fixture(scope="module")
def facts():
    f = fr.load_facts()
    if f is None:
        pytest.skip(f"MISSING DATA: {fr.FACTS_PATH} absent")
    return f


SAMPLE = ("CPT", "MTB", "HBAN", "IBKR", "FITB", "NVDA", "AAPL", "COST", "MAR", "MRNA", "JPM", "MO",
          "WMB", "BRK-B", "DXCM", "PLTR")


def test_reader_reproduces_the_measurement_field_by_field(facts):
    """The nine fields and Beneish's two, against pit_record on the same cache and day.
    Measured 2026-12-09 on all 503 stocks: 5,533 comparisons, 0 differ; here a fixed sample."""
    import pit_record
    have = [t for t in SAMPLE if (facts["ticker"] == t).any()]
    if len(have) < len(SAMPLE) // 2:
        pytest.skip(f"MISSING DATA: facts cache covers {len(have)} of {len(SAMPLE)} sample tickers")
    mine = fr.revenue_for(have, AS_OF, facts)
    for t in have:
        ref = pit_record.statement_fields(facts, t, AS_OF)
        for k in fr.FIELDS + tuple(fr.BENEISH):
            a, b = ref.get(k), mine[t].get(k)
            if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
                continue
            assert a == b, (t, k, a, b)


def test_guard_fails_exactly_the_measured_stocks(facts):
    """On the run the measurement used, the production guard fails the stocks it failed."""
    run = ROOT / "runs" / json.loads(GUARD_JSON.read_text(encoding="utf-8"))["run"]
    if not (run / "00_raw_fetch.parquet").exists():
        pytest.skip(f"MISSING DATA: {run.name} pruned")
    expected = set(json.loads(GUARD_JSON.read_text(encoding="utf-8"))["failed_the_guard"])
    assert {"CPT", "MTB", "HBAN"} <= expected               # the test's own premise
    recs = {r["Ticker"]: r for r in pd.read_parquet(run / "00_raw_fetch.parquet").to_dict("records")}
    filed = fr.revenue_for(list(recs), AS_OF, facts)
    got = {t for t, rec in recs.items() if fr.fragment_guard(rec, filed.get(t, {}))}
    assert got == expected
