"""The industry view and each stock's tie to crude oil (``industry_view.py``, 2026-12-13).

Owner, that day: he had bought two stocks the screener ranked highly "however i did not realize
those are very closely alligned with commodities like oil". Measured on the published page, crude
oil's weekly moves explained 49% of one's and 36% of the other's beyond the market's, and nothing
on either stock's page said so.

These tests hold the arithmetic the page's sentences describe - claims ``context.oil_tie``,
``context.oil_price`` and ``context.industry_medians`` - and the line that keeps it context: no
scoring module imports it. The page's printing of the figures is ``tests/test_industry_view_page.py``.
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

import industry_view as iv  # noqa: E402
import market_context as mc  # noqa: E402

WEEKS = pd.date_range("2025-12-12", periods=53, freq="W-FRI")


def _series(seed: int, n: int = 52, scale: float = 0.03) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(0, scale, n), index=WEEKS[1:n + 1])


def _partial_r(stock, market, oil) -> float:
    """An independent route to the same number: the textbook partial-correlation formula."""
    r_so, r_sm, r_om = stock.corr(oil), stock.corr(market), oil.corr(market)
    return (r_so - r_sm * r_om) / np.sqrt((1 - r_sm ** 2) * (1 - r_om ** 2))


# --------------------------------------------------------------------------- the tie
def test_the_tie_is_the_squared_partial_correlation_and_carries_its_sign():
    market, oil, noise = _series(1), _series(2, scale=0.05), _series(3, scale=0.02)
    for k in (0.6, -0.6, 0.0):
        stock = 0.9 * market + k * oil + noise
        got = iv.tie(stock, market, oil)
        want = _partial_r(stock, market, oil)
        assert got["n"] == 52
        assert got["s"] == pytest.approx(np.sign(want) * want ** 2, abs=1e-9)
    with_oil = iv.tie(0.9 * market + 0.6 * oil + noise, market, oil)["s"]
    against = iv.tie(0.9 * market - 0.6 * oil + noise, market, oil)["s"]
    without = iv.tie(0.9 * market + noise, market, oil)["s"]
    assert with_oil > 0.5 and against < -0.5 and abs(without) < 0.1, (with_oil, against, without)


def test_the_markets_move_is_taken_out_of_both():
    """A stock that only follows the market, in a year when oil followed the market too, is not
    tied to oil. Without the market taken out it would look tied."""
    market, noise, own = _series(4), _series(5, scale=0.01), _series(6, scale=0.01)
    oil = 1.5 * market + own
    stock = 1.1 * market + noise
    assert stock.corr(oil) ** 2 > 0.5                       # the raw link is strong
    assert abs(iv.tie(stock, market, oil)["s"]) < iv.TIE_THRESHOLD


def test_a_tie_needs_forty_weeks_in_common_and_three_series_that_move():
    market, oil, stock = _series(7), _series(8), _series(9)
    assert iv.tie(stock.iloc[:39], market, oil) is None
    assert iv.tie(stock.iloc[:40], market, oil)["n"] == 40
    assert iv.tie(stock * 0, market, oil) is None
    assert iv.tie(stock, market, oil * 0) is None
    holes = oil.copy()
    holes.iloc[:15] = np.nan
    assert iv.tie(stock, market, holes) is None             # 37 weeks left


def test_the_threshold_is_the_one_the_module_states_and_about_one_in_a_thousand_by_chance():
    """With 52 unrelated weekly moves a share of 0.20 or more should almost never appear: the
    docstring's reason for the number. Simulated, not assumed."""
    assert iv.TIE_THRESHOLD == 0.20 and iv.MIN_WEEKS == 40
    rng = np.random.default_rng(20261213)
    market = pd.Series(rng.normal(0, 0.02, 52), index=WEEKS[1:])
    oil = pd.Series(rng.normal(0, 0.05, 52), index=WEEKS[1:])
    hits = sum(abs(iv.tie(pd.Series(0.8 * market.values + rng.normal(0, 0.03, 52), index=WEEKS[1:]), market, oil)["s"])
               >= iv.TIE_THRESHOLD for _ in range(4000))
    assert hits <= 16, f"{hits} of 4000 unrelated stocks cleared the threshold"      # 0.4%


# --------------------------------------------------------------------------- the oil series
def _oil(days: int = 400, last: str = "2026-12-08") -> pd.Series:
    idx = pd.bdate_range(end=last, periods=days)
    return pd.Series(np.linspace(60.0, 84.0, days), index=idx)


def test_oil_changes_are_the_latest_price_against_30_91_and_365_days_before():
    s = _oil(600)
    b = iv.oil_block(s)
    last_d = s.index[-1]
    assert b["last"] == round(float(s.iloc[-1]), 2) and b["date"] == "2026-12-08"
    for tag, days in (("c1m", 30), ("c3m", 91), ("c1y", 365)):
        prior = float(s.loc[s.index <= last_d - pd.Timedelta(days=days)].iloc[-1])
        assert b[tag] == round(float(s.iloc[-1]) / prior - 1, 4)
    assert b["d"][-1] == "2026-12-08" and len(b["d"]) == len(b["v"])
    assert pd.Timestamp(b["d"][0]) >= last_d - pd.Timedelta(days=iv.KEEP_DAYS)
    assert b["id"] == "DCOILWTICO" and "FRED" in b["source"]


def test_a_price_at_or_below_zero_is_not_a_price():
    s = _oil(100)
    s.iloc[50] = -37.63                                     # 2020-04-20
    b = iv.oil_block(s)
    assert min(b["v"]) > 0 and len(b["v"]) == 99
    assert iv.oil_block(pd.Series(dtype=float)) == {}


def test_a_week_whose_oil_price_is_stale_is_not_used():
    b = iv.oil_block(_oil(400, last="2026-12-01"))
    weeks = pd.DatetimeIndex(["2026-11-20", "2026-11-27", "2026-12-04", "2026-12-11"])
    got = iv.oil_weekly(b, weeks)
    assert np.isfinite(got.loc["2026-11-27"]) and np.isfinite(got.loc["2026-12-04"])   # 3 days old: used
    assert np.isnan(got.loc["2026-12-11"])                                              # 10 days old
    assert iv.oil_weekly(None, weeks).empty and iv.oil_weekly({"d": [], "v": []}, weeks).empty


def test_the_market_build_carries_crude_oil_and_survives_its_failure(monkeypatch, tmp_path):
    flat = pd.Series(np.linspace(1.0, 5.0, 4000), index=pd.bdate_range(end="2026-12-08", periods=4000))

    def fetch(sid, session=None, today=None):
        return _oil(600) if sid == iv.OIL_ID else flat
    monkeypatch.setattr(mc, "fetch_series", fetch)
    out = mc.build(write=False)
    assert out["oil"]["last"] == 84.0 and out["oil"]["d"] and "DCOILWTICO" not in out["errors"]

    def broken(sid, session=None, today=None):
        if sid == iv.OIL_ID:
            raise RuntimeError("FRED down")
        return flat
    monkeypatch.setattr(mc, "fetch_series", broken)
    out = mc.build(write=False)
    assert "oil" not in out and "DCOILWTICO" in out["errors"] and len(out["series"]) == len(mc.SERIES)


# --------------------------------------------------------------------------- the generator's side
def _universe():
    """Forty-four stocks over 53 weeks: three follow oil, one runs against it, forty the market."""
    rng = np.random.default_rng(11)
    market = rng.normal(0, 0.02, 52)
    oil_ret = rng.normal(0, 0.05, 52)
    dates = [d.strftime("%Y-%m-%d") for d in WEEKS]
    oil_px = 70 * np.exp(np.concatenate([[0], np.cumsum(oil_ret)]))
    oil = {"d": dates, "v": [round(float(v), 4) for v in oil_px], "last": 1.0}
    detail, table = {}, []
    load = {"OILA": 0.6, "OILB": 0.5, "OILC": 0.4, "AIRA": -0.5}
    for i, t in enumerate(["OILA", "OILB", "OILC", "AIRA"] + [f"MKT{j}" for j in range(40)]):
        r = market + load.get(t, 0.0) * oil_ret + rng.normal(0, 0.015, 52)
        px = 50 * np.exp(np.concatenate([[0], np.cumsum(r)]))
        ind = "Oil & Gas E&P" if t.startswith("OIL") else "Airlines" if t == "AIRA" else "Software"
        detail[t] = {"sector": "Energy" if t.startswith("OIL") else "Other", "industry": ind,
                     "ctx": {"wk": {"d": list(dates), "c": [round(float(v), 4) for v in px]},
                             "r1m": round(0.01 * (i - 5), 4), "r3m": round(0.02 * (i - 5), 4)}}
        table.append({"Ticker": t, "Rank": 44 - i})
    return detail, table, {"oil": oil}


def test_attach_writes_what_tie_returns_and_strips_the_daily_history():
    detail, table, market = _universe()
    rets = iv.weekly_returns(detail)
    mkt = rets.median(axis=1)
    oil_w = np.log(pd.Series(market["oil"]["v"], index=pd.to_datetime(market["oil"]["d"]))).diff().reindex(rets.index)
    want = {t: iv.tie(rets[t], mkt, oil_w) for t in rets}
    block = iv.attach(detail, table, market)
    for t, w in want.items():
        assert detail[t]["ctx"]["ot"] == round(w["s"], 3) and detail[t]["ctx"]["on"] == w["n"] == 52
    tied = {t for t in detail if abs(detail[t]["ctx"]["ot"]) >= iv.TIE_THRESHOLD}
    assert {"OILA", "OILB", "OILC", "AIRA"} <= tied and len(tied) <= 5, tied          # 40 unrelated: ~0 by chance
    assert detail["AIRA"]["ctx"]["ot"] < 0 < detail["OILA"]["ctx"]["ot"]
    assert "d" not in market["oil"] and "v" not in market["oil"]
    assert market["oil"]["measured"] == 44 and market["oil"]["tied"] == len(tied)
    assert block["tie_threshold"] == iv.TIE_THRESHOLD and block["min_weeks"] == iv.MIN_WEEKS


def test_industry_figures_are_medians_and_members_are_in_rank_order():
    detail, table, market = _universe()
    block = iv.attach(detail, table, market)
    by = {r["n"]: r for r in block["list"]}
    assert set(by) == {"Oil & Gas E&P", "Airlines", "Software"}
    oil_ind = by["Oil & Gas E&P"]
    assert oil_ind["t"] == ["OILC", "OILB", "OILA"] and oil_ind["sec"] == "Energy"        # ranks 42, 43, 44
    for key in ("r1m", "r3m", "ot"):
        assert oil_ind[key] == round(float(np.median([detail[t]["ctx"][key] for t in oil_ind["t"]])), 4)
    assert block["all"]["n"] == 44
    assert block["all"]["r1m"] == round(float(np.median([detail[t]["ctx"]["r1m"] for t in detail])), 4)
    assert len(by["Software"]["t"]) == 40 and abs(by["Software"]["ot"]) < iv.TIE_THRESHOLD


def test_without_an_oil_series_the_industries_are_still_listed_and_no_tie_is_claimed():
    detail, table, _ = _universe()
    block = iv.attach(detail, table, {"series": {}})
    assert len(block["list"]) == 3 and all("ot" not in r for r in block["list"])
    assert all("ot" not in s["ctx"] for s in detail.values())
    assert iv.attach({}, [], None) is None
    detail["OILA"]["industry"] = None                        # a stock with no industry is in none
    assert "OILA" not in [t for r in iv.attach(detail, table, None)["list"] for t in r["t"]]


# --------------------------------------------------------------------------- context, never score
SCORING = ("factor_engine.py", "portfolio_constructor.py", "improvement_engine.py", "presets.py",
           "stock_summary.py", "backtest.py", "run_fingerprint.py", "scripts/check_run_health.py",
           "scripts/write_signals.py")


def test_no_scoring_module_imports_the_industry_view_or_reads_a_tie():
    for name in SCORING:
        src = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(import|from)\s+industry_view\b", src, re.M), name
        assert '"ot"' not in src and "'ot'" not in src, name
    run = (ROOT / "run_screener.py").read_text(encoding="utf-8")
    assert "industry_view" not in run, "the run reaches it only through market_context.build()"
    gen = (ROOT / "generate_dashboard.py").read_text(encoding="utf-8")
    assert '"industries"' in re.search(r"^CONTEXT_KEYS = \((.*)\)$", gen, re.M).group(1), \
        "the industries block ships in the context file, after first paint"


def test_the_bot_and_the_score_cannot_see_the_tie_in_the_published_payload():
    """Where the committed payload already carries ties, none is in a scored field."""
    import json
    path = ROOT / "dashboard_data.js"
    if not path.exists():
        pytest.skip("MISSING DATA: dashboard_data.js")
    text = path.read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"):text.rindex("}") + 1])
    assert "industries" not in data, "the industries block belongs in dashboard_context.js"
    for t, s in list(data["stock_detail"].items())[:50]:
        for field in ("raw", "pct", "contrib"):
            assert "ot" not in (s.get(field) or {}), (t, field)
