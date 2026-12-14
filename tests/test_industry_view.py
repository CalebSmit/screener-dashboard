"""The industry view and each stock's ties to commodities and industries (``industry_view.py``).

Owner, 2026-12-13: he had bought two stocks the screener ranked highly "however i did not realize
those are very closely alligned with commodities like oil". Measured on the published page, crude
oil's weekly moves explained 49% of one's and 36% of the other's beyond the market's, and nothing
on either stock's page said so. The same night: "add gold and copper too. if there are any stocks
in there that have significant ties to any commodity or industry, those should be added and
connected to the stock".

These tests hold the arithmetic the page's sentences describe - claims ``context.commodity_tie``,
``context.commodity_price``, ``context.industry_tie`` and ``context.industry_medians`` - and the
line that keeps it context: no scoring module imports it. The page's printing of the figures is
``tests/test_industry_view_page.py``.
"""

from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import industry_view as iv  # noqa: E402
import market_context as mc  # noqa: E402

WEEKS = pd.date_range("2025-12-12", periods=53, freq="W-FRI")
OIL, GOLD, COPPER = iv.COMMODITIES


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


def test_the_thresholds_are_the_ones_the_module_states_and_rare_by_chance():
    """With 52 unrelated weekly moves a share of 0.20 or more should almost never appear, and
    0.30 rarer still: the docstring's reason for the numbers. Simulated, not assumed."""
    assert iv.TIE_THRESHOLD == 0.20 and iv.IND_THRESHOLD == 0.30 and iv.MIN_WEEKS == 40 and iv.MIN_OTHERS == 3
    rng = np.random.default_rng(20261213)
    market = pd.Series(rng.normal(0, 0.02, 52), index=WEEKS[1:])
    oil = pd.Series(rng.normal(0, 0.05, 52), index=WEEKS[1:])
    rets = pd.DataFrame(0.8 * market.values[:, None] + rng.normal(0, 0.03, (52, 4000)), index=WEEKS[1:])
    s = pd.Series({t: g["s"] for t, g in iv.ties_to(oil, rets, market).items()}).abs()
    assert len(s) == 4000
    assert (s >= iv.TIE_THRESHOLD).sum() <= 16, "0.4% of unrelated stocks"
    assert (s >= iv.IND_THRESHOLD).sum() <= 2


def test_the_matrix_pass_gives_the_numbers_tie_gives_a_column_at_a_time():
    rng = np.random.default_rng(5)
    market, x = _series(10), _series(11, scale=0.05)
    rets = pd.DataFrame({f"S{i}": 0.9 * market + (i - 6) * 0.08 * x + rng.normal(0, 0.02, 52) for i in range(12)})
    rets.iloc[3:9, 2] = np.nan                               # a gap: the slow path
    rets.iloc[:20, 5] = np.nan                               # too few weeks: no tie
    rets["FLAT"] = 0.0                                       # did not move: no tie
    x.iloc[50] = np.nan                                      # a week the other series lacks
    got = iv.ties_to(x, rets, market)
    for t in rets:
        want = iv.tie(rets[t], market, x)
        if want is None:
            assert t not in got, t
        else:
            assert got[t]["n"] == want["n"] and got[t]["s"] == pytest.approx(want["s"], abs=1e-9), t
    assert "S5" not in got and "FLAT" not in got and got["S2"]["n"] == 45 and got["S0"]["n"] == 51


# --------------------------------------------------------------------------- the price series
def _px(days: int = 400, last: str = "2026-12-08", lo: float = 60.0, hi: float = 84.0) -> pd.Series:
    idx = pd.bdate_range(end=last, periods=days)
    return pd.Series(np.linspace(lo, hi, days), index=idx)


def test_price_changes_are_the_latest_price_against_30_91_and_365_days_before():
    s = _px(600)
    b = iv.oil_block(s)
    last_d = s.index[-1]
    assert b["last"] == round(float(s.iloc[-1]), 2) and b["date"] == "2026-12-08"
    for tag, days in (("c1m", 30), ("c3m", 91), ("c1y", 365)):
        prior = float(s.loc[s.index <= last_d - pd.Timedelta(days=days)].iloc[-1])
        assert b[tag] == round(float(s.iloc[-1]) / prior - 1, 4)
    assert b["d"][-1] == "2026-12-08" and len(b["d"]) == len(b["v"])
    assert pd.Timestamp(b["d"][0]) >= last_d - pd.Timedelta(days=iv.KEEP_DAYS)
    assert b["k"] == "oil" and b["id"] == "DCOILWTICO" and "FRED" in b["source"] and b["unit"] == "a barrel"
    g = iv.commodity_block(GOLD, _px(600, lo=3000, hi=3700))
    assert g["k"] == "gold" and g["label"] == "Gold" and g["unit"] == "an ounce" and "GC=F" in g["source"] and "id" not in g
    assert iv.commodity_block(COPPER, _px(600, lo=4, hi=5.4))["unit"] == "a pound"


def test_a_price_at_or_below_zero_is_not_a_price():
    s = _px(100)
    s.iloc[50] = -37.63                                     # 2020-04-20
    b = iv.oil_block(s)
    assert min(b["v"]) > 0 and len(b["v"]) == 99
    assert iv.oil_block(pd.Series(dtype=float)) == {}


def test_a_futures_bar_from_a_session_still_trading_is_not_a_close():
    """Yahoo dates the Sunday-evening session, and serves today's bar while it trades. Neither is
    a close, so neither is the price the page prints or a week's move is measured from."""
    s = _px(300, last="2026-12-11", lo=3000, hi=3700)       # Friday
    s.loc[pd.Timestamp("2026-12-13")] = 3729.1              # Sunday evening
    s.loc[pd.Timestamp("2026-12-14")] = 3650.0              # Monday, 02:00: still trading
    b = iv.commodity_block(GOLD, s, today=date(2026, 12, 14))
    assert b["date"] == "2026-12-11" and b["last"] == 3700.0 and b["d"][-1] == "2026-12-11"
    assert iv.commodity_block(GOLD, s, today=date(2026, 12, 15))["date"] == "2026-12-14"
    assert iv.commodity_block(OIL, s, today=date(2026, 12, 14))["date"] == "2026-12-14", "FRED publishes closes only"


def test_a_week_whose_price_is_stale_is_not_used():
    b = iv.oil_block(_px(400, last="2026-12-01"))
    weeks = pd.DatetimeIndex(["2026-11-20", "2026-11-27", "2026-12-04", "2026-12-11"])
    got = iv.weekly_moves(b, weeks)
    assert np.isfinite(got.loc["2026-11-27"]) and np.isfinite(got.loc["2026-12-04"])   # 3 days old: used
    assert np.isnan(got.loc["2026-12-11"])                                              # 10 days old
    assert iv.weekly_moves(None, weeks).empty and iv.weekly_moves({"d": [], "v": []}, weeks).empty
    assert iv.oil_weekly is iv.weekly_moves


def test_the_market_build_carries_each_commodity_and_survives_any_ones_failure(monkeypatch):
    flat = pd.Series(np.linspace(1.0, 5.0, 4000), index=pd.bdate_range(end="2026-12-08", periods=4000))
    monkeypatch.setattr(mc, "fetch_series", lambda sid, session=None, today=None: _px(600) if sid == iv.OIL_ID else flat)
    monkeypatch.setattr(mc, "fetch_futures", lambda sym, today=None: _px(600, lo=3000, hi=3700) if sym == "GC=F" else _px(600, lo=4, hi=5.4))
    out = mc.build(today=date(2026, 12, 14), write=False)
    assert list(out["commodities"]) == ["oil", "gold", "copper"] and "oil" not in out
    assert out["commodities"]["oil"]["last"] == 84.0 and out["commodities"]["gold"]["last"] == 3700.0
    assert out["commodities"]["copper"]["d"] and not set(out["errors"]) & {"DCOILWTICO", "GC=F", "HG=F"}

    def no_oil(sid, session=None, today=None):
        if sid == iv.OIL_ID:
            raise RuntimeError("FRED down")
        return flat

    def no_copper(sym, today=None):
        if sym == "HG=F":
            raise RuntimeError("Yahoo down")
        return _px(600, lo=3000, hi=3700)
    monkeypatch.setattr(mc, "fetch_series", no_oil)
    monkeypatch.setattr(mc, "fetch_futures", no_copper)
    out = mc.build(today=date(2026, 12, 14), write=False)
    assert list(out["commodities"]) == ["gold"] and {"DCOILWTICO", "HG=F"} <= set(out["errors"])
    assert len(out["series"]) == len(mc.SERIES)


def test_the_futures_fetch_caches_and_serves_a_stale_cache_rather_than_failing(monkeypatch, tmp_path):
    monkeypatch.setattr(mc, "DATA_DIR", tmp_path)
    closes = _px(300, last="2026-12-11", lo=4, hi=5.4)
    closes.index = closes.index.tz_localize("America/New_York")
    calls = []

    def download(sym):
        calls.append(sym)
        return closes
    got = mc.fetch_futures("HG=F", download=download)
    assert (tmp_path / "HG_F.csv").exists() and len(got) == 300 and got.index.tz is None
    assert got.iloc[-1] == pytest.approx(5.4) and str(got.index[-1].date()) == "2026-12-11"
    assert len(mc.fetch_futures("HG=F", download=download)) == 300 and calls == ["HG=F"], "fresh: not asked for again"

    def broken(sym):
        raise RuntimeError("Yahoo down")
    monkeypatch.setattr(mc, "MAX_AGE_HOURS", 0)
    assert len(mc.fetch_futures("HG=F", download=broken)) == 300, "a stale cache is served"
    with pytest.raises(RuntimeError):
        mc.fetch_futures("GC=F", download=broken)
    with pytest.raises(RuntimeError):
        mc.fetch_futures("GC=F", download=lambda sym: closes.iloc[:10])      # ten closes is not a series


# --------------------------------------------------------------------------- the generator's side
LOADS = {"OILA": ("oil", 0.6), "OILB": ("oil", 0.5), "OILC": ("oil", 0.4), "OILD": ("oil", 0.45),
         "AIRA": ("oil", -0.5), "GOLDA": ("gold", 0.9), "MIXA": ("both", 0.5)}
INDUSTRY = {"OIL": "Oil Producers", "AIR": "Airlines", "GOL": "Gold", "MIX": "Mining", "DRL": "Drillers",
            "ODD": "Farm Products", "MKT": "Software"}


def _universe():
    """Fifty-two stocks over 53 weeks. Four follow oil, one runs against it, one follows gold, one
    both; four "Drillers" share a move of their own, and ODD, alone in another industry, shares
    it too; forty follow the market only."""
    rng = np.random.default_rng(11)
    market = rng.normal(0, 0.02, 52)
    moves = {"oil": rng.normal(0, 0.05, 52), "gold": rng.normal(0, 0.03, 52)}
    drill = rng.normal(0, 0.03, 52)
    dates = [d.strftime("%Y-%m-%d") for d in WEEKS]

    def block(spec, ret, start):
        px = start * np.exp(np.concatenate([[0], np.cumsum(ret)]))
        return iv.commodity_block(spec, pd.Series(px, index=WEEKS))
    blocks = {"oil": block(OIL, moves["oil"], 70), "gold": block(GOLD, moves["gold"], 3000)}
    names = list(LOADS) + ["DRLA", "DRLB", "DRLC", "DRLD", "ODD"] + [f"MKT{j}" for j in range(40)]
    detail, table = {}, []
    for i, t in enumerate(names):
        r = market + rng.normal(0, 0.015, 52)
        what, k = LOADS.get(t, (None, 0.0))
        if what == "both":
            r = r + k * moves["oil"] + 0.9 * moves["gold"]
        elif what:
            r = r + k * moves[what]
        if t.startswith("DRL") or t == "ODD":
            r = r + drill
        px = 50 * np.exp(np.concatenate([[0], np.cumsum(r)]))
        detail[t] = {"sector": "Energy" if t[:3] in ("OIL", "DRL") else "Other", "industry": INDUSTRY[t[:3]],
                     "ctx": {"wk": {"d": list(dates), "c": [round(float(v), 4) for v in px]},
                             "r1m": round(0.01 * (i - 5), 4), "r3m": round(0.02 * (i - 5), 4)}}
        table.append({"Ticker": t, "Rank": len(names) - i})
    return detail, table, {"commodities": blocks}


def test_attach_writes_what_the_tie_returns_for_each_commodity_at_the_threshold_only():
    detail, table, market = _universe()
    rets = iv.weekly_returns(detail)
    mkt = rets.median(axis=1)
    want = {}
    for k, b in market["commodities"].items():
        w = iv.weekly_moves(b, pd.DatetimeIndex(WEEKS)).reindex(rets.index)
        want[k] = {t: iv.tie(rets[t], mkt, w) for t in rets}
    block = iv.attach(detail, table, market)
    for t in detail:
        expect = sorted(([k, round(want[k][t]["s"], 3), 52] for k in ("oil", "gold")
                         if abs(round(want[k][t]["s"], 3)) >= iv.TIE_THRESHOLD), key=lambda x: -abs(x[1]))
        assert detail[t]["ctx"].get("tie", []) == expect, t
        assert "ot" not in detail[t]["ctx"] and "on" not in detail[t]["ctx"]
    tie = lambda t: {x[0]: x[1] for x in detail[t]["ctx"].get("tie", [])}          # noqa: E731
    assert all(tie(t).get("oil", 0) > 0 for t in ("OILA", "OILB", "OILC", "OILD")) and tie("AIRA")["oil"] < 0
    assert tie("GOLDA")["gold"] > 0.4 and "oil" not in tie("GOLDA")
    assert set(tie("MIXA")) == {"oil", "gold"} and abs(detail["MIXA"]["ctx"]["tie"][0][1]) >= abs(detail["MIXA"]["ctx"]["tie"][1][1])
    tied = [t for t in detail if detail[t]["ctx"].get("tie")]
    assert len(tied) <= 10, tied                             # 7 built in; 45 unrelated: ~0 by chance
    # the market block: summaries in the page's order, no daily history, counts that add up
    assert [m["k"] for m in market["commodities"]] == ["oil", "gold"]
    for m in market["commodities"]:
        assert "d" not in m and "v" not in m and m["measured"] == 52
        assert m["tied"] == sum(1 for t in detail if m["k"] in tie(t))
    assert block["measured"] == 52 and block["tied"] == len(tied)
    assert (block["tie_threshold"], block["ind_threshold"], block["min_weeks"], block["min_others"]) == (0.2, 0.3, 40, 3)


def test_a_stocks_own_industry_tie_leaves_the_stock_out_and_needs_three_others():
    detail, table, market = _universe()
    rets = iv.weekly_returns(detail)
    mkt = rets.median(axis=1)
    _, groups = iv._groups(detail, table)
    got = iv.industry_ties(rets, mkt, groups)
    others = [t for t in groups["Drillers"] if t != "DRLA"]
    want = iv.tie(rets["DRLA"], mkt, rets[others].median(axis=1))
    assert got["DRLA"]["own"] == want and want["s"] > 0.3
    with_self = iv.tie(rets["DRLA"], mkt, rets[groups["Drillers"]].median(axis=1))
    assert with_self["s"] > want["s"], "a median that includes the stock flatters it"
    for alone in ("AIRA", "GOLDA", "MIXA", "ODD"):           # one-stock industries
        assert got[alone]["own"] is None
    trio = groups["Drillers"][:3]                            # three members: two others each
    assert all(v["own"] is None for v in iv.industry_ties(rets[trio], mkt, {"Trio": trio}).values())


def test_another_industry_is_named_only_when_it_explains_more_and_reaches_the_higher_bar():
    detail, table, market = _universe()
    rets = iv.weekly_returns(detail)
    mkt = rets.median(axis=1)
    _, groups = iv._groups(detail, table)
    raw = iv.industry_ties(rets, mkt, groups)
    name, best = raw["ODD"]["other"]
    assert name == "Drillers"
    assert best["s"] == pytest.approx(iv.tie(rets["ODD"], mkt, rets[groups["Drillers"]].median(axis=1))["s"], abs=1e-9)
    assert raw["DRLA"]["other"] is None or raw["DRLA"]["other"][0] != "Drillers", "never its own industry"
    assert all(v["other"] is None or v["other"][0] not in ("Airlines", "Gold", "Mining", "Farm Products")
               for v in raw.values()), "an industry of fewer than three stocks has no median to move with"
    iv.attach(detail, table, market)
    ctx = lambda t: detail[t]["ctx"]                          # noqa: E731
    assert ctx("ODD")["ix"] == ["Drillers", round(best["s"], 3), 52] and best["s"] >= iv.IND_THRESHOLD and "io" not in ctx("ODD")
    assert ctx("DRLA")["io"] == [round(raw["DRLA"]["own"]["s"], 3), 52] and "ix" not in ctx("DRLA")
    for t in detail:
        ix, io = ctx(t).get("ix"), ctx(t).get("io")
        if ix:
            assert ix[1] >= iv.IND_THRESHOLD and (io is None or ix[1] > io[0]), t
    assert sum(1 for t in detail if t.startswith("MKT") and ctx(t).get("io")) == 40
    assert sum(1 for t in detail if t.startswith("MKT") and ctx(t).get("ix")) <= 1, "0.30 is rare by chance"


def test_industry_figures_are_medians_and_members_are_in_rank_order():
    detail, table, market = _universe()
    rets = iv.weekly_returns(detail)
    mkt = rets.median(axis=1)
    oil_w = iv.weekly_moves(market["commodities"]["oil"], pd.DatetimeIndex(WEEKS)).reindex(rets.index)
    block = iv.attach(detail, table, market)
    by = {r["n"]: r for r in block["list"]}
    assert set(by) == set(INDUSTRY.values())
    oil_ind = by["Oil Producers"]
    assert oil_ind["t"] == ["OILD", "OILC", "OILB", "OILA"] and oil_ind["sec"] == "Energy"       # ranks 49..52
    for key in ("r1m", "r3m"):
        assert oil_ind[key] == round(float(np.median([detail[t]["ctx"][key] for t in oil_ind["t"]])), 4)
    # an industry is marked when at least half its stocks are tied one way: a count, from their marks
    n_with = sum(1 for t in oil_ind["t"] if round(iv.tie(rets[t], mkt, oil_w)["s"], 3) >= iv.TIE_THRESHOLD)
    assert oil_ind["tie"] == [["oil", 1, n_with]] and n_with == 4
    assert by["Airlines"]["tie"] == [["oil", -1, 1]] and by["Gold"]["tie"] == [["gold", 1, 1]]
    assert sorted(x[:2] for x in by["Mining"]["tie"]) == [["gold", 1], ["oil", 1]]
    assert "tie" not in by["Drillers"], "no stock tied, no mark"
    n_soft = sum(1 for t in by["Software"]["t"] if detail[t]["ctx"].get("tie"))
    assert n_soft < 20 and "tie" not in by["Software"], "fewer than half is not a mark"
    detail2, table2, market2 = _universe()
    for t in ("OILC", "OILD"):
        detail2[t]["industry"] = "Software"                  # 2 tied of 42: still no mark
    for t in ("OILB",):
        detail2[t]["industry"] = "Airlines"                  # one with, one against, of two: both marks
    by2 = {r["n"]: r for r in iv.attach(detail2, table2, market2)["list"]}
    assert "tie" not in by2["Software"] and sorted(by2["Airlines"]["tie"]) == [["oil", -1, 1], ["oil", 1, 1]]
    assert block["all"]["n"] == 52
    assert block["all"]["r1m"] == round(float(np.median([detail[t]["ctx"]["r1m"] for t in detail])), 4)


def test_without_a_price_series_the_industries_and_their_ties_are_still_there_and_no_commodity_is_claimed():
    detail, table, _ = _universe()
    market = {"series": {}}
    block = iv.attach(detail, table, market)
    assert len(block["list"]) == len(INDUSTRY) and all("tie" not in r for r in block["list"])
    assert all("tie" not in s["ctx"] for s in detail.values()) and "commodities" not in market
    assert block["tied"] == 0 and block["measured"] == 0
    assert detail["ODD"]["ctx"]["ix"][0] == "Drillers", "the industry ties need no commodity"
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
        assert not re.search(r"""\[["'](tie|io|ix)["']\]|\.get\(["'](tie|io|ix)["']""", src), name
    run = (ROOT / "run_screener.py").read_text(encoding="utf-8")
    assert "industry_view" not in run, "the run reaches it only through market_context.build()"
    gen = (ROOT / "generate_dashboard.py").read_text(encoding="utf-8")
    assert '"industries"' in re.search(r"^CONTEXT_KEYS = \((.*)\)$", gen, re.M).group(1), \
        "the industries block ships in the context file, after first paint"


def test_the_bot_and_the_score_cannot_see_a_tie_in_the_published_payload():
    """Whatever the committed payload carries, no tie is in a scored field or the first-paint file."""
    import json
    path = ROOT / "dashboard_data.js"
    if not path.exists():
        pytest.skip("MISSING DATA: dashboard_data.js")
    text = path.read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"):text.rindex("}") + 1])
    assert "industries" not in data, "the industries block belongs in dashboard_context.js"
    for t, s in data["stock_detail"].items():
        for field in ("raw", "pct", "contrib"):
            assert not {"tie", "io", "ix"} & set(s.get(field) or {}), (t, field)
