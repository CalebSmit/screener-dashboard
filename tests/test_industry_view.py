"""The industry view and each stock's ties to commodities and industries (``industry_view.py``).

Owner, 2026-12-13: he had bought two stocks the screener ranked highly "however i did not realize
those are very closely alligned with commodities like oil". Measured on the published page, crude
oil's weekly moves explained 49% of one's and 36% of the other's beyond the market's, and nothing
on either stock's page said so. The same night: "add gold and copper too. if there are any stocks
in there that have significant ties to any commodity or industry, those should be added and
connected to the stock". And then: "make sure they are accurate ... you should do research online
and like pin each one" - so a link is stated from ``industry_links.json``, researched and sourced,
and the statistic is shown beside it; a tie no source explains is never printed.

These tests hold the arithmetic the page's sentences describe - claims ``context.commodity_tie``,
``context.commodity_price``, ``context.industry_tie``, ``context.industry_medians`` and
``context.researched_links`` - and the
line that keeps it context: no scoring module imports it. The page's printing of the figures is
``tests/test_industry_view_page.py``.
"""

from __future__ import annotations

import json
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
OIL, GAS, GOLD, COPPER = iv.COMMODITIES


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
    assert list(out["commodities"]) == ["oil", "gas", "gold", "copper"] and "oil" not in out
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
    assert list(out["commodities"]) == ["gas", "gold"] and {"DCOILWTICO", "HG=F"} <= set(out["errors"])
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


# --------------------------------------------------------------------------- the researched links
def _link(driver, key, role, why="Its revenue is the price of what it produces.", source="https://example.org/a", name="Agency"):
    return {"driver": driver, "key": key, "role": role, "why": why, "source": source, "source_name": name}


def test_a_link_needs_a_source_a_sentence_and_a_known_role_or_it_is_dropped(tmp_path):
    f = tmp_path / "links.json"
    f.write_text(json.dumps({"researched": "2026-12-13", "industries": {
        "Drillers": {"links": [_link("crude oil", "oil", "sells"), _link("lithium", "lithium", "sells"),
                               _link("gold", "gold", "likes"), _link("copper", "copper", "buys", source="a blog"),
                               _link("natural gas", "gas", "buys", why="")]},
        "Software": {"links": []}},
        "stocks": {"ODD": {"links": [_link("jet fuel", "oil", "buys")]}, "NONE": {"links": []}}}), encoding="utf-8")
    got = iv.load_links(f)
    assert got["researched"] == "2026-12-13"
    assert got["industries"]["Drillers"] == [
        {"d": "crude oil", "k": "oil", "r": "sells", "w": "Its revenue is the price of what it produces.",
         "s": "https://example.org/a", "sn": "Agency"},
        {"d": "lithium", "k": None, "r": "sells", "w": "Its revenue is the price of what it produces.",
         "s": "https://example.org/a", "sn": "Agency"}], "no price series for lithium: stated, not measured"
    assert got["industries"]["Software"] == [], "researched and none found is kept: it is a finding"
    assert got["stocks"] == {"ODD": [{"d": "jet fuel", "k": "oil", "r": "buys", "w": "Its revenue is the price of what it produces.",
                                      "s": "https://example.org/a", "sn": "Agency"}],
                             "NONE": []}, "a company set apart with no links: its industry's do not describe it"
    assert iv.load_links(tmp_path / "absent.json") == {"industries": {}, "stocks": {}, "researched": None}
    f.write_text("{not json", encoding="utf-8")
    assert iv.load_links(f)["industries"] == {}, "an unreadable file is no links, never a failed build"


def test_the_committed_links_are_complete_sourced_and_free_of_advice_language():
    import stock_summary
    raw = json.loads(iv.LINKS_PATH.read_text(encoding="utf-8"))
    got = iv.load_links()
    assert got["researched"] and len(got["industries"]) >= 100
    n = 0
    for field in ("industries", "stocks"):
        for name, v in raw[field].items():
            kept = got[field].get(name, [])
            assert len(kept) == len(v["links"]) <= 3, (name, "a link the loader drops should not be in the file")
            for x in kept:
                n += 1
                assert x["s"].startswith("https://") and x["sn"] != "source" and x["r"] in iv.ROLES, (name, x)
                assert 3 <= len(x["w"].split()) <= 20 and x["w"].endswith("."), (name, x["w"])
                assert not stock_summary.advice_terms_in(x["w"] + " " + x["d"]), (name, x["w"])
    assert n >= 20
    keys = {c["k"] for c in iv.COMMODITIES}
    used = {x["k"] for links in list(got["industries"].values()) + list(got["stocks"].values()) for x in links if x["k"]}
    assert used <= keys and "oil" in used


def test_every_company_set_apart_with_no_link_had_its_own_filing_read():
    """The page says "No commodity link was found in its own filing" for a company set apart with an
    empty list (2026-12-21). That is a finding only if the filing was read: each such company needs a
    `checked` reading saying what its filing does name, with the page's address. (Until 2026-12-21 the
    page stated nothing for these, because three - CHRW, EL, WAB - had not been read.)"""
    raw = json.loads(iv.LINKS_PATH.read_text(encoding="utf-8"))
    empty = [t for t, v in raw["stocks"].items() if not v["links"]]
    assert empty, "no company set apart with an empty list - the premise of the page's line is gone"
    unread = [t for t in empty if "https://" not in str(raw["checked"].get(t) or "")]
    assert not unread, f"set apart with no link and no `checked` reading of its own filing: {unread}"


# --------------------------------------------------------------------------- the generator's side
LOADS = {"OILA": ("oil", 0.6), "OILB": ("oil", 0.5), "OILC": ("oil", 0.4), "OILD": ("oil", 0.45),
         "AIRA": ("oil", -0.5), "GOLDA": ("gold", 0.9), "MIXA": ("both", 0.5)}
INDUSTRY = {"OIL": "Oil Producers", "AIR": "Airlines", "GOL": "Gold", "MIX": "Mining", "DRL": "Drillers",
            "ODD": "Farm Products", "MKT": "Software"}


def _links() -> dict:
    """What research pinned in this made-up world. Mining is pinned to gold and lithium only, so the
    oil its one stock also follows is a price pattern nothing explains; Drillers are pinned to oil
    though their prices do not follow it; Software was researched and has none; one Software
    company is pinned apart from its industry; Farm Products was never researched."""
    f = lambda d, k, r: {"d": d, "k": k, "r": r, "w": "Because.", "s": "https://example.org", "sn": "Agency"}   # noqa: E731
    return {"researched": "2026-12-13",
            "industries": {"Oil Producers": [f("crude oil", "oil", "sells"), f("natural gas", "gas", "sells")],
                           "Airlines": [f("jet fuel", "oil", "buys"), f("crude oil", "oil", "buys")],
                           "Gold": [f("gold", "gold", "sells")],
                           "Mining": [f("lithium", None, "sells"), f("gold", "gold", "sells")],
                           "Drillers": [f("crude oil", "oil", "tied")], "Software": []},
            "stocks": {"MKT7": [f("gold", "gold", "buys")], "GONE": [f("gold", "gold", "buys")], "OILD": []}}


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


def test_a_tie_is_written_only_for_a_commodity_research_pins_and_at_any_size():
    detail, table, market = _universe()
    rets = iv.weekly_returns(detail)
    mkt = rets.median(axis=1)
    want = {}
    for k, b in market["commodities"].items():
        w = iv.weekly_moves(b, pd.DatetimeIndex(WEEKS)).reindex(rets.index)
        want[k] = {t: round(iv.tie(rets[t], mkt, w)["s"], 3) for t in rets}
    block = iv.attach(detail, table, market, _links())
    tie = lambda t: detail[t]["ctx"].get("tie")                           # noqa: E731
    # pinned and measured: the share as measured, one entry a commodity, in the links' order
    for t in ("OILA", "OILB", "OILC"):
        assert tie(t) == [["oil", want["oil"][t], 52]] and want["oil"][t] >= iv.TIE_THRESHOLD, "gas has no series here"
    # set apart from its industry with no link of its own: nothing is stated, whatever its price did
    assert tie("OILD") is None and want["oil"]["OILD"] >= iv.TIE_THRESHOLD
    assert tie("AIRA") == [["oil", want["oil"]["AIRA"], 52]] and want["oil"]["AIRA"] <= -iv.TIE_THRESHOLD, "two links, one key"
    assert tie("GOLDA") == [["gold", want["gold"]["GOLDA"], 52]]
    # pinned to gold only: the oil it also follows is a price pattern no source explains
    assert tie("MIXA") == [["gold", want["gold"]["MIXA"], 52]] and want["oil"]["MIXA"] >= iv.TIE_THRESHOLD
    # pinned, and the price has not followed it: still written, so the page can say so
    assert tie("DRLA") == [["oil", want["oil"]["DRLA"], 52]] and abs(want["oil"]["DRLA"]) < iv.TIE_THRESHOLD
    # a company pinned apart from its industry; its industry, researched, has none
    assert tie("MKT7") == [["gold", want["gold"]["MKT7"], 52]] and tie("MKT3") is None and tie("ODD") is None
    unexplained = sum(1 for k in want for t, v in want[k].items()
                      if abs(v) >= iv.TIE_THRESHOLD and (tie(t) is None or k not in [x[0] for x in tie(t)]))
    assert block["price_only"] == unexplained >= 1
    assert all("ot" not in s["ctx"] and "on" not in s["ctx"] for s in detail.values())
    # the market block: summaries in the page's order, no daily history; "tied" counts researched links
    assert [m["k"] for m in market["commodities"]] == ["oil", "gold"]
    by = {m["k"]: m for m in market["commodities"]}
    assert all("d" not in m and "v" not in m and m["measured"] == 52 for m in by.values())
    assert by["oil"]["tied"] == 3 + 1 + 4 and by["gold"]["tied"] == 1 + 1 + 1
    assert block["measured"] == 52 and block["tied"] == 3 + 1 + 1 + 1 + 4 + 1 and block["researched"] == "2026-12-13"
    assert block["stocks"] == {"MKT7": _links()["stocks"]["MKT7"], "OILD": []}, "only companies in this run"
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
    iv.attach(detail, table, market, _links())
    ctx = lambda t: detail[t]["ctx"]                          # noqa: E731
    assert ctx("ODD")["ix"] == ["Drillers", round(best["s"], 3), 52] and best["s"] >= iv.IND_THRESHOLD and "io" not in ctx("ODD")
    assert ctx("DRLA")["io"] == [round(raw["DRLA"]["own"]["s"], 3), 52] and "ix" not in ctx("DRLA")
    for t in detail:
        ix, io = ctx(t).get("ix"), ctx(t).get("io")
        if ix:
            assert ix[1] >= iv.IND_THRESHOLD and (io is None or ix[1] > io[0]), t
    assert sum(1 for t in detail if t.startswith("MKT") and ctx(t).get("io")) == 40
    assert sum(1 for t in detail if t.startswith("MKT") and ctx(t).get("ix")) <= 1, "0.30 is rare by chance"


def test_industry_figures_are_medians_members_are_in_rank_order_and_links_are_the_researched_ones():
    detail, table, market = _universe()
    links = _links()
    block = iv.attach(detail, table, market, links)
    by = {r["n"]: r for r in block["list"]}
    assert set(by) == set(INDUSTRY.values())
    oil_ind = by["Oil Producers"]
    assert oil_ind["t"] == ["OILD", "OILC", "OILB", "OILA"] and oil_ind["sec"] == "Energy"       # ranks 49..52
    for key in ("r1m", "r3m"):
        assert oil_ind[key] == round(float(np.median([detail[t]["ctx"][key] for t in oil_ind["t"]])), 4)
    assert block["all"]["n"] == 52
    assert block["all"]["r1m"] == round(float(np.median([detail[t]["ctx"]["r1m"] for t in detail])), 4)
    for name in INDUSTRY.values():
        if name in links["industries"]:
            assert by[name]["lk"] == links["industries"][name], name
    assert by["Software"]["lk"] == [], "researched, none found: a finding the page may state"
    assert "lk" not in by["Farm Products"], "never researched: the page says nothing rather than 'none found'"
    assert all("tie" not in r for r in block["list"]), "an industry's mark is its researched link, not a count of prices"


def test_a_company_set_apart_with_no_link_is_published_as_read_only_when_its_filing_was():
    """`read` (2026-12-21) is what lets the page say "No commodity link was found in its own filing":
    only a company set apart with an empty list whose own filing was read - never one with links, and
    never one not read (the page states nothing for that, as it did for every empty list before)."""
    detail, table, market = _universe()
    links = _links()
    assert "read" not in iv.attach(detail, table, market, links)
    detail, table, market = _universe()
    links = dict(_links(), read=["OILD", "MKT7", "OILA"])      # empty + read; has links; not set apart
    assert iv.attach(detail, table, market, links)["read"] == ["OILD"]
    got = iv.load_links()
    raw = json.loads(iv.LINKS_PATH.read_text(encoding="utf-8"))
    assert got["read"] and set(got["read"]) <= set(raw["checked"])
    assert all("https://" in raw["checked"][t] for t in got["read"])


def test_without_a_price_series_or_any_research_the_industries_and_their_ties_are_still_there():
    detail, table, _ = _universe()
    market = {"series": {}}
    block = iv.attach(detail, table, market, _links())
    assert len(block["list"]) == len(INDUSTRY) and "commodities" not in market
    assert all("tie" not in s["ctx"] for s in detail.values()), "a link with no price series is stated, not measured"
    assert block["tied"] == 11 and block["measured"] == 0 and block["price_only"] == 0
    assert detail["ODD"]["ctx"]["ix"][0] == "Drillers", "the industry ties need no commodity"
    detail, table, market = _universe()
    block = iv.attach(detail, table, market, {"industries": {}, "stocks": {}, "researched": None})
    assert block["tied"] == 0 and "stocks" not in block and "researched" not in block
    assert all("tie" not in s["ctx"] for s in detail.values()) and all("lk" not in r for r in block["list"])
    assert [m["tied"] for m in market["commodities"]] == [0, 0], "no research, no link: a price pattern alone names nothing"
    assert iv.attach({}, [], None, _links()) is None
    detail["OILA"]["industry"] = None                        # a stock with no industry is in none
    assert "OILA" not in [t for r in iv.attach(detail, table, None, _links())["list"] for t in r["t"]]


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
    assert "industry_view" not in run, \
        "the run reaches it only through context modules (market_context.build, context_signals.write_context_log)"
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


# ---------------------------------------------------------------------------
# the record (plan/industry-view.md item 2, 2026-12-26): every tie, every run, in data/context_log/
# ---------------------------------------------------------------------------

def test_the_record_carries_the_pages_own_numbers_unrounded_for_every_stock():
    """``record`` is what ``attach`` measures - so a later reader of the log can rebuild every note
    the page printed that day - but for every stock and at full precision, so stability can be
    read at any threshold, not only the page's."""
    import copy
    detail, table, market = _universe()
    before = copy.deepcopy((detail, table, market))
    rec = iv.record(detail, table, market, _links()).set_index("Ticker")
    assert (detail, table, market) == before, "the record reads the payload and never writes it"
    iv.attach(detail, table, market, _links())
    # claim context.logged_every_run: every per-stock field the panel publishes is logged. The
    # fetch's fields are held by gd.CTX_FIELDS; these are computed by the generator, which that
    # test cannot see - a new one fails here until the record carries it (2026-12-26).
    added = {k for t in detail for k in detail[t]["ctx"]} - {k for t in before[0] for k in before[0][t]["ctx"]}
    assert added == {"tie", "io", "ix"}, f"a new computed field needs a column in record(): {added}"
    assert len(rec) == 52 and rec["_ctx_tie_oil"].notna().all() and rec["_ctx_tie_gold"].notna().all()
    assert "_ctx_tie_gas" in rec.columns and rec["_ctx_tie_gas"].isna().all(), "no gas series in this world"
    printed = 0
    for t, s in detail.items():
        c = s["ctx"]
        for k, share, weeks in c.get("tie") or []:
            printed += 1
            assert round(rec.at[t, f"_ctx_tie_{k}"], 3) == share and rec.at[t, f"_ctx_tie_{k}_n"] == weeks, t
        if c.get("io"):
            printed += 1
            assert [round(rec.at[t, "_ctx_tie_own"], 3), rec.at[t, "_ctx_tie_own_n"]] == c["io"], t
        else:
            assert pd.isna(rec.at[t, "_ctx_tie_own"]), t
        if c.get("ix"):
            printed += 1
            assert [rec.at[t, "_ctx_tie_other_ind"], round(rec.at[t, "_ctx_tie_other"], 3)] == c["ix"][:2], t
    assert printed >= 10
    # an unlinked oil-follower is recorded even though the page states nothing for it
    assert "tie" not in detail["OILD"]["ctx"] and rec.at["OILD", "_ctx_tie_oil"] >= iv.TIE_THRESHOLD
    # which links were in force that day: keys with a series only, once each, in the links' order
    assert rec.at["OILA", "_ctx_tie_linked"] == "oil,gas" and rec.at["AIRA", "_ctx_tie_linked"] == "oil"
    assert rec.at["MKT7", "_ctx_tie_linked"] == "gold" and pd.isna(rec.at["MKT3", "_ctx_tie_linked"])
    assert pd.isna(rec.at["OILD", "_ctx_tie_linked"]), "set apart with no link of its own"


def test_the_record_is_empty_without_weekly_closes_and_never_needs_a_series():
    assert iv.record({}, [], None, _links()).empty
    detail, table, _ = _universe()
    rec = iv.record(detail, table, None, _links())
    assert len(rec) == 52 and rec["_ctx_tie_oil"].isna().all() and rec["_ctx_tie_own"].notna().any()


def test_the_context_log_carries_the_ties_and_survives_their_failure(tmp_path, monkeypatch):
    """``context_signals.write_context_log`` joins the record from the run's own files: the weekly
    closes in the fetch, the scored table's tickers and ranks, the stored commodity series."""
    import json
    import context_signals as cs
    import market_context
    detail, table, market = _universe()
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"Ticker": list(detail), "industry": [detail[t]["industry"] for t in detail],
                  "_ctx_ret_1m": 0.0,
                  "_ctx_weekly": [json.dumps(detail[t]["ctx"]["wk"]) for t in detail]}
                 ).to_parquet(run / "00_raw_fetch.parquet")
    pd.DataFrame({"Ticker": [r["Ticker"] for r in table], "Rank": [r["Rank"] for r in table],
                  "Sector": "Other"}).to_parquet(run / "05_final_scored.parquet")
    monkeypatch.setattr(cs, "CONTEXT_LOG_DIR", tmp_path / "log")
    monkeypatch.setattr(market_context, "load", lambda *a, **k: market)
    monkeypatch.setattr(iv, "load_links", _links)
    assert cs.write_context_log(run, "2026-12-26") == 52
    log = pd.read_parquet(tmp_path / "log" / "2026-12-26.parquet").set_index("Ticker")
    want = iv.record(detail, table, market, _links()).set_index("Ticker")
    for c in want.columns:
        assert c in log.columns, c
        pd.testing.assert_series_equal(log[c], want[c].reindex(log.index), check_names=False, check_dtype=False)

    def broken(*a, **k):
        raise RuntimeError("no series today")
    monkeypatch.setattr(market_context, "load", broken)
    assert cs.write_context_log(run, "2026-12-27") == 52, "the rest of the log is still written"
    assert not any(c.startswith("_ctx_tie") for c in pd.read_parquet(tmp_path / "log" / "2026-12-27.parquet").columns)
