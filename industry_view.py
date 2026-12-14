"""The industry view and each stock's tie to crude oil. Context beside the score, never in it.

WHY THIS EXISTS - 2026-12-13 (owner, in chat): *"i just bought a stock (APA and CF), because it
looked good from this screeners standpoint, however i did not realize those are very closely
alligned with commodities like oil ... it should say on each stock like for example if they are
heavily tied to how oil does, just so people know a little more research will need to be done. and
then they can look at the indsutry section."*

The score ranks a company against its sector on its own figures. It has no input for the price of
what the company sells, so a stock whose price follows crude oil ranks the same the day before oil
falls as the day after. Measured that evening on the published page (``research/2026-12-13-
commodity-ties.md``): crude oil's weekly moves explained 49% of CF Industries' and 36% of APA's,
beyond the market's, over the past year - second and eighth of 497 stocks - and crude was down 11%
in a month. Nothing on either stock's page said so.

Two things are built here, both from what the page already carries plus one public series:

* **The tie.** For each stock, the squared partial correlation of its weekly log return with crude
  oil's, the market's move taken out of both (the market is the median stock's return that week).
  Signed: positive when they moved the same way. FRED series ``DCOILWTICO`` (WTI spot, daily).
  The stock's page shows a note only at ``TIE_THRESHOLD``.
* **The industries.** Each industry's companies in rank order with the median one- and three-month
  price move beside the same median for every stock, and the median tie.

**A description of the past year, not a forecast, and never an input to the score.** No scoring
module may import this one (``tests/test_industry_view.py``). The tie says how a price *has* moved;
it does not say the company is good or bad, nor where oil goes next.

``TIE_THRESHOLD`` was set from the size of chance, before the page was built: with about 52 weekly
moves, a share of 0.20 or more arises by chance about six times in ten thousand (simulated in the
note's measurement script), so well under one of ~500 notes should be an accident - for stocks
that move independently, which stocks in one sector do not. It is not tuned to which names it shows. One year
of weekly data is the limit of what the page carries; the note says the window it used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OIL_ID = "DCOILWTICO"
OIL_LABEL = "Crude oil (WTI)"
OIL_SOURCE = "FRED series DCOILWTICO (U.S. Energy Information Administration), dollars a barrel"
TIE_THRESHOLD = 0.20     # |signed share| at which a stock's page says so
MIN_WEEKS = 40           # weekly moves needed in common before a tie is measured at all
STALE_DAYS = 4           # a week whose newest oil price is older than this is not used
KEEP_DAYS = 430          # daily history kept in data/market_context.json for the generator


# --------------------------------------------------------------------------- the oil series
def oil_block(raw: pd.Series) -> dict:
    """What ``market_context.build`` stores for crude oil: the latest price, its change over one,
    three and twelve months as fractions, and the daily history the ties are measured from."""
    s = raw.dropna()
    s = s[s > 0]                      # WTI settled below zero on 2020-04-20; a log needs a price
    if s.empty:
        return {}
    last_d, last = s.index[-1], float(s.iloc[-1])
    out = {"id": OIL_ID, "label": OIL_LABEL, "source": OIL_SOURCE,
           "last": round(last, 2), "date": last_d.strftime("%Y-%m-%d")}
    for tag, days in (("c1m", 30), ("c3m", 91), ("c1y", 365)):
        prior = s.loc[s.index <= last_d - pd.Timedelta(days=days)]
        if len(prior):
            out[tag] = round(last / float(prior.iloc[-1]) - 1, 4)
    keep = s.loc[s.index >= last_d - pd.Timedelta(days=KEEP_DAYS)]
    out["d"] = [d.strftime("%Y-%m-%d") for d in keep.index]
    out["v"] = [round(float(v), 2) for v in keep.values]
    return out


def oil_weekly(oil: dict | None, weeks: pd.DatetimeIndex) -> pd.Series:
    """Crude oil's log return between consecutive ``weeks``, from the price on or before each.
    A week whose newest price is more than ``STALE_DAYS`` old has none (FRED runs a few days
    behind), and neither has the week after it."""
    if not oil or not oil.get("d") or not oil.get("v") or len(weeks) < 2:
        return pd.Series(dtype=float)
    s = pd.Series(oil["v"], index=pd.to_datetime(oil["d"]), dtype=float).sort_index()
    level = []
    for w in weeks:
        prior = s.loc[s.index <= w]
        ok = len(prior) and (w - prior.index[-1]).days <= STALE_DAYS
        level.append(float(prior.iloc[-1]) if ok else np.nan)
    return np.log(pd.Series(level, index=weeks)).diff()


# --------------------------------------------------------------------------- the tie
def _resid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """What is left of ``y`` after a straight line on ``x``."""
    slope, icpt = np.polyfit(x, y, 1)
    return y - (slope * x + icpt)


def tie(stock: pd.Series, market: pd.Series, oil: pd.Series, min_weeks: int = MIN_WEEKS) -> dict | None:
    """``{"s": signed share, "n": weeks}``: the squared correlation of the stock's weekly return
    with oil's, the market's taken out of both, carrying the correlation's sign. ``None`` when
    there are fewer than ``min_weeks`` weeks in common or any of the three did not move."""
    df = pd.concat([stock.rename("r"), market.rename("m"), oil.rename("o")], axis=1, join="inner").dropna()
    if len(df) < min_weeks:
        return None
    r, m, o = (df[c].to_numpy(dtype=float) for c in ("r", "m", "o"))
    if min(np.var(r), np.var(m), np.var(o)) <= 0:
        return None
    rs, ro = _resid(r, m), _resid(o, m)
    if np.var(rs) <= 0 or np.var(ro) <= 0:
        return None
    c = float(np.corrcoef(rs, ro)[0, 1])
    if not np.isfinite(c):
        return None
    return {"s": float(np.sign(c) * c * c), "n": int(len(df))}


def weekly_returns(stock_detail: dict) -> pd.DataFrame:
    """Each stock's weekly log return, one column a stock, indexed by week - from the weekly
    closes the context layer already carries (``ctx.wk``), read before the dates are shared out."""
    cols = {}
    for t, s in stock_detail.items():
        wk = (s.get("ctx") or {}).get("wk") or {}
        d, c = wk.get("d"), wk.get("c")
        if not d or not c or len(d) != len(c) or len(c) < 3:
            continue
        px = pd.Series(c, index=pd.to_datetime(d), dtype=float)
        px = px[px > 0]
        cols[t] = np.log(px).diff()
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).sort_index().iloc[1:]


def ties(stock_detail: dict, oil: dict | None) -> dict:
    """``{ticker: {"s", "n"}}`` for every stock with enough weeks; empty without an oil series."""
    rets = weekly_returns(stock_detail)
    if rets.empty:
        return {}
    o = oil_weekly(oil, rets.index.insert(0, rets.index[0] - pd.Timedelta(days=7)))
    o = o.reindex(rets.index)
    if o.notna().sum() < MIN_WEEKS:
        return {}
    market = rets.median(axis=1)
    out = {}
    for t in rets:
        got = tie(rets[t], market, o)
        if got:
            out[t] = got
    return out


# --------------------------------------------------------------------------- the industries
def _median(vals) -> float | None:
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return round(float(np.median(vals)), 4) if vals else None


def industries(stock_detail: dict, table_data: list) -> dict:
    """Every industry: its sector, its tickers in rank order, and the median one- and three-month
    price move and oil tie of its stocks - beside the same medians for every stock."""
    rank = {r.get("Ticker"): r.get("Rank") for r in table_data or []}
    groups: dict[str, list] = {}
    for t, s in stock_detail.items():
        name = (s.get("industry") or "").strip()
        if name and rank.get(t) is not None:
            groups.setdefault(name, []).append(t)
    ctx = lambda t: stock_detail[t].get("ctx") or {}                      # noqa: E731
    rows = []
    for name in sorted(groups):
        ts = sorted(groups[name], key=lambda t: (rank[t], t))
        sectors = [stock_detail[t].get("sector") for t in ts if stock_detail[t].get("sector")]
        row = {"n": name, "sec": max(set(sectors), key=sectors.count) if sectors else "", "t": ts}
        for key in ("r1m", "r3m", "ot"):
            med = _median(ctx(t).get(key) for t in ts)
            if med is not None:
                row[key] = med
        rows.append(row)
    ranked = [t for t in stock_detail if rank.get(t) is not None]
    everyone = {"n": len(ranked)}
    for key in ("r1m", "r3m"):
        med = _median(ctx(t).get(key) for t in ranked)
        if med is not None:
            everyone[key] = med
    return {"list": rows, "all": everyone, "tie_threshold": TIE_THRESHOLD, "min_weeks": MIN_WEEKS}


def attach(stock_detail: dict, table_data: list, market: dict | None) -> dict | None:
    """Write each stock's tie into its ``ctx`` (``ot`` the signed share, ``on`` the weeks used),
    strip the daily oil history from the market block (the page needs the summary only), and
    return the industries block. Call before the weekly dates are shared out of ``ctx.wk``."""
    oil = (market or {}).get("oil")
    measured = ties(stock_detail, oil) if oil else {}
    for t, got in measured.items():
        c = stock_detail[t].setdefault("ctx", {})
        c["ot"], c["on"] = round(got["s"], 3), got["n"]
    if oil:
        oil.pop("d", None)
        oil.pop("v", None)
        oil["measured"] = len(measured)
        oil["tied"] = sum(1 for g in measured.values() if abs(round(g["s"], 3)) >= TIE_THRESHOLD)
    block = industries(stock_detail, table_data)
    return block if block["list"] else None
