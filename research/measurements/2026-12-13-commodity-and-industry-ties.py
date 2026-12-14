"""Which commodities, and which industries, the run's stocks moved with (2026-12-13, second pass).

Owner, after the crude-oil note shipped: "add gold and copper too. if there are any stocks in
there that have significant ties to any commodity or industry, those should be added and
connected to the stock".

WRITTEN BEFORE THE FIRST RUN - the candidates and the rule:

* Candidates: the front-month futures Yahoo Finance serves free, one per commodity a listed
  company plausibly sells or buys in bulk: crude oil, natural gas, gasoline, gold, silver,
  platinum, copper, aluminum, corn, wheat, soybeans, lumber. Nothing is added to this list after
  a result is seen.
* Statistic and threshold: exactly `industry_view.tie` - the signed squared partial correlation of
  weekly log returns, the market (median stock) taken out of both - at 0.20 over >= 40 weeks.
* A commodity ships only if **at least 3 stocks** reach the threshold. One or two is what chance
  and a spiky series produce between them (Henry Hub spot flagged one stock, a health insurer).
* Industries: the same statistic against each industry's median weekly return, the stock itself
  left out of that median, for industries with **at least 3 other members**; same threshold.

    python research/measurements/2026-12-13-commodity-and-industry-ties.py

Reads: dashboard_context.js, dashboard_detail.js (published), Yahoo Finance futures, FRED
DCOILWTICO. Writes nothing. Note: research/2026-12-13-commodity-ties.md, section 8.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import industry_view as iv  # noqa: E402
import market_context as mc  # noqa: E402

CANDIDATES = {"CL=F": "crude oil", "NG=F": "natural gas", "RB=F": "gasoline", "GC=F": "gold", "SI=F": "silver",
              "PL=F": "platinum", "HG=F": "copper", "ALI=F": "aluminum", "ZC=F": "corn", "ZW=F": "wheat",
              "ZS=F": "soybeans", "LBS=F": "lumber"}
MIN_STOCKS = 3
MIN_OTHERS = 3


def load(name: str) -> dict:
    t = (ROOT / name).read_text(encoding="utf-8")
    return json.loads(t[t.index("{"):t.rindex("}") + 1])


def main() -> None:
    import yfinance as yf
    C, detail = load("dashboard_context.js"), load("dashboard_detail.js")["detail"]
    weeks = C["ctx_weeks"]
    sd = {t: {"industry": (detail.get(t) or {}).get("industry"),
              "ctx": {"wk": {"d": c["wk"].get("d") or weeks, "c": c["wk"]["c"]}}}
          for t, c in (C.get("ctx") or {}).items() if (c or {}).get("wk")}
    rets = iv.weekly_returns(sd)
    market = rets.median(axis=1)
    print(f"{rets.shape[1]} stocks, {len(rets)} weekly moves {rets.index[0].date()} to {rets.index[-1].date()}")

    px = yf.download(list(CANDIDATES), period="2y", auto_adjust=True, progress=False, threads=False)["Close"]
    px.index = pd.to_datetime(px.index).tz_localize(None)
    series = {name: px[sym].dropna() for sym, name in CANDIDATES.items() if sym in px and px[sym].notna().sum() > 200}
    series["crude oil (FRED spot)"] = mc.fetch_series(iv.OIL_ID)
    print("no usable series:", sorted(set(CANDIDATES.values()) - set(series)))

    table = {}
    for name, raw in series.items():
        block = iv.oil_block(raw)
        w = iv.oil_weekly(block, rets.index)
        s = pd.Series({t: (iv.tie(rets[t], market, w) or {}).get("s") for t in rets}).dropna()
        tied = s[s.abs() >= iv.TIE_THRESHOLD].sort_values(ascending=False)
        table[name] = s
        verdict = "SHIPS" if len(tied) >= MIN_STOCKS else "left out"
        print(f"\n== {name}: last {block['last']} on {block['date']}, 1m {block.get('c1m', float('nan')):+.1%}, 1y {block.get('c1y', float('nan')):+.1%}; "
              f"weeks used {int(w.notna().sum())}; at threshold {len(tied)} ({(tied > 0).sum()} with, {(tied < 0).sum()} against) -> {verdict}")
        print("   ", ", ".join(f"{t} {v:+.2f}" for t, v in tied.items()))
    T = pd.DataFrame(table)
    both = T[["crude oil", "crude oil (FRED spot)"]].dropna()
    print(f"\ncrude futures vs FRED spot: correlation of the signed shares {both.corr().iloc[0, 1]:.3f}; "
          f"flag sets differ on {int(((both.abs() >= iv.TIE_THRESHOLD).iloc[:, 0] != (both.abs() >= iv.TIE_THRESHOLD).iloc[:, 1]).sum())} stocks")
    ships = [n for n in T if n != "crude oil (FRED spot)" and (T[n].abs() >= iv.TIE_THRESHOLD).sum() >= MIN_STOCKS]
    flagged = (T[ships].abs() >= iv.TIE_THRESHOLD)
    print(f"ships: {ships}; stocks with any note {int(flagged.any(axis=1).sum())}, with two or more {int((flagged.sum(axis=1) >= 2).sum())}")
    print("commodity moves' own correlations (weekly, market out is not applied):")
    W = pd.DataFrame({n: iv.oil_weekly(iv.oil_block(series[n]), rets.index) for n in ships})
    print(W.corr().round(2).to_string())

    # ---- industries
    ind = pd.Series({t: sd[t]["industry"] for t in rets}).dropna()
    groups = {n: list(g.index) for n, g in ind.groupby(ind)}
    rows = []
    for t in rets:
        for n, members in groups.items():
            others = [m for m in members if m != t]
            if len(others) < MIN_OTHERS:
                continue
            got = iv.tie(rets[t], market, rets[others].median(axis=1))
            if got:
                rows.append((t, ind.get(t), n, got["s"]))
    I = pd.DataFrame(rows, columns=["t", "own", "ind", "s"])
    own = I[I.own == I.ind]
    oth = I[(I.own != I.ind) & (I.s.abs() >= iv.TIE_THRESHOLD)]
    print(f"\n== industries with >= {MIN_OTHERS} other members: {I.ind.nunique()}; tests {len(I)}")
    print(f"own industry: {len(own)} stocks measured; at threshold {int((own.s >= iv.TIE_THRESHOLD).sum())}; quantiles {own.s.quantile([.1, .25, .5, .75, .9]).round(2).to_dict()}")
    print(f"another industry at threshold: {len(oth)} pairs over {oth.t.nunique()} stocks ({int((oth.s > 0).sum())} with, {int((oth.s < 0).sum())} against); "
          f"per stock quantiles {oth.groupby('t').size().quantile([.5, .9, 1]).to_dict()}")
    print("by chance at 0.06% a test:", round(len(I) * 0.0006, 1))
    best = oth.assign(a=oth.s.abs()).sort_values("a", ascending=False).groupby("t").head(1)
    print("strongest other-industry tie, top 30:")
    print(best.head(30)[["t", "own", "ind", "s"]].round(2).to_string(index=False))
    print("stocks whose strongest other-industry tie beats their own-industry tie:",
          int((best.set_index("t").a > own.set_index("t").s.reindex(best.t).fillna(0).values).sum()))
    for t in ("APA", "CF", "TPL", "FCX", "NEM", "LIN", "DAL", "NUE", "CAT", "DE"):
        o = own[own.t == t].s.round(2).tolist()
        b = oth[oth.t == t].assign(a=lambda d: d.s.abs()).sort_values("a", ascending=False).head(3)
        print(f"  {t} [{ind.get(t)}] own {o} | other: " + "; ".join(f"{r.ind} {r.s:+.2f}" for r in b.itertuples()))


if __name__ == "__main__":
    main()
