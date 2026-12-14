"""How much of each stock's weekly move crude oil's explained, beyond the market (2026-12-13).

Replays `industry_view.ties` on the published page's own weekly closes with FRED's WTI spot
series, and prints what the page will flag at the threshold stated in advance (0.20), the
distribution the threshold sits in, and the industry medians. Also prints the same statistic for
Henry Hub natural gas, the series considered and left out of v1.

    python research/measurements/2026-12-13-crude-oil-ties.py

Reads: dashboard_context.js, dashboard_detail.js (published), FRED DCOILWTICO and DHHNGSP (free,
no key; cached under cache/ by market_context.fetch_series). Writes nothing.
Note: research/2026-12-13-commodity-ties.md.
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


def load(name: str) -> dict:
    t = (ROOT / name).read_text(encoding="utf-8")
    return json.loads(t[t.index("{"):t.rindex("}") + 1])


def main() -> None:
    C, detail = load("dashboard_context.js"), load("dashboard_detail.js")["detail"]
    weeks = C["ctx_weeks"]
    stock_detail = {}
    for t, c in (C.get("ctx") or {}).items():
        wk = (c or {}).get("wk")
        if not wk:
            continue
        stock_detail[t] = {"industry": (detail.get(t) or {}).get("industry"),
                           "ctx": {"wk": {"d": wk.get("d") or weeks, "c": wk["c"]}}}
    print(f"{len(stock_detail)} stocks with weekly closes; {len(weeks)} weeks {weeks[0]} to {weeks[-1]}")

    for sid, label in ((iv.OIL_ID, "crude oil (WTI)"), ("DHHNGSP", "natural gas (Henry Hub)")):
        block = iv.oil_block(mc.fetch_series(sid))
        got = iv.ties(stock_detail, block)
        s = pd.Series({t: v["s"] for t, v in got.items()})
        tied = s[s.abs() >= iv.TIE_THRESHOLD].sort_values(ascending=False)
        print(f"\n== {label}: {block['last']} on {block['date']}; 1m {block.get('c1m'):+.1%}, 3m {block.get('c3m'):+.1%}, 1y {block.get('c1y'):+.1%}")
        print(f"measured {len(s)}; at or above {iv.TIE_THRESHOLD:.2f}: {len(tied)} ({(tied > 0).sum()} with, {(tied < 0).sum()} against)")
        print("quantiles of the signed share:", s.quantile([.025, .05, .5, .95, .975]).round(3).to_dict())
        print("flagged:", ", ".join(f"{t} {v:+.2f}" for t, v in tied.items()))
        ind = pd.Series({t: stock_detail[t]["industry"] for t in s.index})
        g = pd.DataFrame({"s": s, "industry": ind}).groupby("industry")["s"].agg(["size", "median"])
        print("industry medians at or above the threshold:")
        print(g[g["median"].abs() >= iv.TIE_THRESHOLD].sort_values("median", ascending=False).round(3).to_string())

    # the chance rate the threshold was chosen for: unrelated series of the same length
    rng = np.random.default_rng(20261213)
    idx = pd.date_range("2025-12-12", periods=52, freq="W-FRI")
    market = pd.Series(rng.normal(0, 0.02, 52), index=idx)
    oil = pd.Series(rng.normal(0, 0.05, 52), index=idx)
    n = 20000
    hits = sum(abs(iv.tie(pd.Series(0.8 * market.values + rng.normal(0, 0.03, 52), index=idx), market, oil)["s"]) >= iv.TIE_THRESHOLD
               for _ in range(n))
    print(f"\nby chance: {hits} of {n} unrelated 52-week series reach {iv.TIE_THRESHOLD:.2f} ({hits / n:.2%})")


if __name__ == "__main__":
    main()
