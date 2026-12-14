"""Which commodity ties hold up? (2026-12-13, owner: "make sure they are accurate, like this doesnt
really make sense, for moderna with gold and nvidia and micron with copper")

The first pass (2026-12-13-commodity-and-industry-ties.py) names a commodity when its weekly moves
explained 20% or more of a stock's beyond the market's over one year. That flags 39 stock-commodity
pairs, and the owner is right that three of them are not what drives those companies.

This script measures, for every flagged pair, two further things a sceptical reader would ask for.
Both are stated here before the table is read:

1. STABILITY. The same statistic on the first and second half of the weeks separately. A link that
   is a property of the business should show in both halves, in the same direction; one produced
   by a few shared weeks tends to sit in one half.
2. THE COMPANY'S OWN WORDS. Whether the company's business description or its industry name (both
   Yahoo Finance's, already in the payload) uses a word for the commodity. Word lists below, written
   before the run. It is a crude reading - an airline's description need not say "fuel" - so it is
   reported beside the statistic, not assumed to be right.

Nothing here is tuned: it prints the table and the count each candidate rule would keep.

Run: python research/measurements/2026-12-13-which-commodity-ties-hold-up.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import industry_view as iv  # noqa: E402
import market_context as mc  # noqa: E402

WORDS = {
    "oil": r"\b(oil|crude|petroleum|petrochemical\w*|refin\w+|gasoline|diesel|jet fuel|fuels?|natural gas|hydrocarbon\w*|drilling)\b",
    "gold": r"\b(gold|precious metals?)\b",
    "copper": r"\b(copper)\b",
}


def _load(name: str) -> dict:
    s = (ROOT / name).read_text(encoding="utf-8")
    return json.loads(s[s.index("=") + 1:].rstrip().rstrip(";"))


if __name__ == "__main__":
    data, context, detail = _load("dashboard_data.js"), _load("dashboard_context.js"), _load("dashboard_detail.js")
    detail = detail.get("detail", detail)
    sd = data["stock_detail"]
    weeks = context.get("ctx_weeks")
    for t, c in (context.get("ctx") or {}).items():
        if t in sd:
            c = dict(c or {})
            wk = c.get("wk")
            if isinstance(wk, dict) and "d" not in wk and weeks:
                c["wk"] = {"d": weeks[-len(wk["c"]):], "c": wk["c"]}
            elif isinstance(wk, list) and weeks:
                c["wk"] = {"d": weeks[-len(wk):], "c": wk}
            sd[t]["ctx"] = c
    about = {t: " ".join(str((detail.get(t) or {}).get(k) or sd.get(t, {}).get(k) or "") for k in ("about", "industry"))
             for t in sd}
    rets = iv.weekly_returns(sd)
    mkt = rets.median(axis=1)
    print(f"{rets.shape[1]} stocks, {len(rets)} weekly moves {rets.index[0].date()} to {rets.index[-1].date()}")
    built = mc.build(write=False)
    half = len(rets) // 2
    rows = []
    for spec in iv.COMMODITIES:
        k = spec["k"]
        b = built["commodities"].get(k)
        if not b:
            print("no series:", k)
            continue
        w = iv._series_for(b, rets)
        full = iv.ties_to(w, rets, mkt)
        for t, g in full.items():
            if abs(round(g["s"], 3)) < iv.TIE_THRESHOLD:
                continue
            a = iv.tie(rets[t].iloc[:half], mkt.iloc[:half], w.iloc[:half], min_weeks=20)
            z = iv.tie(rets[t].iloc[half:], mkt.iloc[half:], w.iloc[half:], min_weeks=20)
            rows.append({"commodity": k, "ticker": t, "industry": str((detail.get(t) or {}).get("industry") or "")[:26],
                         "full": round(g["s"], 3), "h1": round(a["s"], 3) if a else None, "h2": round(z["s"], 3) if z else None,
                         "words": bool(re.search(WORDS[k], about[t], re.I))})
    df = pd.DataFrame(rows)
    sign = np.sign(df["full"])
    df["same_dir"] = (np.sign(df["h1"]) == sign) & (np.sign(df["h2"]) == sign)
    df["weaker_half"] = np.minimum(df["h1"] * sign, df["h2"] * sign).round(3)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(df.sort_values(["commodity", "full"], ascending=[True, False]).to_string(index=False))
    print()
    for name, keep in (("same direction in both halves", df["same_dir"]),
                       ("weaker half >= 0.05", df["weaker_half"] >= 0.05),
                       ("weaker half >= 0.10", df["weaker_half"] >= 0.10),
                       ("the company's own words", df["words"]),
                       ("words OR weaker half >= 0.10", df["words"] | (df["weaker_half"] >= 0.10)),
                       ("words AND same direction", df["words"] & df["same_dir"])):
        dropped = [f"{r.ticker}/{r.commodity}" for r in df.loc[~keep].itertuples()]
        print(f"{name}: keeps {int(keep.sum())} of {len(df)}; drops {', '.join(dropped) or 'none'}")
