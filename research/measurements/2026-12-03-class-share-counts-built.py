"""Visa's and Berkshire's class-level share count as built, against criteria e-k. Measured 2026-12-03.

``research/2026-11-19-engine-share-counts.md`` section 9d fixed seven criteria before the build
(and section 9e, a second reader, cleared the design). This reads the rebuilt
``cache/v2_metrics`` and reports each as written, met or not. It changes nothing.

    python research/measurements/2026-12-03-class-share-counts-built.py \
        --before <months as they stood before this build> --before-rule <months before 2026-12-02>

``--before`` is what criterion j compares with (no other ticker may change, exactly); ``--before-rule``
is the cache from before the share-count rule of 2026-12-02, which criterion f is defined against
("the shipped rule had a market value, now unknown"). Both are copies of ``cache/v2_metrics``.

Nothing printed here is evidence about returns (CLAUDE.md rule 5).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pit_record as pr  # noqa: E402

TWO = list(pr.CLASS_LEVEL_TICKERS)
LIVE = {"BRK-B": 2124.5e6, "V": 1865.8e6}            # market value / price on the 2026-12-01 run (9b)
G_BAR = {"BRK-B": 0.01, "V": 0.05}
RANGE = {"V": (50e9, 1.5e12), "BRK-B": (150e9, 1.5e12)}
VALUATION = ["size_log_mcap", "earnings_yield", "fcf_yield", "ev_ebitda", "ev_sales", "pb_ratio"]


def months(d: Path) -> pd.DataFrame:
    out = []
    for p in sorted(d.glob("????-??-??.parquet")):
        df = pd.read_parquet(p)
        df.insert(0, "month", p.stem)
        out.append(df)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--before-rule", required=True)
    a = ap.parse_args()
    new, old, shipped = months(ROOT / "cache" / "v2_metrics"), months(Path(a.before)), months(Path(a.before_rule))
    for d in (new, old, shipped):
        d["cap"] = np.exp(-pd.to_numeric(d["size_log_mcap"], errors="coerce"))
    new["count"] = new["cap"] / pd.to_numeric(new["_current_price"], errors="coerce")
    n_months = new["month"].nunique()
    print(f"rebuilt: {len(new):,} name-months in {n_months} months; {int(new['cap'].notna().sum()):,} with a market value "
          f"({int(old['cap'].notna().sum()):,} before this build; {int(shipped['cap'].notna().sum()):,} before 2026-12-02)")
    verdict = {}

    # ---- e
    cov = {t: int(new[(new["Ticker"] == t) & new["cap"].notna()]["month"].nunique()) for t in TWO}
    rows = {t: int((new["Ticker"] == t).sum()) for t in TWO}
    verdict["e"] = all(v >= 170 for v in cov.values())
    print(f"\ne. months with a market value: {cov} (rows in the cache: {rows}; bar: at least 170 of {n_months} each)"
          f"  ->  {'MET' if verdict['e'] else 'NOT MET'}")

    # ---- f
    m = shipped[["month", "Ticker", "cap"]].merge(new[["month", "Ticker", "cap"]], on=["month", "Ticker"],
                                                 suffixes=("_shipped", "_new"))
    lost = m[m["cap_shipped"].notna() & m["cap_new"].isna()]
    by = lost.groupby("Ticker").size().sort_values(ascending=False)
    verdict["f"] = len(lost) <= 150
    print(f"\nf. had a market value before 2026-12-02, unknown now: {len(lost)} name-months (bar: at most 150; "
          f"436 after 2026-12-02; predicted 137)  ->  {'MET' if verdict['f'] else 'NOT MET'}")
    print("   by ticker:", ", ".join(f"{t} {n}" for t, n in by.items()))

    # ---- g
    raw = json.loads((ROOT / "data" / "sec" / "pit" / "facts_class_raw.json").read_text(encoding="utf-8"))
    ok_g = True
    print("\ng. the newest filing's count against the live page's (2026-12-01 run):")
    for t in TWO:
        r = max((x for x in raw if x["ticker"] == t), key=lambda x: x["filed"])
        q = r["listed_line"] / LIVE[t]
        ok = abs(q - 1) <= G_BAR[t]
        ok_g &= ok
        last = new[(new["Ticker"] == t)].sort_values("month").iloc[-1]
        print(f"   {t}: filed {r['filed']} {r['listed_line'] / 1e6:,.1f}M against {LIVE[t] / 1e6:,.1f}M = {q - 1:+.2%} "
              f"(bar {G_BAR[t]:.0%}) {'ok' if ok else 'MISS'}; the newest rebuilt month, {last['month']}: "
              f"{last['count'] / 1e6:,.1f}M ({last['count'] / LIVE[t] - 1:+.2%})")
    verdict["g"] = ok_g
    print(f"   ->  {'MET' if ok_g else 'NOT MET'}")

    # ---- h
    ok_h = True
    print("\nh. largest month-to-month change in the count (one share basis; bar 1.25x):")
    for t in TWO:
        s = new[new["Ticker"] == t].sort_values("month")
        j = (s["count"] / s["count"].shift(1)).dropna()
        big = s.loc[j[(j > 1.25) | (j < 1 / 1.25)].index, "month"].tolist()
        allowed = [mth for mth in big if t == "V" and mth.startswith("2015-0")]
        bad = [mth for mth in big if mth not in allowed]
        for mth in allowed:
            v = float(j[s.index[s["month"] == mth][0]])
            if not (abs(v / 4.0 - 1) <= 0.02):
                bad.append(mth)
        ok_h &= not bad
        mar = s[s["month"].between("2015-01-31", "2015-04-30")]
        print(f"   {t}: up x{j.max():.4f}, down x{j.min():.4f}; over the bar: {big or 'none'}"
              + (f"; around the March 2015 split: {[round(c / 1e6) for c in mar['count']]} (M)" if t == "V" else ""))
    verdict["h"] = ok_h
    print(f"   ->  {'MET' if ok_h else 'NOT MET'}")

    # ---- i
    ok_i = True
    print("\ni. market value in every month that has one:")
    for t in TWO:
        s = new[(new["Ticker"] == t) & new["cap"].notna()]
        lo, hi = RANGE[t]
        out = s[(s["cap"] < lo) | (s["cap"] > hi)]
        ok_i &= out.empty
        first = s.sort_values("month").iloc[0]
        print(f"   {t}: ${s['cap'].min() / 1e9:,.1f}bn to ${s['cap'].max() / 1e9:,.1f}bn (bar ${lo / 1e9:,.0f}bn-${hi / 1e9:,.0f}bn); "
              f"{first['month']}: ${first['cap'] / 1e9:,.1f}bn; outside: {len(out)}")
    verdict["i"] = ok_i
    print(f"   ->  {'MET' if ok_i else 'NOT MET'}")

    # ---- j
    cols = [c for c in new.columns if c in old.columns and c not in ("month", "Ticker", "cap", "count")
            and not c.startswith("_")]
    mm = old[["month", "Ticker"] + cols].merge(new[["month", "Ticker"] + cols], on=["month", "Ticker"],
                                               how="outer", suffixes=("_o", "_n"), indicator=True)
    others = mm[~mm["Ticker"].isin(TWO)]
    only = int((others["_merge"] != "both").sum())
    changed = {}
    for c in cols:
        o, n = others[c + "_o"], others[c + "_n"]
        if pd.api.types.is_numeric_dtype(o) and pd.api.types.is_numeric_dtype(n):
            diff = ~((o.isna() & n.isna()) | (o == n))
        else:
            diff = ~((o.isna() & n.isna()) | (o.astype(str) == n.astype(str)))
        if diff.any():
            changed[c] = int(diff.sum())
    val_changed = {c: v for c, v in changed.items() if c in VALUATION}
    verdict["j"] = not val_changed and only == 0
    print(f"\nj. every other ticker, every month, exact equality with the months before this build "
          f"({len(others):,} name-months, {len(cols)} columns): rows in one build only {only}; market value / "
          f"size / valuation columns changed {val_changed or 'none'}; any other column changed {({c: v for c, v in changed.items() if c not in VALUATION}) or 'none'}"
          f"  ->  {'MET' if verdict['j'] else 'NOT MET'}")
    two = mm[mm["Ticker"].isin(TWO)]
    tc = {}
    for c in cols:
        o, n = two[c + "_o"], two[c + "_n"]
        if pd.api.types.is_numeric_dtype(o) and pd.api.types.is_numeric_dtype(n):
            d = ~((o.isna() & n.isna()) | (o == n))
            if d.any():
                tc[c] = int(d.sum())
    print(f"   (the two companies themselves, {len(two)} name-months: columns changed {tc})")

    print("\nk. traceability: tests/test_class_share_count.py holds the filed facts of four Visa and three "
          "Berkshire filings verbatim and reproduces the count the record uses (run the suite).")
    print("\nSUMMARY:", ", ".join(f"{k} {'met' if v else 'NOT MET'}" for k, v in verdict.items()), "(k: by test)")


if __name__ == "__main__":
    main()
