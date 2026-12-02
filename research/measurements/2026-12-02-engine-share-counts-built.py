"""The share-count rule as built, against its four pre-written criteria. Measured 2026-12-02.

``research/2026-11-19-engine-share-counts.md`` section 4 fixed four acceptance criteria for the
rule before it was run, and section 7 asks the build to run them again on the rebuilt months and
"not tune further". This reads the rebuilt ``cache/v2_metrics`` and reports each criterion as
written, pass or fail. It changes nothing.

    python research/measurements/2026-12-02-engine-share-counts-built.py --before <dir>

``--before`` is a copy of ``cache/v2_metrics`` taken before the rebuild (criterion b compares the
two, and so does the table of what else moved). ``--candidate`` is the per-name-month table that
``2026-11-19-engine-share-counts.py --evaluate --version 3`` writes to the gitignored ``logs/``,
taken before the rebuild: the reference implementation's market value, to set beside the built one.

Nothing printed here is evidence about returns (CLAUDE.md rule 5).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

REALLY_OVER_4T = {"AAPL", "GOOG", "GOOGL", "NVDA"}        # section 4: from 2025-07 onward


def months(d: Path, cols=None) -> pd.DataFrame:
    out = []
    for p in sorted(d.glob("????-??-??.parquet")):
        df = pd.read_parquet(p) if cols is None else pd.read_parquet(p, columns=[c for c in cols])
        df.insert(0, "month", p.stem)
        out.append(df)
    return pd.concat(out, ignore_index=True)


def cap_of(df: pd.DataFrame) -> pd.Series:
    s = pd.to_numeric(df["size_log_mcap"], errors="coerce")
    return np.exp(-s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--candidate", default=str(ROOT / "logs" / "2026-11-19-engine-share-counts.evaluate-v3.csv"))
    a = ap.parse_args()
    new_all, old_all = months(ROOT / "cache" / "v2_metrics"), months(Path(a.before))
    keep = ["month", "Ticker", "size_log_mcap", "_current_price"]
    new, old = new_all[keep].copy(), old_all[keep].copy()
    new["cap"], old["cap"] = cap_of(new), cap_of(old)
    new["count"] = new["cap"] / pd.to_numeric(new["_current_price"], errors="coerce")
    print(f"name-months: rebuilt {len(new):,} in {new['month'].nunique()} months "
          f"({int(new['cap'].notna().sum()):,} with a market value); before {len(old):,} "
          f"({int(old['cap'].notna().sum()):,} with one)")

    # ---- a
    lo, hi = new[new["cap"] < 1e8], new[new["cap"] > 4e12]
    other = sorted(set(hi["Ticker"]) - REALLY_OVER_4T)
    early = hi[hi["month"] < "2025-07"]
    a_ok = lo.empty and not other and early.empty
    print(f"\na. under $100M: {len(lo)} name-months {sorted(lo['Ticker'].unique())}; over $4T: {len(hi)} "
          f"({sorted(hi['Ticker'].unique())}, first {hi['month'].min() if len(hi) else '-'}); "
          f"others over $4T: {other}; before 2025-07: {len(early)}  ->  {'MET' if a_ok else 'NOT MET'}")

    # ---- b
    m = old.merge(new, on=["month", "Ticker"], how="outer", suffixes=("_old", "_new"), indicator=True)
    both = m[m["_merge"] == "both"]
    lost = both[both["cap_old"].notna() & both["cap_new"].isna()]
    gained = both[both["cap_old"].isna() & both["cap_new"].notna()]
    by = lost.groupby("Ticker").size().sort_values(ascending=False)
    print(f"\nb. had a market value, now unknown: {len(lost)} name-months (bar: at most 150)  ->  "
          f"{'MET' if len(lost) <= 150 else 'NOT MET'}")
    print("   by ticker:", ", ".join(f"{t} {n}" for t, n in by.items()))
    print(f"   gained a market value they did not have: {len(gained):,}")
    print(f"   rows only before / only after the rebuild: {int((m['_merge'] == 'left_only').sum())} / "
          f"{int((m['_merge'] == 'right_only').sum())}")

    # ---- c
    s = new.sort_values(["Ticker", "month"])
    j = s.groupby("Ticker")["count"].transform(lambda x: x / x.shift(1))
    big = s[(j > 5) | (j < 0.2)].assign(jump=j[(j > 5) | (j < 0.2)])
    mid = int(((j > 1.5) | (j < 1 / 1.5)).sum())
    print(f"\nc. month-to-month jumps in the count of more than 5x: {len(big)} (bar: at most 3)  ->  "
          f"{'MET' if len(big) <= 3 else 'NOT MET'}; of more than 1.5x: {mid}")
    for _, r in big.iterrows():
        print(f"   {r['Ticker']} {r['month']}: x{r['jump']:.3g}")

    # ---- d
    import run_context
    run = run_context.latest_run_dir()
    raw = pd.read_parquet(run / "00_raw_fetch.parquet", columns=["Ticker", "marketCap", "currentPrice"])
    raw["live"] = pd.to_numeric(raw["marketCap"], errors="coerce") / pd.to_numeric(raw["currentPrice"], errors="coerce")
    last = new[new["month"] == new["month"].max()].merge(raw[["Ticker", "live"]], on="Ticker")
    q = last["count"] / last["live"]
    within, off2 = int(((q - 1).abs() <= 0.10).sum()), int(((q > 2) | (q < 0.5)).sum())
    print(f"\nd. newest month ({new['month'].max()}) against the live fetch's count (run {run.name}): compared "
          f"{int(q.notna().sum())}; within 10% {within} (bar: at least 474); off by more than 2x {off2} "
          f"(bar: at most 5)  ->  {'MET' if within >= 474 and off2 <= 5 else 'NOT MET'}")
    print("   off by more than 25%:", [(t, round(v, 3)) for t, v in zip(last["Ticker"], q) if v > 1.25 or v < 0.8])

    # ---- not a criterion: how far the market value moved
    r = both["cap_new"] / both["cap_old"]
    for k in (1.1, 2, 10):
        n = int(((r > k) | (r < 1 / k)).sum())
        print(f"{'' if k != 1.1 else chr(10)}moved by more than {k}x: {n:,} name-months, "
              f"{both.loc[(r > k) | (r < 1 / k), 'Ticker'].nunique()} tickers")

    # ---- the built rule against the reference implementation, where a table of it exists
    cp = Path(a.candidate)
    if cp.exists():
        c = pd.read_csv(cp)[["ticker", "month", "cap_cand2"]].rename(columns={"ticker": "Ticker"})
        z = new.merge(c, on=["month", "Ticker"])
        rr = z["cap"] / z["cap_cand2"]
        same = (z["cap"].isna() & z["cap_cand2"].isna()) | ((rr - 1).abs() <= 0.001)
        print(f"\nbuilt against the reference (version 3 as measured before the rebuild): {len(z):,} name-months; "
              f"equal within 0.1% or both unknown {int(same.sum()):,}; one unknown "
              f"{int((z['cap'].isna() ^ z['cap_cand2'].isna()).sum())}; both known and more than 1% apart "
              f"{int(((rr - 1).abs() > 0.01).sum())}")
        d = z[~same].assign(r=rr[~same])
        print("   by ticker:", ", ".join(f"{t} {n}" for t, n in d.groupby("Ticker").size().sort_values(ascending=False).head(20).items()))

    # ---- what else moved: every metric column, name-months whose value changed
    cols = [c for c in new_all.columns if c in old_all.columns and c not in ("month", "Ticker", "Company", "Sector")
            and pd.api.types.is_numeric_dtype(new_all[c]) and pd.api.types.is_numeric_dtype(old_all[c])]
    mm = old_all[["month", "Ticker"] + cols].merge(new_all[["month", "Ticker"] + cols], on=["month", "Ticker"],
                                                   suffixes=("_o", "_n"))
    rows = []
    for c in cols:
        o, n = pd.to_numeric(mm[c + "_o"], errors="coerce"), pd.to_numeric(mm[c + "_n"], errors="coerce")
        ch = ~((o.isna() & n.isna()) | (np.isclose(o, n, rtol=1e-9, atol=1e-12, equal_nan=True)))
        if ch.any():
            rows.append((c, int(ch.sum()), int((o.notna() & n.isna()).sum()), int((o.isna() & n.notna()).sum())))
    print(f"\nwhat moved, of {len(mm):,} name-months in both (column: changed / lost a value / gained one):")
    for c, n, lostn, gain in sorted(rows, key=lambda x: -x[1]):
        if not c.startswith("_"):
            print(f"   {c:28s} {n:7,d} / {lostn:6,d} / {gain:6,d}")
    print("   (underscore columns:", ", ".join(f"{c} {n:,}" for c, n, _, _ in sorted(rows, key=lambda x: -x[1]) if c.startswith("_")), ")")


if __name__ == "__main__":
    main()
