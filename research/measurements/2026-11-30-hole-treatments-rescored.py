"""What each documented treatment of a hole would do to the stocks that have one.  (2026-11-30)

Sizes a question; proposes nothing. The published run is rescored offline from its own
`01_raw_metrics.parquet` with only the affected stocks' statement metrics changed:

  base      what was published (the latest fiscal year). Printed against the published ranks first,
            and nothing else is printed unless it reproduces them.
  trailing  the source's own trailing-twelve-month statements in place of the fiscal year, for the
            stocks with a trailing column on their newest quarter. Metrics that compare with a
            year earlier (they need a prior twelve months the trailing series does not carry)
            keep their published value.
  roe       MSCI's ROE condition (Fundamental Data Methodology, June 2024, 2.2.2): ROE left
            blank where the book value is dated after the earnings.
  withhold  no flow figure at all for these stocks: every metric that reads one goes unscored.

Read-only: one live request pair per affected stock, and the run folder of the published page.

    python research/measurements/2026-11-30-hole-treatments-rescored.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import check_run_health as H  # noqa: E402
import factor_engine as fe  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
IS = [("totalRevenue", ["TotalRevenue"]), ("grossProfit", ["GrossProfit"]),
      ("ebit", ["OperatingIncome", "EBIT"]), ("ebitda", ["EBITDA"]), ("netIncome", ["NetIncome"]),
      ("incomeTaxExpense", ["TaxProvision"]), ("pretaxIncome", ["PretaxIncome"]),
      ("costOfRevenue", ["CostOfRevenue"]),
      ("interestExpense", ["InterestExpense", "InterestExpenseNonOperating"])]
CF = [("operatingCashFlow", ["OperatingCashFlow"]), ("capex", ["CapitalExpenditure"]),
      ("da_cf", ["DepreciationAndAmortization", "ReconciledDepreciation"])]


def newest(df, labels):
    if df is None or df.empty:
        return np.nan
    col = max(df.columns, key=pd.Timestamp)
    for name in labels:
        if name in df.index and pd.notna(df.loc[name, col]):
            return float(df.loc[name, col])
    return np.nan


def metrics_of(recs, cfg):
    with contextlib.redirect_stdout(io.StringIO()):
        return fe.compute_metrics(recs, pd.Series(dtype=float), cfg, risk_free_rate=0.04).set_index("Ticker")


def score(df, cfg):
    with contextlib.redirect_stdout(io.StringIO()):
        d = fe.compute_sector_percentiles(df.copy())
        d = fe.apply_percentile_transform(d, cfg)
        d = fe.compute_category_scores(d, cfg)
        d = fe.compute_composite(d, cfg)
        return fe.rank_stocks(d).set_index("Ticker")


def same(a, b):
    return a == b or (pd.isna(a) and pd.isna(b))


def main():
    import yfinance as yf
    d = H.published_payload_whole("HEAD")
    sd = d["stock_detail"]
    pub = dict((r["Ticker"], r["Rank"]) for r in d["table_data"])
    rd = ROOT / "runs" / d["kpis"]["run_id"]
    cfg = yaml.safe_load((rd / "config.yaml").read_text(encoding="utf-8"))
    raw = pd.read_parquet(rd / "00_raw_fetch.parquet")
    recs = dict()
    for r in raw.to_dict("records"):
        recs[r["Ticker"]] = dict((k, v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items())
    m0 = pd.read_parquet(rd / "01_raw_metrics.parquet")
    m0 = m0[m0["Ticker"].isin(pub)]
    base = score(m0, cfg)
    moved = sum(int(base.loc[t, "Rank"]) != pub[t] for t in pub)
    print(f"run {d['kpis']['run_id']}: base rescored, {moved} of {len(pub)} ranks differ from the page")
    if moved:
        sys.exit("the rescore does not reproduce the page; nothing below would mean anything")

    pool = [t for t in sorted(pub, key=pub.get)
            if (sd[t].get("flags") or dict()).get("annual_instead")]
    later = [t for t in pub if (sd[t].get("asof") or dict()).get("bs")
             and (sd[t].get("asof") or dict()).get("is")
             and (pd.Timestamp(sd[t]["asof"]["bs"]) - pd.Timestamp(sd[t]["asof"]["is"])).days > 20]
    print(f"balance sheet dated after the income statement: {len(later)} of {len(pub)}; "
          f"{len(set(later) & set(pool))} of them read from the annual statement; the rest: "
          f"{sorted(set(later) - set(pool))}")

    hole = json.loads((Path(__file__).parent / "2026-11-30-hole-in-the-quarters.json").read_text(encoding="utf-8"))
    usable = [r["ticker"] for r in hole["flagged"]
              if r["net income"].get("gap_days") == 0 and r["net income"].get("hole_at") == [1]]
    # cash flow fills only where its own hole is the same one (note section 7, rule 4)
    cf_usable = [r["ticker"] for r in hole["flagged"]
                 if r["operating cash flow"].get("gap_days") == 0
                 and r["operating cash flow"].get("hole_at") == [1]]
    patched, blank = dict(), dict()
    for t in pool:
        r = dict(recs[t])
        for k, _ in IS + CF:
            r[k] = np.nan
        blank[t] = r
        if t in usable:
            tk = yf.Ticker(t)
            i, c = tk.get_income_stmt(freq="trailing"), tk.get_cash_flow(freq="trailing")
            r = dict(recs[t])
            n_cf = (pd.Timestamp(max(c.columns, key=pd.Timestamp)) if c is not None and not c.empty else None)
            cf_ok = t in cf_usable and n_cf is not None and n_cf == pd.Timestamp(max(i.columns, key=pd.Timestamp))
            for k, names in IS + (CF if cf_ok else []):
                v = newest(i if (k, names) in IS else c, names)
                if pd.notna(v):
                    r[k] = v
            patched[t] = r
            time.sleep(0.5)

    plain = metrics_of([recs[t] for t in pool], cfg)
    arms = dict(trailing=metrics_of(list(patched.values()), cfg), withhold=metrics_of(list(blank.values()), cfg))
    # a metric that compares two years needs a prior twelve months the trailing series does not have
    prior_cols = [c for c in ("revenue_growth", "piotroski_f_score", "operating_leverage", "asset_growth",
                              "beneish_m_score") if c in m0.columns]
    cols = [c for c in fe.METRIC_COLS if c in m0.columns]
    out = dict(run=d["kpis"]["run_id"], later_bs=len(later), arms=dict())

    def arm(name, frame=None):
        df = m0.copy().set_index("Ticker")
        touched = dict()
        if name == "roe":
            for t in pool:
                if t in later and pd.notna(df.loc[t, "roe"]):
                    df.loc[t, "roe"] = np.nan
                    touched[t] = ["roe"]
        else:
            for t in frame.index:
                ch = [c for c in cols if c in frame and not same(frame.loc[t, c], plain.loc[t, c])
                      and not (name == "trailing" and c in prior_cols)]
                for c in ch:
                    df.loc[t, c] = frame.loc[t, c]
                touched[t] = ch
        s = score(df.reset_index(), cfg)
        mv = dict((t, int(base.loc[t, "Rank"]) - int(s.loc[t, "Rank"])) for t in touched if t in s.index)
        dropped = [t for t in pub if t not in s.index or pd.isna(s.loc[t, "Rank"])]
        a = [abs(v) for v in mv.values()]
        t25 = set(base.nsmallest(25, "Rank").index) ^ set(s.nsmallest(25, "Rank").index)
        others = [abs(int(base.loc[t, "Rank"]) - int(s.loc[t, "Rank"])) for t in pub
                  if t in s.index and t not in touched]
        print(f"\n{name}: {len(touched)} stocks changed, up {sum(v > 0 for v in mv.values())}, down "
              f"{sum(v < 0 for v in mv.values())}; median move {np.median(list(mv.values())):+.0f}, median |move| "
              f"{np.median(a):.0f}, max {max(a)}, 25+ places {sum(x >= 25 for x in a)}; top 25 changes "
              f"{sorted(t25)}; everyone else median |move| {np.median(others):.0f}, max {max(others)}; "
              f"unranked {dropped}")
        print("  ", " ".join(f"{t} {pub[t]}->{pub[t] - mv[t]}" for t in mv))
        out["arms"][name] = dict(moves=mv, top25=sorted(t25), metrics=touched)

    arm("trailing", arms["trailing"])
    arm("roe")
    arm("withhold", arms["withhold"])
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
