"""If revenue were read from the companies' filings, what would the 2026-12-07 ranking have been?

Yahoo has served no "Total Revenue" since the 02:00 run of 2026-12-08. Three stand-ins from Yahoo
were measured against one criterion (98% of stocks within 0.5% on four horizons) and refused
(research/2026-12-08-yahoo-stopped-returning-total-revenue.md, sections 3-6). The filings are the
route left. Section 5 of that note says what this has to be: not a stand-in but a change of input
definition, "with a criterion written first". This file is that criterion and its measurement.

THE RULE BEING MEASURED - fixed before tonight, nothing chosen here
    pit_record.statement_fields(facts, ticker, as_of="2026-12-07"), as it stands on main at
    7a09d17: written 2026-10, the research engine's reading of 176 months of filings. For revenue
    it takes, per period, the largest of six us-gaap revenue tags (pit_record.REVENUE). Its nine
    revenue fields replace the same-named fields of the 2026-12-07 run's raw fetch; the two Beneish
    revenue fields take its fiscal-year figures, as the live fetch fills them. A field the filings
    do not give is left empty - never filled from Yahoo, because Yahoo has none to give now.
    Everything else in every record is the run's own.

THE COMPARISON - same day, same prices, same code, one thing changed
    base   the run's own metrics, ranked by the research engine's rank_month (the live order)
    filed  the same, with every metric that reads revenue recomputed from the swapped records
    none   the same, with the revenue fields empty (what the refused runs scored)
    Controls first, and the comparison is not run if either fails:
    K1  compute_metrics on the run's unmodified raw records reproduces the run's own
        01_raw_metrics on every revenue-reading metric (max relative difference under 1e-9)
    K2  rank_month on the run's 01_raw_metrics, less the share-class lines the run itself set
        aside (its share_classes.json), reproduces the run's 05_final_scored: every composite
        within 0.005 and every rank identical. (As first written K2 left the share classes in
        and failed - 502 ranked against the run's 499 - before any comparison had been run; the
        live run scores a company once and the research engine's months never carry two lines.)

THE CRITERION - written 2026-12-08, committed (198799a, 22:33 CST) before the comparison was run
    Filed revenue is worth proposing as the screener's revenue while Yahoo serves none only if
    ALL of these hold for `filed` against `base`:
    C1  coverage: revenue_growth, revenue_cagr_3yr, ev_sales and beneish_m_score each have a
        value for at least 95% as many stocks as in `base`
    C2  the ranking moves no more than an ordinary day does. The 06:00 session measured the five
        day-to-day changes 12-01..12-07 (note section 6): Spearman of composites 0.993-0.9995,
        new top-25 names 0-2, top-25 names falling below 40: 0, median rank move 1-7, 90th
        percentile 6-26. So: Spearman >= 0.993, new top-25 names <= 2, top-25 names now below
        40 == 0, median absolute rank move <= 7, 90th percentile <= 26
    C3  no sector is hit harder than the alternative on the table hits the whole universe: in
        each of the eleven GICS sectors the median absolute rank move is <= 15 (publishing
        without the four moved the median stock 15 places - note section 6)
    If any fails: REFUSED as a bridge, and the numbers go to the owner's 2026-12-14 decision as
    they are. No threshold is revisited after the result, and no second rule for choosing the
    revenue line is tried tonight as a near miss.

ALSO REPORTED, NOT PART OF THE CRITERION
    The stand-in test, unchanged, for comparison with the three Yahoo routes: filed revenue
    within 0.5% of the run's Total Revenue on the latest fiscal year, the year before, three
    years before and the trailing twelve months (98% needed, 90% in every sector). It is
    expected to fail - research/2026-10-14-yahoo-vs-sec.md measured 88.5% - and failing it is
    what makes this a definition change and not a stand-in. The same table for `none`.

Reads: runs/d6b47dd892a7 (the published run of 2026-12-07; a copy is archived outside the prune),
data/sec/pit/facts.parquet (+ predecessors). Writes the .json beside this file. Imports the research
engine's record layer, which production may not - this is a measurement, not production.

    python research/measurements/2026-12-08-filed-revenue-rescored.py controls
    python research/measurements/2026-12-08-filed-revenue-rescored.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2 as b2          # noqa: E402
import factor_engine as fe        # noqa: E402
import pit_record                 # noqa: E402

RUN = ROOT / "runs" / "d6b47dd892a7"
AS_OF = pd.Timestamp("2026-12-07")
FOUR = ("revenue_growth", "revenue_cagr_3yr", "ev_sales", "beneish_m_score")
SWAP = ("totalRevenue", "totalRevenue_prior", "_rev_q0", "_rev_q4", "_rev_q0_date", "_rev_q4_date",
        "totalRevenue_3yr_ago", "totalRevenue_annual", "totalRevenue_annual_prior")
BENEISH = {"_beneish_revenue": "totalRevenue_annual", "_beneish_revenue_p": "totalRevenue_annual_prior"}
HORIZONS = {"latest fiscal year": "totalRevenue_annual", "the year before": "totalRevenue_annual_prior",
            "three years before": "totalRevenue_3yr_ago", "trailing twelve months": "totalRevenue"}
ORDINARY = {"spearman_min": 0.993, "new_top25_max": 2, "top25_below_40_max": 0,
            "median_move_max": 7, "p90_move_max": 26}
SECTOR_MEDIAN_MAX = 15
COVERAGE_MIN = 0.95


def records() -> list[dict]:
    raw = pd.read_parquet(RUN / "00_raw_fetch.parquet")
    out = []
    for rec in raw.to_dict("records"):
        out.append({k: (None if isinstance(v, float) and np.isnan(v) and k.endswith("_date") else v)
                    for k, v in rec.items()})
    return out


def with_revenue(rec: dict, src: dict | None) -> dict:
    """``rec`` with its revenue fields taken from ``src`` (a statement_fields dict), or emptied."""
    r = dict(rec)
    for k in SWAP:
        v = (src or {}).get(k)
        r[k] = v if v is not None else (None if k.endswith("_date") else np.nan)
    for k, frm in BENEISH.items():
        v = (src or {}).get(frm)
        r[k] = v if v is not None else np.nan
    return r


def metrics(recs: list[dict], cfg: dict) -> pd.DataFrame:
    closes = json.loads((RUN / "market_closes.json").read_text())
    s = pd.Series(closes) if isinstance(closes, dict) else pd.Series(dtype=float)
    try:
        s.index = pd.to_datetime(s.index)
        mr = s.sort_index().pct_change().dropna()
    except Exception:  # noqa: BLE001 - the market leg is not read by any metric compared here
        mr = pd.Series(dtype=float)
    return b2.metrics_month(recs, cfg, mr, 0.045).set_index("Ticker", drop=False)


def differs(a: pd.Series, b: pd.Series) -> pd.Series:
    a, b = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    both = a.notna() & b.notna()
    rel = (a - b).abs() / b.abs().clip(lower=1e-12)
    return (a.notna() != b.notna()) | (both & (rel > 1e-9))


def moves(base: pd.DataFrame, other: pd.DataFrame) -> dict:
    b, o = base.set_index("Ticker"), other.set_index("Ticker")
    common = b.index.intersection(o.index)
    d = (o.loc[common, "Rank"] - b.loc[common, "Rank"]).abs()
    top_b, top_o = set(b.index[b["Rank"] <= 25]), set(o.index[o["Rank"] <= 25])
    sect = b.loc[common, "Sector"]
    return {
        "ranked_base": int(len(b)), "ranked": int(len(o)), "common": int(len(common)),
        "spearman": round(float(b.loc[common, "Composite"].corr(o.loc[common, "Composite"], method="spearman")), 4),
        "new_top25": sorted(top_o - top_b),
        "top25_below_40": sorted(t for t in top_b if t not in o.index or o.loc[t, "Rank"] > 40),
        "median_move": float(d.median()), "p90_move": float(d.quantile(0.9)), "max_move": float(d.max()),
        "sector_median_move": {k: float(v) for k, v in d.groupby(sect).median().sort_values(ascending=False).items()},
        "largest_moves": [{"ticker": t, "sector": sect[t], "from": int(b.loc[t, "Rank"]), "to": int(o.loc[t, "Rank"])}
                          for t in d.sort_values(ascending=False).index[:15]],
    }


def levels(recs: list[dict], swapped: list[dict], sector: dict) -> dict:
    out = {}
    for name, field in HORIZONS.items():
        rows = []
        for a, b in zip(recs, swapped):
            y, f = a.get(field), b.get(field)
            if y is None or not np.isfinite(y) or y == 0:
                continue
            rows.append((a["Ticker"], sector.get(a["Ticker"], "?"), y,
                         f if f is not None and np.isfinite(f) else np.nan))
        df = pd.DataFrame(rows, columns=["t", "sector", "yahoo", "filed"])
        df["ratio"] = df["filed"] / df["yahoo"]
        df["ok"] = (df["ratio"] - 1).abs() <= 0.005
        far = df[df["filed"].notna() & ~df["ok"]].assign(off=lambda x: (x["ratio"] - 1).abs()).sort_values("off", ascending=False)
        out[name] = {
            "yahoo_had": int(len(df)), "filed_has": int(df["filed"].notna().sum()), "within_0.5pct": int(df["ok"].sum()),
            "share": round(float(df["ok"].mean()), 4),
            "over_10pct": int(((df["ratio"] - 1).abs() > 0.10).sum()),
            "sector_share": {k: round(float(v), 3) for k, v in df.groupby("sector")["ok"].mean().sort_values().items()},
            "furthest": [{"ticker": r.t, "sector": r.sector, "ratio": round(float(r.ratio), 3)} for r in far.head(12).itertuples()],
        }
    return out


def main() -> int:
    cfg = fe.load_config(RUN / "config.yaml")
    state = json.loads((RUN / "effective_weights.json").read_text()).get("momentum_regime") or {}
    recs = records()
    run_metrics = pd.read_parquet(RUN / "01_raw_metrics.parquet").set_index("Ticker", drop=False)
    final = pd.read_parquet(RUN / "05_final_scored.parquet")

    m_own = metrics(recs, cfg)
    m_none = metrics([with_revenue(r, None) for r in recs], cfg)
    numeric = [c for c in m_own.columns if c in run_metrics.columns and c in fe.METRIC_COLS]
    reads_revenue = [c for c in numeric if differs(m_none[c], m_own[c].reindex(m_none.index)).any()]
    common = m_own.index.intersection(run_metrics.index)
    k1 = {c: int(differs(m_own.loc[common, c], run_metrics.loc[common, c]).sum()) for c in reads_revenue}
    secondary = list(json.loads((RUN / "share_classes.json").read_text())["secondary"])
    run_metrics = run_metrics[~run_metrics["Ticker"].isin(secondary)]
    base = b2.rank_month(run_metrics.reset_index(drop=True), cfg, state)
    f = final.set_index("Ticker")
    bb = base.set_index("Ticker")
    both = bb.index.intersection(f.index)
    k2 = {"ranked_by_run": int(len(f)), "ranked_here": int(len(bb)),
          "max_composite_diff": float((bb.loc[both, "Composite"] - f.loc[both, "Composite"]).abs().max()),
          "ranks_differing": int((bb.loc[both, "Rank"] != f.loc[both, "Rank"]).sum())}
    controls = {"reads_revenue": reads_revenue, "K1_rows_differing_from_the_run": k1, "K2": k2,
                "share_class_lines_set_aside": secondary,
                "K1_pass": bool(reads_revenue) and not any(k1.values()),
                "K2_pass": k2["ranked_by_run"] == k2["ranked_here"] and k2["max_composite_diff"] <= 0.005
                           and k2["ranks_differing"] == 0}
    print(json.dumps(controls, indent=1))
    if len(sys.argv) > 1 and sys.argv[1] == "controls":
        return 0
    if not (controls["K1_pass"] and controls["K2_pass"]):
        print("A control failed: the comparison is not run.")
        return 1

    print('controls pass; reading the filings', file=sys.stderr, flush=True)
    facts = b2._load_facts(ROOT)
    filed_fields = {r["Ticker"]: pit_record.statement_fields(facts, r["Ticker"], AS_OF) for r in recs}
    swapped = [with_revenue(r, filed_fields[r["Ticker"]]) for r in recs]
    print('filed fields read; recomputing metrics', file=sys.stderr, flush=True)
    m_filed = metrics(swapped, cfg)
    print('metrics recomputed; ranking', file=sys.stderr, flush=True)

    def scenario(m: pd.DataFrame) -> pd.DataFrame:
        x = run_metrics.copy()
        for c in reads_revenue:
            x[c] = m[c].reindex(x.index)
        return b2.rank_month(x.reset_index(drop=True), cfg, state)

    ranked = {"filed": scenario(m_filed), "none": scenario(m_none)}
    print('ranked; comparing', file=sys.stderr, flush=True)
    sector = dict(zip(base["Ticker"], base["Sector"]))
    out = {"run": RUN.name, "as_of": str(AS_OF.date()), "facts_newest_filed": str(facts["filed"].max())[:10],
           "controls": controls, "scenarios": {}}
    for name, r in ranked.items():
        m = m_filed if name == "filed" else m_none
        cov = {c: {"base": int(run_metrics[c].notna().sum()), "now": int(m[c].reindex(run_metrics.index).notna().sum())}
               for c in reads_revenue}
        out["scenarios"][name] = {"coverage": cov, "moves": moves(base, r)}
    # Descriptive, added after the first result and changing nothing the criterion reads: how old
    # is the filed revenue quarter beside the quarter Yahoo's statement was for? (Yahoo rounds a
    # period end to the month end, so ten days apart is the same quarter.) And which stocks' filed
    # figure is more than 10% from Yahoo's on any horizon.
    def _days(t):
        y = next((r.get("_rev_q0_date") or r.get("_stmt_date_financials") for r in recs if r["Ticker"] == t), None)
        f = filed_fields[t].get("_rev_q0_date")
        if not y or not f:
            return None
        return int((pd.Timestamp(str(y)[:10]) - pd.Timestamp(str(f)[:10])).days)
    lag = {t: _days(t) for t in filed_fields}
    out["periods"] = {
        "no_filed_record": sorted(t for t, v in filed_fields.items() if not v),
        "no_filed_revenue_quarter": sorted(t for t, v in filed_fields.items() if v and not v.get("_rev_q0_date")),
        "same_quarter": sum(1 for d in lag.values() if d is not None and abs(d) <= 10),
        "filed_one_quarter_behind": sorted(t for t, d in lag.items() if d is not None and 10 < d <= 110),
        "filed_further_behind": {t: d for t, d in sorted(lag.items()) if d is not None and d > 110},
        "filed_ahead": {t: d for t, d in sorted(lag.items()) if d is not None and d < -10},
    }
    out["levels_filed_vs_yahoo"] = levels(recs, swapped, sector)

    far = {}
    for name, field in HORIZONS.items():
        for a, b in zip(recs, swapped):
            y, f = a.get(field), b.get(field)
            if y is not None and f is not None and np.isfinite(y) and np.isfinite(f) and y != 0 and abs(f / y - 1) > 0.10:
                far.setdefault(a["Ticker"], {"sector": sector.get(a["Ticker"], "?")})[name] = round(float(f / y), 3)
    out["over_10pct_on_any_horizon"] = dict(sorted(far.items()))
    fm, cov = out["scenarios"]["filed"]["moves"], out["scenarios"]["filed"]["coverage"]
    c1 = {c: round(cov[c]["now"] / cov[c]["base"], 4) for c in FOUR}
    verdict = {
        "C1_coverage": c1, "C1_pass": all(v >= COVERAGE_MIN for v in c1.values()),
        "C2_pass": (fm["spearman"] >= ORDINARY["spearman_min"] and len(fm["new_top25"]) <= ORDINARY["new_top25_max"]
                    and len(fm["top25_below_40"]) <= ORDINARY["top25_below_40_max"]
                    and fm["median_move"] <= ORDINARY["median_move_max"] and fm["p90_move"] <= ORDINARY["p90_move_max"]),
        "C3_worst_sector": max(fm["sector_median_move"].items(), key=lambda kv: kv[1]),
        "C3_pass": max(fm["sector_median_move"].values()) <= SECTOR_MEDIAN_MAX,
    }
    verdict["all_pass"] = verdict["C1_pass"] and verdict["C2_pass"] and verdict["C3_pass"]
    out["verdict"] = verdict
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    slim = {k: v for k, v in out.items() if k != "levels_filed_vs_yahoo"}
    print(json.dumps(slim, indent=1, default=str)[:6000])
    print(json.dumps({k: {x: v[x] for x in ("yahoo_had", "filed_has", "within_0.5pct", "share", "over_10pct")}
                      for k, v in out["levels_filed_vs_yahoo"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
