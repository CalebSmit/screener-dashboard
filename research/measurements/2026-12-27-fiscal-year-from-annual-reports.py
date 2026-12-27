"""Which stocks the filed-revenue reader dates to a fiscal year that is not one, and what reading the
fiscal year from annual reports only would do to them.

Read-only measurement for ``research/2026-12-27-the-latest-fiscal-year.md``. The rule it tests and the
criteria it reports against were written in that note and committed with this script **before** it
first ran.

The defect: ``filed_revenue.revenue_fields`` (and ``pit_record.statement_fields``, which it is pinned
to) take "the latest fiscal year" as the latest end of any 340-380-day fact for net income or revenue,
**from any form**. A company whose 10-Qs carry trailing-twelve-month columns (Amazon's cash-flow
statement does) gets a quarter-end as its fiscal year, so its fiscal-year revenue, the year before and
three years back are read at dates where no fiscal year ended, and come back empty.

The rule tested (``ANNUAL_ONLY``): the latest fiscal year is the latest end of a 340-380-day fact
**reported in a 10-K or 10-K/A** - the reader's own ``_annual_report`` test, which already decides
which version of a fiscal-year fact wins. Nothing else changes: the trailing twelve months, the
quarters, the concepts and the guard are untouched.

Same run, same prices, same config, same momentum regime as the 2026-12-26 measurement (``RUN``), and
its controls K1-K3; then the reader before and after on every ticker, the fragment guard, each
changed stock's fiscal year against Yahoo's last served figure (run ``YAHOO_RUN``, 2026-12-07, the
last published run before the outage), and the ranking re-scored.

    python -X utf8 research/measurements/2026-12-27-fiscal-year-from-annual-reports.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2 as b2          # noqa: E402
import filed_revenue as fr        # noqa: E402
import factor_engine as fe        # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "rc", ROOT / "research" / "measurements" / "2026-12-26-revenue-concepts.py")
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)

RUN, YAHOO_RUN, AS_OF = rc.RUN, rc.YAHOO_RUN, rc.AS_OF

# The criteria, written in the note's section 3 before this script first ran. Do not edit after.
C1_TOL = 0.05          # a changed fiscal-year figure within 5% of Yahoo's 2026-12-07 figure
C3 = {"spearman_min": 0.993, "new_top25_max": 2, "median_move_max": 7, "p90_move_max": 26}


def latest_end_annual(self, keys, lo, hi):
    """The rule tested: a 340-380-day end counts only when a 10-K or 10-K/A reported it."""
    ends = []
    for k in keys:
        for c in fr.CONCEPTS[k]:
            g = self._rows(c)
            if g is None:
                continue
            g = g[g["days"].between(lo, hi)]
            if lo >= 340:
                g = g[g["form"].str.startswith("10-K")]
            ends.append(g["end"].max())
    ends = [e for e in ends if pd.notna(e)]
    return max(ends) if ends else None


def fy0(facts_t, rule):
    saved = fr._Company.latest_end
    try:
        if rule:
            fr._Company.latest_end = latest_end_annual
        F = fr._Company(facts_t, AS_OF)
        return F.latest_end(("net_income", "revenue"), 340, 380)
    finally:
        fr._Company.latest_end = saved


def main() -> int:
    cfg = fe.load_config(RUN / "config.yaml")
    state = json.loads((RUN / "effective_weights.json").read_text()).get("momentum_regime") or {}
    raw = fr.overlay(pd.read_parquet(RUN / "00_raw_fetch.parquet"), RUN)
    recs = rc.records(raw)
    tickers = [r["Ticker"] for r in recs]
    run_metrics = pd.read_parquet(RUN / "01_raw_metrics.parquet").set_index("Ticker", drop=False)
    final = pd.read_parquet(RUN / "05_final_scored.parquet")

    # ---- 1. controls (as 2026-12-26)
    m_own = rc.metrics(recs, cfg)
    empty = [{**r, **{k: (None if k.endswith("_date") else np.nan) for k in fr.FIELDS + tuple(fr.BENEISH)}}
             for r in recs]
    m_none = rc.metrics(empty, cfg)
    numeric = [c for c in m_own.columns if c in run_metrics.columns and c in fe.METRIC_COLS]
    reads_revenue = [c for c in numeric if rc.differs(m_none[c], m_own[c].reindex(m_none.index)).any()]
    common = m_own.index.intersection(run_metrics.index)
    k1 = {c: int(rc.differs(m_own.loc[common, c], run_metrics.loc[common, c]).sum()) for c in reads_revenue}
    secondary = list(json.loads((RUN / "share_classes.json").read_text())["secondary"])
    rm = run_metrics[~run_metrics["Ticker"].isin(secondary)]
    base = b2.rank_month(rm.reset_index(drop=True), cfg, state)
    f, bb = final.set_index("Ticker"), base.set_index("Ticker")
    both = bb.index.intersection(f.index)
    k2 = {"ranked_by_run": int(len(f)), "ranked_here": int(len(bb)),
          "max_composite_diff": float((bb.loc[both, "Composite"] - f.loc[both, "Composite"]).abs().max()),
          "ranks_differing": int((bb.loc[both, "Rank"] != f.loc[both, "Rank"]).sum())}
    facts = fr.load_facts()
    before = fr.revenue_for(tickers, AS_OF, facts)
    run_filed = pd.read_parquet(RUN / "00_filed_revenue.parquet").set_index("Ticker")
    by_rec = {r["Ticker"]: r for r in recs}
    k3 = 0
    for t in run_filed.index:
        if t in by_rec and fr.fragment_guard(by_rec[t], before.get(t) or {}):
            continue
        for k in ("totalRevenue", "totalRevenue_annual"):
            if rc.differs(pd.Series([run_filed.loc[t, k]]), pd.Series([(before.get(t) or {}).get(k)])).iloc[0]:
                k3 += 1
    ok = (bool(reads_revenue) and not any(k1.values()) and k2["ranked_by_run"] == k2["ranked_here"]
          and k2["max_composite_diff"] <= 0.005 and k2["ranks_differing"] == 0 and k3 == 0)
    print(json.dumps({"reads_revenue": reads_revenue, "K1": k1, "K2": k2, "K3_fields_differing": k3,
                      "controls_pass": ok}, indent=1))
    if not ok:
        print("A control failed: the comparison is not run.")
        return 1

    # ---- 2. the fiscal year each rule dates, every ticker
    by = {t: g for t, g in facts[facts["ticker"].isin(set(tickers))].groupby("ticker")}
    dated = {}
    for t in tickers:
        if t not in by:
            continue
        a, b = fy0(by[t], False), fy0(by[t], True)
        if a != b:
            dated[t] = [None if a is None else str(a.date()), None if b is None else str(b.date())]

    # ---- 3. the reader under the rule
    saved = fr._Company.latest_end
    try:
        fr._Company.latest_end = latest_end_annual
        after_f = fr.revenue_for(tickers, AS_OF, facts)
    finally:
        fr._Company.latest_end = saved

    yahoo = pd.read_parquet(YAHOO_RUN / "00_raw_fetch.parquet").set_index("Ticker")
    keys = [k for k in fr.FIELDS + tuple(fr.BENEISH) if not k.endswith("_date")]
    changed, swapped, unchanged_but_moved = {}, [], []
    for r in recs:
        t = r["Ticker"]
        b, a = before.get(t) or {}, after_f.get(t) or {}
        moved = [k for k in keys if rc.differs(pd.Series([a.get(k)]), pd.Series([b.get(k)])).iloc[0]]
        if moved and t not in dated:
            unchanged_but_moved.append(t)
        guard = fr.fragment_guard(r, a)
        nrec = dict(r)
        if moved:
            if not guard:
                for k in fr.FIELDS + tuple(fr.BENEISH):
                    v = a.get(k)
                    nrec[k] = v if v is not None else (None if k.endswith("_date") else np.nan)
            else:
                for k in fr.FIELDS + tuple(fr.BENEISH):
                    nrec[k] = None if k.endswith("_date") else np.nan
            ya = rc.num(yahoo.loc[t, "totalRevenue_annual"]) if t in yahoo.index else None
            fa = rc.num(a.get("totalRevenue_annual"))
            changed[t] = {
                "fy0_before_after": dated.get(t),
                "fields_moved": moved,
                "before": {k: rc.num(b.get(k)) for k in ("totalRevenue", "totalRevenue_annual",
                                                          "totalRevenue_annual_prior", "totalRevenue_3yr_ago")},
                "after": {k: rc.num(a.get(k)) for k in ("totalRevenue", "totalRevenue_annual",
                                                         "totalRevenue_annual_prior", "totalRevenue_3yr_ago")},
                "yahoo_fy_2026_12_07": ya,
                "after_over_yahoo": (round(fa / ya, 4) if fa and ya else None),
                "guard_fails": guard,
            }
        swapped.append(nrec)

    m_new = rc.metrics(swapped, cfg)
    x = rm.copy()
    for c in reads_revenue:
        x[c] = m_new[c].reindex(x.index)
    # Piotroski reads revenue (signals 8 and 9) - recompute it from the swapped records too
    extra = [c for c in ("piotroski_f_score", "operating_leverage") if c in m_new.columns and c in x.columns
             and c not in reads_revenue]
    for c in extra:
        x[c] = m_new[c].reindex(x.index)
    after = b2.rank_month(x.reset_index(drop=True), cfg, state)
    a = after.set_index("Ticker")
    cols = rc.score_cols(bb)
    d = (a.loc[both, "Rank"] - bb.loc[both, "Rank"]).abs()
    top_b, top_a = set(bb.index[bb["Rank"] <= 25]), set(a.index[a["Rank"] <= 25])
    watched = list(reads_revenue) + extra
    per_stock = {t: {"rank": [int(bb.loc[t, "Rank"]), int(a.loc[t, "Rank"])],
                     "composite": [round(float(bb.loc[t, "Composite"]), 2), round(float(a.loc[t, "Composite"]), 2)],
                     **{c: [round(float(bb.loc[t, k]), 1), round(float(a.loc[t, k]), 1)]
                        for c, k in cols.items() if k and c in ("valuation", "quality", "growth")},
                     "metrics": {c: [None if pd.isna(v) else round(float(v), 4)
                                     for v in (rm.loc[t, c], x.loc[t, c])] for c in watched}}
                 for t in changed if t in bb.index and t in a.index}
    c1 = {t: v["after_over_yahoo"] for t, v in changed.items() if v["after"]["totalRevenue_annual"] is not None}
    c1_fail = sorted(t for t, r in c1.items() if r is None or abs(r - 1) > C1_TOL)
    sp = float(bb.loc[both, "Composite"].corr(a.loc[both, "Composite"], method="spearman"))
    crit = {
        "C1_right_year": {"pass": not c1_fail, "failing": c1_fail, "ratios": c1},
        "C2_only_misdated_move": {"pass": not unchanged_but_moved, "failing": unchanged_but_moved},
        "C3_ordinary_day": {"pass": bool(sp >= C3["spearman_min"] and len(top_a - top_b) <= C3["new_top25_max"]
                                     and not any(a.loc[t, "Rank"] > 40 for t in top_b)
                                     and d.median() <= C3["median_move_max"] and d.quantile(0.9) <= C3["p90_move_max"])},
    }
    out = {
        "run": RUN.name, "as_of": str(AS_OF.date()),
        "fy0_dated_differently": dated, "changed": changed, "per_stock": per_stock,
        "coverage_before_after": {c: [int(rm[c].notna().sum()), int(x[c].notna().sum())] for c in watched},
        "spearman_composites": round(sp, 5),
        "new_top25": sorted(top_a - top_b), "top25_now_below_40": sorted(t for t in top_b if a.loc[t, "Rank"] > 40),
        "median_rank_move": float(d.median()), "p90_rank_move": float(d.quantile(0.9)), "max_rank_move": int(d.max()),
        "stocks_whose_rank_moved": int((d > 0).sum()),
        "exposure_before": rc.exposures(base), "exposure_after": rc.exposures(after),
        "criteria": crit,
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
