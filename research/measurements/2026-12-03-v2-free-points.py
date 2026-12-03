"""Does backtest v2 already recompute "the 34.1 free points" every month?

The question. ``plan/backtest-v2.md`` (written 2026-10-01, before ``backtest_v2.py`` existed) says
the cheapest honest improvement to the backtest is the composite weight that is "free to fix":
``lookahead.PRICE_RESTATABLE`` (restatable from one month-end price) plus
``lookahead.PRICE_DERIVED_HELD`` (a function of a price history). CLAUDE.md priority 3 and
``OWNER_FOCUS.md``'s 2026-12-01 item still name it as the *next* step. ``backtest_v2.py`` was built
on 2026-10-15 and its docstring says it values every month at that month's close and runs the live
fetch's own ``price_history_fields`` on each month's daily history. If so the step is done and the
queue names finished work. This script checks it on the built months rather than on the docstring.

For every metric carrying composite weight under the live ``config.yaml``:

* its look-ahead bucket and composite weight (``lookahead.composite_metric_weights``);
* whether v2 scores it at all (``backtest_v2.UNMEASURABLE_METRICS`` -> weight 0);
* over the months in ``cache/v2_metrics/`` (one parquet per month-end): median coverage, and the
  share of (ticker, month -> next month) pairs, both non-null, whose value **changed**. A metric
  frozen from one snapshot changes in ~0% of pairs; a price-based one recomputed monthly changes in
  nearly all; a statement-based one changes about when a new filing lands (~1 month in 3).

Diagnostic only, reads gitignored caches, writes the JSON beside itself. Not decision-grade
(CLAUDE.md rule 5): it measures what the backtest *computes*, not what anything returns.

    python research/measurements/2026-12-03-v2-free-points.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2  # noqa: E402
import lookahead  # noqa: E402

MONTHS = ROOT / "cache" / "v2_metrics"
OUT = Path(__file__).with_suffix(".json")


def bucket_of(metric: str) -> str:
    for name, members in lookahead.BUCKETS.items():
        if metric in members:
            return name
    return "unclassified"


def main() -> dict:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    weights = {m: w for m, w in lookahead.composite_metric_weights(cfg).items() if w > 0}
    files = sorted(p for p in MONTHS.glob("*.parquet"))
    if not files:
        raise SystemExit(f"MISSING DATA: no months in {MONTHS}")
    cols = ["Ticker"] + sorted(weights)
    frames = []
    for p in files:
        d = pd.read_parquet(p)
        d = d[[c for c in cols if c in d.columns]].copy()
        d["month"] = p.stem
        frames.append(d)
    panel = pd.concat(frames, ignore_index=True)
    months = sorted(panel["month"].unique())
    nxt = dict(zip(months, months[1:]))

    rows = []
    for m, w in sorted(weights.items(), key=lambda kv: (bucket_of(kv[0]), -kv[1])):
        scored = m not in backtest_v2.UNMEASURABLE_METRICS
        rec = {"metric": m, "bucket": bucket_of(m), "weight": round(w, 3), "v2_scores_it": scored}
        if m in panel.columns:
            cov = panel.groupby("month")[m].apply(lambda s: s.notna().mean())
            a = panel[["Ticker", "month", m]].dropna()
            b = a.assign(month=a["month"].map(nxt)).dropna(subset=["month"])
            pairs = a.merge(b, on=["Ticker", "month"], suffixes=("_next", "_prev"))
            changed = ~np.isclose(pairs[m + "_next"], pairs[m + "_prev"], rtol=1e-9, atol=0)
            # A frozen metric keeps one value for a ticker across all its months; count tickers
            # with more than 12 non-null months and a single distinct value.
            per = a.groupby("Ticker")[m].agg(["nunique", "size"])
            rec["frozen_tickers"] = int(((per["nunique"] == 1) & (per["size"] > 12)).sum())
            rec.update(median_coverage=round(float(cov.median()), 3),
                       min_coverage=round(float(cov.min()), 3),
                       pairs=int(len(pairs)),
                       share_changed_month_to_month=round(float(changed.mean()), 3) if len(pairs) else None)
        else:
            rec.update(median_coverage=None, min_coverage=None, pairs=0,
                       share_changed_month_to_month=None, frozen_tickers=None)
        # Recomputed per month: v2 scores it, it has values, and no ticker is frozen. (A trailing
        # drawdown legitimately repeats month to month while its peak and trough stay in the
        # window, so "changed" alone is not the test.)
        rec["recomputed_per_month"] = bool(scored and rec["pairs"] and rec["frozen_tickers"] == 0)
        rows.append(rec)

    free = [r for r in rows if r["bucket"] in ("price_restatable", "price_derived_held")]
    free_total = round(sum(r["weight"] for r in free), 3)
    free_recomputed = round(sum(r["weight"] for r in free if r["recomputed_per_month"]), 3)
    free_not = [r["metric"] for r in free if not r["recomputed_per_month"]]
    result = {
        "months": [months[0], months[-1], len(months)],
        "weight_buckets": lookahead.weight_buckets(cfg),
        "free_points_total": free_total,
        "free_points_recomputed_monthly_in_v2": free_recomputed,
        "free_points_not_recomputed": free_not,
        "v2_weight_zero": round(sum(r["weight"] for r in rows if not r["v2_scores_it"]), 3),
        "metrics": rows,
    }
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    r = main()
    print(f"months {r['months']}")
    print(f"free points {r['free_points_total']}: recomputed monthly in v2 {r['free_points_recomputed_monthly_in_v2']}; "
          f"not: {r['free_points_not_recomputed']}")
    print(f"weight v2 sets to 0 (no free history): {r['v2_weight_zero']}")
    print(f"{'metric':24s} {'bucket':20s} {'w':>6s} {'v2':>3s} {'frozen':>6s} {'cov':>6s} {'min':>6s} {'changed':>8s}")
    for x in r["metrics"]:
        print(f"{x['metric']:24s} {x['bucket']:20s} {x['weight']:6.2f} {'y' if x['v2_scores_it'] else 'n':>3s} "
              f"{x['frozen_tickers'] if x['frozen_tickers'] is not None else '-':>6} "
              f"{x['median_coverage'] if x['median_coverage'] is not None else '-':>6} "
              f"{x['min_coverage'] if x['min_coverage'] is not None else '-':>6} "
              f"{x['share_changed_month_to_month'] if x['share_changed_month_to_month'] is not None else '-':>8}")
