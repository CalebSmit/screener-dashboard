"""Where backtest v2's filings-built record is thinner than the live fetch, metric by metric.

The question. With the price-based "free points" already recomputed every month
(``2026-12-03-v2-free-points.py``), the instrument's remaining free gap inside the scored universe
is **coverage**: a filings-only record is missing whatever XBRL tag a company did not use, so a
statement metric the live fetch scores comes out NaN in v2 and the engine renormalises around it
(``plan/research-engine.md`` item 4(d), 2026-10-24: "Exxon files no ``OperatingIncomeLoss`` at all
and is ranked in 1 month of 176"). This sizes that gap before anyone adds tags.

For every statement-based metric with composite weight (``lookahead.NEEDS_POINT_IN_TIME`` plus
``PRICE_RESTATABLE``/``PRICE_DERIVED_HELD`` - which also divide by filed figures - minus v2's
``UNMEASURABLE_METRICS``), on the tickers present in **both**:

* coverage in v2's newest built month and in the newest live run (``runs/<id>/01_raw_metrics``);
* the tickers the live run scores and v2 does not, and for each, which of the record's raw
  statement fields (``pit_record.FIELD_CLASSES['statement']``) are NaN in v2's rebuild of it.

The two dates differ by up to a few months, so a handful of differences are timing (a filing in
between); a field NaN for a company in v2 but present live is almost always a tag the record does
not read. Diagnostic only, reads gitignored caches, writes the JSON beside itself. Not decision-
grade (CLAUDE.md rule 5): it measures what the backtest can compute, not what anything returns.

    python research/measurements/2026-12-03-v2-statement-coverage.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2  # noqa: E402
import lookahead  # noqa: E402
import metric_lineage as ml  # noqa: E402
import pit_record as pr  # noqa: E402
import run_context  # noqa: E402

OUT = Path(__file__).with_suffix(".json")


def main() -> dict:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    weights = {m: w for m, w in lookahead.composite_metric_weights(cfg).items() if w > 0}
    price_only = set(lookahead.RECOMPUTED) | {"residual_momentum", "max_drawdown_1y"}
    metrics = sorted((m for m in weights if m not in backtest_v2.UNMEASURABLE_METRICS
                      and m not in price_only), key=lambda m: -weights[m])

    month_file = sorted((ROOT / "cache" / "v2_metrics").glob("*.parquet"))[-1]
    v2 = pd.read_parquet(month_file).set_index("Ticker")
    run = run_context.latest_run_dir()
    live = pd.read_parquet(Path(run) / "01_raw_metrics.parquet")
    live = live.set_index("Ticker")
    common = sorted(set(v2.index) & set(live.index))

    # A bank-like stock is scored on ``bank_metric_weights`` in the categories that table names,
    # where most of these metrics carry 0 - a gap there changes nothing, so it is not counted.
    bank_cfg = dict(cfg)
    bank_cfg["metric_weights"] = {**cfg["metric_weights"], **(cfg.get("bank_metric_weights") or {})}
    bank_w = lookahead.composite_metric_weights(bank_cfg)
    is_bank = live["_is_bank_like"].fillna(False).astype(bool) if "_is_bank_like" in live else \
        pd.Series(False, index=live.index)

    def w_for(t, m):
        return bank_w.get(m, 0.0) if is_bank.get(t, False) else weights[m]

    rows = []
    for m in metrics:
        a, b = v2.loc[common, m], live.loc[common, m]
        missing = [t for t in common if pd.isna(a[t]) and pd.notna(b[t]) and w_for(t, m) > 0]
        inputs = [row[1] for row in ml.LINEAGE[m]["inputs"]]
        rows.append({"metric": m, "weight": round(weights[m], 3),
                     "v2_coverage": round(float(a.notna().mean()), 3),
                     "live_coverage": round(float(b.notna().mean()), 3),
                     "live_only": len(missing), "v2_only": int((a.notna() & b.isna()).sum()),
                     "lost_weight_points": round(sum(w_for(t, m) for t in missing) / len(common), 3),
                     "lineage_inputs": inputs, "live_only_tickers": missing})

    # Which raw statement fields does v2's own rebuild lack for the live-only tickers? Rebuild the
    # records at the month's own date from the same inputs v2 used.
    inputs = backtest_v2.Inputs.load()
    as_of = pd.Timestamp(month_file.stem)
    gap_tickers = sorted({t for r in rows for t in r["live_only_tickers"]})
    field_missing = collections.Counter()
    by_ticker = {}
    for t in gap_tickers:
        rec, why = backtest_v2.record_at(t, inputs, as_of)
        if rec is None:
            by_ticker[t] = f"no record ({why})"
            continue
        # Bookkeeping fields the live fetch sets and a filings record never does (labels of how a
        # trailing sum was formed, a rejection note) are not inputs and are left out.
        nan = [f for f in pr.FIELD_CLASSES["statement"]
               if not f.endswith(("_labels", "_rejected"))
               and not isinstance(rec.get(f), (list, dict)) and pd.isna(rec.get(f))]
        by_ticker[t] = nan
        field_missing.update(nan)

    result = {
        "v2_month": month_file.stem, "live_run": Path(run).name, "common_tickers": len(common),
        "lost_weight_points_total": round(sum(r["lost_weight_points"] for r in rows), 3),
        "metrics": rows,
        "statement_fields_nan_among_gap_tickers": dict(field_missing.most_common()),
        "gap_tickers": len(gap_tickers),
        "by_ticker": by_ticker,
    }
    OUT.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


if __name__ == "__main__":
    r = main()
    print(f"v2 month {r['v2_month']}, live run {r['live_run']}, {r['common_tickers']} tickers in both")
    print(f"composite weight-points lost to v2-only gaps, averaged over the common tickers: "
          f"{r['lost_weight_points_total']}")
    print(f"{'metric':22s} {'w':>5s} {'v2':>6s} {'live':>6s} {'liveonly':>8s} {'v2only':>6s} {'lost':>6s}")
    for x in r["metrics"]:
        print(f"{x['metric']:22s} {x['weight']:5.2f} {x['v2_coverage']:6.3f} {x['live_coverage']:6.3f} "
              f"{x['live_only']:8d} {x['v2_only']:6d} {x['lost_weight_points']:6.3f}")
    print(f"\n{r['gap_tickers']} tickers scored live on some metric v2 lacks; raw fields NaN in v2 among them:")
    for f, n in list(r["statement_fields_nan_among_gap_tickers"].items())[:25]:
        print(f"  {f:28s} {n}")
