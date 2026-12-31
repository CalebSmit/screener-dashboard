"""The 2026-12-31 ranking re-scored under the rule before the fiscal-year alignment, offline - the
alignment's exposure shift on one closing session (changelog 2026-12-30; prompts/nightly.md section 3
asks for `exposure_shift` on pages reading the same session, and the run before the change read another).

Takes the first published run under the rule (``RUN``), its records as scored (``00_raw_fetch`` with
the run's own ``00_filed_revenue`` laid over), and changes one thing: the filed revenue wired without
``_stmt_date_annual`` - the rule before 2026-12-30 13:00. Same day, same prices, same config, same
momentum regime. The method and both controls are 2026-12-22-xom-rescored.py's:

    K1  compute_metrics on the run's own scored records reproduces its 01_raw_metrics on every
        revenue-reading metric
    K2  rank_month on the run's 01_raw_metrics (less the share-class lines it set aside) reproduces
        its 05_final_scored: every composite within 0.005, every rank identical

Reports the eighteen stocks' ranks under each rule, the ranking's Spearman, and the composite's
Spearman against each category before and after (the brief's exposure lines). Imports the research
engine's record layer, which production may not - this is a measurement.

    python -X utf8 research/measurements/2026-12-31-alignment-rescored.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import backtest_v2 as b2          # noqa: E402
import factor_engine as fe        # noqa: E402
import filed_revenue as fr        # noqa: E402

RUN = ROOT / "runs" / "ed9891f4c920"
CATS = ("valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment")


def records(raw: pd.DataFrame) -> list[dict]:
    return [{k: (None if isinstance(v, float) and np.isnan(v) and k.endswith("_date") else v)
             for k, v in rec.items()} for rec in raw.to_dict("records")]


def metrics(recs, cfg):
    closes = json.loads((RUN / "market_closes.json").read_text())
    s = pd.Series(closes) if isinstance(closes, dict) else pd.Series(dtype=float)
    try:
        s.index = pd.to_datetime(s.index)
        mr = s.sort_index().pct_change().dropna()
    except Exception:  # noqa: BLE001 - no revenue-reading metric reads the market leg
        mr = pd.Series(dtype=float)
    return b2.metrics_month(recs, cfg, mr, 0.045).set_index("Ticker", drop=False)


def differs(a, b):
    a, b = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    both = a.notna() & b.notna()
    return (a.notna() != b.notna()) | (both & ((a - b).abs() / b.abs().clip(lower=1e-12) > 1e-9))


def score_cols(df):
    return {c: next((k for k in df.columns if k.lower() == f"{c}_score"), None) for c in CATS}


def exposures(r):
    cols = score_cols(r)
    return {c: round(float(r["Composite"].corr(r[k], method="spearman")), 4) for c, k in cols.items() if k}


def main() -> int:
    meta = json.loads((RUN / "meta.json").read_text())
    as_of = pd.Timestamp(meta["factor_engine_stats"]["filed_revenue"]["as_of"])
    cfg = fe.load_config(RUN / "config.yaml")
    state = json.loads((RUN / "effective_weights.json").read_text()).get("momentum_regime") or {}
    raw = pd.read_parquet(RUN / "00_raw_fetch.parquet")
    recs = records(fr.overlay(raw, RUN))
    run_metrics = pd.read_parquet(RUN / "01_raw_metrics.parquet").set_index("Ticker", drop=False)
    final = pd.read_parquet(RUN / "05_final_scored.parquet")

    m_own = metrics(recs, cfg)
    empty = [{**r, **{k: (None if k.endswith("_date") else np.nan) for k in fr.FIELDS + tuple(fr.BENEISH)}}
             for r in recs]
    m_none = metrics(empty, cfg)
    numeric = [c for c in m_own.columns if c in run_metrics.columns and c in fe.METRIC_COLS]
    reads_revenue = [c for c in numeric if differs(m_none[c], m_own[c].reindex(m_none.index)).any()]
    common = m_own.index.intersection(run_metrics.index)
    k1 = {c: int(differs(m_own.loc[common, c], run_metrics.loc[common, c]).sum()) for c in reads_revenue}
    secondary = list(json.loads((RUN / "share_classes.json").read_text())["secondary"])
    rm = run_metrics[~run_metrics["Ticker"].isin(secondary)]
    base = b2.rank_month(rm.reset_index(drop=True), cfg, state)
    f, bb = final.set_index("Ticker"), base.set_index("Ticker")
    both = bb.index.intersection(f.index)
    k2 = {"ranked_by_run": int(len(f)), "ranked_here": int(len(bb)),
          "max_composite_diff": float((bb.loc[both, "Composite"] - f.loc[both, "Composite"]).abs().max()),
          "ranks_differing": int((bb.loc[both, "Rank"] != f.loc[both, "Rank"]).sum())}
    ok = (bool(reads_revenue) and not any(k1.values()) and k2["ranked_by_run"] == k2["ranked_here"]
          and k2["max_composite_diff"] <= 0.005 and k2["ranks_differing"] == 0)
    print(json.dumps({"reads_revenue": reads_revenue, "K1": k1, "K2": k2, "controls_pass": ok}, indent=1))
    if not ok:
        print("A control failed: the comparison is not run.")
        return 1

    # The rule before: the same raw fetch wired without the annual column's date.
    old, st0 = fr.wire([{k: v for k, v in r.items() if k != "_stmt_date_annual"} for r in records(raw)],
                       as_of, fr.load_facts())
    m_old = metrics(old, cfg)
    changed = sorted(t for t in m_old.index if t in m_own.index and
                     differs(m_old.loc[[t], reads_revenue].T.iloc[:, 0],
                             m_own.loc[[t], reads_revenue].T.iloc[:, 0]).any())
    x = rm.copy()
    for c in reads_revenue:
        x[c] = m_old[c].reindex(x.index)
    before = b2.rank_month(x.reset_index(drop=True), cfg, state)   # the old rule
    a, b = bb, before.set_index("Ticker")                         # a = as published (the rule)
    d = (a.loc[both, "Rank"] - b.loc[both, "Rank"])
    out = {
        "run": RUN.name, "as_of": str(as_of.date()), "metrics_changed_for": changed,
        "ranks_old_rule_to_rule": {t: [int(b.loc[t, "Rank"]), int(a.loc[t, "Rank"])] for t in changed if t in both},
        "spearman_composites": round(float(b.loc[both, "Composite"].corr(a.loc[both, "Composite"],
                                                                          method="spearman")), 5),
        "stocks_whose_rank_moved": int((d != 0).sum()), "max_rank_move": int(d.abs().max()),
        "top25_changed": sorted(set(a.index[a["Rank"] <= 25]) ^ set(b.index[b["Rank"] <= 25])),
        "exposure_old_rule": exposures(before), "exposure_rule": exposures(base),
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
