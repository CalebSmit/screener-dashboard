"""Today's ranking re-scored with the predecessor filings joined (XOM's revenue), offline.

Read-only measurement for the 2026-12-22 proposal. Takes the published run of 2026-12-22
(``RUN``), its records as scored (``00_raw_fetch`` with the run's own ``00_filed_revenue`` laid over,
``filed_revenue.overlay``), and changes one thing: every ticker's revenue fields from
``filed_revenue.revenue_for`` on ``facts.parquet`` joined with ``facts_predecessor.parquet`` (the
proposal in ``research/2026-12-22-xom-revenue-under-its-former-registrant.md``; not what production
reads). Same day, same prices, same config, same momentum regime.

Controls, run first; the comparison is not run if either fails (the 2026-12-08 rescoring's K1/K2):
    K1  compute_metrics on the run's own scored records reproduces its 01_raw_metrics on every
        revenue-reading metric
    K2  rank_month on the run's 01_raw_metrics (less the share-class lines it set aside) reproduces
        its 05_final_scored: every composite within 0.005, every rank identical

Reports: which tickers' revenue fields changed (expected: XOM alone), XOM's metrics, category
scores and rank before and after, and the composite's Spearman against each category before and
after (the brief's exposure lines). Imports the research engine's record layer, which production
may not - this is a measurement.

    python -X utf8 research/measurements/2026-12-22-xom-rescored.py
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
import filed_revenue as fr        # noqa: E402

RUN = ROOT / "runs" / "e62e2ac52c07"
AS_OF = pd.Timestamp("2026-12-22")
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
    cfg = fe.load_config(RUN / "config.yaml")
    state = json.loads((RUN / "effective_weights.json").read_text()).get("momentum_regime") or {}
    raw = fr.overlay(pd.read_parquet(RUN / "00_raw_fetch.parquet"), RUN)
    recs = records(raw)
    run_metrics = pd.read_parquet(RUN / "01_raw_metrics.parquet").set_index("Ticker", drop=False)
    final = pd.read_parquet(RUN / "05_final_scored.parquet")

    m_own = metrics(recs, cfg)
    empty = [{**r, **{k: (None if k.endswith("_date") else np.nan) for k in fr.FIELDS + tuple(fr.BENEISH)}} for r in recs]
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

    facts = fr.load_facts()
    pred = pd.read_parquet(ROOT / "data/sec/pit/facts_predecessor.parquet")[list(facts.columns)]
    filed = fr.revenue_for([r["Ticker"] for r in recs], AS_OF, pd.concat([facts, pred], ignore_index=True))
    swapped, changed = [], []
    for r in recs:
        new = dict(r)
        src = filed.get(r["Ticker"]) or {}
        if not fr.fragment_guard(r, src):
            for k in fr.FIELDS + tuple(fr.BENEISH):
                v = src.get(k)
                new[k] = v if v is not None else (None if k.endswith("_date") else np.nan)
        if any(differs(pd.Series([new.get(k)]), pd.Series([r.get(k)])).iloc[0]
               for k in fr.FIELDS + tuple(fr.BENEISH) if not k.endswith("_date")):
            changed.append(r["Ticker"])
        swapped.append(new)
    m_new = metrics(swapped, cfg)
    x = rm.copy()
    for c in reads_revenue:
        x[c] = m_new[c].reindex(x.index)
    after = b2.rank_month(x.reset_index(drop=True), cfg, state)
    a = after.set_index("Ticker")
    cols = score_cols(bb)
    d = (a.loc[both, "Rank"] - bb.loc[both, "Rank"]).abs()
    out = {
        "run": RUN.name, "revenue_fields_changed": changed,
        "xom_metrics": {c: [None if pd.isna(v) else round(float(v), 4) for v in (rm.loc["XOM", c], x.loc["XOM", c])]
                        for c in reads_revenue},
        "xom_before": {"rank": int(bb.loc["XOM", "Rank"]), "composite": round(float(bb.loc["XOM", "Composite"]), 2),
                       **{c: round(float(bb.loc["XOM", k]), 1) for c, k in cols.items() if k}},
        "xom_after": {"rank": int(a.loc["XOM", "Rank"]), "composite": round(float(a.loc["XOM", "Composite"]), 2),
                      **{c: round(float(a.loc["XOM", k]), 1) for c, k in cols.items() if k}},
        "spearman_composites": round(float(bb.loc[both, "Composite"].corr(a.loc[both, "Composite"], method="spearman")), 5),
        "stocks_whose_rank_moved": int((d > 0).sum()), "max_rank_move": int(d.max()),
        "top25_changed": sorted(set(a.index[a["Rank"] <= 25]) ^ set(bb.index[bb["Rank"] <= 25])),
        "exposure_before": exposures(base), "exposure_after": exposures(after),
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
