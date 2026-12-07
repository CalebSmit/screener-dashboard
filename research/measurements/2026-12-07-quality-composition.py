"""What does the Quality category measure in this screener, and what does it overlap?

Research note: research/2026-12-07-what-is-quality-for.md (section 6).

Reads the published payload (dashboard_data.js with every shard folded back, so each stock's
metric percentiles are present) and reports, for the generic (non-bank) stocks:

1. each Quality metric's within-sector Spearman correlation with the other Quality metrics,
   with the Risk category score and its two scored inputs (volatility, beta), and with the
   Valuation, Growth and composite scores;
2. each Quality metric's share of the cross-sectional variance of the Quality score
   (weight x covariance with the score / variance of the score - the shares sum to 1 where
   every stock has every metric; renormalised stocks make the sum approximate).

Within-sector: every correlation is computed inside each GICS sector and averaged, weighted by
the sector's number of stocks, because the engine ranks within sector.

Description only. Nothing here is an IC, a return or a backtest; it describes the shape of
today's scores. Run: python research/measurements/2026-12-07-quality-composition.py
Writes the JSON beside this file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import check_run_health as H  # noqa: E402

OUT = Path(__file__).with_suffix(".json")


def read(name: str):
    p = ROOT / name
    return p.read_text(encoding="utf-8") if p.exists() else None


def main() -> int:
    raw = read("dashboard_data.js")
    payload = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    payload = H.fold_shards(payload, read)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    qw = {m: w for m, w in cfg["metric_weights"]["quality"].items() if w}

    rows = []
    for r in payload["table_data"]:
        t = r["Ticker"]
        sd = payload["stock_detail"].get(t, {})
        if sd.get("flags", {}).get("is_bank"):
            continue
        pct = sd.get("pct") or {}
        row = {"Ticker": t, "Sector": r.get("Sector")}
        for k, v in r.items():
            if k.endswith("_score") or k in ("Composite",):
                row[k] = v
        for m in list(qw) + ["volatility", "beta"]:
            row[m] = pct.get(m)
        rows.append(row)
    df = pd.DataFrame(rows)
    score_cols = [c for c in df.columns if c.endswith("_score")]
    targets = list(qw) + ["volatility", "beta"] + score_cols + ["Composite"]
    for c in targets:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    def within_sector_corr(a: str, b: str):
        num = den = 0.0
        for _, g in df.groupby("Sector"):
            x = g[[a, b]].dropna()
            if len(x) < 8:
                continue
            c = x[a].rank().corr(x[b].rank())
            if pd.notna(c):
                num += c * len(x)
                den += len(x)
        return round(num / den, 3) if den else None

    corr = {m: {t: within_sector_corr(m, t) for t in targets if t != m} for m in qw}
    cats = [c for c in score_cols if c.replace("_score", "") in cfg["category_weights"]] \
        if "category_weights" in cfg else [c for c in score_cols if c not in qw]
    quality_vs_categories = {c: within_sector_corr("quality_score", c)
                             for c in cats + ["Composite"] if c != "quality_score"}

    # variance share of each metric in the Quality score, within sector (demeaned by sector)
    share = {}
    q = "quality_score" if "quality_score" in df.columns else next(
        (c for c in score_cols if c.lower().startswith("quality")), None)
    if q:
        d = df.copy()
        for c in list(qw) + [q]:
            d[c] = d[c] - d.groupby("Sector")[c].transform("mean")
        var_q = d[q].var()
        tot_w = sum(qw.values())
        for m, w in qw.items():
            x = d[[m, q]].dropna()
            share[m] = round((w / tot_w) * x[m].cov(x[q]) / var_q, 3) if len(x) else None

    out = {
        "payload_run_timestamp": payload.get("kpis", {}).get("run_timestamp"),
        "n_generic_stocks": int(len(df)),
        "quality_weights": qw,
        "score_columns": score_cols,
        "quality_score_column": q,
        "within_sector_spearman": corr,
        "quality_score_vs_categories": quality_vs_categories,
        "variance_share_of_quality_score": share,
        "coverage": {m: int(df[m].notna().sum()) for m in qw},
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
