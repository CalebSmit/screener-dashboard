"""Step 2's switch, rehearsed on a real outage run (13:00 scheduled session, 2026-12-09).

research/2026-12-08-revenue-from-the-filings.md was measured on the 2026-12-07 run, which HAD Yahoo's
revenue: the filed figures were swapped in for Yahoo's. The build will meet the opposite case - a run
with no Yahoo revenue at all. The refused 02:00 run of 2026-12-09 (runs/0f4dd9121b4d) is that case.
This applies the production module's own functions to it - ``filed_revenue.switch_state``,
``revenue_for`` and ``apply_filed`` (the reader and the fiscal-year guard that passed G1-G3) - scores
it, and compares its ranking with the page the site shows (the 2026-12-07 run, d6b47dd892a7).

THE CRITERION - written before this ran; it decides nothing about the method (section 9.5 did that),
only whether step 2 as built behaves on the run it exists for:
    S1  switch_state(records)["active"] is True on the outage run, and False on the 12-07 run
    S2  each of the four revenue metrics is available for >= 95% as many stocks as on the 12-07 run
        (the note's C1 bar)
    S3  the trading bot's continuity gate against the published ranking passes unchanged:
        Spearman >= 0.90, <= 8 new top-25 names, <= 3 top-25 names below #40
        (check_run_health's thresholds, CLAUDE.md row 0.5/0.7)
    S4  the guard fails no stock outside the four it failed on 12-07 (CPT, HBAN, IBKR, MTB)
REPORTED, NOT JUDGED: the note's ordinary-day bounds (C2/C3) - this comparison spans a new price
session as well as the switch, so it is not the same comparison.

    python research/measurements/2026-12-09-filed-revenue-switch-on-the-outage-run.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2 as b2          # noqa: E402
import factor_engine as fe        # noqa: E402
import filed_revenue as fr        # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "filed_rescored", ROOT / "research" / "measurements" / "2026-12-08-filed-revenue-rescored.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

OUTAGE = ROOT / "runs" / "0f4dd9121b4d"
PUBLISHED = M.RUN                                  # d6b47dd892a7, the page the site shows
AS_OF = pd.Timestamp("2026-12-09")
GUARDED_ON_1207 = {"CPT", "HBAN", "IBKR", "MTB"}
COVERAGE_MIN = 0.95
GATE = {"spearman_min": 0.90, "new_top25_max": 8, "top25_below_40_max": 3}


def records(run: Path) -> list[dict]:
    raw = pd.read_parquet(run / "00_raw_fetch.parquet")
    return [{k: (None if isinstance(v, float) and v != v and k.endswith("_date") else v) for k, v in r.items()}
            for r in raw.to_dict("records")]


def metrics(run: Path, recs, cfg) -> pd.DataFrame:
    closes = json.loads((run / "market_closes.json").read_text())
    s = pd.Series(closes) if isinstance(closes, dict) else pd.Series(dtype=float)
    try:
        s.index = pd.to_datetime(s.index)
        mr = s.sort_index().pct_change().dropna()
    except Exception:  # noqa: BLE001 - no metric compared here reads the market leg
        mr = pd.Series(dtype=float)
    return b2.metrics_month(recs, cfg, mr, 0.045).set_index("Ticker", drop=False)


def ranked(run: Path, replace: pd.DataFrame | None, cols) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = fe.load_config(run / "config.yaml")
    state = json.loads((run / "effective_weights.json").read_text()).get("momentum_regime") or {}
    rm = pd.read_parquet(run / "01_raw_metrics.parquet").set_index("Ticker", drop=False)
    secondary = list(json.loads((run / "share_classes.json").read_text())["secondary"])
    rm = rm[~rm["Ticker"].isin(secondary)]
    if replace is not None:
        for c in cols:
            rm[c] = replace[c].reindex(rm.index)
    return b2.rank_month(rm.reset_index(drop=True), cfg, state), rm


def main() -> int:
    recs_out, recs_pub = records(OUTAGE), records(PUBLISHED)
    s_out, s_pub = fr.switch_state(recs_out), fr.switch_state(recs_pub)
    filed = fr.revenue_for([r["Ticker"] for r in recs_out], AS_OF)
    switched, report = fr.apply_filed(recs_out, filed)
    cfg = fe.load_config(OUTAGE / "config.yaml")
    m_sw = metrics(OUTAGE, switched, cfg)
    print("switched metrics computed", file=sys.stderr, flush=True)

    base, rm_pub = ranked(PUBLISHED, None, [])
    after, rm_after = ranked(OUTAGE, m_sw, M.FOUR)
    refused, rm_ref = ranked(OUTAGE, None, [])
    mv = M.moves(base, after)
    mv_refused = M.moves(base, refused)
    cov = {c: {"published": int(rm_pub[c].notna().sum()), "switched": int(rm_after[c].notna().sum()),
               "refused_run": int(rm_ref[c].notna().sum())} for c in M.FOUR}
    c = {k: round(v["switched"] / v["published"], 4) for k, v in cov.items()}
    verdict = {
        "S1_state": {"outage": s_out, "published": s_pub},
        "S1_pass": s_out["active"] and not s_pub["active"],
        "S2_coverage": c, "S2_pass": all(v >= COVERAGE_MIN for v in c.values()),
        "S3_pass": (mv["spearman"] >= GATE["spearman_min"] and len(mv["new_top25"]) <= GATE["new_top25_max"]
                    and len(mv["top25_below_40"]) <= GATE["top25_below_40_max"]),
        "S4_guarded": sorted(report["guarded"]),
        "S4_pass": set(report["guarded"]) <= GUARDED_ON_1207,
    }
    verdict["all_pass"] = all(verdict[k] for k in ("S1_pass", "S2_pass", "S3_pass", "S4_pass"))
    out = {"outage_run": OUTAGE.name, "published_run": PUBLISHED.name, "as_of": str(AS_OF.date()),
           "verdict": verdict, "coverage": cov, "guard": report,
           "moves_switched_vs_published": mv,
           "for_comparison_moves_without_revenue_vs_published": {k: mv_refused[k] for k in
               ("spearman", "new_top25", "top25_below_40", "median_move", "p90_move")},
           "ordinary_day_bounds_reported_not_judged": M.ORDINARY}
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
