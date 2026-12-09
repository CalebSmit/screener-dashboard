"""Condition 2 of research/2026-12-08-revenue-from-the-filings.md: the ONE revised guard of section 9.3.

THIS FILE (13:00 scheduled session, 2026-12-09) is a copy of
2026-12-09-filed-revenue-fragment-guard.py with only what the note's section 9.3 specified changed,
committed before it was run:
    NOW_LINES   = ("_gp_a0", "ebit_annual", "_ni_a0")        - the fiscal-year lines only
    PRIOR_LINES = ("_gp_a1", "ebit_prior", "_ni_a1")
    guard_fails  no longer compares trailing-twelve-month revenue at all
G1-G3 are unchanged (the constants below and those imported from the 2026-12-08 script). Section 9.3:
if this fails, the proposal fails condition 2 and is REFUSED, with no third guard. The text below is
the first guard's header, kept as it was; where it names trailing lines, read the three changes above.

The second reader's measurement (scheduled session, 2026-12-09). The note proposed reading every
stock's revenue from its SEC filings while Yahoo serves no "Total Revenue", and found that the
research engine's rule (the largest of six us-gaap revenue tags) returns a fragment for some
companies - Camden 0.008 of its revenue, M&T 0.17, Huntington 0.19 - because the top line is tagged
outside the six. Its section 6 condition 2: "some rule, reading only what the run has, that leaves a
stock's revenue metrics empty and explained rather than computed on a fragment. It must catch CPT,
MTB and HBAN at least, and C1-C3 must be re-measured with it in place and still hold. If no such rule
can be written without Yahoo's old figure to compare with, that is a finding, and the proposal fails
on it." The note's author deliberately did not write the guard; this file is a different reader's.

THE GUARD - written before it was run against anything
    Revenue is the top line: no company's revenue is smaller than its gross profit, its operating
    income, its pretax income or its net income for the same year. A filed figure smaller than any
    of those lines (as Yahoo still serves them during the outage) is not the company's revenue.
    So, for each stock:
        R_now   = the largest positive value among Yahoo's grossProfit, _gp_a0, ebit, ebit_annual,
                  pretaxIncome, netIncome, _ni_a0 (the run's own record)
        R_prior = the largest positive value among grossProfit_prior, _gp_a1, ebit_prior,
                  netIncome_prior, _ni_a1
        The stock FAILS the guard if its filed latest-fiscal-year or trailing-twelve-month revenue
        is below R_now, or its filed prior-year revenue is below R_prior (each comparison only where
        both figures exist).
    A stock that fails has ALL its revenue fields left empty (the nine, and Beneish's two) - so
    its four revenue metrics are unscored and say why, exactly as a stock with no filed revenue is.
    It never falls back to Yahoo (there is nothing to fall back to) and is never partly filled.
    Inputs it reads: the filed figures and Yahoo's profit lines from the same run. Before this was
    written it was checked (and only this) that those seven-plus-five Yahoo lines are still served:
    the refused 02:00 run of 2026-12-09 (runs/0f4dd9121b4d) has each of them for exactly as many
    stocks as the 2026-12-07 run (grossProfit 449, pretaxIncome 501, ebit 475, netIncome 503, ...),
    while totalRevenue and totalRevenue_annual are 0.
    It has no referee for the three-years-ago figure; what that misses is reported (Fifth Third).

THE CRITERION - written 2026-12-09 before the guard was run; failing any one = the proposal fails
condition 2 as the note wrote it, and no second guard is tried in this session
    G1  it fails CPT, MTB and HBAN
    G2  false alarms: at most 5 stocks fail it whose filed figure is within 10% of Yahoo's 2026-12-07
        figure on every horizon where both exist (Yahoo's old figure is the judge here only; the
        guard itself never reads it)
    G3  C1, C2 and C3 of the 2026-12-08 criterion (thresholds unchanged, imported from that file)
        still hold for `guarded` against `base`

ALSO REPORTED, NOT PART OF THE CRITERION
    every stock the guard fails, with its filed/Yahoo ratios; which of the 2026-12-08 run's 33
    stocks over 10% on some horizon it fails and which it lets through; Fifth Third and Interactive
    Brokers by name (a three-years-ago fragment; a net-of-interest line the note called definitional)

    python research/measurements/2026-12-09-filed-revenue-fragment-guard.py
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
import factor_engine as fe        # noqa: E402
import pit_record                 # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "filed_rescored", ROOT / "research" / "measurements" / "2026-12-08-filed-revenue-rescored.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

NOW_LINES = ("_gp_a0", "ebit_annual", "_ni_a0")
PRIOR_LINES = ("_gp_a1", "ebit_prior", "_ni_a1")
MUST_CATCH = ("CPT", "MTB", "HBAN")
FALSE_ALARM_MAX = 5


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def referee(rec: dict, lines) -> float | None:
    vals = [x for x in (_num(rec.get(k)) for k in lines) if x is not None and x > 0]
    return max(vals) if vals else None


def guard_fails(rec: dict, filed: dict) -> list[str]:
    """The reasons a stock's filed revenue fails the guard (empty list = passes)."""
    why = []
    r_now, r_prior = referee(rec, NOW_LINES), referee(rec, PRIOR_LINES)
    for field, ref, label in (("totalRevenue_annual", r_now, "latest fiscal year"),
                              ("totalRevenue_annual_prior", r_prior, "the year before")):
        f = _num((filed or {}).get(field))
        if f is not None and ref is not None and f < ref:
            why.append(f"{label}: filed {f:,.0f} < profit line {ref:,.0f}")
    return why


def main() -> int:
    run = M.RUN
    cfg = fe.load_config(run / "config.yaml")
    state = json.loads((run / "effective_weights.json").read_text()).get("momentum_regime") or {}
    recs = M.records()
    run_metrics = pd.read_parquet(run / "01_raw_metrics.parquet").set_index("Ticker", drop=False)
    secondary = list(json.loads((run / "share_classes.json").read_text())["secondary"])
    m_own = M.metrics(recs, cfg)
    m_none = M.metrics([M.with_revenue(r, None) for r in recs], cfg)
    numeric = [c for c in m_own.columns if c in run_metrics.columns and c in fe.METRIC_COLS]
    reads_revenue = [c for c in numeric if M.differs(m_none[c], m_own[c].reindex(m_none.index)).any()]
    run_metrics = run_metrics[~run_metrics["Ticker"].isin(secondary)]
    base = b2.rank_month(run_metrics.reset_index(drop=True), cfg, state)
    print("base ranked", file=sys.stderr, flush=True)

    facts = b2._load_facts(ROOT)
    filed = {r["Ticker"]: pit_record.statement_fields(facts, r["Ticker"], M.AS_OF) for r in recs}
    fails = {r["Ticker"]: w for r in recs if (w := guard_fails(r, filed[r["Ticker"]]))}
    guarded = [M.with_revenue(r, None if r["Ticker"] in fails else filed[r["Ticker"]]) for r in recs]
    m_g = M.metrics(guarded, cfg)
    print("guarded metrics computed", file=sys.stderr, flush=True)
    x = run_metrics.copy()
    for c in reads_revenue:
        x[c] = m_g[c].reindex(x.index)
    ranked = b2.rank_month(x.reset_index(drop=True), cfg, state)
    mv = M.moves(base, ranked)
    cov = {c: {"base": int(run_metrics[c].notna().sum()), "now": int(m_g[c].reindex(run_metrics.index).notna().sum())}
           for c in reads_revenue}

    ratios = {}
    for r in recs:
        t = r["Ticker"]
        ratios[t] = {}
        for name, field in M.HORIZONS.items():
            y, f = _num(r.get(field)), _num((filed[t] or {}).get(field))
            if y and f is not None:
                ratios[t][name] = round(f / y, 3)
    far_any = {t for t, d in ratios.items() if any(abs(v - 1) > 0.10 for v in d.values())}
    clean = {t for t, d in ratios.items() if d and all(abs(v - 1) <= 0.10 for v in d.values())}
    false_alarms = sorted(t for t in fails if t in clean)

    c1 = {c: round(cov[c]["now"] / cov[c]["base"], 4) for c in M.FOUR}
    o = M.ORDINARY
    verdict = {
        "G1_caught": {t: t in fails for t in MUST_CATCH},
        "G1_pass": all(t in fails for t in MUST_CATCH),
        "G2_false_alarms": false_alarms,
        "G2_pass": len(false_alarms) <= FALSE_ALARM_MAX,
        "C1_coverage": c1, "C1_pass": all(v >= M.COVERAGE_MIN for v in c1.values()),
        "C2_pass": (mv["spearman"] >= o["spearman_min"] and len(mv["new_top25"]) <= o["new_top25_max"]
                    and len(mv["top25_below_40"]) <= o["top25_below_40_max"]
                    and mv["median_move"] <= o["median_move_max"] and mv["p90_move"] <= o["p90_move_max"]),
        "C3_worst_sector": max(mv["sector_median_move"].items(), key=lambda kv: kv[1]),
        "C3_pass": max(mv["sector_median_move"].values()) <= M.SECTOR_MEDIAN_MAX,
    }
    verdict["G3_pass"] = verdict["C1_pass"] and verdict["C2_pass"] and verdict["C3_pass"]
    verdict["all_pass"] = verdict["G1_pass"] and verdict["G2_pass"] and verdict["G3_pass"]
    out = {
        "run": run.name, "as_of": str(M.AS_OF.date()), "verdict": verdict,
        "moves_guarded_vs_base": mv, "coverage": cov,
        "failed_the_guard": {t: {"why": w, "ratios": ratios.get(t)} for t, w in sorted(fails.items())},
        "over_10pct_caught": sorted(far_any & set(fails)),
        "over_10pct_let_through": {t: ratios[t] for t in sorted(far_any - set(fails))},
        "named": {t: {"failed": t in fails, "ratios": ratios.get(t)} for t in ("FITB", "IBKR")},
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, default=str)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
