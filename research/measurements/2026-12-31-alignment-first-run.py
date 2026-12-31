"""The fiscal-year alignment's first run (changelog 2026-12-30, "a filed fiscal-year revenue is read for
the year the run's other annual lines are on"): its pre-written criterion, read from the run itself.

Unlike 2026-12-30-year-alignment-effect.py this asks Yahoo for nothing: the run under the rule recorded
each stock's annual column date (`_stmt_date_annual`) in its own raw fetch, so the old rule is the same
inputs wired with that field removed. Reproducible from the run folder alone.

    python research/measurements/2026-12-31-alignment-first-run.py [RUN_ID]
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import factor_engine as fe  # noqa: E402
import filed_revenue as fr  # noqa: E402
from run_context import latest_run_dir  # noqa: E402

run = Path(ROOT / "runs" / sys.argv[1]) if len(sys.argv) > 1 else Path(latest_run_dir())
meta = json.loads((run / "meta.json").read_text())
state = (meta.get("factor_engine_stats") or {}).get("filed_revenue") or {}
as_of = pd.Timestamp(state.get("as_of") or meta["start_time"][:10])
print("run", run.name, meta["start_time"], "git", meta.get("git_sha", "")[:7], "as_of", as_of.date())
print("run state: other_year", len(state.get("other_year") or {}), "no_year", len(state.get("no_year") or {}))

raw = pd.read_parquet(run / "00_raw_fetch.parquet")
recs = [{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}
        for r in raw.to_dict("records")]
dated = sum(r.get("_stmt_date_annual") is not None for r in recs)
print("records", len(recs), "with _stmt_date_annual", dated)

facts = fr.load_facts()
old, st0 = fr.wire([{k: v for k, v in r.items() if k != "_stmt_date_annual"} for r in recs], as_of, facts)
new, st1 = fr.wire([dict(r) for r in recs], as_of, facts)
expected = sorted(set(st1.get("other_year") or {}) | set(st1.get("no_year") or {}))
run_set = sorted(set(state.get("other_year") or {}) | set(state.get("no_year") or {}))
print("rewired state equals the run's own:", expected == run_set, expected)
print("old rule: other_year", len(st0.get("other_year") or {}), "no_year", len(st0.get("no_year") or {}))

FY = ("totalRevenue_annual", "totalRevenue_annual_prior", "totalRevenue_3yr_ago", "totalRevenue_prior",
      "_beneish_revenue", "_beneish_revenue_p")
TTM = ("totalRevenue", "_rev_q0", "_rev_q4")


def same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and
                                         ((pd.isna(a) and pd.isna(b)) or a == b))


moved = sorted(o["Ticker"] for o, n in zip(old, new) if any(not same(o.get(k), n.get(k)) for k in FY))
ttm = sorted(o["Ticker"] for o, n in zip(old, new) if any(not same(o.get(k), n.get(k)) for k in TTM))
print("fiscal-year fields moved for", len(moved), "- equals other_year + no_year:", moved == expected)
print("no twelve-month or quarter field moved:", ttm == [], ttm)

mr = pd.Series(dtype=float)
m0 = fe.compute_metrics(old, mr).set_index("Ticker")
m1 = fe.compute_metrics(new, mr).set_index("Ticker")
cols = [c for c in ("beneish_m_score", "piotroski_f_score", "revenue_cagr_3yr", "revenue_growth",
                    "operating_leverage") if c in m0.columns]
diff = sorted(t for t in m0.index if any(not same(m0.at[t, c], m1.at[t, c]) for c in cols))
print("stocks whose", cols, "moved:", len(diff), "- outside the set:", sorted(set(diff) - set(expected)))
for t in diff:
    print(f"  {t:6s} " + "  ".join(f"{c}: {float(m0.at[t, c]):.4f} -> {float(m1.at[t, c]):.4f}"
                                     for c in cols if not same(m0.at[t, c], m1.at[t, c])))

# The run's scored metrics are the new rule's (no drift between this rewiring and what was published).
scored = pd.read_parquet(run / "01_raw_metrics.parquet").set_index("Ticker")
mism = [t for t in expected if t in scored.index and any(
    c in scored.columns and not same(scored.at[t, c], m1.at[t, c])
    and not (pd.notna(scored.at[t, c]) and pd.notna(m1.at[t, c])
             and abs(float(scored.at[t, c]) - float(m1.at[t, c])) < 1e-9) for c in cols)]
print("the 18 as scored in the run equal the new rule's metrics:", mism == [], mism)
