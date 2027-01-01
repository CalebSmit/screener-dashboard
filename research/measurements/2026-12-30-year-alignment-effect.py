"""What reading the filed fiscal year Yahoo's annual statement is on does to the newest run's metrics
(2026-12-30 13:00, the decision in research/2026-12-30-filed-and-yahoo-fiscal-years.md).

Reads the newest run's raw fetch, asks Yahoo for each stock's annual income-statement column (the
fetch's own `_populated_columns` rule, so the date is the one `_stmt_val(fins, ..., 0)` reads), then
wires filed revenue twice - without the dates (the rule before) and with them - and computes the
metrics both ways. Prints the stocks whose fiscal-year revenue fields changed and what moved.
Reads Yahoo live: a dated observation.

    python research/measurements/2026-12-30-year-alignment-effect.py
"""
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import factor_engine as fe  # noqa: E402
import filed_revenue as fr  # noqa: E402
from run_context import latest_run_dir  # noqa: E402

AS_OF = pd.Timestamp("2026-12-30")
run = latest_run_dir()
raw = pd.read_parquet(Path(run) / "00_raw_fetch.parquet")
recs = [{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}
        for r in raw.to_dict("records")]
print("run", run, len(recs), "records")


def annual_end(t):
    try:
        f = yf.Ticker(t).financials
        cols = fe._populated_columns(f) if f is not None and not f.empty else []
        return t, str(pd.Timestamp(cols[0]).date()) if cols else None
    except Exception:
        return t, None


with ThreadPoolExecutor(4) as ex:
    ends = dict(ex.map(annual_end, [r["Ticker"] for r in recs]))
print("annual dates read:", sum(v is not None for v in ends.values()))

facts = fr.load_facts()
before, st0 = fr.wire([dict(r) for r in recs], AS_OF, facts)
after, st1 = fr.wire([{**r, "_stmt_date_annual": ends.get(r["Ticker"])} for r in recs], AS_OF, facts)
print("switch active:", st1.get("active"), "source:", st1.get("source"))
print("other_year:", len(st1.get("other_year", {})), st1.get("other_year"))
print("no_year:", st1.get("no_year"))
print("guarded before/after:", sorted(st0.get("guarded", {})), sorted(st1.get("guarded", {})))

FY = ("totalRevenue_annual", "totalRevenue_annual_prior", "totalRevenue_3yr_ago", "totalRevenue_prior",
      "_beneish_revenue", "_beneish_revenue_p")
TTM = ("totalRevenue", "_rev_q0", "_rev_q4")


def same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and
                                         ((pd.isna(a) and pd.isna(b)) or a == b))


moved = sorted(b["Ticker"] for b, a in zip(before, after) if any(not same(b.get(k), a.get(k)) for k in FY))
ttm_moved = sorted(b["Ticker"] for b, a in zip(before, after) if any(not same(b.get(k), a.get(k)) for k in TTM))
expected = sorted(set(st1.get("other_year", {})) | set(st1.get("no_year", {})))
print("fiscal-year fields moved for", len(moved), moved)
print("criterion 1 - moved == other_year + no_year:", moved == expected)
print("criterion 2 - no twelve-month or quarter field moved:", ttm_moved == [], ttm_moved)

mr = pd.Series(dtype=float)
m0 = fe.compute_metrics(before, mr).set_index("Ticker")
m1 = fe.compute_metrics(after, mr).set_index("Ticker")
cols = [c for c in ("beneish_m_score", "piotroski_f_score", "revenue_cagr_3yr", "revenue_growth",
                    "operating_leverage") if c in m0.columns]
diff = [t for t in m0.index if any(not same(m0.at[t, c], m1.at[t, c]) for c in cols)]
print("criterion 3 - stocks whose", cols, "moved:", len(diff), "outside the set:",
      sorted(set(diff) - set(expected)))
for t in sorted(diff):
    print(f"  {t:6s} " + "  ".join(f"{c}: {float(m0.at[t, c]):.4f} -> {float(m1.at[t, c]):.4f}" for c in cols
                                     if not same(m0.at[t, c], m1.at[t, c])))
