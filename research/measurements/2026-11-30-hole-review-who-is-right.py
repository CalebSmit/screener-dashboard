"""Where the trailing statement and four summed quarters disagree, which one do the filings back?

Reads 2026-11-30-hole-review-every-line.json (run that first) and the SEC cache. Read-only.
"""
import importlib.util, json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import sec_crosscheck as X
from sec_fundamentals import FACTS_PATH
HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("hole", HERE / "2026-11-30-hole-in-the-quarters.py")
hole = importlib.util.module_from_spec(spec); spec.loader.exec_module(hole)
d = json.loads((HERE / "2026-11-30-hole-review-every-line.json").read_text(encoding="utf-8"))
src = json.loads((HERE / "2026-11-30-hole-in-the-quarters.json").read_text(encoding="utf-8"))
ctl = dict((r["ticker"], r) for r in src["control"])
facts = pd.read_parquet(FACTS_PATH)
by = dict(tuple(facts[facts["form"].isin(X.FORMS)].groupby("ticker")))
C = dict(totalRevenue=("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"),
         grossProfit=("GrossProfit",), ebit=("OperatingIncomeLoss",), netIncome=("NetIncomeLoss", "ProfitLoss"),
         incomeTaxExpense=("IncomeTaxExpenseBenefit",),
         operatingCashFlow=("NetCashProvidedByUsedInOperatingActivities",),
         capex=("PaymentsToAcquirePropertyPlantAndEquipment",))
# a quarter not yet published makes the engine's figure older by design: not a disagreement
real = [r for r in d["control"] if ctl[r["ticker"]]["net income"].get("hole_at") == []]
print("controls with four published quarters:", len(real))
SCORED = ["totalRevenue", "grossProfit", "ebit", "netIncome", "incomeTaxExpense", "pretaxIncome",
          "operatingCashFlow", "capex", "da_cf"]
anyoff = set()
for f in SCORED:
    n = ok = ok2 = 0
    for r in real:
        x = r["lines"][f]
        if x["sum4"] and x["trailing"] is not None:
            g = abs(x["trailing"] - x["sum4"]) / abs(x["sum4"])
            n += 1; ok += g <= .005; ok2 += g <= .02
            if g > .005: anyoff.add(r["ticker"])
    print(f"{f:18s} within 0.5% {ok}/{n} = {ok/n:.1%}   within 2% {ok2}/{n}")
print("stocks off on at least one scored line:", len(anyoff), "of", len(real), sorted(anyoff))
t_right = s_right = 0
for r in real:
    for f, cs in C.items():
        x = r["lines"][f]
        if not x["sum4"] or x["trailing"] is None or abs(x["trailing"] - x["sum4"]) / abs(x["sum4"]) <= .005:
            continue
        v = hole.filed_ttm(by.get(r["ticker"]), cs, pd.Timestamp(ctl[r["ticker"]]["net income"]["trailing_end"]))
        if f == "capex" and v: v = -abs(v)
        if not v:
            print(f"  {r['ticker']} {f}: no filed twelve months"); continue
        a, b = abs(x["trailing"] / v - 1), abs(x["sum4"] / v - 1)
        t_right += a < b; s_right += b < a
        print(f"  {r['ticker']} {f}: trailing {a:.2%} from the filing, four quarters {b:.2%}")
print("nearer the filing: trailing", t_right, "four quarters", s_right)
