"""Experiment 22's comparison, and the 2014 release as a diagnostic (never counted).

Needs data/lab/dm/DM_data_2017_03.tar.gz and DM_data_2014_02.tar.gz (kentdaniel.net/data.php) and
the French files experiment 2 reads. Run from the repo root: python research/measurements/<this file>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import factor_lab as f  # noqa: E402

lib = f.momentum_data()
market = f.market_data(lib["months"])
exp = f.MOMENTUM_CRASHES_AUTHORS
for rel in ("DM_data_2017_03.tar.gz", "DM_data_2014_02.tar.gz"):
    dm = f.momentum_dm_data(lib["months"], release=rel)
    r = f.reproduce_crashes(dm, market, exp)
    print(f"== {rel}: {dm['months'][0]}..{dm['months'][-1]} ({len(dm['months'])} months): "
          f"{r['within']} of {r['total']} within")
    for row in r["rows"]:
        print(f"  {row['key']:14s} paper {row['paper']:>8} here {row['here']:9.3f} diff {row['diff']:+8.3f} "
              f"tol {row['tolerance']:<5} {'within' if row['within'] else 'OUTSIDE'}")
    print("  missed:", r["missed"])
    print("  panic cell:", r["cells"][3], "rest", round(r["rest_mean"], 3))
    if rel.startswith("DM_data_2017"):
        a = f.crash_run(dm, market, "201304", "209912")
        print("  after the paper, panic:", a["cells"][3], "all", a["all_mean"], "months", len(a["months"]))
        s = f.stats([dm["wml"][i] for i, m in enumerate(dm["months"]) if m >= "201304"])
        print("  after the paper, wml stats:", s)
