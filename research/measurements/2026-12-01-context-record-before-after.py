"""The context record under the old return (two logs' closes divided) and the new one, and what the
12-04 expected-move reading would have been handed. Read-only.
Run: python research/measurements/2026-12-01-context-record-before-after.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import context_eval as ce  # noqa: E402

logs = ce.load_logs()
raw = {f.stem: pd.read_parquet(f).set_index("Ticker")["_ctx_last_close"]
       for f in sorted((ROOT / "data/context_log").glob("*.parquet"))}
panel = ce.load_panel(logs)
new = ce.daily_ics(logs, panel)
rows, sndk = [], []
for d in sorted(logs):
    f = ce._forward_date(sorted(logs), d)
    if f is None:
        continue
    fwd = raw[f] / raw[d] - 1
    sndk.append((d, f, fwd.get("SNDK")))
    a = logs[d].set_index("Ticker")
    for s in ce.SIGNALS:
        pair = pd.DataFrame({"x": a[s], "y": fwd}).dropna()
        if len(pair) >= ce.MIN_STOCKS and pair["x"].nunique() >= 3:
            rows.append((d, s, pair["x"].rank().corr(pair["y"].rank()), len(pair)))
old = pd.DataFrame(rows, columns=["date", "signal", "ic", "n"]).dropna()
m = old.merge(new, on=["date", "signal"], suffixes=("_old", "_new"), how="outer")
print("observations old/new:", len(old), len(new), " readings per date lost:", (m.n_old - m.n_new).describe()[["min", "max"]].to_dict())
print((m.groupby("signal")[["ic_old", "ic_new"]].mean()).round(4))
d = (m.ic_old - m.ic_new).abs()
print("largest single-day IC move:", m.loc[d.idxmax()].to_dict())
print("sign of the mean changed:", [s for s, g in m.groupby("signal") if g.ic_old.mean() * g.ic_new.mean() < 0])
print("SNDK, old return:", [(a, b, None if c != c else round(c, 4)) for a, b, c in sndk])
a4 = logs["2026-11-04"].set_index("Ticker")
print("2026-11-04 expected-move readings:", int(a4["options_expected_move"].notna().sum()),
      "SNDK's:", a4.loc["SNDK", "options_expected_move"], "rank", a4["options_expected_move"].rank(ascending=False)["SNDK"])
