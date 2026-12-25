"""Bucketing step 4, measured before choosing (2026-12-24; plan/universe-expansion.md phase 1). Read-only.

The Reporting soon panel's "Last quarter" column reads `eq4` (in the detail shard). Since step 3 the
shard is one file per bucket, so opening the panel fetches the bucket file of every row it shows.
How many files is that, and what would a bounded first-paint copy cost instead?

For each published dashboard_data.js revision on a sample of dates (git history), counts the rows
the panel shows at 7 and 14 days (earn.d within 0..N days of kpis.run_timestamp - the page's own
`daysUntil`), maps each row's ticker to today's bucket (`db` on the current payload; a historical
payload has no `db`, so this is an approximation stated here: buckets follow sector and size, which
move little), and prices:

  fetch  - the gzipped size of the distinct bucket files those rows sit in (today's files,
           regenerated from the current payload with the generator's own split);
  copy   - the gzipped growth of first paint if each 14-day row carried its last quarter
           ([date, surprise], the two values the column prints) - measured on today's payload with
           the rows that today's 14-day window, and on the peak date by the same per-row cost.

    python research/measurements/2026-12-24-reporting-eq4-buckets.py
"""
from __future__ import annotations

import copy
import datetime as dt
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_dashboard as gd  # noqa: E402
import check_run_health as crh  # noqa: E402


def parse(text: str) -> dict:
    return json.loads(text[text.index("=") + 1:].strip().rstrip(";"))


def gz(obj) -> int:
    return len(gzip.compress(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode(), 9))


def rows_within(data: dict, days: int) -> list:
    run = dt.date.fromisoformat(str(data["kpis"]["run_timestamp"])[:10])
    out = []
    for r in data.get("table_data") or []:
        s = data["stock_detail"].get(r["Ticker"]) or {}
        d = (s.get("earn") or {}).get("d")
        if not d:
            continue
        try:
            n = (dt.date.fromisoformat(d) - run).days
        except ValueError:
            continue
        if 0 <= n <= days:
            out.append(r["Ticker"])
    return out


def last_quarter(eq4):
    q = [x for x in (eq4 or []) if x[3] is not None]
    return [q[-1][0], q[-1][3]] if q else None


# --- today's payload, folded, and today's bucket files ---------------------------------------
cur_text = (ROOT / "dashboard_data.js").read_text(encoding="utf-8")
cur = parse(cur_text)
folded = crh.fold_shards(copy.deepcopy(cur), lambda n: (ROOT / n).read_text(encoding="utf-8")
                         if (ROOT / n).exists() else None)
db = {t: s.get("db") for t, s in cur["stock_detail"].items() if s.get("db") is not None}
files, manifest = gd.split_detail_files(copy.deepcopy(folded))
size_of = {}
for name, shard in files.items():
    txt = "window.SCREENER_DETAIL = " + json.dumps(shard, separators=(",", ":"), ensure_ascii=False) + ";"
    size_of[name] = len(gzip.compress(txt.encode(), 9))
print(f"today: {len(db)} stocks bucketed, {len(files)} files, {sum(size_of.values()):,} B gzipped together")


def fetch_cost(tickers):
    names = {gd.detail_bucket_file(db[t]) for t in tickers if t in db}
    return len(names), sum(size_of[n] for n in names)


# Cost of a copy: today's rows' last quarter, added to first paint as a field per stock.
rows14 = rows_within(cur, 14)
base = gz(cur)
withc = copy.deepcopy(cur)
added = 0
for t in rows14:
    lq = last_quarter((folded["stock_detail"].get(t) or {}).get("eq4"))
    if lq is not None:
        withc["stock_detail"][t]["lq"] = lq
        added += 1
print(f"copy on today's payload: {added} of {len(rows14)} 14-day rows have a quarter; "
      f"+{gz(withc) - base:,} B gzipped first paint")
# Per-row cost from every stock (today's window is one row, too few to price a row by).
alls = copy.deepcopy(cur)
n_all = 0
for t, s in folded["stock_detail"].items():
    lq = last_quarter(s.get("eq4"))
    if lq is not None and t in alls["stock_detail"]:
        alls["stock_detail"][t]["lq"] = lq
        n_all += 1
per_row = (gz(alls) - base) / n_all
print(f"copy for every stock with a quarter ({n_all}): +{gz(alls) - base:,} B gzipped ({per_row:.1f} B a row)")

# --- history: the panel's rows on each sampled date -------------------------------------------
log = subprocess.run(["git", "log", "--format=%H %ad", "--date=short", "--", "dashboard_data.js"],
                     cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
by_date = {}
for line in log:
    if line.strip():
        h, d = line.split()
        by_date.setdefault(d, h)          # newest commit of the day
dates = sorted(by_date)
print(f"\n{len(dates)} dates with a published payload, {dates[0]}..{dates[-1]}")
print(f"{'date':10} {'7d rows':>7} {'files':>5} {'KB':>6} | {'14d rows':>8} {'files':>5} {'KB':>6} {'copy KB':>8}")
worst = (0, "")
for d in dates[::3] + [dates[-1]]:
    try:
        txt = subprocess.run(["git", "show", f"{by_date[d]}:dashboard_data.js"], cwd=ROOT,
                             capture_output=True, check=True).stdout.decode("utf-8")
        data = parse(txt)
        r7, r14 = rows_within(data, 7), rows_within(data, 14)
    except Exception as exc:  # noqa: BLE001 - an old payload shape is skipped, said
        print(f"{d}: skipped ({type(exc).__name__})")
        continue
    f7, k7 = fetch_cost(r7)
    f14, k14 = fetch_cost(r14)
    worst = max(worst, (len(r14), d))
    print(f"{d:10} {len(r7):7} {f7:5} {k7/1024:6.0f} | {len(r14):8} {f14:5} {k14/1024:6.0f} {len(r14)*per_row/1024:8.1f}")
print(f"\nlargest 14-day window sampled: {worst[0]} rows on {worst[1]}")
