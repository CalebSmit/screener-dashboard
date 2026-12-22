"""Bucketing step 1 on the published run (2026-12-22; plan/universe-expansion.md phase 1). Read-only.

Assigns every stock its bucket with ``generate_dashboard.detail_buckets`` on the frame the generator
builds the page from (``load_run_data`` - the scored frame alone has no market cap), then reads the *published* page's peer lists (built by the same peer rule from the same
frame) and counts how many files a sheet with its default peers would read. Also prices `db` in
first paint: the published dashboard_data.js re-serialised with and without the key, gzipped.

    python research/measurements/2026-12-22-detail-buckets-step1.py
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402
import run_context  # noqa: E402

run = Path(run_context.latest_run_dir())
df = gd.load_run_data(run)["df"]       # the frame the generator builds the page from (`_mcap` joined)
b = gd.detail_buckets(df)
print(f"run {run.name}: {len(df)} stocks, {len(b)} assigned, {len(set(b.values()))} buckets")
sizes = Counter(b.values())
print(f"bucket sizes: min {min(sizes.values())}, max {max(sizes.values())}")

txt = (ROOT / "dashboard_data.js").read_text(encoding="utf-8")
data = json.loads(txt[txt.index("=") + 1:].strip().rstrip(";"))
sd = data["stock_detail"]
files = Counter()
missing = 0
for t, s in sd.items():
    if t not in b:
        missing += 1
        continue
    ids = {b[t]} | {b[p["ticker"]] for p in s.get("peers") or [] if p.get("ticker") in b}
    files[len(ids)] += 1
print(f"files read by a sheet with its default peers: {dict(sorted(files.items()))}; "
      f"published stocks with no bucket: {missing}")

compact = lambda d: json.dumps(d, separators=(",", ":"), ensure_ascii=False).encode()
before = len(gzip.compress(compact(data), 9))
for t, s in sd.items():
    if t in b:
        s["db"] = b[t]
after = len(gzip.compress(compact(data), 9))
print(f"first paint gzipped (re-serialised): {before:,} -> {after:,} bytes (+{after - before:,})")
