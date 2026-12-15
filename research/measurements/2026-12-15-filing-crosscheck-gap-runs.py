"""The filing cross-check's counts for the runs whose logs were pruned, rebuilt from git.

`research/2026-10-14-yahoo-vs-sec.md` section 5 (as amended 2026-11-17) committed to re-running
the range table "over the runs from 2026-11-18" on the first data run on or after 2026-12-15, and
to one rule: total assets, equity and operating cash flow become a gate at the bar of 25 only if
each stayed at or below 5 stocks over 10% on every run.

`2026-11-17-filing-crosscheck-range.py` reads the check's line from `logs/datarun-*.log`, and
`logs/` keeps about two weeks: on 2026-12-15 the oldest log carrying the line is 2026-11-30's. The
morning brief, which is committed, carries the line for every run since, but only as "within
0.5%" counts and without equity. So this rebuilds the counts for 2026-11-18 .. 2026-11-29 from
the payload each data commit published (all three shards, folded back), compared with the SEC
companyfacts cache **as it stood on the run's day** - facts filed after the run's date are
dropped, so a filing the run could not have seen cannot make it look better or worse.

    python research/measurements/2026-12-15-filing-crosscheck-gap-runs.py

Rebuilt, not logged: the cache on disk today is a later download, so a fact the SEC revised
between then and now is read as revised. The brief's committed "within 0.5%" counts for total
assets and operating cash flow are printed beside the rebuild as the check on it.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

import check_run_health as H  # noqa: E402
import sec_crosscheck as X  # noqa: E402
from sec_fundamentals import FACTS_PATH  # noqa: E402

CANDIDATES = ("total_assets", "equity", "operating_cash_flow")
BAR = 5
SINCE, UNTIL = "2026-11-18", "2026-11-30"


def data_commits() -> list[tuple[str, str]]:
    """(sha, subject) of every commit that changed dashboard_data.js in the window, oldest first."""
    # git's --since reads the committer date, which a rebase or merge can move: start a day early
    # and select by the payload's own run_timestamp below
    since = str((pd.Timestamp(SINCE) - pd.Timedelta(days=1)).date())
    out = subprocess.run(["git", "-C", str(ROOT), "log", "--reverse", f"--since={since}",
                          f"--until={UNTIL}", "--format=%h|%s", "--", "dashboard_data.js"],
                         capture_output=True, text=True, encoding="utf-8").stdout
    return [tuple(ln.split("|", 1)) for ln in out.splitlines() if ln]


if __name__ == "__main__":
    facts_all = pd.read_parquet(FACTS_PATH)
    fields = [f for f in X.FIELDS if f[0] in CANDIDATES]
    seen: set[str] = set()
    print(f"{'commit':<9}{'run_timestamp':<28}" + "".join(f"{k:>24}" for k in CANDIDATES))
    worst = {k: 0 for k in CANDIDATES}
    for sha, subject in data_commits():
        p = H.published_payload_whole(sha)
        if p is None:
            continue
        stamp = str((p.get("kpis") or {}).get("run_timestamp"))
        if stamp < SINCE or stamp in seen:
            continue                        # a presentation rebuild of a run already counted
        seen.add(stamp)
        day = pd.Timestamp(stamp[:10])
        facts = facts_all[pd.to_datetime(facts_all["filed"]) <= day]
        s = X.summary(X.compare(p, facts, fields))
        for k in CANDIDATES:
            worst[k] = max(worst[k], s.get(k, {}).get("over_10pct", 0))
        print(f"{sha:<9}{stamp:<28}" + "".join(
            f"{str(s[k]['over_10pct']) + ' (' + str(s[k]['within_half_pct']) + '/' + str(s[k]['compared']) + ')':>24}"
            if k in s else f"{'-':>24}" for k in CANDIDATES))
    print("\nover 10% (within 0.5% / compared)")
    for k in CANDIDATES:
        print(f"{k}: max {worst[k]} -> {'MET' if worst[k] <= BAR else 'NOT MET'} (<= {BAR} on every run)")
