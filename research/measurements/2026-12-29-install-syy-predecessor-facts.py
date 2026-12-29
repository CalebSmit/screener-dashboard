"""Install SYY's predecessor facts into today's SEC cache, exactly as the next refresh will.

The 2026-12-29 00:18 refresh read Sysco Holdings Corp (CIK 2134688) alone and left SYY out of
``data/sec/pit/facts.parquet``. That cache is not refreshed again for seven days, so without this
the 2026-12-30..2027-01-04 runs would score Sysco without its filed revenue. This reads both
registrants with ``sec_fundamentals``' own functions (``_fact_rows``, ``predecessor_rows``) and
appends SYY's rows; every other company's rows are left byte-for-byte as they were.

    python research/measurements/2026-12-29-install-syy-predecessor-facts.py [--dry-run]

Refuses if the cache already holds SYY rows (nothing to do). Prints what it wrote.
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import sec_fundamentals as sf  # noqa: E402
from insider_activity import Edgar, ticker_map, user_agent  # noqa: E402

T = "SYY"
dry = "--dry-run" in sys.argv
facts = pd.read_parquet(sf.FACTS_PATH)
if (facts["ticker"] == T).any():
    sys.exit(f"{T} already has {int((facts['ticker'] == T).sum())} rows - nothing to do")

ed = Edgar(user_agent())
cik = ticker_map(ed)[T]
own = sf._fact_rows(ed.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json").json(), T)
time.sleep(1.0)
pred_cik = sf.PREDECESSOR_REGISTRANTS[T]
pred = sf.predecessor_rows(
    sf._fact_rows(ed.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{pred_cik:010d}.json").json(), T),
    own)
print(f"{T}: listed registrant CIK {cik} - {len(own)} periodic facts; predecessor CIK {pred_cik} - "
      f"{len(pred)} facts admitted")
new = pd.DataFrame(own + pred, columns=list(facts.columns))
for col in ("start", "end", "filed"):
    new[col] = pd.to_datetime(new[col], errors="coerce")
print("  forms:", new["form"].value_counts().to_dict(), " newest filed:", new["filed"].max().date(),
      " newest end:", new["end"].max().date())
if dry:
    sys.exit(0)
before = len(facts)
out = pd.concat([facts, new], ignore_index=True)
out.to_parquet(sf.FACTS_PATH)
check = pd.read_parquet(sf.FACTS_PATH)
assert len(check) == before + len(new)
assert check.iloc[:before].equals(facts.reset_index(drop=True)), "other companies' rows changed"
print(f"  wrote {sf.FACTS_PATH}: {before:,} -> {len(check):,} rows")
