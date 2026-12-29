"""SYY's ticker moved to a new SEC registrant. What does each record hold?

For each CIK given (default: Sysco Holdings Corp 2134688, Sysco Corp 96021, and Citigroup 831001),
prints the registrant's name, former names, and its recent filings (form, date, period), from
https://data.sec.gov/submissions/. One request per CIK, a second apart (sec.gov refuses a burst).
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from insider_activity import Edgar, user_agent  # noqa: E402

CIKS = [int(c) for c in sys.argv[1:]] or [2134688, 96021, 831001]
ed = Edgar(user_agent())
for cik in CIKS:
    j = ed.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    print(f"\nCIK {cik}: {j.get('name')}  tickers={j.get('tickers')}  exchanges={j.get('exchanges')}")
    print("  former names:", j.get("formerNames"))
    rec = j["filings"]["recent"]
    rows = list(zip(rec["form"], rec["filingDate"], rec["reportDate"], rec["primaryDocDescription"]))
    shown = 0
    for form, fd, rd, desc in rows:
        if shown >= 18:
            break
        print(f"  {fd} {form:10s} period={rd} {desc}")
        shown += 1
    periodic = [(f, d, r) for f, d, r, _ in rows if f in ("10-K", "10-Q", "10-K/A", "10-Q/A")][:4]
    print("  newest periodic:", periodic)
    time.sleep(1.0)
