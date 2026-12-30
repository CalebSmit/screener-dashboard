"""Is Clorox's fiscal-2026 10-K on the SEC, and is it in the SEC's companyfacts record?

Synthesis 2026-12-30. The facts cache holds no Clorox filing between 2026-04-30 and 2026-11-02, so
under the filed-revenue switch its latest fiscal year reads as June 2025 and its twelve-month revenue
(EV/sales' denominator) is empty. This asks the SEC three things, a second apart, through the
repository's own client and identity (`insider_activity.Edgar`, `user_agent`):

1. the submissions record: every 10-K / 10-Q Clorox filed in 2026, with accession and report date;
2. the companyfacts record: whether any revenue or net-income fact carries the 10-K's accession;
3. which accessions the companyfacts record holds for 2026 filings at all.

    python research/measurements/2026-12-30-clorox-fiscal-2026-10k.py [CIK]

Default CIK 21076 (The Clorox Company, from the SEC ticker file via `ticker_map`). Writes nothing.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from insider_activity import Edgar, ticker_map, user_agent  # noqa: E402


def main(cik=None):
    edgar = Edgar(user_agent())
    if cik is None:
        cik = int(ticker_map(edgar)["CLX"])
        time.sleep(1)
    cik = int(cik)
    print("CIK", cik)
    sub = edgar.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    r = sub["filings"]["recent"]
    filed_10k = []
    for a, form, filed, rep in zip(r["accessionNumber"], r["form"], r["filingDate"], r["reportDate"]):
        if form.startswith(("10-K", "10-Q")) and filed >= "2025-06-01":
            print(f"  submissions: {form:7s} filed {filed} report {rep} accession {a}")
            if form.startswith("10-K"):
                filed_10k.append(a)
    time.sleep(1)
    cf = edgar.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json").json()
    accns = {}
    for concept, body in (cf.get("facts", {}).get("us-gaap") or {}).items():
        for unit, facts in (body.get("units") or {}).items():
            for f in facts:
                if f.get("filed", "") >= "2025-06-01":
                    accns.setdefault((f.get("accn"), f.get("form"), f.get("filed")), set()).add(concept)
    print("\n  companyfacts: accessions filed since 2025-06-01")
    for (a, form, filed), concepts in sorted(accns.items(), key=lambda kv: kv[0][2]):
        print(f"    {form:7s} filed {filed} accession {a}  concepts {len(concepts)}")
    for a in filed_10k:
        print(f"\n  10-K {a} in companyfacts: {any(k[0] == a for k in accns)}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
