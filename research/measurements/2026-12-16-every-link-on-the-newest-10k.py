"""Does every sec.gov link in industry_links.json cite a filing at least as new as the company's newest
10-K? Read-only; one submissions request per company, one every 1.5 s, stop on a 403.

Prints each company whose newest 10-K was accepted after the filing a link cites (by accession
number's filing date from the submissions list), and a count. Run:
    python research/measurements/2026-12-16-every-link-on-the-newest-10k.py
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ACC = re.compile(r"/Archives/edgar/data/0*(\d+)/(\d{18})/")


def main():
    import requests
    from insider_activity import user_agent

    ua = user_agent()
    if not ua:
        print("no SEC contact identity configured - not fetching")
        return 2
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    d = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    cited = {}
    for sec in ("industries", "stocks"):
        for name, v in d[sec].items():
            for lk in v["links"]:
                m = ACC.search(lk.get("source", ""))
                if m:
                    cited.setdefault(m.group(1), set()).add((m.group(2), f"{sec}:{name}:{lk['driver']}"))
    print(f"{sum(len(x) for x in cited.values())} sec.gov links, {len(cited)} companies")
    late = 0
    for cik, accs in sorted(cited.items()):
        time.sleep(1.5)
        r = s.get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json", timeout=60)
        if r.status_code == 403:
            print("HTTP 403 - stopping")
            return 1
        rec = r.json()["filings"]["recent"]
        date = {a.replace("-", ""): f for a, f in zip(rec["accessionNumber"], rec["filingDate"])}
        form = {a.replace("-", ""): f for a, f in zip(rec["accessionNumber"], rec["form"])}
        newest = next((a.replace("-", ""), rec["filingDate"][k]) for k, a in enumerate(rec["accessionNumber"])
                      if rec["form"][k] == "10-K")
        for acc, where in sorted(accs):
            filed = date.get(acc, "older than the recent list")
            if acc != newest[0] and (filed == "older than the recent list" or filed < newest[1]):
                late += 1
                print(f"  {where}: cites {form.get(acc, '?')} filed {filed}; newest 10-K filed {newest[1]}")
    print(f"{late} link(s) cite a filing older than the company's newest 10-K")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
