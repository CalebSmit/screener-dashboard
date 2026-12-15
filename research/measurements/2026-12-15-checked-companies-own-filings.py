"""Fetch each company's current 10-K for plan/industry-view.md queue item 10 (b), and print the
passages a first reader needs.

The 11 companies in `industry_links.json` "checked" whose card shows a sentence written from **another
company's** filing (2026-12-15, 13:00 session): ONEOK (Kinder Morgan's), Apache, EOG, Occidental,
Diamondback, Devon (ConocoPhillips's), Chevron (ExxonMobil's), Marathon Petroleum, Phillips 66
(Valero's), Southwest, United (Delta's). ConocoPhillips joins them: its row cites its fiscal 2024 10-K.

Method, written before any page was fetched:
- the CIK from data/sec/company_tickers.json; the newest form "10-K" in the company's submissions
  (data.sec.gov), its primary document;
- one request every 1.5 s, stop on the first 403 (sec.gov refused a burst on 2026-12-14);
- pages are kept, as served, under the gitignored data/sec/filings_10b/ (untrusted data: read as text,
  never executed);
- for each company, the passages around the words a reader looks for (KEYS) are printed, so the first
  reader writes from the page and not from memory.

Writes nothing in the repo. Run:
    python research/measurements/2026-12-15-checked-companies-own-filings.py [fetch|show TICKER]
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "sec" / "filings_10b"
TICKERS = ["OKE", "APA", "EOG", "OXY", "FANG", "DVN", "COP", "CVX", "MPC", "PSX", "LUV", "UAL"]

KEYS = {
    "OKE": ["fee-based", "commodity price", "crude oil prices", "drilling", "volumes"],
    "APA": ["depend highly", "prices it receives", "commodity price"],
    "EOG": ["depend to a great extent", "prevailing commodity prices", "crude oil price"],
    "OXY": ["correlate closely", "particularly oil", "hedg"],
    "FANG": ["volatility in prices for oil", "oil and natural gas prices", "revenue"],
    "DVN": ["significantly impact our business", "highly dependent", "ngl prices"],
    "COP": ["most significant factors impacting our revenues", "sales prices for crude oil"],
    "CVX": ["crude oil prices", "significantly affected", "upstream earnings"],
    "MPC": ["highly dependent on the margins", "fluctuate independently", "crack spread"],
    "PSX": ["relationship, or margin", "crude oil", "feedstock"],
    "LUV": ["fuel and oil", "operating expenses", "fuel prices"],
    "UAL": ["most volatile operating expense", "aircraft fuel", "fuel prices"],
}

BLOCK = re.compile(r"<(?:/?(?:p|div|td|th|tr|li|br|h[1-6]|table|tbody|ul|ol)\b)[^>]*>", re.I)


def text_of(raw: str) -> str:
    """Readable text: block tags become breaks, inline tags vanish, entities decoded, spaces folded."""
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", raw)
    t = html.unescape(re.sub(r"<[^>]+>", "", BLOCK.sub(" ", raw)))
    t = t.replace("’", "'").replace("‘", "'").replace("\xa0", " ")
    return re.sub(r"\s+", " ", t).strip()


def fetch() -> int:
    import requests
    from insider_activity import user_agent

    ua = user_agent()
    if not ua:
        print("no SEC contact identity configured - not fetching")
        return 2
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    tick = json.loads((ROOT / "data" / "sec" / "company_tickers.json").read_text(encoding="utf-8"))
    rows = tick.values() if isinstance(tick, dict) else tick
    cik = {r["ticker"]: int(r["cik_str"]) for r in rows}
    CACHE.mkdir(parents=True, exist_ok=True)
    index = {}
    idx_file = CACHE / "index.json"
    if idx_file.exists():
        index = json.loads(idx_file.read_text(encoding="utf-8"))
    for t in TICKERS:
        if t in index and (CACHE / f"{t}.htm").exists():
            continue
        c = cik[t]
        time.sleep(1.5)
        r = s.get(f"https://data.sec.gov/submissions/CIK{c:010d}.json", timeout=60)
        if r.status_code == 403:
            print("HTTP 403 - stopping")
            break
        rec = r.json()["filings"]["recent"]
        i = next(k for k, f in enumerate(rec["form"]) if f == "10-K")
        acc = rec["accessionNumber"][i].replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{c}/{acc}/{rec['primaryDocument'][i]}"
        time.sleep(1.5)
        p = s.get(url, timeout=120)
        if p.status_code == 403:
            print("HTTP 403 - stopping")
            break
        (CACHE / f"{t}.htm").write_text(p.text, encoding="utf-8")
        index[t] = {"url": url, "filed": rec["filingDate"][i], "period": rec["reportDate"][i]}
        idx_file.write_text(json.dumps(index, indent=1), encoding="utf-8")
        print(f"{t}: {url} filed {rec['filingDate'][i]} period {rec['reportDate'][i]} ({len(p.text):,} chars)")
    return 0


def show(t: str, extra: list[str], n: int = 3) -> int:
    index = json.loads((CACHE / "index.json").read_text(encoding="utf-8"))
    print(t, index[t])
    page = text_of((CACHE / f"{t}.htm").read_text(encoding="utf-8"))
    for key in (extra or KEYS[t]):
        hits = [m.start() for m in re.finditer(re.escape(key), page, re.I)][:n]
        print(f"\n== '{key}': {len(hits)} shown")
        for h in hits:
            print(f"   ...{page[max(0, h - 400): h + 500]}...\n")
    return 0


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%$]+", " ", t.lower())).strip()


def verify() -> int:
    """Every fragment of each pinned link's `evidence` and `seen` (split on "...") is on the page."""
    links = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    index = json.loads((CACHE / "index.json").read_text(encoding="utf-8"))
    bad = 0
    for t in TICKERS:
        row = links["stocks"].get(t)
        if not row:
            print(f"{t}: not pinned")
            continue
        page = norm(text_of((CACHE / f"{t}.htm").read_text(encoding="utf-8")))
        for i, lk in enumerate(row["links"]):
            assert lk["source"] == index[t]["url"], (t, i)
            for label in ("evidence", "seen"):
                frs = [norm(p) for p in re.split(r"\.\.\.|…", lk.get(label, "")) if norm(p)]
                miss = [f for f in frs if f not in page]
                bad += bool(miss)
                print(f"{t} [{i}] {lk['driver']:<18} {label:<8} {'ON THE PAGE' if not miss else 'MISSING ' + str(miss)}")
    print(f"\n{bad} phrase(s) not on their page")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        raise SystemExit(verify())
    if len(sys.argv) > 1 and sys.argv[1] == "first":   # one passage per key, for several companies
        for tk in sys.argv[2:]:
            show(tk, [], 1)
            print("\n" + "=" * 100)
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "show":
        raise SystemExit(show(sys.argv[2], sys.argv[3:]))
    raise SystemExit(fetch())
