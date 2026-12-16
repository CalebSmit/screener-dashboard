"""Move the links still on a 2025 filing to the company's current 10-K - plan/industry-view.md queue
item 0, what was left after 2026-12-15 (33 links on 21 sec.gov pages, listed by
2026-12-16-links-on-a-2025-filing.py).

Method, written before any page was fetched (the 2026-12-15 method, unchanged):
- the CIK from data/sec/company_tickers.json; the newest form "10-K" in the company's submissions
  (data.sec.gov), its primary document;
- one request every 1.5 s, stop on the first 403;
- pages kept as served under the gitignored data/sec/filings_10c/ (untrusted: read as text only);
- `check` prints, for every link on a 2025 page, whether each fragment of its `evidence` and `seen`
  (split on "...") is on the company's current 10-K word for word (case and punctuation folded).
  A link whose fragments are all there may move with its sentence unchanged, after a reader looks at
  the passage; one with a fragment missing is read on the new page and rewritten from it, or stays.
- a 10-Q or an earnings release moves to the 10-K only where the 10-K says the same thing.

Writes nothing in the repo. Run:
    python research/measurements/2026-12-16-links-to-the-current-10k.py [fetch|check|show T key..|verify]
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

CACHE = ROOT / "data" / "sec" / "filings_10c"
# The company behind each 2025 page (CIK in the URL); the page's links may sit under `stocks` or
# under an industry row that quotes it.
PAGES = {
    "AOS": "91142", "ALB": "915913", "ALLE": "1579241", "AMCR": "1748790", "APTV": "1521332",
    "BE": "1664703", "CMG": "1058090", "STZ": "16918", "CPRT": "900075", "DE": "315189",
    "ETN": "1551182", "FDX": "1048911", "HPQ": "47217", "HRL": "48465", "SJM": "91419",
    "LYB": "1489393", "PG": "80424", "RCL": "884887", "SNDK": "2023554", "TEL": "1385157",
    "TSLA": "1318605",
    # Not a 2025 sec.gov page: Kinder Morgan's two Midstream links cite the 10-K as a PDF on the
    # company's own site; fetched to see whether the filing itself says the same words.
    "KMI": "1506307",
}
ACC = re.compile(r"/Archives/edgar/data/0*(\d+)/(\d{10})(\d{2})(\d{6})/")
BLOCK = re.compile(r"<(?:/?(?:p|div|td|th|tr|li|br|h[1-6]|table|tbody|ul|ol)\b)[^>]*>", re.I)


def text_of(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", raw)
    t = html.unescape(re.sub(r"<[^>]+>", "", BLOCK.sub(" ", raw)))
    t = t.replace("’", "'").replace("‘", "'").replace("\xa0", " ")
    return re.sub(r"\s+", " ", t).strip()


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%$]+", " ", t.lower())).strip()


def fragments(s: str) -> list[str]:
    return [norm(p) for p in re.split(r"\.\.\.|…", s or "") if norm(p)]


def links_on_2025_pages():
    d = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    by_cik = {v: k for k, v in PAGES.items()}
    out = []
    for sec in ("industries", "stocks"):
        for name, v in d[sec].items():
            for i, lk in enumerate(v.get("links", [])):
                m = ACC.search(lk.get("source", ""))
                if m and m.group(3) == "25":
                    out.append((by_cik[m.group(1)], sec, name, i, lk))
    return out


def fetch() -> int:
    import requests
    from insider_activity import user_agent

    ua = user_agent()
    if not ua:
        print("no SEC contact identity configured - not fetching")
        return 2
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    CACHE.mkdir(parents=True, exist_ok=True)
    idx_file = CACHE / "index.json"
    index = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.exists() else {}
    for t, c in PAGES.items():
        if t in index and (CACHE / f"{t}.htm").exists():
            continue
        c = int(c)
        time.sleep(1.5)
        r = s.get(f"https://data.sec.gov/submissions/CIK{c:010d}.json", timeout=60)
        if r.status_code == 403:
            print("HTTP 403 - stopping")
            return 1
        rec = r.json()["filings"]["recent"]
        i = next(k for k, f in enumerate(rec["form"]) if f == "10-K")
        acc = rec["accessionNumber"][i].replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{c}/{acc}/{rec['primaryDocument'][i]}"
        time.sleep(1.5)
        p = s.get(url, timeout=120)
        if p.status_code == 403:
            print("HTTP 403 - stopping")
            return 1
        (CACHE / f"{t}.htm").write_text(p.text, encoding="utf-8")
        index[t] = {"url": url, "filed": rec["filingDate"][i], "period": rec["reportDate"][i]}
        idx_file.write_text(json.dumps(index, indent=1), encoding="utf-8")
        print(f"{t}: {url} filed {rec['filingDate'][i]} period {rec['reportDate'][i]} ({len(p.text):,} chars)")
    return 0


def check() -> int:
    index = json.loads((CACHE / "index.json").read_text(encoding="utf-8"))
    pages = {}
    for t, sec, name, i, lk in links_on_2025_pages():
        if t not in pages:
            pages[t] = norm(text_of((CACHE / f"{t}.htm").read_text(encoding="utf-8")))
            same = index[t]["url"].split("/")[-2] in lk["source"]
            print(f"\n{t}: current 10-K filed {index[t]['filed']} period {index[t]['period']}"
                  f"{'  (SAME as cited)' if same else ''}  {index[t]['url']}")
        res = []
        for label in ("evidence", "seen"):
            frs = fragments(lk.get(label, ""))
            miss = [f for f in frs if f not in pages[t]]
            res.append(f"{label}:{'ok' if not miss else 'MISSING ' + repr(miss)}")
        print(f"   {sec}:{name} #{i} {lk['driver']:<22} " + "  ".join(res))
    return 0


def show(t: str, keys: list[str], n: int = 3) -> int:
    index = json.loads((CACHE / "index.json").read_text(encoding="utf-8"))
    print(t, index[t])
    page = text_of((CACHE / f"{t}.htm").read_text(encoding="utf-8"))
    for key in keys:
        hits = [m.start() for m in re.finditer(re.escape(key), page, re.I)][:n]
        print(f"\n== '{key}': {len(hits)} shown")
        for h in hits:
            print(f"   ...{page[max(0, h - 350): h + 450]}...\n")
    return 0


def verify() -> int:
    """After the move: every link whose source is a page in the index has each fragment of its
    `evidence` and `seen` on that page."""
    d = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    index = json.loads((CACHE / "index.json").read_text(encoding="utf-8"))
    url_t = {v["url"]: t for t, v in index.items()}
    pages, bad, n = {}, 0, 0
    for sec in ("industries", "stocks"):
        for name, v in d[sec].items():
            for i, lk in enumerate(v.get("links", [])):
                t = url_t.get(lk.get("source"))
                if not t:
                    continue
                n += 1
                if t not in pages:
                    pages[t] = norm(text_of((CACHE / f"{t}.htm").read_text(encoding="utf-8")))
                for label in ("evidence", "seen"):
                    miss = [f for f in fragments(lk.get(label, "")) if f not in pages[t]]
                    if miss:
                        bad += 1
                        print(f"{sec}:{name} #{i} {label} MISSING {miss}")
    print(f"{n} links on the current pages; {bad} phrase(s) not on their page")
    return 1 if bad else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    if cmd == "check":
        raise SystemExit(check())
    if cmd == "verify":
        raise SystemExit(verify())
    if cmd == "show":
        raise SystemExit(show(sys.argv[2], sys.argv[3:]))
    raise SystemExit(fetch())
