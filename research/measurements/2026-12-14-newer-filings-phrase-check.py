"""For each link in industry_links.json carrying `newer_source_offered`: is its recorded phrase on
the newer filing?

plan/industry-view.md queue item 0's remainder (2026-12-14). A second reader offered a newer filing
for 13 links; the small-hours session moved a link only where the phrase the reader quoted was found
on the newer page, and left these 13 because the filings site refused a third pass (HTTP 403).

Method, one rule for all 13, written before any page was fetched:
- fetch each distinct newer filing once, one request every 1.5 s, and stop on the first 403;
- strip markup, fold case, collapse whitespace and drop punctuation (as the 2026-12-14 small-hours
  check did);
- the link's `seen` phrase is split on "..." (a reader's elision); **every fragment** must be on the
  page, else the link's `evidence` phrase is tried the same way;
- FOUND means the link may move to the newer filing (`was_source` keeps the old address); anything
  else leaves it where it was read.

Prints a verdict per link and writes nothing. Run:
    python research/measurements/2026-12-14-newer-filings-phrase-check.py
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


BLOCK = re.compile(r"<(?:/?(?:p|div|td|th|tr|li|br|h[1-6]|table|tbody|ul|ol)\b)[^>]*>", re.I)


def norm(text: str) -> str:
    # Block tags are word breaks; inline tags (span, font, ix:*) are not - inline XBRL filings split
    # a single word across styled spans, and a space there breaks every phrase that crosses one.
    text = html.unescape(re.sub(r"<[^>]+>", "", BLOCK.sub(" ", text)))
    text = text.replace("’", "'").replace("‘", "'").replace("\xa0", " ")
    text = re.sub(r"[^a-z0-9%]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def fragments(phrase: str) -> list[str]:
    parts = re.split(r"\.\.\.|…", phrase or "")
    return [norm(p) for p in parts if len(norm(p).split()) >= 2]


KEYS = {   # the word a reader looks for first on the newer page, per link
    "industries/Beverages - Wineries & Distilleries/links[0]": "commodities exposures",
    "industries/Beverages - Wineries & Distilleries/links[1]": "agave",
    "industries/Beverages - Wineries & Distilleries/links[2]": "white oak",
    "industries/Farm Products/links[0]": "crushing",
    "stocks/ADM/links[0]": "soybeans",
    "stocks/CASY/links[0]": "sale of fuel",
    "stocks/MAS/links[1]": "titanium dioxide",
    "stocks/MKC/links[0]": "raw materials",
    "stocks/MKC/links[1]": "dairy",
    "stocks/TSN/links[0]": "live cattle",
    "stocks/TSN/links[1]": "feed ingredients",
}


def offered(links: dict):
    """(path, link) for every link that carries newer_source_offered."""
    for ind, row in links.get("industries", {}).items():
        for i, lk in enumerate(row.get("links", [])):
            if lk.get("newer_source_offered"):
                yield f"industries/{ind}/links[{i}]", lk
    for tk, row in links.get("stocks", {}).items():
        for i, lk in enumerate(row.get("links", [])):
            if lk.get("newer_source_offered"):
                yield f"stocks/{tk}/links[{i}]", lk


def main() -> int:
    import requests
    from insider_activity import user_agent

    ua = user_agent()
    if not ua:
        print("no SEC contact identity configured (SEC_USER_AGENT or data/sec/user_agent.txt) - not fetching")
        return 2
    links = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    todo = list(offered(links))
    print(f"{len(todo)} links offer a newer filing; {len({l['newer_source_offered'] for _, l in todo})} distinct pages")
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else None   # optional: keep pages outside the repo
    pages: dict[str, str | None] = {}
    for _, lk in todo:
        url = lk["newer_source_offered"]
        if url in pages:
            continue
        cached = cache / re.sub(r"[^A-Za-z0-9.-]", "_", url.rsplit("/", 1)[-1]) if cache else None
        if cached and cached.exists():
            pages[url] = norm(cached.read_text(encoding="utf-8"))
            continue
        time.sleep(1.5)
        r = s.get(url, timeout=60)
        if r.status_code == 403:
            print(f"HTTP 403 on {url} - stopping, as the method says")
            pages[url] = None
            break
        if r.ok and cached:
            cache.mkdir(parents=True, exist_ok=True)
            cached.write_text(r.text, encoding="utf-8")
        pages[url] = norm(r.text) if r.ok else None
        print(f"fetched {url} -> HTTP {r.status_code}, {len(r.text):,} chars")
    found = 0
    for path, lk in todo:
        page = pages.get(lk["newer_source_offered"])
        if page is None:
            print(f"NOT READ  {path}")
            continue
        verdict = None
        for label in ("seen", "evidence"):
            frs = fragments(lk.get(label, ""))
            if frs and all(f in page for f in frs):
                verdict = label
                break
        if verdict:
            found += 1
            print(f"FOUND     {path}  (by its {verdict} phrase)")
        else:
            miss = [f for f in fragments(lk.get("seen", "")) if f not in page]
            print(f"NOT FOUND {path}  missing: {miss}")
        # For a reader: the passage around the link's key word on the newer page. A filing a year
        # or more later restates its figures and rewords; whether it still says what the link's
        # sentence says is a reading, not a string match.
        key = KEYS.get(path)
        if key:
            hits = [m.start() for m in re.finditer(norm(key), page)][:2]
            for h in hits:
                print(f"    ...{page[max(0, h - 260): h + 260]}...")
            if not hits:
                print(f"    key '{key}' not on the page")
    print(f"\n{found} of {len(todo)} found verbatim")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
