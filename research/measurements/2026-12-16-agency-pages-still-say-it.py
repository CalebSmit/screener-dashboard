"""Are the four industry links on agency pages (EIA x3, NAHB) still live, and do the pages still
carry the words under `evidence`? plan/industry-view.md queue item 0, 2026-12-16 (13:00).

Read-only; one request every 1.5 s. Prints status, whether the phrase is on the page, and the first
dates printed on it (for "is there a newer edition"). Pages are read as text, never executed.
"""
import html
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%$]+", " ", t.lower())).strip()


def main():
    d = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    for name, v in d["industries"].items():
        for lk in v["links"]:
            u = lk["source"]
            if "sec.gov" in u:
                continue
            time.sleep(1.5)
            try:
                r = requests.get(u, headers={"User-Agent": UA}, timeout=60)
            except Exception as e:  # noqa: BLE001 - a read-only check reports and moves on
                print("ERR", e, u)
                continue
            text = html.unescape(re.sub(r"<[^>]+>", " ", r.text)).replace("’", "'")
            frs = [norm(p) for p in re.split(r"\.\.\.", lk.get("evidence", "")) if norm(p)]
            on = all(f in norm(text) for f in frs)
            dates = re.findall(MONTH + r" \d{1,2}, \d{4}", text)[:3]
            print(f"{r.status_code} phrase_on_page={on} dates={dates} | {name} | {lk['driver']} | {u}")


if __name__ == "__main__":
    main()
