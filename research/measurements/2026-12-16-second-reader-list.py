"""Print the links the 2026-12-16 (13:00) second reader is given: every link marked "pending" by
2026-12-16-apply-current-10k.py, plus Aptiv's copper link (its evidence was corrected the same session).
Each line: page key | where | name | driver | sentence | address. The reader gets the sentence and the
page only - never `evidence` or `seen`.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    d = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    idx = json.loads((ROOT / "data" / "sec" / "filings_10c" / "index.json").read_text())
    u2t = {v["url"]: t for t, v in idx.items()}
    rows = []
    for sec in ("industries", "stocks"):
        for name, v in d[sec].items():
            for lk in v["links"]:
                if lk.get("second_reader") == "pending" or (name == "APTV" and lk["driver"] == "copper"):
                    rows.append((u2t[lk["source"]], sec, name, lk["driver"], lk["why"], lk["source"]))
    rows.sort()
    print(len(rows))
    for r in rows:
        print(" | ".join(r))


if __name__ == "__main__":
    main()
