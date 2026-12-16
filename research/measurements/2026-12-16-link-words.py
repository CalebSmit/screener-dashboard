"""Words in the links' sentences (`why`), main against the working tree - the "fewer words" log line
for the 2026-12-16 (13:00) session. Usage: python research/measurements/2026-12-16-link-words.py [ref]"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def words(d):
    out = {}
    for sec in ("industries", "stocks"):
        for name, v in d[sec].items():
            for lk in v["links"]:
                out[(sec, name, lk["driver"])] = len(lk["why"].split())
    return out


def main():
    ref = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
    old = words(json.loads(subprocess.run(["git", "show", f"{ref}:industry_links.json"], cwd=ROOT,
                                          capture_output=True, text=True, encoding="utf-8").stdout))
    new = words(json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8")))
    changed = [k for k in new if old.get(k) != new[k]]
    print(f"all sentences: {sum(old.values())} -> {sum(new.values())} words; "
          f"{len(changed)} changed length: {sum(old[k] for k in changed)} -> {sum(new[k] for k in changed)}")


if __name__ == "__main__":
    main()
