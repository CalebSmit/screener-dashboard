"""Where the Methodology's words are, and how many a test or a registered claim holds in place.

Written for `plan/methodology-fewer-words.md` (owner, 2026-12-09: "there is just way too many words
everywhere"). Reads the generator's output, never the committed file (CLAUDE.md rule 10).

    python research/measurements/2026-12-10-methodology-words.py

What "pinned" means here, and its limit: a sentence (or a table cell) counts as pinned when any run
of five consecutive words in it also appears in a test module, `claims.py` or the publish gate. That
finds a sentence a test quotes. It misses a sentence a test checks by a shorter phrase or a pattern,
so **the pinned count is a floor and the free count a ceiling** - a sentence reported free still has
to be read with the tests before it is cut.
"""
from __future__ import annotations

import collections
import glob
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

import run_screener  # noqa: E402

LONG = 100                      # words: a paragraph longer than this is "long"
RUN = 5                         # words: the run a test has to share with a sentence to pin it


def norm(s: str) -> str:
    s = s.lower().replace("**", "").replace("`", "")
    s = s.replace("—", "-").replace("–", "-").replace("’", "'")
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    return re.sub(r"[^a-z0-9%.'\- ]+", " ", s)


def test_corpus() -> str:
    files = sorted(glob.glob(str(ROOT / "tests" / "*.py")))
    files += [str(ROOT / "claims.py"), str(ROOT / "test_screener.py"),
              str(ROOT / "scripts" / "check_published_claims.py")]
    text = " ".join(norm(Path(f).read_text(encoding="utf-8", errors="replace")) for f in files)
    return " " + re.sub(r"\s+", " ", text) + " "


def words(s: str) -> int:
    return len(s.split())


def sentences(line: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+(?=[A-Z\"(*\[])", line)


def main() -> None:
    doc = run_screener.build_screener_overview(
        yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
    corpus = test_corpus()

    def pinned(s: str) -> bool:
        w = norm(s).split()
        return len(w) >= RUN and any(
            (" " + " ".join(w[i:i + RUN]) + " ") in corpus for i in range(len(w) - RUN + 1))

    print(f"The Methodology: {words(doc):,} words\n")
    print(f"{'section':<46}{'words':>7}{'pinned':>8}{'free':>7}{'in long paras':>15}")
    tot_p = tot_f = 0
    long_paras: list[tuple[int, int, str, str]] = []
    dated = [0, 0]
    for sec in re.split(r"\n(?=## )", doc):
        head = sec.splitlines()[0]
        subs = re.split(r"\n(?=### )", sec) if head.startswith("## The ") and "categories" in head else [sec]
        for sub in subs:
            name = sub.splitlines()[0].lstrip("# ")[:44]
            p = f = lng = 0
            for line in sub.splitlines()[1:]:
                if not line.strip() or line.startswith("#") or re.match(r"^\|[-: |]+\|$", line):
                    continue
                if line.startswith("|"):
                    for cell in line.strip("|").split("|"):
                        if pinned(cell):
                            p += words(cell)
                        else:
                            f += words(cell)
                    continue
                pw = 0
                for s in sentences(line):
                    if pinned(s):
                        p += words(s)
                        pw += words(s)
                    else:
                        f += words(s)
                    if re.search(r"20\d\d-\d\d-\d\d", s):
                        dated[0] += words(s)
                        dated[1] += words(s) if pinned(s) else 0
                if words(line) > LONG:
                    lng += words(line)
                    long_paras.append((words(line), pw, name[:24], line[:60]))
            tot_p += p
            tot_f += f
            print(f"{name:<46}{p + f:>7,}{p:>8,}{f:>7,}{lng:>15,}")
    print(f"\npinned (a floor) {tot_p:,}; free (a ceiling) {tot_f:,}; "
          f"{100 * tot_p / (tot_p + tot_f):.0f}% pinned")

    n = sum(x[0] for x in long_paras)
    print(f"\nparagraphs over {LONG} words: {len(long_paras)}, holding {n:,} words, "
          f"{sum(x[1] for x in long_paras):,} of them pinned")
    for w, pw, name, lead in sorted(long_paras, reverse=True):
        print(f"  {w:>4} words, {pw:>4} pinned | {name:<24} | {lead.encode('ascii', 'replace').decode()}")
    print(f"\nsentences that carry a date: {dated[0]:,} words, {dated[1]:,} pinned")

    secs = re.split(r"\n(?=## )", doc)
    seen: dict[str, set[int]] = collections.defaultdict(set)
    for i, s in enumerate(secs):
        w = norm(s).split()
        for j in range(len(w) - 7):
            seen[" ".join(w[j:j + 8])].add(i)
    print(f"eight-word runs that appear in more than one section: "
          f"{sum(1 for v in seen.values() if len(v) > 1)} (the repetition is of ideas, not of sentences)")


if __name__ == "__main__":
    main()
