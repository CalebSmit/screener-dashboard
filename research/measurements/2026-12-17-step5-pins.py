"""Phase 3 step 5 of `plan/methodology-fewer-words.md`: which sentences of the five Excel / command-line sections are pinned.

Reads the generator's output (CLAUDE.md rule 10). Prints each sentence of "Portfolio construction",
"Outputs", "Factor-exposure diagnostics", "Reproducibility" and "Running it yourself" (or, after the
step, the one section "If you run the code") marked P (some run of five words is
in a test, `claims.py` or the publish gate) or F (none is) - F is a ceiling, read the tests before cutting.

    python research/measurements/2026-12-17-step5-pins.py
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "mw", ROOT / "research" / "measurements" / "2026-12-10-methodology-words.py")
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

import yaml  # noqa: E402

import run_screener  # noqa: E402

SECTIONS = ("Portfolio construction", "Outputs", "Factor-exposure diagnostics", "Reproducibility",
            "Running it yourself", "If you run the code")


def main() -> None:
    doc = run_screener.build_screener_overview(
        yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
    corpus = mw.test_corpus()

    def pinned(s: str) -> bool:
        w = mw.norm(s).split()
        return len(w) >= mw.RUN and any(
            (" " + " ".join(w[i:i + mw.RUN]) + " ") in corpus for i in range(len(w) - mw.RUN + 1))

    total = 0
    for sec in re.split(r"\n(?=## )", doc):
        head = sec.splitlines()[0].lstrip("# ").strip()
        if head not in SECTIONS:
            continue
        p = f = 0
        print(f"\n=== {head}: {mw.words(sec)} words")
        for line in sec.splitlines()[1:]:
            if not line.strip() or re.match(r"^\|[-: |]+\|$", line):
                continue
            parts = [c for c in line.strip("|").split("|")] if line.startswith("|") else mw.sentences(line)
            for s in parts:
                n = mw.words(s)
                pin = pinned(s)
                p += n if pin else 0
                f += 0 if pin else n
                if "-q" not in sys.argv:
                    print(f"  {'P' if pin else 'F'} {n:>3}  {s.strip()[:150]}")
        print(f"  -> pinned {p}, free {f}")
        total += mw.words(sec)
    print(f"\nthese sections: {total} words; whole document {mw.words(doc)}")


if __name__ == "__main__":
    main()
