"""Does every detail file the payload names exist, and does no stale one remain?

Since 2026-12-24 the sheet-only half of ``stock_detail`` ships as one file per bucket
(``dashboard_detail_<NN>.js``, plan/universe-expansion.md phase 1, step 3), and the first-paint
payload names them in ``detail_files``. Two ways that can go wrong on the live site, both checked:

1. **A named file is missing** - the page asks Pages for it, gets a 404, and every sheet in that
   bucket says its figures failed to load.
2. **A stale bucket file remains** - a file of the bucket pattern the payload does not name: an
   old run's figures, served to anyone who asks for that address. (The one-file
   ``dashboard_detail.js`` is not judged stale here: it holds the stocks with no bucket, which the
   payload does not list.)

``--index`` reads what is *staged* (``git show :<file>``), which is what the data loop is about to
commit - the working tree can be right while the commit is not, if a pathspec misses a file.
Without it, the files in ``--dir`` (default: the repository) are read.

Exit 0 when both hold, 1 when either fails, 2 when the payload cannot be read.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _names(manifest: dict) -> list:
    out = []
    for v in (manifest or {}).values():
        n = str(v).split("?", 1)[0]
        out.append(n[2:] if n.startswith("./") else n)
    return sorted(set(out))


def _payload(text: str) -> dict:
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def problems(payload: dict, present: set) -> list:
    """What is wrong, as sentences; empty when nothing is. ``present`` is the set of detail-file
    names that exist (in the folder, or in the index)."""
    import generate_dashboard as gd
    named = _names(payload.get("detail_files"))
    out = [f"{n} is named in detail_files and is not there" for n in named if n not in present]
    for n in sorted(present):
        if n != gd.DETAIL_FILE and n not in named:
            out.append(f"{n} is a bucket file the payload does not name (stale)")
    if not named and gd.DETAIL_FILE not in present:
        out.append(f"the payload names no bucket files and {gd.DETAIL_FILE} is not there")
    return out


def _index_state(root: Path) -> tuple[dict, set]:
    import generate_dashboard as gd
    r = subprocess.run(["git", "-C", str(root), "show", ":dashboard_data.js"], capture_output=True)
    if r.returncode != 0:
        raise ValueError("dashboard_data.js is not in the index")
    payload = _payload(r.stdout.decode("utf-8"))
    ls = subprocess.run(["git", "-C", str(root), "ls-files", "--cached", "--", "dashboard_detail*.js"],
                        capture_output=True, text=True)
    present = {n.strip() for n in ls.stdout.splitlines() if gd.is_detail_file(n.strip())}
    return payload, present


def _dir_state(folder: Path) -> tuple[dict, set]:
    import generate_dashboard as gd
    payload = _payload((folder / "dashboard_data.js").read_text(encoding="utf-8"))
    return payload, set(gd.detail_file_names(folder))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", action="store_true", help="judge what is staged, not the working tree")
    ap.add_argument("--dir", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    try:
        payload, present = _index_state(args.dir) if args.index else _dir_state(args.dir)
    except (OSError, ValueError) as exc:
        print(f"DETAIL FILES: cannot read the payload ({exc})")
        return 2
    bad = problems(payload, present)
    where = "staged" if args.index else str(args.dir)
    if bad:
        print(f"DETAIL FILES: FAIL ({where})")
        for b in bad:
            print(f"  {b}")
        return 1
    print(f"DETAIL FILES: PASS ({where}; {len(_names(payload.get('detail_files')))} bucket file(s) named, "
          f"{len(present)} present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
