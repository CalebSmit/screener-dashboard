"""``python -m second_opinion <command>`` (plan/second-opinion/BUILD-SPEC.md 7.5).

Milestone 1 has one command, ``extract``, which is offline: it cleans one filing held in a
folder or file and prints what the sectioner found. No network, no model.
"""

import argparse
import sys
from pathlib import Path

from . import extract


def _fixture_file(path: Path) -> Path:
    if path.is_file():
        return path
    for name in ("primary.htm", "primary.html"):
        if (path / name).is_file():
            return path / name
    only = sorted(path.glob("*.htm"))
    if len(only) == 1:
        return only[0]
    raise SystemExit(f"extract: no primary.htm, primary.html or single .htm file in {path}")


def _cmd_extract(args) -> int:
    source = _fixture_file(Path(args.fixture))
    doc = extract.html_to_text(source.read_text(encoding="utf-8", errors="replace"))
    form = args.form or extract.detect_form(doc.text)
    if form is None:
        print("extract: the form could not be read from the cover; pass --form "
              + " | ".join(f'"{f}"' for f in extract.FORMS), file=sys.stderr)
        return 2
    print(f"file: {source.as_posix()}")
    print(f"form: {form}" + ("" if args.form else " (read from the cover)"))
    print(f"document: {doc.chars:,} characters, {doc.tables_dropped} table(s) dropped, "
          f"extractor version {extract.EXTRACTOR_VERSION}")
    print(f"{'section':<18} {'chars':>8}  {'status':<24} {'headings':>8}  data gap")
    for key, sec in extract.sections(doc, form).items():
        print(f"{key:<18} {sec.chars:>8,}  {sec.status:<24} {sec.candidates:>8}  {sec.data_gap or '-'}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m second_opinion")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract", help="clean one filing offline and print its sections")
    p.add_argument("--fixture", required=True,
                   help="a folder holding primary.htm (or its only .htm), or the HTML file itself")
    p.add_argument("--form", choices=extract.FORMS, help="override the form read from the cover")
    p.set_defaults(func=_cmd_extract)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
