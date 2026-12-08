"""The 2026-12-04 second reading of the survivorship test's rows, redone on the rebuilt months (2026-12-08).

The registrant rule (research/2026-12-08-registrant-before-the-cik-column.md, ACCEPTED and built
2026-12-08) stopped the current months scoring CB and JCI on ACE's and Tyco's filings for
2012-01..2014-04. The 2026-12-04 reading counted 56 of the survivorship test's added rows as
duplicates of exactly those: ACE and TYC put back beside a CB and a JCI that were the same
registrants. The page prints the reading beside the result, so it has to be a reading of the build
the ledger's row ran on. This runs **the 2026-12-04 script unchanged** on the rebuilt months and
writes its output here, leaving the 2026-12-04 JSON as the record of what was read then.

    python research/measurements/2026-12-08-extended-second-read-after-registrant.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EARLIER = HERE / "2026-12-04-extended-second-read.py"
OUT = Path(__file__).with_suffix(".json")


def main() -> int:
    spec = importlib.util.spec_from_file_location("second_read_1204", EARLIER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OUT = OUT
    mod.main()
    r = json.loads(OUT.read_text(encoding="utf-8"))
    r["as_of"] = "2026-12-08"
    r["reading_of"] = ("the extended months rebuilt 2026-12-08 under the registrant rule, by the "
                       "2026-12-04 script unchanged")
    r["earlier_reading"] = EARLIER.with_suffix(".json").name
    OUT.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
