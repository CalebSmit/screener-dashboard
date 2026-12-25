"""The literal lists the PowerShell runners hold, read once, the same way for every reader.

Why this exists (2026-12-25 retrospective): seven modules each read `data-run.ps1`'s
`$DataArtifacts` with their own regex. On 2026-12-24 a comment inside the array gained an
apostrophe ("a swept file's deletion"), and every reader that did not strip comments first paired
that apostrophe with the next quote - so `'([^']+)'` returned "s deletion ..." and then the commas
*between* entries, and lost `dashboard_detail_*.js`, `signals.json`, `factor_vol_history.csv`,
`improvement` and every other entry after it. Nothing failed:
`tests/test_health_reads_every_shard.py` still found five `.js` names and passed, with the glob
branch written that same day for the new files never reached; `scripts/retro_artifact_coverage.py`
printed nonsense. A derived membership rule is only as wide as the parser it derives through.

So: strip PowerShell comments first, then refuse anything that does not look like a path.
`tests/test_runner_lists.py` holds both.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RUNNER = ROOT / "scripts" / "data-run.ps1"

# What an entry may look like: a repo-relative path, or a git pathspec glob.
ENTRY = re.compile(r"^[\w./*-]+$")


def strip_comments(src: str) -> str:
    """PowerShell source without `<# ... #>` blocks or `#` line comments. No entry contains `#`."""
    src = re.sub(r"<#.*?#>", "", src, flags=re.S)
    return re.sub(r"(?m)#.*$", "", src)


def array_entries(src: str, name: str) -> list[str]:
    """The quoted entries of `$<name> = @( ... )` in `src`, comments removed first.

    Raises ValueError if the array is missing, empty, or holds anything that is not path-like -
    a parser that silently narrows is the failure this function exists to prevent.
    """
    code = strip_comments(src)
    m = re.search(r"\$" + re.escape(name) + r"\s*=\s*@\((.*?)\)", code, re.S)
    if not m:
        raise ValueError(f"${name} = @( ... ) not found")
    body = m.group(1)
    entries = re.findall(r"'([^']*)'", body)
    # Every non-blank line of the array is exactly one quoted entry and an optional comma.
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not entries or len(entries) != len(lines):
        raise ValueError(f"${name}: {len(entries)} quoted entries on {len(lines)} lines")
    bad = [e for e in entries if not ENTRY.match(e)]
    if bad:
        raise ValueError(f"${name}: entries that are not paths: {bad!r}")
    return entries


def data_artifacts(path: Path = DATA_RUNNER) -> list[str]:
    """Everything `data-run.ps1` stages for its data commit, in the order it lists them."""
    return array_entries(path.read_text(encoding="utf-8-sig"), "DataArtifacts")


if __name__ == "__main__":
    for a in data_artifacts():
        print(a)
