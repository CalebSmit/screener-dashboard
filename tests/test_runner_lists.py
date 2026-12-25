"""`scripts/runner_lists.py`: the runners' literal lists, read one way (2026-12-25 retrospective).

On 2026-12-24 an apostrophe in a comment inside `$DataArtifacts` ("a swept file's deletion") made
every reader that did not strip comments pair it with the next quote, and lose every entry from
`dashboard_detail_*.js` onwards - silently, because each reader still found *something*. These
tests hold the parser to two properties: comments cannot move what it reads, and it refuses rather
than narrows. And they stop a new reader from going around it.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import runner_lists as rl  # noqa: E402

SRC = rl.DATA_RUNNER.read_text(encoding="utf-8-sig")


def test_the_real_array_parses_and_its_last_entry_is_read():
    arts = rl.data_artifacts()
    # The array's last line, read without a regex: if the parser stopped early, this differs.
    block = rl.strip_comments(SRC)
    block = block[block.index("$DataArtifacts"):]
    block = block[:block.index(")")]
    last = [ln.strip().strip(",").strip("'") for ln in block.splitlines() if ln.strip()][-1]
    assert arts[-1] == last
    assert len(arts) == len(set(arts))


@pytest.mark.parametrize("comment", [
    "        # a swept file's deletion",                 # the 2026-12-24 apostrophe
    "        # it's 'quoted' and (parenthesised)",
    "        <# a block comment's own 'quotes' #>",
])
def test_a_comment_cannot_change_what_is_read(comment):
    before = rl.data_artifacts()
    anchor = "        'signals.json',"
    assert anchor in SRC
    mutated = SRC.replace(anchor, comment + "\n" + anchor, 1)
    assert rl.array_entries(mutated, "DataArtifacts") == before


def test_it_refuses_rather_than_narrows():
    with pytest.raises(ValueError):
        rl.array_entries(SRC.replace("'signals.json',", "'signals json',", 1), "DataArtifacts")
    with pytest.raises(ValueError):
        rl.array_entries(SRC.replace("'signals.json',", "'signals.json', 'extra.js',", 1), "DataArtifacts")
    with pytest.raises(ValueError):
        rl.array_entries("nothing here", "DataArtifacts")


def test_no_reader_parses_the_array_with_comments_left_in():
    """A module that regex-reads `$DataArtifacts = @(` must strip comments or use this parser.

    The ones that strip with their own `_code()` (comments removed before any search) are fine and
    predate this module; the ones that did not are what went blind on 2026-12-24.
    """
    offenders = []
    for path in sorted(list((ROOT / "tests").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))):
        if path.name in ("runner_lists.py", "test_runner_lists.py"):
            continue
        src = path.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"\\\$DataArtifacts\\s\*=", src):
            continue
        strips = "runner_lists" in src or re.search(r'\(\?m\)#\.\*\$', src)
        if not strips:
            offenders.append(path.name)
    assert offenders == [], f"read $DataArtifacts with comments in: {offenders}"
