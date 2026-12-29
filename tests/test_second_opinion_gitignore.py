"""The second opinion's working folder is ignored by git.

``scripts/data-run.ps1`` sweeps untracked files with ``git stash push -u`` before the 02:00 run.
An unignored ``data/second_opinion/`` would be stashed away with the evening job's read in it.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_second_opinion_folder_is_ignored():
    lines = [ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert "data/second_opinion/" in lines
    # The tracked daily log is a different folder and must not be caught by the same line.
    assert "data/second_opinion_log/" not in lines
    assert "data/second_opinion*" not in lines
