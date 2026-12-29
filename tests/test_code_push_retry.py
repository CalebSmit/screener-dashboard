"""The code loop's push to main must not jam both loops for a day (2026-12-28).

WHY THIS EXISTS. On 2026-12-27 the 13:00 session passed all five gates and the runner merged it.
The push met "Could not resolve host: github.com" and the runner stopped with "Push to main failed.
Local main is ahead; resolve by hand." The next morning brief is a commit on origin/main, so local
main, holding seven unpushed commits, had diverged: the 02:00 data run, the 06:00 and 13:00 code
sessions and the 18:00 retry of 2026-12-28 each stopped on "cannot fast-forward". The data loop had
been given this protection on 2026-11-23 (`tests/test_data_push_retry.py`); the code loop had not -
the asymmetry CLAUDE.md warns about, the other way round.

What is pinned here:

* **The push is tried several times**, with a wait between.
* **A push that never lands leaves local main level with origin/main.** The runner asks origin
  whether the merge arrived after all; if not it takes back only its own merge (first parent = where
  main stood), never with `--hard`, and the gated work stays on its branch.
* **The next run pushes a held branch that is only on this machine**, because the health line finds
  held work by reading `origin/nightly/*`.
* The take-back is checked on a real repository: main returns to where it stood, the tree is clean,
  the branch still holds the work, and a later brief commit fast-forwards.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "scripts" / "nightly-screener.ps1"
PUSH = "'push', 'origin', 'main'"
TAKE_BACK = "'reset', '-q', '--keep', $preMerge"


def _src() -> str:
    return RUNNER.read_text(encoding="utf-8-sig").replace("\r\n", "\n")


def _push_block() -> str:
    src = _src()
    start = src.index("$PushTries =")
    return src[start:src.index("# --- Tag the rollback point", start)]


def test_the_push_is_tried_more_than_once_with_a_wait_between():
    block = _push_block()
    tries = int(re.search(r"\$PushTries = (\d+)", block).group(1))
    wait = int(re.search(r"\$PushWaitSeconds = (\d+)", block).group(1))
    assert tries >= 3, "one try is what lost 2026-12-28"
    assert 20 <= wait and tries * wait <= 600, "long enough for a blip to pass, short enough for an unattended run"
    loop = block[block.index("foreach ($try in 1..$PushTries)"):block.index("if ($push.ExitCode -ne 0) {")]
    assert PUSH in loop and "break" in loop and "Start-Sleep -Seconds $PushWaitSeconds" in loop


def test_main_is_pushed_from_one_place_and_only_after_the_gates():
    src = _src()
    assert src.count(PUSH) == 1
    assert src.index("SHIP GATES FAILED") < src.index("All gates passed. Merging to main.") < src.index(PUSH)


def test_a_push_that_never_lands_takes_back_only_its_own_merge():
    block = _push_block()
    failed = block[block.index("if ($push.ExitCode -ne 0) {"):]
    fetch = failed.index("'fetch', 'origin', 'main'")
    arrived = failed.index("if ($remoteHead -eq $shipped)")
    own = failed.index("$parent -eq $preMerge")
    reset = failed.index(TAKE_BACK)
    keep = failed.index("'push', '-u', 'origin', $Branch")
    stop = failed.index("Stop-Run")
    assert fetch < arrived < own < reset < keep < stop, \
        "ask origin first; take back only this run's own merge; push the branch that holds the work; then stop"
    assert "--hard" not in failed, "never a hard reset: --keep refuses rather than lose a local change"
    src = _src()
    assert src.index("$preMerge = (Invoke-Native 'git' @('rev-parse', 'HEAD'))") < src.index("'merge', '--no-ff', $Branch")


def test_the_ending_that_left_main_ahead_is_gone():
    assert "Local main is ahead; resolve by hand." not in _src()


def test_a_merge_taken_back_is_not_called_shipped():
    block = _push_block()
    src = _src()
    assert "shipped to main" not in block and "$SuccessMarker" not in block
    assert src.index("Push to main failed $PushTries times") < src.index("=== Run complete: shipped to main ===")


def test_the_next_run_pushes_held_work_that_is_only_on_this_machine():
    src = _src()
    start = src.index("# --- Push held work that exists only on this machine")
    block = src[start:src.index("# --- Branch ---", start)]
    assert "'branch', '--no-merged', 'main'" in block and "-like 'nightly/*'" in block
    assert '"refs/remotes/origin/$b"' in block and "'push', '-u', 'origin', $b" in block
    assert "Stop-Run" not in block, "a branch push that fails is a warning, never the end of the session"
    assert src.index("'pull', '--ff-only'") < start < src.index("Invoking Claude Code")


# ---------------------------------------------------------------------------
# The same git commands on a real repository.
# ---------------------------------------------------------------------------

def _git(cwd, *args):
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, f"git {' '.join(args)}: {done.stderr}"
    return done.stdout.strip()


def test_taking_the_merge_back_leaves_main_able_to_fast_forward(tmp_path):
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    other = tmp_path / "other"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    _git(tmp_path, "clone", "-q", str(origin), str(work))
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false")):
        _git(work, "config", key, value)
    (work / "a.txt").write_text("one\n", encoding="utf-8")
    _git(work, "add", "a.txt")
    _git(work, "commit", "-q", "-m", "base")
    _git(work, "push", "-q", "origin", "HEAD:main")
    _git(work, "branch", "-q", "-u", "origin/main")

    # The session's branch, gated and merged - and a push that never lands.
    _git(work, "checkout", "-q", "-b", "nightly/x")
    (work / "b.txt").write_text("work\n", encoding="utf-8")
    _git(work, "add", "b.txt")
    _git(work, "commit", "-q", "-m", "session work")
    _git(work, "checkout", "-q", "main")
    pre_merge = _git(work, "rev-parse", "HEAD")
    _git(work, "merge", "-q", "--no-ff", "nightly/x", "-m", "nightly")
    assert _git(work, "rev-parse", "HEAD~1") == pre_merge, "the runner's own-merge test"

    # Meanwhile the brief lands on origin/main, as publish-brief.ps1 puts it there.
    _git(tmp_path, "clone", "-q", str(origin), str(other))
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false")):
        _git(other, "config", key, value)
    (other / "BRIEF.md").write_text("brief\n", encoding="utf-8")
    _git(other, "add", "BRIEF.md")
    _git(other, "commit", "-q", "-m", "brief")
    _git(other, "push", "-q", "origin", "HEAD:main")

    # Without the take-back this is the 2026-12-28 jam.
    _git(work, "fetch", "-q", "origin")
    jam = subprocess.run(["git", "pull", "--ff-only"], cwd=work, capture_output=True, text=True)
    assert jam.returncode != 0, "premise: a merge left on local main cannot fast-forward past the brief"

    # The take-back, with the runner's arguments.
    assert TAKE_BACK in _src()
    _git(work, "reset", "-q", "--keep", pre_merge)
    assert _git(work, "rev-parse", "HEAD") == pre_merge
    assert _git(work, "status", "--porcelain") == "", "the tree is clean for the next run"
    assert not (work / "b.txt").exists()
    assert _git(work, "rev-list", "--count", "main..nightly/x") == "1", "the gated work stays on its branch"
    _git(work, "pull", "-q", "--ff-only")
    assert (work / "BRIEF.md").exists(), "and the next run fast-forwards"
