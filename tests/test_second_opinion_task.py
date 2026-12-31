"""The second opinion's night is a seventh scheduled task, and it must stay harmless.

It mirrors ``tests/test_option_quote_refresh_task.py``: the task publishes nothing, so it needs
no gates of its own - which is true only while it runs no git command, takes no repo lock and
writes only under the gitignored ``data/second_opinion/``. Unlike the quote refresh it spends
Claude quota, so its description must say so.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTER = ROOT / "scripts" / "register-tasks.ps1"
REFRESH = ROOT / "scripts" / "refresh-second-opinion.ps1"
DATA_RUN = ROOT / "scripts" / "data-run.ps1"
NIGHTLY = ROOT / "scripts" / "nightly-screener.ps1"

TASK_NAME = "Screener Second Opinion"


def _src(p: Path) -> str:
    return p.read_text(encoding="utf-8-sig")


def _spec() -> str:
    """The task's own entry in ``$Specs``, up to the end of its Description line."""
    src = _src(REGISTER)
    m = re.search(r"Name\s*=\s*'" + re.escape(TASK_NAME) + r"'", src)
    assert m, f"{TASK_NAME} has no entry in $Specs"
    block = src[m.start():]
    return block[:block.index("\n", block.index("Description"))]


def _block() -> str:
    spec = _spec()
    return spec[:spec.index("Description")]


def test_the_script_exists_and_the_definition_is_in_version_control():
    assert REFRESH.exists(), "register-tasks.ps1 would SKIP a task whose script is missing"
    assert "refresh-second-opinion.ps1" in _block()
    src = _src(REGISTER)
    assert src.index("'Screener Option Quotes'") < src.index(f"'{TASK_NAME}'") < src.index("'Screener Midday Session'")
    assert TASK_NAME in _src(REFRESH)


def test_it_runs_in_the_evening_sunday_to_thursday():
    """After the quote task and the 18:00 retry's latest end, done before the 02:00 run it feeds."""
    block = _block()
    assert re.match(r"^(?:9|10):\d{2}PM$", re.search(r"At\s*=\s*'([^']+)'", block).group(1))
    days = re.findall(r"'(\w+day)'", re.search(r"Days\s*=\s*@\(([^)]*)\)", block).group(1))
    assert days == ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"]


def test_no_logon_trigger_no_catch_up_three_hours():
    block = _block()
    assert re.search(r"NoLogon\s*=\s*\$true", block) and re.search(r"NoCatchUp\s*=\s*\$true", block)
    assert "LogonDelay" not in block
    assert re.search(r"Limit\s*=\s*\(New-TimeSpan -Hours 3\)", block)
    assert re.findall(r"LogonDelay\s*=\s*'(PT\d+M)'", _src(REGISTER)) == ["PT3M", "PT20M"]


def test_the_description_says_what_it_costs_and_what_it_cannot_do():
    spec = _spec()
    assert "Claude quota" in spec and "can never change a score" in spec


def test_it_takes_no_repo_lock_and_runs_no_mutating_git_command():
    src = _src(REFRESH)
    assert "Enter-RepoLock" not in src and "repo-lock.ps1" not in src
    for cmd in ("git add", "git commit", "git push", "git checkout", "git merge", "git reset", "git stash",
                "git tag", "git pull"):
        assert cmd not in src, cmd
    assert "git status --porcelain" in src and "dirty" in src.lower()


def test_it_exits_zero_whatever_the_night_returned():
    src = _src(REFRESH)
    assert re.search(r"^exit 0\s*$", src, re.M) and "exit 1" not in src
    assert "$ErrorActionPreference = 'Continue'" in src
    assert "& python -m second_opinion nightly" in src and "2>&1" in src
    assert "if ($code -ne 0)" in src and "'WARN'" in src


def test_it_logs_like_the_other_runners():
    src = _src(REFRESH)
    assert '"second-opinion-"' in src and "'logs'" in src and "function Write-Log" in src
    assert "'[{0}] [{1}] {2}'" in src.replace('"', "'")


def test_the_smoke_cap_is_passed_only_when_asked_for():
    src = _src(REFRESH)
    assert "[int]$MaxCalls = 0" in src
    assert re.search(r"if \(\$MaxCalls -gt 0\) \{[^}]*'--max-calls', \$MaxCalls", src)


def test_the_loops_never_call_it():
    for p in (DATA_RUN, NIGHTLY):
        assert "refresh-second-opinion" not in _src(p) and "second_opinion nightly" not in _src(p), p.name


def test_bom_and_ascii():
    raw = REFRESH.read_bytes()
    assert raw[:3] == b"\xef\xbb\xbf"
    assert all(b < 128 for b in raw[3:])


def test_a_worktree_reads_the_main_checkouts_page():
    """Until the branch is merged the script exists only in a linked worktree, whose own copy of
    the published page is as old as the branch."""
    src = _src(REFRESH)
    assert "SO_SHARED_ROOT" in src and "-PathType Leaf" in src and "(-not $env:SO_SHARED_ROOT)" in src


def test_only_registers_one_task_and_leaves_the_rest():
    src = _src(REGISTER)
    assert "[string]$Only = ''" in src
    i = src.index("if ($Only) {")
    assert i < src.index("foreach ($s in $Specs) {"), "the filter must come before anything is registered"
    assert "Where-Object { $_.Name -eq $Only }" in src[i:i + 200]
