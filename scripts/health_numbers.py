"""Print CLAUDE.md rule 8's five health numbers as the line a NIGHTLY_LOG.md entry opens with.

WHY THIS EXISTS - 2026-11-02. Every session works the five numbers out by hand before it does
anything else, and the hand-made versions have gone wrong in exactly the ways rule 8 records: the
evidence line read off the wrong horizon for weeks, and a hand-written "age 1 day" stayed in a file
for eight days. The brief already computes most of them (``write_brief.ic_observations``,
``outcome``); this prints them in the log's own shape, from the same functions, so the entry and
the brief cannot disagree. Read the line before pasting it: it reports, it does not judge whether
the session should change its plan - rule 8's "if it exceeds 40, finding out why is that session's
work" still needs a reader.

Read-only. Never raises; a number it cannot read says "unknown" and why.

    python scripts/health_numbers.py
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import write_brief as wb  # noqa: E402

# A code-session log is finished once the runner has started its brief (it does so from
# `finally`, whatever happened). The session reading this is usually inside the newest log, which
# has no such line yet - so "the last code session" is the newest *finished* one. That is
# "Writing morning brief", not "Morning brief published" (2026-11-03): a run that could not reach
# GitHub never publishes one, so the 06:00 session skipped that morning for a DNS failure was
# passed over as unfinished, and the line reported the day before's login failure in its place.
FINISHED = wb.FINISHED
OPEN_ITEM = re.compile(r"^\*\*(\d+(?:\.\d+)?)\. ([^*(]+?)\s*\(opened (\d{4}-\d{2}-\d{2})", re.M)

# The runner's own marker for a session that never started, and nothing else.
#
# WHY THIS IS A PATTERN AND NOT A SUBSTRING - 2026-11-03. This function used to ask
# ``"SESSION DID NOT RUN" in text``, and the runner *logs this module's output* into every run log
# ("[INFO] Health: **Health (rule 8, all five):** last code session ran? **no** - ... SESSION DID
# NOT RUN (...)"). So the phrase appears in the log of a session that ran perfectly, carried there
# by the previous session's verdict - and the next run reads it back as its own.
#
# That makes the alarm **self-perpetuating**: from the first genuine failure onward, every later
# session is reported as "did not run" for ever, however healthy. Measured that day:
# `logs/nightly-2026-11-03_080346.log` ends "=== Run complete: shipped to main ===", merged six
# commits and tagged `good/2026-11-03`, and was reported as "**no** - SESSION DID NOT RUN ()" -
# with an empty reason, because the echoed copy reads "RUN (" where the real marker reads "RUN:".
# Both the 06:00 and 13:00 sessions were handed that false line in their prompts.
#
# It is the stuck-alarm twin of the stuck-green defect rule 8 exists for (2026-09-18: "a tripwire
# wired to a number that cannot stand still is decoration"). A health line that cannot leave the
# alarm state gets ignored, and an ignored line still looks like coverage - the watchdog row's own
# argument. So: match the runner's line shape (`[ERROR] SESSION DID NOT RUN: <reason>`), never the
# phrase wherever it appears.
DID_NOT_RUN = re.compile(r"\[ERROR\]\s*SESSION DID NOT RUN:\s*(.*)")
# An error the runner wrote itself - unindented; echoed native output under [ERROR] is indented.
RUNNER_ERROR = re.compile(r"^﻿?\[\d{2}:\d{2}:\d{2}\] \[ERROR\] (\S.*?)\s*$")


def last_code_session() -> str:
    for path in sorted(wb.LOGS.glob("nightly-*.log"), key=lambda p: p.stat().st_mtime, reverse=True):
        lines = wb.tail(path, 400)
        if wb.said(lines, *wb.NOT_A_SESSION) or not wb.said(lines, *FINISHED):
            continue
        marker = next((m for m in (DID_NOT_RUN.search(ln) for ln in lines) if m), None)
        if marker:
            why = marker.group(1).strip()
            # 2026-11-30: the runner writes this marker for any session that ends in an error, and
            # one cut off by a usage limit 47 minutes in (2026-11-28 13:00) had already committed
            # work that the gates passed and merged. It ran, and its work is live: say both. A
            # session that failed with nothing committed never prints "shipped" and stays a "no".
            if wb.said(lines, wb.COMPLETED[1]):
                return (f"yes, cut short - `logs/{path.name}` (ended on an error: {why[:140]}; "
                        "what it had committed passed the gates and shipped to main)")
            return f"**no** - `logs/{path.name}`: SESSION DID NOT RUN ({why[:140]})"
        state, _ = wb.outcome(lines)
        # A refused session whose work has since reached main ran and its work landed: not an alarm.
        if state.startswith("completed") or state.endswith("has since reached main"):
            return f"yes - `logs/{path.name}` ({state})"
        # Say why it stopped: "failed" alone sent a reader to the log for the one fact that matters.
        errors = [m.group(1) for m in map(RUNNER_ERROR.search, lines) if m]
        why = f": {errors[-1][:140]}" if errors else ""
        return f"**{state}** - `logs/{path.name}` ({state}{why})"
    return "unknown - no finished code-session log in logs/"


# A data-run log that records no run: the 18:00 same-day retry finding the 02:00 run already
# published, or standing down (data-run.ps1 -Retry, 2026-11-10). Read as "the newest run", it made
# the health line say "Data loop published? **no** ... failed" on every evening after a good
# morning - first seen by an owner-run session at 21:00 on 2026-11-19.
DATA_NOT_A_RUN = ("Data loop already completed successfully today",
                  "Same-day retry standing down")


def data_loop() -> str:
    path = None
    for p in sorted(wb.LOGS.glob("datarun-*.log"), key=lambda q: q.stat().st_mtime, reverse=True):
        if not wb.said(wb.tail(p, 60), *DATA_NOT_A_RUN):
            path = p
            break
    if not path:
        return "unknown - no data-run log in logs/"
    lines = wb.tail(path, 2000)
    state, _ = wb.outcome(lines)
    # check_run_health's verdict is native output, so it is the one marker read indented.
    passed = any(m.lstrip().startswith("HEALTH: PASS") for m in wb.messages(lines))
    health = "HEALTH: PASS" if passed else "no HEALTH: PASS line"
    published = wb.said(lines, "=== Data loop complete ===")
    verdict = "yes" if published else "**no**"
    return f"{verdict} - `logs/{path.name}` ({state}; {health})"


def evidence_base(today: datetime | None = None) -> str:
    return wb.ic_observations(today)


def priority_0() -> str:
    try:
        cfg = (ROOT / "config.yaml").read_text(encoding="utf-8")
    except OSError:
        return "unknown - config.yaml unreadable"
    m = re.search(r"^\s*allow_auto_apply:\s*(\w+)", cfg, re.M)
    flag = m.group(1) if m else "unknown"
    return f"`allow_auto_apply` **{flag}**" + ("" if flag == "false" else " - rule 4 says false")


def open_items(claude_md: str | None = None, today: datetime | None = None) -> list[tuple[str, str, int]]:
    """(number, title, age in days) for each item under "### Open" carrying an opened date and
    not marked closed or done in its own heading, in file order."""
    text = claude_md if claude_md is not None else (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    start = text.find("### Open")
    if start < 0:
        return []
    today = today or datetime.now()
    out = []
    for m in OPEN_ITEM.finditer(text, start):
        line = text[m.start(): text.find("\n", m.start())]
        if re.search(r"\b(CLOSED|DONE)\b", line):
            continue
        age = (today.date() - datetime.strptime(m.group(3), "%Y-%m-%d").date()).days
        out.append((m.group(1), m.group(2).strip().rstrip(".").strip(), age))
    return out


# A standing programme's age since it was opened measures nothing (2026-11-17). 0.13, the Factor
# Lab, is one finished experiment every lab Friday with no end: its "age 36 days" grew every day
# while it shipped on schedule, six sessions in a row logged it as "deferred", and the
# deferral-streak rule - written for a task that sits untouched - was about to force a session to
# "resolve" a programme that was not late. So an item whose heading says where its progress is
# recorded - "progress in `plan/<file>.md`" - also reports the days since the newest dated bullet
# under that file's "## Progress". Derived, never written by hand (rule 8: a hand-written age was
# still saying 1 day eight days later).
STANDING = re.compile(r"progress in `([^`]+)`")
PROGRESS_BULLET = re.compile(r"^- \*\*(\d{4}-\d{2}-\d{2})(.*)$", re.M)
# A bullet that says so in its first line records upkeep, not progress, and does not reset the clock
# (2026-12-11 retrospective: the 12-04 library refresh, "a refresh and not an experiment", made the
# lab read 7 days fresh when its last experiment was 16 days old).
NOT_PROGRESS = re.compile(r"\bnot an experiment\b", re.I)
STANDING_BOUND_DAYS = 21  # lab Fridays alternate with retrospectives: 14 days, plus one lost week


def last_advanced(claude_md: str | None = None, today: datetime | None = None,
                  root: Path | None = None) -> dict[str, tuple[str, int | None]]:
    """{item number: (plan path, days since its newest dated Progress bullet or None)} for each
    open item whose heading names a progress file."""
    text = claude_md if claude_md is not None else (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    start = text.find("### Open")
    if start < 0:
        return {}
    today = today or datetime.now()
    out: dict[str, tuple[str, int | None]] = {}
    for m in OPEN_ITEM.finditer(text, start):
        line = text[m.start(): text.find("\n", m.start())]
        s = STANDING.search(line)
        if not s or re.search(r"\b(CLOSED|DONE)\b", line):
            continue
        days = None
        try:
            plan = ((root or ROOT) / s.group(1)).read_text(encoding="utf-8")
            at = plan.find("## Progress")
            dates = [datetime.strptime(d, "%Y-%m-%d").date()
                     for d, rest in PROGRESS_BULLET.findall(plan[at:] if at >= 0 else "")
                     if not NOT_PROGRESS.search(rest)]
            dates = [d for d in dates if d <= today.date()]
            if dates:
                days = (today.date() - max(dates)).days
        except (OSError, ValueError):
            pass
        out[m.group(1)] = (s.group(1), days)
    return out


def top_roadmap(today: datetime | None = None) -> str:
    try:
        items = open_items(today=today)
    except OSError:
        return "unknown - CLAUDE.md unreadable"
    if not items:
        return "unknown - no item under \"### Open\" carries an opened date"
    num, title, age = items[0]
    rest = "; ".join(f"{n} {a}d" for n, _, a in items[1:])
    standing = ""
    try:
        path, days = last_advanced(today=today).get(num, (None, None))
    except OSError:
        path, days = None, None
    if path:
        if days is None:
            standing = f"; a standing programme - no dated bullet under Progress in `{path}`"
        else:
            late = f" - **past its {STANDING_BOUND_DAYS}-day bound**" if days > STANDING_BOUND_DAYS else ""
            standing = (f"; a standing programme, last advanced **{days} days** ago per `{path}`"
                        f" (bound {STANDING_BOUND_DAYS}){late}")
    return f"**{num}, {title}** (age **{age} days**{standing})" + (f"; also open: {rest}" if rest else "")


# Work a ship gate refused, still waiting on origin (2026-11-04). When the runner's gates fail it
# pushes the session's branch "for inspection" and stops - and until this line nothing told the
# next session the work existed. On 2026-11-04 the 06:00 session decided an owner-queue proposal,
# a one-off rehearsal failure kept it off main, and the 13:00 session would have started from a
# main without it - and without the morning's NIGHTLY_LOG entry, which was on the same branch.
def held_back(run=None) -> list[tuple[str, int, str]]:
    """(branch, commits not on origin/main, newest subject) for each origin/nightly/* branch
    carrying commits origin/main lacks, newest first. Reads the refs as they stand: the runner
    fetches with --prune before computing this line. Never raises; unreadable means none."""
    import subprocess
    run = run or (lambda args: subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                                              text=True, encoding="utf-8", errors="replace"))
    try:
        refs = run(["for-each-ref", "--sort=-committerdate", "--format=%(refname:short)",
                    "refs/remotes/origin/nightly/"])
        if refs.returncode != 0:
            return []
        out = []
        for ref in (r.strip() for r in refs.stdout.splitlines()):
            if not ref:
                continue
            n = run(["rev-list", "--count", f"origin/main..{ref}"])
            if n.returncode != 0 or not n.stdout.strip().isdigit() or int(n.stdout) == 0:
                continue
            subj = run(["log", "-1", "--format=%s", ref]).stdout.strip()
            out.append((ref, int(n.stdout), subj))
        return out
    except (OSError, ValueError):
        return []


def held_back_text(items: list[tuple[str, int, str]]) -> str:
    if not items:
        return ""
    parts = [f"`{ref}` ({n} commit{'s' if n != 1 else ''}, newest: {subj[:90]})" for ref, n, subj in items]
    return (" **Held back by the gates, not on main:** " + "; ".join(parts)
            + " - see prompts/nightly.md, \"Work the gates held back\".")


def line(today: datetime | None = None) -> str:
    return ("**Health (rule 8, all five):** last code session ran? " + last_code_session()
            + ". Data loop published? " + data_loop()
            + ". Evidence base at `1m`: " + evidence_base(today)
            + ". Priority 0: " + priority_0()
            + ". Top open roadmap item: " + top_roadmap(today) + "."
            # Not one of rule 8's five: the product's own pulse, beside them so the trade between
            # defect-fixing and product work is visible when it is made (2026-11-19).
            + " Shipped to readers: " + wb.shipped_to_readers(today=today) + "."
            + held_back_text(held_back()))


def main() -> int:
    # The line quotes log text, and a piped Windows stdout is cp1252: one character it cannot
    # write cost the 2026-11-30 session its whole health line and turned main red.
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError, OSError):
        pass
    try:
        print(line())
    except Exception as e:  # noqa: BLE001 - a helper that prints a status must not be the failure
        print(f"health_numbers: could not compute ({type(e).__name__}: {e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
