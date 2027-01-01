#!/usr/bin/env python3
"""Write MORNING_BRIEF.md - a plain-language summary of the last runs.

The owner asked to be told what happened each night without having to read
logs. This assembles that from what the loops already produce: the run logs,
the improvement-engine evidence, git history, and the session's own
NIGHTLY_LOG.md entry.

It is committed, so it is also readable on GitHub, and the push that carries it
triggers a GitHub notification email if the repo is watched.

Usage:
    python scripts/write_brief.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
BRIEF = ROOT / "MORNING_BRIEF.md"


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# What a reader of the site or the lab sees: the page and its payload builder, the per-stock
# sentences, the methodology page's generator, the research page, the lab. A commit that touches one
# of these changed something a user can see or read; one that touches none did not (2026-11-19).
READER_FACING = ("generate_dashboard.py", "stock_summary.py", "run_screener.py", "research_page.py",
                 "lab.html", "lab_engine.js", "factor_lab.py", "metric_lineage.py", "calc_trace.py")
# Commits that publish rather than change anything: the data loop's run and the brief.
NOT_A_CHANGE = ("data: ", "brief: ", "Merge ")
SHIPPED_DAYS = 7


def shipped_to_readers(days: int = SHIPPED_DAYS, log_text: str | None = None,
                       changelog: str | None = None, today: datetime | None = None) -> str:
    """The one number for whether the routine is improving the product (2026-11-19).

    Between 2026-11-05 and 11-19 seventeen scheduled sessions shipped no change a reader could see,
    every one of them busy and defensible on the day, and no figure anywhere said so (the fresh-eyes
    review, finding 4). Counted, not judged: commits in the last ``days`` days that changed a
    READER_FACING file, and METHODOLOGY_CHANGELOG.md entries dated in the same window. Zero for a
    week is the signal. ``log_text`` is ``git log --format=%x00%s --name-only`` output (tests).
    """
    today = today or datetime.now()
    if log_text is None:
        log_text = git("log", f"--since={days}.days", "--no-merges", "--format=%x00%s", "--name-only")
    commits = 0
    for block in log_text.split("\x00")[1:]:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines or lines[0].startswith(NOT_A_CHANGE):
            continue
        if any(f in READER_FACING for f in lines[1:]):
            commits += 1
    if changelog is None:
        try:
            changelog = (ROOT / "METHODOLOGY_CHANGELOG.md").read_text(encoding="utf-8")
        except OSError:
            changelog = ""
    cutoff = (today - timedelta(days=days)).strftime("%Y-%m-%d")
    entries = sum(1 for d in re.findall(r"^## (\d{4}-\d{2}-\d{2})", changelog, re.M) if d > cutoff)
    flag = " - **nothing reached a reader this week**" if commits == 0 and entries == 0 else ""
    return (f"{commits} commit(s) changed what a reader sees, {entries} methodology change(s), "
            f"in the last {days} days{flag}")


def newest(pattern: str) -> Path | None:
    files = sorted(LOGS.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


# A runner's log line: "[HH:MM:SS] [LEVEL] message". Everything a runner echoes - git and pytest
# output, the merge stat, the commit subjects it is about to merge - is logged as a message too,
# indented where it is native output, and the health line it hands the session is a message of its
# own. So an outcome marker counts only as the start of a message the runner wrote itself, never
# as a phrase found anywhere in the text (2026-11-03). The phrase test is how the health line's
# "SESSION DID NOT RUN" alarm became self-perpetuating (health_numbers.DID_NOT_RUN), and every
# check below had the same shape: a commit subject reading "... shipped to main" or "Standing down
# ...", echoed before the merge, would have re-classified the run that merged it.
LOG_LINE = re.compile(r"^﻿?\[\d{2}:\d{2}:\d{2}\] \[(?:INFO|WARN|ERROR)\] (.*?)\s*$")


def messages(lines: list[str]) -> list[str]:
    """The runner's messages, in order, with any indentation kept (echoed output is indented)."""
    return [m.group(1) for m in map(LOG_LINE.match, lines) if m]


def said(lines: list[str], *starts: str) -> bool:
    """Whether the runner itself wrote a message beginning with one of ``starts``."""
    return any(msg.startswith(starts) for msg in messages(lines))


# A code-session log that records no session: a dry run, or an extra slot standing down because
# the owner was working (scripts/nightly-screener.ps1 -Slot). Since 2026-10-14 there can be several
# of these a day, and the newest log is no longer necessarily the newest *session* - a 08:15 dry
# run published a brief calling the day's code session "failed".
NOT_A_SESSION = ("=== Dry run complete ===", "Standing down")
# The runners' own outcome lines, verbatim (data-run.ps1, nightly-screener.ps1, Stop-Run).
COMPLETED = ("=== Data loop complete ===", "=== Run complete: shipped to main ===")
NO_CHANGES = ("=== Run complete (no changes) ===",)
STOPPED = ("Run discarded",)
# A code session whose work a ship gate refused: it ran and did work, which sits on its branch.
# Called "stopped deliberately" until 2026-11-04, which read as the session choosing to stop and
# did not say where the work was.
GATES_FAILED = ("SHIP GATES FAILED:",)
# The runner lists a refused session's commits under this line, newest first, one indented
# "<sha> <subject>" message each (nightly-screener.ps1, before the gate verdict).
NEW_COMMITS = re.compile(r"^\d+ new commit\(s\) since main was at [0-9a-f]+$")
COMMIT_LINE = re.compile(r"^\s+([0-9a-f]{7,40}) ")


def held_work_landed(lines: list[str]) -> bool:
    """Whether the newest commit a gate-refused session made is now on ``origin/main``.

    Added 2026-11-04. That morning the 06:00 session's work was refused by a gate failure that never
    reproduced, an owner-run session merged it after re-running all five gates, and the 13:00
    session's health line still said "held back by its gates" - so that session spent its opening
    looking for a branch to merge that was already on main. The log is history and cannot change; the
    answer has to come from where the work is now. False whenever it cannot be shown - no commit
    listed, or a sha git does not know - so the warning is never softened on a guess.
    """
    msgs = messages(lines)
    for i, m in enumerate(msgs):
        if NEW_COMMITS.match(m) and i + 1 < len(msgs):
            sha = COMMIT_LINE.match(msgs[i + 1])
            if not sha:
                return False
            try:
                return subprocess.run(
                    ["git", "merge-base", "--is-ancestor", sha.group(1), "origin/main"],
                    cwd=ROOT, capture_output=True, timeout=30).returncode == 0
            except (OSError, subprocess.SubprocessError):
                return False
    return False


def refused_label(lines: list[str]) -> str:
    """A data run its own gates discarded, and which gate (2026-11-20).

    Called "stopped deliberately" until then. On 2026-11-20 the health line read "(stopped
    deliberately; HEALTH: PASS)" for a run the published-claims gate had refused with seven failed
    tests - accurate, and it sent the reader to the one gate that had passed. The runner's own
    ``Run discarded`` line names the gate; say it."""
    for msg in messages(lines):
        if msg.startswith(STOPPED):
            why = msg[len(STOPPED[0]):].lstrip(" :-").split(" - ")[0].strip().removeprefix("by ").rstrip(" .")
            return f"refused by its publish gates ({why})" if why else "refused by its publish gates"
    return "refused by its publish gates"


# Written from the runner's `finally`, after everything else: a log without it is still running.
FINISHED = ("Writing morning brief",)


# --- What the site's readers are told about a run that was not published (2026-12-09) ----------
# The page has said "N weekday runs since then have not [appeared]" since 2026-10-27 and never why.
# On 2026-12-08..09 three runs in a row were refused because the data source served no revenue
# figures, and a reader saw a ranking going stale with no account of it. The brief is already
# published after every run and already served by Pages beside the page, so it is the channel: its
# last line is one machine-readable comment the page reads when it finds itself behind
# (generate_dashboard.py, `showHeldBack`). It carries a date, a verdict, a kind from the fixed list
# below and metric keys - never a sentence. The page writes the sentence, so nothing a log happens
# to contain can reach a reader.
RUN_STATUS_MARK = "run-status"
SCREENER_STARTED = ("Running: python run_screener.py",)
LOG_DATE = re.compile(r"datarun-(\d{4}-\d{2}-\d{2})_\d{6}\.log$")
# check_run_health's line for a weighted metric the source stopped serving (its `FAIL` prefix is
# part of an echoed, indented message).
INPUT_EMPTIED = re.compile(r"^\s*FAIL ([a-z0-9_]+): available for 0/\d+ stocks, was \d+/\d+ on ")
HEALTH_FAIL = re.compile(r"^\s*FAIL ")
STATUS_KINDS = ("inputs_missing", "data_checks", "page_checks", "source", "unfinished")


def run_kind(lines: list[str]) -> tuple[str, list[str]]:
    """Why a data run that started the screener published nothing: a kind and the emptied inputs."""
    msgs = messages(lines)
    fails = [m for m in msgs if HEALTH_FAIL.match(m)]
    emptied = [INPUT_EMPTIED.match(m).group(1) for m in fails if INPUT_EMPTIED.match(m)]
    stopped = next((m for m in msgs if m.startswith(STOPPED)), "")
    if "health check" in stopped or "could not verify it was healthy" in stopped:
        if fails and len(emptied) == len(fails):
            return "inputs_missing", sorted(emptied)
        return "data_checks", []
    if "published-claims" in stopped:
        return "page_checks", []
    if "synthetic data" in stopped or "fetch failure rate" in stopped or "no data quality log" in stopped:
        return "source", []
    if stopped or said(lines, "Refusing to publish", "Dashboard generation failed"):
        return "page_checks", []
    return "unfinished", []


def run_status(logs: Path | None = None) -> dict | None:
    """The newest data run that started the screener: did it publish, and if not, why.

    The newest *informative* log of the newest day, because a day can hold more than one run: on
    2026-12-09 the 02:00 run was refused by the health check and a 09:21 catch-up died mid-fetch,
    and "it did not finish" would have hidden the refusal that is the actual account. A published
    run always wins - once one publishes, nothing earlier that day matters. None when no run can
    be read, and the page then says only what it always said."""
    runs = []
    for path in sorted((logs or LOGS).glob("datarun-*.log"), key=lambda p: p.name, reverse=True)[:12]:
        when = LOG_DATE.search(path.name)
        lines = tail(path, 2000)
        if when and said(lines, *SCREENER_STARTED):
            runs.append((when.group(1), lines))
    if not runs:
        return None
    day = runs[0][0]
    todays = [lines for d, lines in runs if d == day]
    if any(said(lines, *COMPLETED) for lines in todays):
        return {"v": 1, "date": day, "published": True}
    kinds = [run_kind(lines) for lines in todays if said(lines, *FINISHED)]
    if not kinds:
        return None                       # still running: say nothing yet
    kind, inputs = next((k for k in kinds if k[0] != "unfinished"), kinds[0])
    status = {"v": 1, "date": day, "published": False, "kind": kind}
    if inputs:
        status["inputs"] = inputs
    return status


def run_status_line(status: dict | None) -> str:
    """The brief's last line. An HTML comment, so the brief reads the same on GitHub."""
    if not status:
        return ""
    return f"<!-- {RUN_STATUS_MARK} {json.dumps(status, sort_keys=True, separators=(',', ':'))} -->"


def newest_session(pattern: str = "nightly-*.log") -> Path | None:
    """The newest log that records a session that actually ran."""
    for path in sorted(LOGS.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True):
        if not said(tail(path, 60), *NOT_A_SESSION):
            return path
    return None


def tail(path: Path | None, n: int = 400) -> list[str]:
    if not path or not path.exists():
        return []
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def run_age(path: Path | None) -> tuple[str, int | None]:
    """How long ago this loop last ran, and whether that is alarming.

    The brief reads the *newest* log and reports its outcome. If a loop stops
    firing entirely there is no new log, so the brief keeps cheerfully
    reporting the last successful run - which is exactly how 2026-08-17..20
    passed unnoticed, and how the machine sat at a login screen for six days
    with the status page saying everything was fine. Absence has to be louder
    than the last success.
    """
    if not path or not path.exists():
        return "never", None
    days = (datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)).days
    if days == 0:
        return "today", 0
    if days == 1:
        return "yesterday", 1
    return f"{days} days ago", days


def outcome(lines: list[str]) -> tuple[str, list[str]]:
    """Classify a run log and pull out the lines worth showing."""
    if not lines:
        return "did not run", []
    notable = [
        ln.split("] ", 2)[-1].strip()
        for ln in lines
        if "[ERROR]" in ln or "[WARN]" in ln or "ATTENTION - " in ln
    ]
    if said(lines, *COMPLETED):
        return "completed", notable
    if said(lines, *NO_CHANGES):
        return "completed, nothing to change", notable
    if said(lines, *GATES_FAILED):
        if held_work_landed(lines):
            return "held back by its gates, and that work has since reached main", notable
        return "held back by its gates (work kept on its branch, not on main)", notable
    if said(lines, *STOPPED):
        return refused_label(lines), notable
    return "failed", notable


# The payload keys this brief reads. Checked at runtime rather than assumed,
# because every lookup below uses `.get()` with a default: when the dashboard
# dropped the `portfolio` key on 2026-08-26 the Top 5 row simply stopped being
# emitted, with no error in the run log and nothing missing that anyone would
# notice from the page itself. A silently-shortened status page is the same
# failure shape as a silently-stalled loop.
PAYLOAD_KEYS = ("kpis", "stock_detail", "table_data")


def dashboard_facts() -> dict:
    path = ROOT / "dashboard_data.js"
    if not path.exists():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
        d = json.loads(text[text.index("{"):].rstrip().rstrip(";"))
    except (OSError, ValueError):
        return {}
    detail = d.get("stock_detail") or {}
    return {
        "timestamp": d.get("kpis", {}).get("run_timestamp", "?"),
        "scored": d.get("kpis", {}).get("stocks_scored", "?"),
        "priced": f"{sum(1 for v in detail.values() if v.get('price'))}/{len(detail)}",
        "targeted": f"{sum(1 for v in detail.values() if v.get('pt_mean'))}/{len(detail)}",
        "top5": top5_tickers(d.get("table_data") or []),
        "growth": growth_exposure(d.get("table_data") or []),
        "missing_keys": [k for k in PAYLOAD_KEYS if k not in d],
        "run_id": d.get("kpis", {}).get("run_id"),
    }


def revenue_source(run_id: str | None, runs_dir: Path | None = None, names: int = 6) -> str:
    """Where the published run read revenue, and how many stocks' annual statement the usual source
    has left a fiscal year behind the filings.

    Why (2026-12-31, the 2026-12-30 (13:00) session's Next 2): while the filings switch is on, a
    stock whose newer 10-K is filed but whose Yahoo annual statement is still on the year before is
    read for Yahoo's year (`filed_revenue` `other_year`; changelog 2026-12-30). On 12-30 Yahoo had
    updated none of 17 such stocks, three of whose 10-Ks were filed in November; if its annual
    statements are frozen, every December year-end joins the count as its 10-K arrives in February.
    The rule copes; this row is how a reader sees it happening. Read from the published run's own
    `meta.json` (`factor_engine_stats.filed_revenue`), never re-derived; empty when that run's
    folder or state is missing - the row is then left out, never guessed."""
    if not run_id:
        return ""
    try:
        meta = json.loads(((runs_dir or ROOT / "runs") / run_id / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    st = (meta.get("factor_engine_stats") or {}).get("filed_revenue")
    if not isinstance(st, dict) or "active" not in st:
        return ""
    if not st.get("active"):
        return "Yahoo (the filings switch is off)"

    def few(d) -> str:
        t = sorted(d or {})
        return ", ".join(t[:names]) + (f" and {len(t) - names} more" if len(t) > names else "")

    other, none = st.get("other_year") or {}, st.get("no_year") or {}
    parts = [f"**SEC filings** - Yahoo served none for {st.get('yahoo_missing', '?')} of "
             f"{st.get('universe', '?')}"]
    parts.append(f"**{len(other)}** read a fiscal year behind their newest 10-K, because Yahoo's annual "
                 f"statement has not added it" + (f" ({few(other)})" if other else ""))
    if none:
        parts.append(f"{len(none)} with no 10-K for Yahoo's year, fiscal-year revenue empty ({few(none)})")
    return "; ".join(parts)


def context_coverage() -> str:
    """How much of the context layer landed: usable option quotes (and the session they are
    from), SEC-sourced insider data, and the earnings-variability candidate. One line, so a
    session can see whether the 20:00 quote task and the SEC caches are doing their job."""
    try:
        t = (ROOT / "dashboard_context.js").read_text(encoding="utf-8")
        c = json.loads(t[t.index("{"):].rstrip().rstrip(";"))
        ctx = c.get("ctx") or {}
        n = len(ctx)
        ok = sum(1 for v in ctx.values() if v.get("os") in ("ok", "partial"))
        closed = sum(1 for v in ctx.values() if v.get("os") == "quotes-closed")
        sec = sum(1 for v in ctx.values() if (v.get("ins") or {}).get("src") == "sec")
        d = (ROOT / "dashboard_data.js").read_text(encoding="utf-8")
        dd = json.loads(d[d.index("{"):].rstrip().rstrip(";"))
        # `raw` is in dashboard_detail.js since 2026-11-27: fold every shard back, or this count
        # reads 0 every morning (the 2026-11-09 shape: a check of a moved field sees none of it).
        sys.path.insert(0, str(ROOT / "scripts"))
        import check_run_health as _health
        dd = _health.fold_shards(dd, _health._dir_reader(ROOT))
        ev = sum(1 for v in (dd.get("stock_detail") or {}).values()
                 if (v.get("raw") or {}).get("earnings_variability") is not None)
        return (f"options usable {ok}/{n}" + (f" ({closed} quotes-closed)" if closed else "")
                + f" - insider from SEC {sec}/{n} - earnings variability {ev}")
    except Exception:  # noqa: BLE001 - the brief must still publish
        return "no context payload"


GROWTH_BAND = 0.05      # the 2026-10-13 review's band for "close to neutral"


def growth_exposure(table: list[dict]) -> str:
    """The published ranking's lean on growth: Spearman of Composite against the Growth score.

    The methodology page stopped calling the ranking growth-neutral on 2026-11-02, when this
    drifted from -0.009 to +0.058 in three weeks (`research/2026-11-02-growth-exposure-drift.md`,
    an open proposal). The brief carries it every day so whoever decides that proposal sees the
    drift as it happens. Report only - it gates nothing."""
    try:
        import pandas as pd
        t = pd.DataFrame(table)
        rho = pd.to_numeric(t["Composite"], errors="coerce").corr(
            pd.to_numeric(t["growth_score"], errors="coerce"), method="spearman")
        if rho != rho:      # NaN
            return ""
        where = "within" if abs(rho) <= GROWTH_BAND else "OUTSIDE"
        return f"{rho:+.3f} ({where} the review's +-{GROWTH_BAND} band; 2026-10-13 read -0.009)"
    except Exception:  # noqa: BLE001 - the brief must still publish
        return ""


def top5_tickers(table: list[dict]) -> list[str]:
    """The dashboard's Top 5, computed the way the dashboard computes it.

    Until 2026-08-26 this read `portfolio.holdings`. That surface was removed
    that evening and its payload key went with it, so `d.get("portfolio", {})`
    quietly returned an empty dict, `top5` became `[]`, and the row was
    dropped. The brief has shipped without a Top 5 line ever since - the single
    most decision-relevant row on the owner's daily page, gone with no error
    anywhere, because every step of that path degrades silently.

    Mirrors `renderTop5()` in generate_dashboard.py: trap-flagged names are
    excluded, then rank order. Keep the two in step - if they disagree, the
    brief is telling the owner something the dashboard does not show.
    """
    ranked = [
        r for r in table
        if not r.get("Value_Trap_Flag")
        and not r.get("Growth_Trap_Flag")
        and r.get("Rank") is not None
        and r.get("Ticker")
    ]
    ranked.sort(key=lambda r: r["Rank"])
    return [r["Ticker"] for r in ranked[:5]]


OPTIMIZATION_HORIZON = "1m"
HORIZON_DAYS = {"1w": 7, "1m": 30, "3m": 90}


def _effective_observations(dates: list[str], horizon: str) -> int:
    """Count non-overlapping return windows among these run dates.

    Deliberately duplicated from improvement_engine._effective_observations()
    rather than imported: this script is stdlib-only on purpose, because it is
    what reports that everything else is broken. Keep the two in step.
    """
    span = HORIZON_DAYS.get(horizon, 30)
    parsed = []
    for d in dates:
        try:
            parsed.append(datetime.strptime(d, "%Y-%m-%d"))
        except ValueError:
            continue

    n_eff, window_end = 0, None
    for ts in sorted(set(parsed)):
        if window_end is None or ts >= window_end:
            n_eff += 1
            window_end = ts + timedelta(days=span)
    return n_eff


STALE_AFTER_DAYS = 40     # CLAUDE.md rule 8: the newest `1m` run date within 40 days of today


def ic_observations(today: datetime | None = None) -> str:
    p = ROOT / "improvement" / "live_ic_history.csv"
    if not p.exists():
        return "unknown"
    try:
        rows = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return "unknown"

    if len(rows) < 2:
        return "0 of 8 needed - the series is empty"

    # Report the count the engine's gate actually reads: EFFECTIVE
    # (non-overlapping) observations at the optimization horizon. The raw row
    # count is not the same thing and is much larger - after the 2026-08-24
    # repair the file holds 23 rows but only 2 effective 1-month observations,
    # so "23 of 8 needed" would read as a cleared gate that is nowhere near
    # cleared. Overlapping 30-day windows are the same measurement repeated.
    parsed = []
    for r in rows[1:]:
        parts = r.split(",")
        if len(parts) >= 2:
            parsed.append((parts[0].strip(), parts[1].strip()))
    if not parsed:
        return "unknown"

    at_horizon = [d for d, h in parsed if h == OPTIMIZATION_HORIZON]
    n_eff = _effective_observations(at_horizon, OPTIMIZATION_HORIZON)

    # The date is what distinguishes slow progress from no progress. It read
    # "3 of 8 needed" on every brief from February to 2026-08-21 while the data
    # loop ran successfully every weekday, because nothing called
    # compute_live_ic(). A number that never moves looks like slow progress.
    #
    # Read at the optimization horizon and nowhere else (CLAUDE.md rule 8,
    # corrected 2026-09-18). The newest date across all horizons rises every
    # weekday as the 1-week horizon gains a row, so it cannot stand still: on
    # 2026-09-18 the `1m` date had not moved for six sessions while the whole
    # file's kept rising. This line still read the whole file, against a 21-day
    # bound, until 2026-10-29 - "newest 2026-10-21" beside a `1m` date of
    # 2026-09-28. The bound is rule 8's: 40 days (30-day horizon plus a weekend
    # is 30-33 in steady state; 40 tolerates a week of missed runs).
    if not at_horizon:
        return (f"0 of 8 needed at the {OPTIMIZATION_HORIZON} horizon - no "
                f"{OPTIMIZATION_HORIZON} rows yet ({len(parsed)} rows across all horizons)")
    newest = max(at_horizon)
    age = ""
    try:
        days = ((today or datetime.now()) - datetime.strptime(newest, "%Y-%m-%d")).days
        age = f" ({days} days ago" + (
            f" - STALE: over the {STALE_AFTER_DAYS}-day bound, find out why)" if days > STALE_AFTER_DAYS
            else f", bound {STALE_AFTER_DAYS})")
    except ValueError:
        pass

    return (
        f"{n_eff} of 8 needed at the {OPTIMIZATION_HORIZON} horizon "
        f"({len(at_horizon)} rows, but overlapping windows are not independent; "
        f"{len(parsed)} rows across all horizons), newest {OPTIMIZATION_HORIZON} "
        f"run date {newest}{age}"
    )


def run_stamp(ts) -> str:
    """The run's timestamp to the minute: "2026-10-29 02:00", not "2026-10-29T02:00:05.052320".
    Anything that does not parse is shown as it came, so the row never hides a strange value."""
    if not ts:
        return "?"
    try:
        return datetime.fromisoformat(str(ts)).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(ts)


def context_record() -> str:
    """One line on the record the context signals are building (context_eval.py)."""
    p = ROOT / "data" / "context_eval.json"
    try:
        sys.path.insert(0, str(ROOT))
        import context_eval
        line = context_eval.summary_line(json.loads(p.read_text(encoding="utf-8")))
        # the line is written for the data-run log, where it names itself; the brief's row label
        # already says "Context signals" (it read "Context signals | Context signals: ...")
        return re.sub(r"^Context signals:\s*", "", line)
    except Exception:  # noqa: BLE001 - the brief must still publish
        return "no context evaluation yet"


# A research note that proposes a change and leaves it for a second session to decide carries
# one line:  **Proposal status: OPEN** - <what is proposed>   The session that decides rewrites
# it (DECIDED <date> - built / refused). Until then the brief shows it with its age, because a
# proposal nobody is reminded of is a decision made by default.
PROPOSAL_OPEN = re.compile(r"^\*\*Proposal status: OPEN\*\*\s*-\s*(.+?)\s*$", re.M)


def open_proposals(research_dir: Path | None = None, today: datetime | None = None) -> list[str]:
    """One line per research note with an open proposal, oldest first. Never raises: the brief
    is written from a `finally` and must not be the thing that fails."""
    research_dir = research_dir or ROOT / "research"
    today = today or datetime.now()
    out = []
    try:
        notes = sorted(research_dir.glob("20??-??-??-*.md"))
    except OSError:
        return out
    for note in notes:
        try:
            found = PROPOSAL_OPEN.search(note.read_text(encoding="utf-8", errors="replace"))
            opened = datetime.strptime(note.name[:10], "%Y-%m-%d")
        except (OSError, ValueError):
            continue
        if not found:
            continue
        days = max(0, (today.date() - opened.date()).days)
        age = "today" if days == 0 else f"{days} day{'' if days == 1 else 's'}"
        out.append(f"**{proposal_text(found)}** - open {age} - `research/{note.name}`")
    return out


PROPOSAL_MAX_CHARS = 200


def proposal_text(found: re.Match) -> str:
    """The proposal's own sentence, not just the first line of it.

    Status lines wrap at the note's line width, so the first line alone read "decide how the
    screener holds the ranking's growth exposure near" and "a later session (not the one that
    wrote this) decides whether to adopt" (2026-11-02) - nothing a reader could act on. This
    takes the wrapped paragraph up to its first clause break outside parentheses, drops the
    note's own emphasis markers (they would break the brief's bold), and cuts at a word.
    """
    text = found.string[found.start(1):]
    para = []
    for line in text.splitlines():
        if not line.strip():
            break
        para.append(line.strip())
    s = " ".join(para).replace("*", "")
    depth, cut = 0, len(s)
    for i, ch in enumerate(s):
        depth += ch == "("
        depth -= ch == ")" and depth > 0
        if depth == 0 and ch in ";." and (i + 1 == len(s) or s[i + 1] == " "):
            cut = i
            break
    s = s[:cut].rstrip(" ,:")
    if len(s) > PROPOSAL_MAX_CHARS:
        s = s[:PROPOSAL_MAX_CHARS].rsplit(" ", 1)[0].rstrip(" ,:(") + "..."
    return s


FILING_LINE = "inputs against SEC filings: "
TOP_LINE = "top 25, worth a look: "
PHASE_LINE = "PHASE TIMING (s): "


def top_of_ranking(lines: list[str]) -> str:
    """The health check's top-25 line (``check_top_of_ranking``), as printed, or empty."""
    line = next((ln for ln in reversed(lines) if TOP_LINE in ln), "")
    return line.split(TOP_LINE, 1)[1].strip() if line else ""


def filing_check(lines: list[str]) -> str:
    """The data run's agreement with the companies' own SEC filings, short enough for one row.

    The health check prints one line per run (``check_inputs_against_filings``, 2026-10-14); this
    keeps the four figures that sit near 100% when nothing is wrong. Empty when the run printed
    none (an older run, or the cache missing) - the row is then left out, never guessed."""
    import re
    line = next((ln for ln in reversed(lines) if FILING_LINE in ln), "")
    if not line:
        return ""
    body = line.split(FILING_LINE, 1)[1]
    keep = []
    for label, short in (("total assets", "total assets"), ("operating cash flow", "operating cash flow"),
                         ("net income", "net income"), ("market value / price vs filed shares", "market value")):
        m = re.search(re.escape(label) + r" (\d+)/(\d+) within (\S+)", body)
        if m:
            keep.append(f"{short} {m.group(1)}/{m.group(2)} within {m.group(3)}")
    # The stocks scored a quarter behind a filing over a month old (2026-10-29): 15 that morning,
    # Amazon and Bank of America among them, printed on the health line and dropped here - the one
    # figure on the line about scores that are out of date rather than inputs that disagree.
    # research/2026-10-29-ttm-fills-the-empty-quarter.md.
    late = re.search(r"(\d+) stocks scored a period behind a filing over 30 days old", body)
    if keep and late:
        keep.append(f"{late.group(1)} scored a quarter behind a filing over 30 days old")
    # The stocks the check cannot see (2026-11-18): "filings cached 0 days ago" stood beside 20
    # companies with nothing in the cache since May, because the file's age is not its contents'.
    blind = re.search(r"(\d+) stocks with no 10-K or 10-Q in the SEC cache filed in the last (\d+) days", body)
    if keep and blind:
        keep.append(f"{blind.group(1)} with no filing in the cache for {blind.group(2)} days")
    age = re.search(r"SEC cache (\d+) days old", body)
    if keep and age:
        keep.append(f"filings cached {age.group(1)} days ago")
    attention = any("ATTENTION - " in ln for ln in lines)
    return "; ".join(keep) + (" - **see the ATTENTION note below**" if attention and keep else "")


def run_timing(lines: list[str]) -> str:
    """How long the data run took and whether Yahoo throttled it, for one row.

    Added 2026-10-27. `research/2026-10-26-data-run-timing.md` section 5 item 6 proposed raising
    the fetch's worker count only after the rate-limited count reads 0 "on every 02:00 run for a
    month" - and the first 02:00 run that could report it reported **39**. A number nobody is shown
    is a number nobody watches, which is the failure CLAUDE.md rule 8 exists for, so the count goes
    where a session reads it first. Provenance about the machine, not about a stock: this module
    neither scores nor publishes a ranking, which is why `tests/test_phase_timing.py`'s
    `_MUST_NOT_READ` does not list it.

    Empty when the run printed no timing line (a run from before phase timing) - the row is then
    left out, never guessed.
    """
    line = next((ln for ln in reversed(lines) if PHASE_LINE in ln), "")
    if not line:
        return ""
    body = line.split(PHASE_LINE, 1)[1].strip()
    phases = {}
    for part in body.split("|"):
        bits = part.strip().rsplit(" ", 1)
        if len(bits) == 2 and re.fullmatch(r"\d+(\.\d+)?", bits[1]):
            phases[bits[0].strip()] = float(bits[1])
    total = phases.pop("total", None)
    if total is None:
        return ""
    out = [f"**{total / 60:.0f} min** total"]
    slowest = sorted(phases.items(), key=lambda kv: -kv[1])[:3]
    if slowest:
        out.append("slowest " + ", ".join(f"`{k}` {v:.0f} s" for k, v in slowest))

    limited = _rate_limited()
    if limited is not None:
        out.append(f"**{limited} tickers rate-limited**" if limited
                   else "0 tickers rate-limited")
    return "; ".join(out)


def _rate_limited() -> int | None:
    """The newest run's rate-limited ticker count, or None if it did not record one."""
    try:
        sys.path.insert(0, str(ROOT))
        import run_context
        d = run_context.latest_run_dir()
        meta = json.loads((Path(d) / "meta.json").read_text(encoding="utf-8"))
        return int(meta["phase_detail"]["fetch.tickers"]["rate_limited"])
    except Exception:  # noqa: BLE001 - the brief never fails over a missing figure
        return None


# What a lapsed CLI login looks like in each loop's log: the data loop's own check
# (scripts/check_cli_login.py) and the error the code runner records when the session dies on it.
LOGIN_MARKERS = ("CLI LOGGED OUT", "Failed to authenticate", "OAuth session expired")


def login_alert(data_lines: list[str], code_lines: list[str], data_is_newer: bool) -> list[str]:
    """The one thing only the owner can do, said first - or nothing.

    2026-11-01..02: the CLI's login lapsed and four scheduled code sessions died in two seconds
    each. The error was in this brief, as the seventh of nine attention lines, worded for the
    runner rather than for the person who has to act. A newer data-loop log that reads "CLI login:
    OK" clears it: the owner signed in after the last failed session.
    """
    data_text, code_text = "\n".join(data_lines), "\n".join(code_lines)
    if data_is_newer and "CLI login: OK" in data_text:
        return []
    if not any(m in data_text or m in code_text for m in LOGIN_MARKERS):
        expiring = next((ln for ln in data_lines if "CLI LOGIN EXPIRES" in ln), "")
        if not expiring:
            return []
        when = expiring.split("CLI LOGIN EXPIRES", 1)[1].split(" - ", 1)[0].strip()
        return [
            f"## Coming up, only you can do it: the Claude CLI login runs out {when}",
            "",
            "The code sessions run through the Claude Code CLI on this PC, and its login",
            "lasts about 30 days. When it runs out, every scheduled session fails within",
            "seconds until you sign in again. Doing it early loses nothing - open a",
            "terminal on the PC and run:",
            "",
            "    claude.cmd auth login",
            "",
        ]
    return [
        "## ONE THING ONLY YOU CAN DO: log the Claude CLI back in",
        "",
        "The code sessions run through the Claude Code CLI on this PC, and its login has",
        "lapsed, so every scheduled session fails within seconds of starting. The data",
        "loop does not use it and is unaffected. Open a terminal on the PC and run:",
        "",
        "    claude.cmd auth login",
        "",
        "(`.cmd`, because Windows PowerShell blocks the plain `claude` script.) Then",
        "`claude.cmd auth status` should say `\"loggedIn\": true`.",
        "",
    ]


# Dated commitments the project has written down, so the day one arrives is visible to whoever
# reads the brief rather than to whoever happens to reread the document that set it (2026-11-02:
# two were set that day alone). Each entry names the file that commits to the date, and
# tests/test_morning_brief.py fails if that file stops carrying it - so an entry cannot outlive or
# contradict its source. When one is done, delete it here in the same commit.
COMING_UP = (
    ("2027-01-28", "A month of commodity and industry ties in `data/context_log/` (`_ctx_tie_*`, from the "
                   "2026-12-28 run): count the stocks crossing the page's 0.20 in or out, and any linked "
                   "stock whose printed tie flipped sign; then decide queue item 3 (a daily version).",
     "plan/industry-view.md"),
    ("2027-02-11", "The backtest may be cited as evidence from this date (rule 5); not before.",
     "CLAUDE.md"),
    ("2027-03-02", "The first combined 10-Ks since the SEC began holding a jointly filed report's facts "
                   "under a co-registrant are all due by now. Read the weekly SEC refresh's log line "
                   "naming the companies still gapped, and the health line's 'no filing in the cache' "
                   "count (1, Citigroup, on 2026-11-19): the co-registrant follow was built and "
                   "verified on 10-Qs only.",
     "research/2026-11-18-combined-filings-under-a-co-registrant.md"),
    ("2027-03-02", "The calendar-year companies' fiscal 2026 10-Ks are filed by now: re-run "
                   "`research/measurements/2026-12-16-every-link-on-the-newest-10k.py` and move each "
                   "commodity link it names to the new filing only after reading the page (a second "
                   "reader for any sentence that changes).",
     "research/2026-12-13-commodity-ties.md"),
    ("2027-03-02", "ExxonMobil Holdings' first 10-K (fiscal 2026) is due by now; XOM has been read with "
                   "Exxon Mobil Corp's filings since 2026-12-29 (`sec_fundamentals.PREDECESSOR_REGISTRANTS`). "
                   "Check XOM's fiscal-2026 revenue on the page is the new 10-K's, and that XOM and SYY "
                   "are not in `kpis.revenue_source.left_out`.",
     "research/2026-12-22-xom-revenue-under-its-former-registrant.md"),
)
COMING_UP_DAYS = 14


def coming_up(today: datetime | None = None, entries=COMING_UP) -> list[str]:
    """Commitments due within COMING_UP_DAYS, or past due and still listed, soonest first."""
    today = (today or datetime.now()).date()
    out = []
    for day, what, source in sorted(entries):
        try:
            due = datetime.strptime(day, "%Y-%m-%d").date()
        except ValueError:
            continue
        left = (due - today).days
        if left > COMING_UP_DAYS:
            continue
        when = ("**today**" if left == 0 else f"in {left} day{'' if left == 1 else 's'}" if left > 0
                else f"**due {-left} day{'' if left == -1 else 's'} ago - still listed**")
        out.append(f"{day} ({when}) - {what} `{source}`")
    return out


def login_row(data_lines: list[str]) -> str:
    """The data run's reading of the CLI login, for the glance table: how long it has left."""
    for ln in data_lines:
        if "CLI login: OK - valid until " in ln:
            return ln.split("valid until ", 1)[1].split(";", 1)[0].strip()
        if "CLI LOGIN EXPIRES" in ln:
            return "**runs out " + ln.split("CLI LOGIN EXPIRES", 1)[1].split(" - ", 1)[0].strip() + "**"
        if "CLI LOGGED OUT" in ln:
            return "**logged out**"
    return ""


def last_log_entry() -> str:
    """The most recent dated section of NIGHTLY_LOG.md, lightly trimmed."""
    p = ROOT / "NIGHTLY_LOG.md"
    if not p.exists():
        return ""
    text = p.read_text(encoding="utf-8", errors="replace")
    entries = re.split(r"^## ", text, flags=re.M)
    if len(entries) < 2:
        return ""
    body = entries[-1].strip()
    lines = body.splitlines()
    return "\n".join(lines[:45]) + ("\n..." if len(lines) > 45 else "")


def main() -> int:
    now = datetime.now()
    data_log = newest("datarun-*.log")
    code_log = newest_session("nightly-*.log")
    data_state, data_notes = outcome(tail(data_log))
    code_state, code_notes = outcome(tail(code_log))
    facts = dashboard_facts()
    data_age_pre, data_days_pre = run_age(data_log)
    code_age_pre, code_days_pre = run_age(code_log)

    since = git("log", "--oneline", "--since=36 hours ago", "--no-merges")
    commits = [c for c in since.splitlines() if c.strip()]

    out: list[str] = []
    a = out.append

    a(f"# Morning Brief - {now:%A %d %B %Y, %H:%M}")
    a("")
    a("Written automatically after each run. Newest state only - the full")
    a("history is in `NIGHTLY_LOG.md`.")
    a("")

    stalled = []
    for label, age, days in (("Data run", data_age_pre, data_days_pre),
                             ("Code session", code_age_pre, code_days_pre)):
        if days is None or days >= 2:
            stalled.append(f"**{label}** has not run since {age}")
    if stalled:
        a("## THE ROUTINE IS NOT RUNNING")
        a("")
        for s in stalled:
            a(f"- {s}")
        a("")
        a("Nothing below is current. A loop that stops firing writes no log, so")
        a("the rest of this page describes the last run that *did* happen, not")
        a("today. Most likely cause: the PC rebooted and nobody logged back in -")
        a("the tasks only run while a user is signed in. See NIGHTLY_LOG.md")
        a("2026-08-20 and `scripts/register-tasks.ps1`.")
        a("")

    data_is_newer = bool(data_log and code_log
                         and data_log.stat().st_mtime > code_log.stat().st_mtime)
    out.extend(login_alert(tail(data_log), tail(code_log), data_is_newer))

    a("## At a glance")
    a("")
    a("| | |")
    a("|---|---|")
    data_age, data_days = run_age(data_log)
    code_age, code_days = run_age(code_log)
    a(f"| Data run (2 AM) | **{data_state}** - last ran {data_age} |")
    a(f"| Code session (latest) | **{code_state}** - last ran {code_age} |")
    if facts:
        a(f"| Dashboard data from | {run_stamp(facts.get('timestamp'))} |")
        a(f"| Stocks scored | {facts.get('scored', '?')} |")
        a(f"| With a price | {facts.get('priced', '?')} |")
        a(f"| With an analyst target | {facts.get('targeted', '?')} |")
        if facts.get("top5"):
            a(f"| Top 5 | {', '.join(facts['top5'])} |")
        if facts.get("growth"):
            a(f"| Ranking's lean on growth | {facts['growth']} |")
    a(f"| Shipped to readers | {shipped_to_readers()} |")
    a(f"| Evidence for weight changes | {ic_observations()} |")
    a(f"| Context signals | {context_record()} |")
    _filings = filing_check(tail(data_log))
    if _filings:
        a(f"| Inputs vs SEC filings | {_filings} |")
    _revenue = revenue_source((facts or {}).get("run_id"))
    if _revenue:
        a(f"| Revenue source | {_revenue} |")
    _top = top_of_ranking(tail(data_log))
    if _top:
        a(f"| Top 25, worth a look | {_top} |")
    _timing = run_timing(tail(data_log))
    if _timing:
        a(f"| Data run timing | {_timing} |")
    _login = login_row(tail(data_log))
    if _login:
        a(f"| Code-session login | {_login} |")
    a(f"| Context coverage | {context_coverage()} |")
    a("")

    proposals = open_proposals(today=now)
    if proposals:
        a("## Waiting for a decision")
        a("")
        a("A session researched these, proposed a change and left it for review. The next")
        a("session decides and records why; you can also answer in `OWNER_FOCUS.md`.")
        a("")
        for p in proposals:
            a(f"- {p}")
        a("")

    upcoming = coming_up(now)
    if upcoming:
        a("## Coming up")
        a("")
        a("Dates the project has committed to. A past-due line stays until the session that")
        a("does it deletes it from `COMING_UP` in `scripts/write_brief.py`.")
        a("")
        for u in upcoming:
            a(f"- {u}")
        a("")

    payload_notes = []
    if facts.get("missing_keys"):
        payload_notes.append(
            "`dashboard_data.js` no longer has: "
            + ", ".join(f"`{k}`" for k in facts["missing_keys"])
            + ". Rows above that depend on it are missing from this brief. A "
            "payload key was probably renamed or removed - see "
            "`PAYLOAD_KEYS` in `scripts/write_brief.py`."
        )

    if data_notes or code_notes or payload_notes:
        a("## Things that needed attention")
        a("")
        for n in dict.fromkeys(payload_notes + data_notes + code_notes):
            a(f"- {n}")
        a("")

    a("## What changed in the repo")
    a("")
    if commits:
        for c in commits[:15]:
            a(f"- `{c}`")
    else:
        a("- Nothing committed in the last 36 hours.")
    a("")

    entry = last_log_entry()
    if entry:
        a("## The session's own account")
        a("")
        a("> " + entry.replace("\n", "\n> "))
        a("")

    a("---")
    a("")
    a("If a run says **refused by its publish gates** or **held back by its gates**, that is the safety")
    a("gates working: the live dashboard was left untouched rather than published with bad data.")
    a("`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.")
    a("")
    try:
        status_line = run_status_line(run_status())
    except Exception:  # the brief is written from `finally`; a status it cannot work out is no status
        status_line = ""
    if status_line:
        a(status_line)

    BRIEF.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {BRIEF.name} ({BRIEF.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
