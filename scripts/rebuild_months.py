"""Rebuild the research engine's monthly records in small shards - so a rebuild that is stopped resumes.

WHY THIS EXISTS - 2026-12-02 and 2026-12-03 (NIGHTLY_LOG.md, the owner-run entries of those dates).

A change to how a month is built (``pit_record.py``, ``backtest_v2.py``, a filings side file) means
all 176 monthly records are rebuilt, then every ledger row rerun. The documented way was six big
shards per era (``backtest_v2.py --shard k/6``, ~30 months each), and a shard writes its scores only
when its last month is done. On 2026-12-02 a build run that way was stopped from outside fifteen
minutes in - no error, every process gone at once - and thirty months of work went with it; a
second attempt was stopped inside a minute. The cause was never found.

What worked, twice (176 months in 68 minutes, then again the next night): **the engine's own
mechanism with a K large enough that a shard is two months** - about six minutes - six shards at a
time, and a controller that **skips any shard whose part files already exist**. A stop then costs
the shards in flight and nothing else, and the same command carries on.

It is a scheduler over ``backtest_v2.py`` and never a second implementation of it: every month is
built by ``backtest_v2.py --shard k/K`` and merged by ``backtest_v2.py --merge K``. Nothing here is
in ``v2_experiments.RESULT_PATHS``, and nothing in them changed to make it possible.

    python scripts/rebuild_months.py --status                # what is built; changes nothing
    python scripts/rebuild_months.py presample main          # both eras' months (the usual rebuild)
    python scripts/rebuild_months.py lookahead               # the positive control's arm
    python scripts/rebuild_months.py presample main --minutes 8   # start shards for 8 minutes, then
                                                             # let the ones in flight finish
    python scripts/rebuild_months.py presample main --base-run ee8d481c489c --name <change>
                                                             # every shard on one named live run, so
                                                             # the build differs from the cache only
                                                             # by the change (see KEPT_BASE_RUNS)

``--minutes N`` stops new shards from starting after N minutes (a file named ``STOP`` in the run's
log folder does the same at once); the exit status is then 2 and the same command resumes. Exit 0:
every era named is built and merged. Exit 1: a shard failed - its part files are removed, so a
rerun builds it again.

**A foreground call is cut off at 600 seconds** (and moved to the background, where on 2026-12-02/03
it carried on to the end). An unattended session that must not leave a job running uses
``--minutes 8`` and calls again; ``scripts/wait_for.py --file logs/rebuild-<name>/controller.log
--contains "ALL DONE"`` watches a longer one. After the months: ``python
scripts/rerun_experiments.py --jobs 4`` and ``python v2_experiments.py report``.

The run's name (``--name``, default today's date) is its log folder, ``logs/rebuild-<name>/``, and
where an era's ``.done`` marker lives - so a second rebuild on the same day needs another name, or
it will report the first one's eras as already merged.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import functools
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MONTHS_PER_SHARD = 2
POOL = 6
# The positive control's arm reads every month's filings as of this date - the registry's own
# ``built_by`` (research/experiments/registry.yaml, control ``lookahead-filings``).
LOOKAHEAD_AS_OF = "2026-10-25"
ERAS = {  # name: (start, end, extra arguments, tag of the part and output files)
    "presample": ("2012-01-31", "2019-12-31", ["--tag", "_presample"], "_presample"),
    "main": ("2020-01-31", "2026-09-30", [], ""),
    "lookahead": ("2020-01-31", "2026-09-30", ["--diagnostic-filings-as-of", LOOKAHEAD_AS_OF], "_lookahead"),
    # the registered extended universe (2026-12-03; registry.yaml universe_tests): 2012-2019 with the
    # departed member-months on the admission list. Its own scores, census and metrics directory, so
    # it never touches a file the three eras above write. Never part of the default rebuild.
    "extended": ("2012-01-31", "2019-12-31", ["--extended", "--tag", "_presample_extended"],
                 "_presample_extended"),
}


# Visa's and Berkshire's share counts come from a side file that is NOT part of the weekly filings
# download (research/2026-11-19-engine-share-counts.md section 9f). A count is stale at 460 days, so
# a side file nobody re-runs would quietly return both companies to "no market value" about fifteen
# months on - and a rebuild is the moment that would be baked into every month. Each company files
# a 10-Q or 10-K about every 91 days, so a newest filing older than this means one was missed.
CLASS_FACTS = ROOT / "data" / "sec" / "pit" / "facts_class.parquet"
CLASS_FACTS_SCRIPT = "research/measurements/2026-12-03-class-share-facts.py"
CLASS_FACTS_MAX_AGE_DAYS = 150


def class_facts_note(path: Path = CLASS_FACTS, today: _dt.date | None = None) -> str:
    """One line to say before a rebuild if the class-level side file is absent or behind; "" if
    it is in date. A note, never a refusal: a build without it is still a valid build, with no
    market value for those two companies, and the ledger records which file a result ran on."""
    today = today or _dt.date.today()
    if not path.is_file():
        return (f"NOTE: no {path.name} - Visa and Berkshire will have no market value in these months. "
                f"Run: python {CLASS_FACTS_SCRIPT}")
    try:
        import pandas as pd
        d = pd.read_parquet(path, columns=["ticker", "filed"])
        newest = {t: pd.Timestamp(v).date() for t, v in d.groupby("ticker")["filed"].max().items()}
    except Exception as e:  # noqa: BLE001 - a note must never stop a build
        return f"NOTE: {path.name} could not be read ({type(e).__name__}); Visa and Berkshire may have no market value."
    behind = {t: (today - v).days for t, v in newest.items() if (today - v).days > CLASS_FACTS_MAX_AGE_DAYS}
    if not behind:
        return ""
    worst = max(behind, key=behind.get)
    return (f"NOTE: {path.name} is behind - {worst}'s newest filing in it is {newest[worst]} ({behind[worst]} days ago; "
            f"a filing arrives about every 91). Run: python {CLASS_FACTS_SCRIPT}  before building months it does not cover.")


def n_months(start: str, end: str) -> int:
    """Month-ends in [start, end] - ``universe_history.month_ends`` counts the same ones."""
    s, e = _dt.date.fromisoformat(start), _dt.date.fromisoformat(end)
    return (e.year - s.year) * 12 + (e.month - s.month) + 1


def shard_count(era: str) -> int:
    start, end, _, _ = ERAS[era]
    return math.ceil(n_months(start, end) / MONTHS_PER_SHARD)


def era_args(era: str) -> list[str]:
    start, end, extra, _ = ERAS[era]
    return ["--start", start, "--end", end, *extra]


def parts(era: str, k: int, cache: Path) -> tuple[Path, Path]:
    tag = ERAS[era][3]
    return cache / f"v2_scores{tag}.shard{k}.parquet", cache / f"v2_census{tag}.shard{k}.json"


def pending(era: str, cache: Path) -> list[int]:
    """The shards with no part files yet. A shard writes both only when its months are done."""
    return [k for k in range(shard_count(era)) if not all(p.exists() for p in parts(era, k, cache))]


def stopping(logs: Path, deadline: float | None, clock=time.time) -> str:
    if (logs / "STOP").exists():
        return "STOP file"
    if deadline is not None and clock() >= deadline:
        return "time"
    return ""


# --base-run (2026-12-08, research/2026-12-08-registrant-before-the-cik-column.md sections 6 and 8).
# Without it every shard borrows the static fields (sector, industry) of the NEWEST live run, which
# changes five mornings a week - so a rebuild made to test one change cannot show that nothing else
# moved ("no other row is added, removed or changed"): a sector relabel between two runs would move
# rows too. Naming the run the cached months were built from (cache/v2_metrics/_build.json
# "base_run") makes the old and new builds differ only by the change. backtest_v2.py reads the run
# from runs/<id>/ and nowhere else; the data loop prunes runs/ to twenty runs (about four weeks), so a
# run kept for this purpose lives in KEPT_BASE_RUNS, outside OneDrive and the prune, and is put back
# into runs/ before the first shard starts.
KEPT_BASE_RUNS = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "ScreenerRebuildBase"
RAW = "00_raw_fetch.parquet"


def shard_command(era: str, k: int, K: int, base_run: str = "") -> list[str]:
    """The one command a shard runs - ``backtest_v2.py`` itself, never a second engine."""
    extra = ["--base-run", base_run] if base_run else []
    return [sys.executable, "backtest_v2.py", *era_args(era), *extra, "--shard", f"{k}/{K}"]


def prepare_base_run(base_run: str, runs_dir: Path | None = None, kept: Path | None = None,
                     say=print) -> str:
    """"" when ``runs/<base_run>/`` holds the run's raw fetch (putting a kept copy back first if the
    prune has removed it); otherwise why it cannot, so the rebuild stops before any shard starts -
    one clear refusal rather than every shard failing on the same missing file.

    The copy keeps file times (``shutil.copytree`` copies with ``copy2``): ``backtest_v2`` takes the
    run with the newest raw-fetch *mtime* as its default, and a restored old run must never become it.
    """
    import shutil
    runs_dir = runs_dir or ROOT / "runs"
    kept = kept or KEPT_BASE_RUNS
    if not base_run:
        return ""
    if (runs_dir / base_run / RAW).is_file():
        return ""
    if (kept / base_run / RAW).is_file():
        shutil.copytree(kept / base_run, runs_dir / base_run, dirs_exist_ok=True)
        say(f"base run {base_run}: restored to runs/ from {kept / base_run} (the prune had removed it)")
        return ""
    return (f"base run {base_run}: no {RAW} in {runs_dir / base_run} or in {kept / base_run} - "
            "name a run that exists, or rebuild the months it is to be compared with")


def _launch(era: str, k: int, K: int, logs: Path, base_run: str = ""):
    out = open(logs / f"{era}_shard{k}.txt", "w", encoding="utf-8")
    return subprocess.Popen(shard_command(era, k, K, base_run), cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)


def _merge(era: str, K: int) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "backtest_v2.py", *era_args(era), "--merge", str(K)], cwd=ROOT,
                       capture_output=True, text=True)
    return r.returncode, (r.stdout or r.stderr).strip()[-300:]


def control(eras: list[str], logs: Path, cache: Path, deadline: float | None = None, pool: int = POOL,
            launch=_launch, merge=_merge, poll: float = 5.0, say=print, clock=time.time, sleep=time.sleep,
            class_note=class_facts_note) -> int:
    logs.mkdir(parents=True, exist_ok=True)

    def note(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with open(logs / "controller.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        say(line, flush=True)

    warn = class_note() if class_note else ""
    if warn:
        note(warn)
    for era in eras:
        if (logs / f"{era}.done").exists():
            note(f"{era}: already merged")
            continue
        K = shard_count(era)
        todo = pending(era, cache)
        note(f"{era}: {len(todo)} of {K} shards to build")
        running, bad, why, t0 = [], [], "", clock()
        while todo or running:
            why = why or stopping(logs, deadline, clock)
            while todo and len(running) < pool and not why:
                k = todo.pop(0)
                running.append((k, launch(era, k, K, logs)))
            if why and not running:
                break
            sleep(poll)
            for k, p in list(running):
                rc = p.poll()
                if rc is None:
                    continue
                running.remove((k, p))
                if rc != 0:
                    bad.append(k)
                    for q in parts(era, k, cache):
                        q.unlink(missing_ok=True)
                note(f"{era}: shard {k} exit {rc} ({K - len(pending(era, cache))}/{K} built, "
                     f"{round((clock() - t0) / 60, 1)} min)")
        if bad:
            note(f"{era}: FAILED shards {sorted(bad)} - their part files are removed; run again")
            return 1
        if pending(era, cache):
            note(f"{era}: PAUSED ({why}) with {len(pending(era, cache))} shards left - run again to resume")
            return 2
        rc, tail = merge(era, K)
        note(f"{era}: merge exit {rc}: {tail}")
        if rc != 0:
            return 1
        (logs / f"{era}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        note(f"{era}: DONE")
    note("ALL DONE")
    return 0


def status(logs: Path, cache: Path) -> list[str]:
    out = []
    for era in ERAS:
        K = shard_count(era)
        if (logs / f"{era}.done").exists():
            out.append(f"{era}: merged in this run")
        else:
            out.append(f"{era}: {K - len(pending(era, cache))} of {K} shards built")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("eras", nargs="*", choices=[*ERAS, []], help="default: presample main")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--minutes", type=float, help="stop starting shards after this many minutes")
    ap.add_argument("--name", default=_dt.date.today().isoformat(), help="the run's name: logs/rebuild-<name>/")
    ap.add_argument("--pool", type=int, default=min(POOL, os.cpu_count() or POOL))
    ap.add_argument("--base-run", default="",
                    help="the live run every shard borrows its static fields from (backtest_v2.py --base-run); "
                         "default the newest. Name the cached months' own (cache/v2_metrics/_build.json) when "
                         "the rebuild must show that nothing but the change moved")
    a = ap.parse_args(argv)
    logs, cache = ROOT / "logs" / f"rebuild-{a.name}", ROOT / "cache"
    if a.status:
        print("\n".join(status(logs, cache) + [n for n in [class_facts_note()] if n]))
        return 0
    why = prepare_base_run(a.base_run)
    if why:
        print(f"REFUSED: {why}")
        return 1
    deadline = time.time() + 60 * a.minutes if a.minutes else None
    launch = functools.partial(_launch, base_run=a.base_run)
    return control(a.eras or ["presample", "main"], logs, cache, deadline, pool=max(1, a.pool), launch=launch)


if __name__ == "__main__":
    sys.exit(main())
