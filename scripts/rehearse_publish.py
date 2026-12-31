"""Would the next data run publish a page that passes the suite?

    python scripts/rehearse_publish.py            # the page's tests and the publish gate
    python scripts/rehearse_publish.py --full     # the whole suite

Why this exists. The ship gates run against the *committed* `index.html` and payload, which
only a full screener run rewrites. So a session that changes `generate_dashboard.py`, the
methodology generator or anything else the page is built from can pass all four gates and
still have changed what the 02:00 data loop will publish - and the first test run to see the
new page is the next session's baseline. On 2026-10-12 that is how a page 8 elements over its
first-paint budget came within four hours of making the 06:00 baseline red: gate 1 was green
all evening and was never looking at that evening's page. It was found by doing by hand what
this script does.

What it does:
1. copies the newest full run to a scratch folder (`logs/rehearse-publish/`, gitignored) -
   the newest one a data run could publish: not a `--tickers` trial, not a run that fetched
   nothing, and not a run in which the source emptied a weighted metric (it says so when it
   passes one over);
2. regenerates the dashboard from that copy with the working tree's code;
3. installs the regenerated page and payload over the published files;
4. runs the tests that read them, and `scripts/check_published_claims.py`;
5. **puts the published files back, whatever happened**, and checks they are byte-identical
   to what was there before.

It changes no score and publishes nothing. Run it whenever the diff touches a generator.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = ROOT / "logs" / "rehearse-publish"
PUBLISHED = ("dashboard.html", "index.html", "dashboard_data.js", "dashboard_context.js",
             "dashboard_detail.js", "dashboard_second_opinion.js")
# The detail shards' per-bucket files (2026-12-24), installed by name as the generator writes them
# and swept as the data loop sweeps them (regenerate): the pattern data-run.ps1 stages.
PUBLISHED_GLOBS = ("dashboard_detail_*.js",)
# The modules that read the generated page or payload. `--full` runs everything instead.
PAGE_TESTS = ("tests/test_dashboard_browser.py", "tests/test_dashboard_navigation.py",
              "tests/test_dashboard_surfaces.py", "tests/test_dashboard_js.py",
              "tests/test_index_is_the_dashboard.py", "tests/test_payload_parse_gate.py",
              "tests/test_bot_payload_contract.py", "tests/test_calculation_reproducibility.py",
              "tests/test_metric_lineage.py", "tests/test_holdings_panel.py",
              "tests/test_dashboard_interaction.py", "tests/test_club_readiness.py")
# A full run is one that scored at least the universe's plausible membership floor
# (universe.py, 2026-11-03): 495 for the S&P 500.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from universe import CURRENT as _UNIVERSE  # noqa: E402

MIN_UNIVERSE = _UNIVERSE.min_members
# Exit status when there is no full run to regenerate from: not a verdict on the code. The code
# runner (gate 5) warns and goes on, the `node` fallback's precedent - a gate that can only fail
# closed jams an unattended loop.
NO_RUN = 3
# A diff touching only these is prose: nothing the 02:00 loop builds the page from can have moved.
PROSE_SUFFIXES = (".md", ".txt")


def needs_rehearsal(changed: list[str]) -> bool:
    """Whether a diff can change what the next data run publishes or the tests that gate it.

    Deliberately wide (2026-11-02, when the code runner began enforcing it): the generators are
    the obvious cases, but a test module in the publish gate, `claims.py`, `config.yaml` or a JSON
    file the methodology page reads moves the verdict too, and a session reasoning about which
    files "count" is the judgement this gate exists to take out of the loop. Only prose is exempt."""
    return any(not p.lower().endswith(PROSE_SUFFIXES) for p in changed if p.strip())


# The modules that write a run's scores (``05_final_scored.parquet``, ``effective_weights.json``):
# a change here is invisible to this rehearsal, which regenerates the page from a run scored before
# it. Added 2026-11-20, after the 2026-11-19 missing-category rule passed this gate (rehearsed on the
# 11-19 run, scored under the old rule) and the first full run under it was refused by the claims
# gate: four tests still asserted the old rule's wording, and only a payload scored by the new
# engine took the page down the branch they could not read.
#
# **Derived, not listed** (2026-11-27 retrospective). The hand-kept list of six missed
# ``context_signals.py``: on 2026-11-26 it switched the options panel's published construction to
# our own implied volatilities, gate 5 printed no note, and the first run computed under it was
# refused at 02:00 by a test that inherited the old construction's field. So the list is every
# local module ``run_screener.py`` reaches through its imports *without passing through the
# generator* - what the run executes and the rehearsal does not - plus the config it reads.
# Over-inclusion costs a warning; omission costs a refused night.
_GENERATOR_SIDE = {"generate_dashboard"}


def _local_imports(path: Path) -> set[str]:
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out.add(n.module.split(".")[0])
    return {m for m in out if (ROOT / f"{m}.py").exists()}


def engine_modules(entry: str = "run_screener") -> tuple[str, ...]:
    """Every local module the scoring run executes before the generator, as repo-relative paths."""
    seen: set[str] = set()
    todo = [entry]
    while todo:
        m = todo.pop()
        if m in seen or m in _GENERATOR_SIDE:
            continue
        seen.add(m)
        todo.extend(_local_imports(ROOT / f"{m}.py"))
    return tuple(sorted(f"{m}.py" for m in seen))


ENGINE_FILES = engine_modules() + ("config.yaml",)


def engine_changes(changed: list[str]) -> list[str]:
    """The changed paths that alter how a run is scored, which no regenerated page can show."""
    return sorted(p for p in changed if p.replace("\\", "/") in ENGINE_FILES)


def engine_changed_since_run(run: Path) -> list[str]:
    """Scoring modules that differ between the commit ``run`` was scored with and the working tree.
    Empty when the run records no commit or git cannot compare: a note, never a guess."""
    import json
    try:
        sha = json.loads((run / "meta.json").read_text(encoding="utf-8")).get("git_sha") or ""
    except (OSError, ValueError):
        return []
    if not sha or sha == "unknown":
        return []
    out = subprocess.run(["git", "diff", "--name-only", sha, "--", *ENGINE_FILES], cwd=ROOT,
                         capture_output=True, text=True)
    return engine_changes(out.stdout.splitlines()) if out.returncode == 0 else []


def changed_since(base: str) -> list[str]:
    out = subprocess.run(["git", "diff", "--name-only", f"{base}..HEAD"], cwd=ROOT,
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"git diff {base}..HEAD failed: {out.stderr.strip()}")
    return [p for p in out.stdout.splitlines() if p.strip()]


def emptied_weighted_metrics(run: Path) -> list[str]:
    """The weighted metrics that have a value for **no stock** in this run - a source outage.

    2026-12-08: Yahoo served no "Total Revenue" series, so the 02:00 run scored 497 stocks with
    ``revenue_growth``, ``revenue_cagr_3yr``, ``ev_sales`` and ``beneish_m_score`` empty for every
    one. ``check_run_health`` refused it, correctly, and the live site kept the day before's page.
    But as the newest folder under ``runs/`` it was what this rehearsal regenerated from, and the
    page tests fail on such a page whatever the branch holds ("no stock has a published value to
    test") - so gate 5 would have kept every code session's work off ``main`` until a good run
    arrived, the fix for the fault itself included, and put the pressure of a red gate behind
    whatever made revenue reappear. The same jam as the 2026-11-06 run below.

    The rule is the narrowest that names it, and reads only the run's own files: a metric that
    carries weight **in the run's own config snapshot** and has a column in the run's scored frame
    with not one value in it. A metric that is merely thin is not this (return on equity has ~45
    values, the banks); a metric with no column is not this (an older run from before the metric
    existed); and where the weights or the frame cannot be read the answer is "none found", so the
    run is rehearsed from as it always was. Replayed against the 21 full runs on disk that night:
    it names the refused run and no other (``NIGHTLY_LOG.md`` 2026-12-08).

    Nothing a branch does can empty a metric in a run already scored, so passing such a run over
    hides nothing about the branch: the page code is still regenerated, tested and put through the
    claims gate, on the newest run the data loop could have published."""
    import pandas as pd
    try:
        import factor_engine as F
        gen, bank = F.weighted_metric_sets(F.load_config(run / "config.yaml"))
        df = pd.read_parquet(run / "05_final_scored.parquet")
    except Exception:  # noqa: BLE001 - cannot tell is not "emptied"
        return []
    return sorted(m for m in set(gen) | set(bank) if m in df.columns and not df[m].notna().any())


def newest_full_run(runs: Path) -> Path:
    """The most recent run that fetched and scored the whole universe, and that a data run
    could have published.

    A run in which the source emptied a weighted metric does not count
    (``emptied_weighted_metrics``, 2026-12-08); each one passed over is printed, never skipped
    in silence.

    Two more kinds of run do not count. A ``--tickers`` trial scores too few stocks. And a run that
    reused the day's scored cache (``[CACHE HIT]``) fetched nothing: it has no
    ``00_raw_fetch.parquet``, and the cache keeps none of the internal columns the page rebuilds
    its scores from, so no data run could ever publish what it holds. On 2026-11-06 the 16:00
    catch-up run was such a run; it was discarded correctly, but as the newest folder it made this
    rehearsal fail with ``CalculationMismatch`` for any branch until it was moved aside - it would
    have kept every weekend session's work off ``main`` (``tests/test_same_day_rerun.py``)."""
    import pandas as pd
    full = []
    for d in runs.iterdir() if runs.exists() else []:
        scored = d / "05_final_scored.parquet"
        if (scored.exists() and (d / "effective_weights.json").exists()
                and (d / "00_raw_fetch.parquet").exists()
                and len(pd.read_parquet(scored)) >= MIN_UNIVERSE):
            full.append(d)
    if not full:
        raise SystemExit("no full run under runs/ to regenerate from; run the screener once first")
    full.sort(key=lambda d: (d / "05_final_scored.parquet").stat().st_mtime, reverse=True)
    for d in full:
        empty = emptied_weighted_metrics(d)
        if not empty:
            return d
        print(f"NOT REHEARSING FROM run {d.name}: no stock has a value for {', '.join(empty)} "
              f"({len(empty)} weighted metric(s)) - a source outage the data loop's health check "
              "refuses, so no data run could publish it. Trying the run before it.")
    raise SystemExit(f"no publishable full run under runs/: each of the {len(full)} has a weighted "
                     "metric with no value for any stock (a source outage)")


WRITE_ATTEMPTS = 6       # a synced folder can refuse a write for a moment (OneDrive, 2026-10-15)


def _write(p: Path, data: bytes | None, attempts: int = WRITE_ATTEMPTS, pause: float = 0.5) -> None:
    """Write (or, for None, remove) a file, retrying a refused write with a growing pause.

    2026-10-15: Windows refused a write to ``dashboard_data.js`` mid-rehearsal (``OSError: [Errno
    22] Invalid argument`` - the synced folder holding the file), the exception escaped the
    restore, and the published file was left as the rehearsal's version until it was restored by
    hand. A refused write is retried; one that keeps failing is still raised."""
    import time
    for i in range(attempts):
        try:
            if data is None:
                p.unlink(missing_ok=True)
            else:
                p.write_bytes(data)
            return
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(pause * (i + 1))


def with_installed(new_files: dict[Path, bytes], action):
    """Write `new_files`, run `action()`, and restore what was there - also when it raises.
    Returns (action's result, whether every file is back to its original bytes).

    Every file is restored on its own: a write that fails after its retries does not leave the
    files after it un-restored, and the failure is raised only once all have been tried."""
    before = {p: (p.read_bytes() if p.exists() else None) for p in new_files}
    try:
        for p, data in new_files.items():
            _write(p, data)
        result = action()
    finally:
        failed = []
        for p, data in before.items():
            try:
                _write(p, data)
            except OSError as exc:
                failed.append((p, exc))
        if failed:
            names = ", ".join(p.name for p, _ in failed)
            raise OSError(f"could not restore {names} after {WRITE_ATTEMPTS} attempts each - restore "
                          f"them with `git checkout -- <file>` before anything else") from failed[0][1]
    restored = all((p.read_bytes() if p.exists() else None) == data for p, data in before.items())
    return result, restored


def _drop_stale(run: Path, copy: Path) -> None:
    """Delete every file in the scratch ``copy`` that ``run`` does not have.

    ``copytree(..., dirs_exist_ok=True)`` overwrites but never deletes, so a file an earlier rehearsal
    left behind is read as this run's own (2026-12-10: a rehearsal of a run scored on filed revenue
    left its ``00_filed_revenue.parquet``, and the next rehearsal of an ordinary run overlaid that
    run's revenue on it - 7 metric-lineage tests and the claims gate failed on a page no data run
    would publish). Files only: the synced folder may refuse to remove a directory, never a file."""
    have = {p.relative_to(run) for p in run.rglob("*") if p.is_file()}
    for p in [p for p in copy.rglob("*") if p.is_file()]:
        if p.relative_to(copy) not in have:
            p.unlink()


def regenerate(run: Path, scratch: Path = SCRATCH) -> dict[str, bytes]:
    """Every published file as the working tree's generator would write them."""
    sys.path.insert(0, str(ROOT))
    import generate_dashboard as gd
    copy = scratch / "run"
    shutil.copytree(run, copy, dirs_exist_ok=True)       # a synced folder can refuse removal; overwrite
    _drop_stale(run, copy)
    site = scratch / "site"
    site.mkdir(parents=True, exist_ok=True)
    gd.generate_dashboard(copy, site / "dashboard.html")
    page = (site / "dashboard.html").read_bytes()
    out = {"dashboard.html": page, "index.html": page}
    for name in ("dashboard_data.js", "dashboard_context.js", "dashboard_second_opinion.js"):
        if (site / name).exists():
            out[name] = (site / name).read_bytes()
    # The detail shards, one per bucket since 2026-12-24: every one the generator wrote, and every
    # published one it did not write mapped to None - removed while the tests run, as the data
    # loop's sweep would, and put back afterwards (with_installed restores both ways).
    written = gd.detail_file_names(site)
    for name in written:
        out[name] = (site / name).read_bytes()
    for name in gd.detail_file_names(ROOT):
        if name not in written:
            out[name] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--full", action="store_true", help="run the whole suite, not only the page's tests")
    ap.add_argument("--changed-since", metavar="SHA",
                    help="rehearse only if the diff from SHA to HEAD touches more than prose "
                         "(the code runner's gate 5)")
    args = ap.parse_args(argv)

    if args.changed_since:
        changed = changed_since(args.changed_since)
        if not needs_rehearsal(changed):
            print(f"REHEARSAL NOT NEEDED: {len(changed)} changed file(s), all prose.")
            return 0
        print(f"rehearsing: {len(changed)} changed file(s) since {args.changed_since[:8]}, not all prose")

    try:
        run = newest_full_run(ROOT / "runs")
    except SystemExit as e:
        print(f"REHEARSAL SKIPPED: {e}")
        return NO_RUN
    print(f"regenerating from a copy of run {run.name} with the working tree's code")
    moved = engine_changed_since_run(run)
    if moved:
        # A note, not a verdict: the runner logs it at WARN (nightly-screener.ps1, gate 5).
        print(f"ENGINE CHANGED since run {run.name} was scored ({', '.join(moved)}): this rehearsal shows "
              "the new page code on that run's old scores, so the next 02:00 run is the first to put the "
              "new scores before the claims gate. A page branch keyed on a new payload field needs a test "
              "that sets the field in the browser (prompts/nightly.md, section 4).")
    files = regenerate(run)
    for name, data in files.items():
        old = (ROOT / name).read_bytes() if (ROOT / name).exists() else b""
        if data is None:
            print(f"  {name}: removed for the rehearsal (the generator no longer writes it)")
            continue
        print(f"  {name}: {len(data):,} bytes ({'unchanged' if data == old else 'differs from the published file'})")

    def tests() -> list[tuple[str, int]]:
        targets = ["tests/", "test_screener.py"] if args.full else [t for t in PAGE_TESTS if (ROOT / t).exists()]
        results = [("pytest " + ("(full suite)" if args.full else "(page tests)"),
                    subprocess.run([sys.executable, "-m", "pytest", *targets, "-q", "-p", "no:cacheprovider"],
                                   cwd=ROOT).returncode)]
        results.append(("check_published_claims",
                        subprocess.run([sys.executable, "scripts/check_published_claims.py"], cwd=ROOT).returncode))
        return results

    results, restored = with_installed({ROOT / n: d for n, d in files.items()}, tests)
    print()
    for name, code in results:
        print(f"  {'PASS' if code == 0 else 'FAIL'}  {name}")
    print(f"  {'PASS' if restored else 'FAIL'}  published files restored byte-for-byte")
    ok = restored and all(code == 0 for _, code in results)
    print("\nREHEARSAL " + ("PASSED: the next data run's page passes these tests."
                            if ok else "FAILED: fix it before the data loop publishes it."))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
