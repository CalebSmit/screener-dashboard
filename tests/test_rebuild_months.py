"""The resumable rebuild of the research engine's months (``scripts/rebuild_months.py``).

WHY THIS EXISTS. On 2026-12-02 a rebuild run as six big shards was stopped from outside fifteen
minutes in and lost thirty months of work, because a shard writes its scores only at its end; the
cause was never found. Two-month shards with a controller that skips what is already built made a
stop cost minutes, and rebuilt all 176 months twice. That controller was a scratch script for two
nights; this is it in ``scripts/``, and these tests hold what makes it safe to rely on:

* it **skips** a shard whose part files exist, so the same command resumes;
* a **failed** shard's part files are removed, so a rerun builds it again;
* a deadline or a STOP file stops new shards and lets the ones in flight finish;
* it only ever runs ``backtest_v2.py`` - it is a scheduler, never a second engine;
* its dates are the engine's and the registry's, not a second copy that can drift.

No test here builds a month: the launcher and the merge are faked.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load():
    spec = importlib.util.spec_from_file_location("rebuild_months", ROOT / "scripts" / "rebuild_months.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = _load()


class FakeProc:
    def __init__(self, rc=0, polls=1, on_done=None):
        self.rc, self.polls, self.on_done = rc, polls, on_done

    def poll(self):
        if self.polls > 0:
            self.polls -= 1
            return None
        if self.on_done:
            self.on_done()
            self.on_done = None
        return self.rc


def _harness(tmp_path, fail=(), slow=1):
    logs, cache = tmp_path / "logs", tmp_path / "cache"
    cache.mkdir()
    launched, merged, peak = [], [], [0]
    live = set()

    def launch(era, k, K, _logs):
        launched.append((era, k, K))
        live.add(k)
        peak[0] = max(peak[0], len(live))

        def done():
            live.discard(k)
            if k not in fail:
                for p in R.parts(era, k, cache):
                    p.write_text("x")
            else:                                   # a shard that died after writing one of its two files
                R.parts(era, k, cache)[0].write_text("half")
        return FakeProc(rc=1 if k in fail else 0, polls=slow, on_done=done)

    def merge(era, K):
        merged.append((era, K))
        for k in range(K):
            for p in R.parts(era, k, cache):
                p.unlink()
        return 0, f"merged {era}"

    def run(eras, **kw):
        kw.setdefault("class_note", lambda: "")
        return R.control(eras, logs, cache, launch=launch, merge=merge, poll=0, say=lambda *a, **k: None,
                         sleep=lambda s: None, **kw)
    return run, logs, cache, launched, merged, peak


def test_a_shard_is_two_months_and_the_eras_are_the_engines():
    assert R.MONTHS_PER_SHARD == 2
    assert (R.n_months("2012-01-31", "2019-12-31"), R.n_months("2020-01-31", "2026-09-30")) == (96, 81)
    assert (R.shard_count("presample"), R.shard_count("main"), R.shard_count("lookahead")) == (48, 41, 41)
    import universe_history as uh
    for start, end, _, _ in R.ERAS.values():
        assert R.n_months(start, end) == len(uh.month_ends(start, end))
    src = (ROOT / "backtest_v2.py").read_text(encoding="utf-8")
    start = re.search(r'add_argument\("--start", default="([^"]+)"', src).group(1)
    end = re.search(r'add_argument\("--end", default="([^"]+)"', src).group(1)
    assert R.ERAS["main"][:2] == (start, end), "the 2020-2026 era is backtest_v2's own default window"


def test_the_control_arm_is_built_as_the_registry_says():
    reg = (ROOT / "research" / "experiments" / "registry.yaml").read_text(encoding="utf-8")
    assert f"built_by: python backtest_v2.py --diagnostic-filings-as-of {R.LOOKAHEAD_AS_OF}" in reg
    assert R.era_args("lookahead")[-2:] == ["--diagnostic-filings-as-of", R.LOOKAHEAD_AS_OF]
    assert R.ERAS["lookahead"][3] == "_lookahead" and R.ERAS["presample"][3] == "_presample"


def test_it_builds_every_shard_six_at_a_time_then_merges(tmp_path):
    run, logs, cache, launched, merged, peak = _harness(tmp_path)
    assert run(["presample"], pool=6) == 0
    assert sorted(k for _, k, _ in launched) == list(range(48)) and {K for _, _, K in launched} == {48}
    assert peak[0] == 6, "never more than the pool at once, and the pool is used"
    assert merged == [("presample", 48)] and (logs / "presample.done").exists()
    assert "ALL DONE" in (logs / "controller.log").read_text(encoding="utf-8")


def test_a_shard_already_built_is_not_built_again(tmp_path):
    """The whole point: stopped after some shards, the same command carries on."""
    run, logs, cache, launched, merged, _ = _harness(tmp_path)
    for k in (0, 1, 2, 7):
        for p in R.parts("main", k, cache):
            p.write_text("x")
    R.parts("main", 9, cache)[0].write_text("only one of its two files")     # not a finished shard
    assert R.pending("main", cache) == [k for k in range(41) if k not in (0, 1, 2, 7)]
    assert run(["main"]) == 0
    built = sorted(k for _, k, _ in launched)
    assert built == [k for k in range(41) if k not in (0, 1, 2, 7)] and 9 in built
    assert merged == [("main", 41)]


def test_a_failed_shard_is_removed_and_nothing_is_merged(tmp_path):
    run, logs, cache, launched, merged, _ = _harness(tmp_path, fail={5})
    assert run(["main"]) == 1
    assert merged == [] and not (logs / "main.done").exists()
    assert not any(p.exists() for p in R.parts("main", 5, cache)), "a half-written shard must not look built"
    assert R.pending("main", cache) == [5]
    assert "FAILED shards [5]" in (logs / "controller.log").read_text(encoding="utf-8")


def test_a_stop_file_stops_new_shards_and_the_same_command_resumes(tmp_path):
    run, logs, cache, launched, merged, _ = _harness(tmp_path)
    logs.mkdir()
    (logs / "STOP").write_text("")
    assert run(["main"]) == 2 and launched == [] and merged == []
    (logs / "STOP").unlink()
    assert run(["main"]) == 0 and len(launched) == 41


def test_a_deadline_lets_the_shards_in_flight_finish(tmp_path):
    run, logs, cache, launched, merged, _ = _harness(tmp_path, slow=2)
    ticks = iter(range(10_000))
    assert run(["main"], deadline=3, clock=lambda: next(ticks), pool=6) == 2
    assert 0 < len(launched) < 41, "some shards started before the deadline and none after"
    built = 41 - len(R.pending("main", cache))
    assert built == len(launched), "every shard that started was allowed to finish and is kept"
    assert merged == [] and "PAUSED (time)" in (logs / "controller.log").read_text(encoding="utf-8")


def test_an_era_merged_in_this_run_is_not_rebuilt(tmp_path):
    run, logs, cache, launched, merged, _ = _harness(tmp_path)
    assert run(["presample"]) == 0
    n = len(launched)
    assert run(["presample", "main"]) == 0
    assert [e for e, _, _ in launched[n:]] == ["main"] * 41 and merged == [("presample", 48), ("main", 41)]
    assert R.status(logs, cache)[:2] == ["presample: merged in this run", "main: merged in this run"]


# --------------------------------------------------------------------------- the class-level side file
def _class_file(tmp_path, rows):
    import pandas as pd
    p = tmp_path / "facts_class.parquet"
    pd.DataFrame(rows, columns=["ticker", "filed"]).assign(filed=lambda d: pd.to_datetime(d["filed"])).to_parquet(p)
    return p


def test_a_rebuild_says_so_when_the_class_side_file_is_missing_or_behind(tmp_path):
    """Visa's and Berkshire's counts are not in the weekly download. Left alone, the side file
    returns both to "no market value" once its newest count is 460 days old, and a rebuild would
    bake that into every month without a word."""
    import datetime as dt
    today = dt.date(2026, 12, 3)                      # a fixed day: the note must not depend on the clock
    assert "no facts_class.parquet" in R.class_facts_note(tmp_path / "facts_class.parquet", today)
    fresh = _class_file(tmp_path, [("V", "2026-11-05"), ("V", "2026-07-29"), ("BRK-B", "2026-11-09")])
    assert R.class_facts_note(fresh, today) == ""
    assert R.class_facts_note(fresh, dt.date(2027, 4, 3)) == "", "149 days after the newest filing is still in date"
    late = R.class_facts_note(fresh, dt.date(2027, 4, 5))
    assert "is behind" in late and "V's newest filing in it is 2026-11-05 (151 days ago" in late
    assert R.CLASS_FACTS_SCRIPT in late and (ROOT / R.CLASS_FACTS_SCRIPT).is_file()
    assert R.CLASS_FACTS_MAX_AGE_DAYS == 150
    import backtest_v2 as b2
    assert R.CLASS_FACTS == ROOT / b2.CLASS_FACTS, "the file the engine joins"


def test_the_note_is_said_once_before_the_build_and_never_stops_it(tmp_path):
    import datetime as dt
    run, logs, cache, launched, merged, _ = _harness(tmp_path)
    assert run(["main"], class_note=lambda: "NOTE: the side file is behind") == 0
    log = (logs / "controller.log").read_text(encoding="utf-8")
    assert log.count("NOTE: the side file is behind") == 1 and log.index("NOTE:") < log.index("main:")
    assert len(launched) == 41 and merged == [("main", 41)], "a note, never a refusal"
    bad = tmp_path / "facts_class.parquet"
    bad.write_text("not a parquet file")
    assert "could not be read" in R.class_facts_note(bad, dt.date(2026, 12, 3))


def test_it_runs_the_engine_and_nothing_else():
    src = (ROOT / "scripts" / "rebuild_months.py").read_text(encoding="utf-8")
    calls = re.findall(r"\[sys\.executable, \"([^\"]+)\"", src)
    assert calls == ["backtest_v2.py", "backtest_v2.py"], calls
    assert "import pit_record" not in src and "import backtest_v2" not in src and "import factor_engine" not in src
    import v2_experiments as X
    assert "scripts/rebuild_months.py" not in X.RESULT_PATHS, "a scheduler cannot change a number"


# --------------------------------------------------------------------------- --base-run (2026-12-08)
# research/2026-12-08-registrant-before-the-cik-column.md sections 6 and 8: a rebuild that must show
# "no other row changed" has to borrow the same live run's static fields as the cached months, and
# that run has to survive the data loop's prune of runs/.
def test_a_named_base_run_reaches_every_shard_and_none_is_added_without_one():
    plain = R.shard_command("main", 3, 41)
    named = R.shard_command("main", 3, 41, "ee8d481c489c")
    assert "--base-run" not in plain, "an ordinary rebuild makes exactly the call it always made"
    assert named[:2] == plain[:2] and named[-2:] == plain[-2:] == ["--shard", "3/41"]
    assert named[named.index("--base-run") + 1] == "ee8d481c489c"
    assert R.shard_command("presample", 0, 48, "x")[2:-2] == [*R.era_args("presample"), "--base-run", "x"]
    src = (ROOT / "backtest_v2.py").read_text(encoding="utf-8")
    assert 'add_argument("--base-run"' in src, "the engine's own flag - this script only passes it on"


def _run_dir(root, name, mtime=1_000_000_000):
    import os
    d = root / name
    d.mkdir(parents=True)
    for f in (R.RAW, "meta.json"):
        (d / f).write_text(f)
        os.utime(d / f, (mtime, mtime))
    return d


def test_a_pruned_base_run_is_put_back_from_the_kept_copy_with_its_old_file_times(tmp_path):
    runs, kept, said = tmp_path / "runs", tmp_path / "kept", []
    runs.mkdir()
    _run_dir(kept, "ee8d481c489c")
    assert R.prepare_base_run("ee8d481c489c", runs, kept, say=said.append) == ""
    assert (runs / "ee8d481c489c" / R.RAW).read_text() == R.RAW and (runs / "ee8d481c489c" / "meta.json").is_file()
    assert (runs / "ee8d481c489c" / R.RAW).stat().st_mtime == 1_000_000_000, \
        "backtest_v2 defaults to the newest raw fetch by mtime - a restored old run must not become it"
    assert len(said) == 1 and "restored" in said[0]
    said.clear()
    assert R.prepare_base_run("ee8d481c489c", runs, kept, say=said.append) == "" and said == [], \
        "present in runs/: nothing to do and nothing said"


def test_a_base_run_that_exists_nowhere_stops_the_rebuild_before_any_shard(tmp_path, monkeypatch):
    runs, kept = tmp_path / "runs", tmp_path / "kept"
    runs.mkdir()
    why = R.prepare_base_run("gone", runs, kept, say=lambda *_: None)
    assert "gone" in why and R.RAW in why
    assert R.prepare_base_run("", runs, kept) == "", "no name, no check: the default is the newest run"
    monkeypatch.setattr(R, "KEPT_BASE_RUNS", kept)
    monkeypatch.setattr(R, "control", lambda *a, **k: pytest.fail("no shard may start"))
    assert R.main(["main", "--base-run", "no-such-run-a5f3", "--name", "t"]) == 1


def test_main_hands_the_base_run_to_the_launcher(monkeypatch):
    got = {}
    monkeypatch.setattr(R, "prepare_base_run", lambda name: "")
    monkeypatch.setattr(R, "control", lambda eras, logs, cache, deadline, pool, launch: got.update(
        eras=eras, launch=launch) or 0)
    assert R.main(["presample", "main", "--base-run", "ee8d481c489c", "--name", "t"]) == 0
    assert got["eras"] == ["presample", "main"]
    assert got["launch"].func is R._launch and got["launch"].keywords == {"base_run": "ee8d481c489c"}


def test_the_plan_points_at_this_script():
    plan = (ROOT / "plan" / "backtest-v2.md").read_text(encoding="utf-8")
    assert "scripts/rebuild_months.py" in plan
