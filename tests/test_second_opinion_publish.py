"""The tracked daily log (BUILD-SPEC.md 3.6): what the second opinion said on the day it said it."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from second_opinion import paths, publish, settings, view
from tests import so_view

LOG_KEYS = {"schema", "run_day", "source_run_id", "freshness_now", "latest", "reorder_hidden", "publish_view",
            "published_top", "second_order", "dist", "names", "new_read_hashes"}


@pytest.fixture
def fx(tmp_path, monkeypatch):
    f = so_view.Fixture(tmp_path, monkeypatch)
    f.run_dir = tmp_path / "run"
    f.run_dir.mkdir()
    pd.DataFrame(f.table)[["Ticker", "Rank", "Composite"]].to_parquet(f.run_dir / "05_final_scored.parquet")
    (f.run_dir / "meta.json").write_text(json.dumps({"run_id": "run-xyz", "start_time": f.run_ts}), encoding="utf-8")
    f.log_dir = tmp_path / "logdir"
    f.write = lambda day=None, **kw: publish.write_daily_log(f.run_dir, day or f.run_day, log_dir=f.log_dir, **kw)
    f.log = lambda day=None: json.loads((f.log_dir / f"{day or f.run_day}.json").read_text(encoding="utf-8"))
    return f


def test_the_daily_log_shape(fx):
    fx.all_runs("CCC", "+2")
    line = fx.write()
    log = fx.log()
    assert set(log) == LOG_KEYS and log["schema"] == 1 and log["run_day"] == fx.run_day and log["source_run_id"] == "run-xyz"
    assert log["freshness_now"] == fx.run_ts and log["publish_view"] is True and log["reorder_hidden"] is False
    assert log["latest"] == {"present": True, "status": "complete", "run_id": fx.latest()["run_id"],
                             "finished_at_local": fx.latest()["finished_at_local"], "age_hours": 3.0, "used": True,
                             "reason_unused": None}
    assert log["published_top"][:2] == [["AAA", 1, 90.0], ["BBB", 2, 89.0]] and len(log["published_top"]) == 25
    assert log["second_order"][:3] == [["CCC", 1, 2], ["AAA", 2, -1], ["BBB", 3, -1]]
    assert log["dist"] == {"higher": 1, "lower": 0, "same": 2, "not_read": 22, "flagged": 0, "of": 25}
    assert set(log["names"]) == {"AAA", "BBB", "CCC"}
    c = log["names"]["CCC"]
    assert set(c) == {"vintage", "prompt_version", "q", "a", "places", "dims", "plain_q", "prior_q", "firm", "flags"}
    assert (c["q"], c["a"], c["places"], c["firm"], c["flags"]) == (2.0, 1.0, 5, "firm", [])
    assert c["dims"] == {d: 2.0 for d in so_view.DIMS} and c["prompt_version"] == settings.PROMPT_VERSION
    assert c["plain_q"] == fx.latest()["names"]["CCC"]["plain"]["q"] and "prior_q" in c
    assert line == f"Second opinion: 3 of 25 read (last read {fx.latest()['finished_at_local'][:16].replace('T', ' ')}, 3h old); 22 not read yet"
    # the log and the page work the order out with one function
    payload = fx.payload()
    assert [r[0] for r in log["second_order"]] == payload["so_meta"]["order"] and log["dist"] == payload["so_meta"]["dist"]
    assert {t: v["places"] for t, v in log["names"].items()} == {t: payload["so"][t]["places"] for t in log["names"]}


def test_the_log_is_written_whether_or_not_the_view_is_published(fx, monkeypatch):
    monkeypatch.setattr(settings, "PUBLISH_VIEW", False)
    fx.write()
    assert fx.log()["publish_view"] is False
    assert fx.log()["latest"]["used"] is True and fx.log()["names"]
    monkeypatch.setattr(settings, "PUBLISH_VIEW", True)
    fx.write()
    assert fx.log()["publish_view"] is True
    assert len(list(fx.log_dir.iterdir())) == 1                           # a second run the same day overwrites


def test_daily_log_skips_subset_and_mid_session_runs(fx):
    assert fx.write(subset=True) == "Second opinion: log not written (a subset run)"
    assert "mid-session" in fx.write(mid_session="prices dated today, fetched at 13:21 ET")
    assert not fx.log_dir.exists()
    src = (Path(__file__).resolve().parents[1] / "run_screener.py").read_text(encoding="utf-8")
    block = src[src.index("# ---- 11.5. Context layer"):src.index("# ---- 12. Generate interactive dashboard")]
    call = block.index("_so_publish.write_daily_log(")
    assert block.index("elif cfg.get(\"context\", {}).get(\"enabled\", True):") < call      # the universe-run branch only
    assert "mid_session=_mid_so" in block and "mid_session_reason(" in block
    assert block.index("from second_opinion import publish") > block.rindex("try:", 0, call) - 1   # the import is inside the try
    assert "second opinion log not written" in block


def test_recent_logs_newest_first_at_most_n(fx):
    assert publish.recent_logs(fx.log_dir, 10) == []
    fx.log_dir.mkdir()
    for i in range(1, 14):
        (fx.log_dir / f"2026-12-{i:02d}.json").write_text(json.dumps({"schema": 1, "run_day": f"2026-12-{i:02d}"}), encoding="utf-8")
    (fx.log_dir / "2026-12-14.json").write_text("{broken", encoding="utf-8")
    (fx.log_dir / "2026-12-15.json").write_text(json.dumps({"schema": 2}), encoding="utf-8")
    (fx.log_dir / "notes.json").write_text("{}", encoding="utf-8")
    got = publish.recent_logs(fx.log_dir, 10)
    assert [g["run_day"] for g in got] == [f"2026-12-{i:02d}" for i in range(13, 3, -1)]
    assert len(publish.recent_logs(fx.log_dir, 3)) == 3
    import generate_dashboard as G
    src = Path(G.__file__).read_text(encoding="utf-8")
    assert "history=_so_publish.recent_logs(_so_paths.LOG_DIR, 10)" in src


def test_new_read_hashes_lists_only_files_newer_than_the_previous_log(fx):
    fx.write("2026-12-30")
    first = fx.log("2026-12-30")["new_read_hashes"]
    assert len(first) == 3 and all(k.startswith("vintages/") and len(v) == 64 for k, v in first.items())   # no earlier log: all
    old = view._parse(fx.run_ts).timestamp() - 3600
    files = sorted(paths.VINTAGES_DIR.rglob("*.json"))
    for p in files:
        os.utime(p, (old, old))
    new = paths.DATA_DIR / "eval" / "reads" / "MSFT" / "0000950170-26-000123.json"
    new.parent.mkdir(parents=True)
    new.write_text("{}", encoding="utf-8")
    later = view._parse(fx.run_ts).timestamp() + 3600
    os.utime(new, (later, later))
    os.utime(files[0], (later, later))
    fx.write("2026-12-31")
    second = fx.log("2026-12-31")["new_read_hashes"]
    assert set(second) == {"eval/reads/MSFT/0000950170-26-000123.json", files[0].relative_to(paths.DATA_DIR).as_posix()}
    fx.write("2026-12-31")                                                 # the same day again: still against the 30th
    assert set(fx.log("2026-12-31")["new_read_hashes"]) == set(second)


def test_since_and_record_come_from_earlier_days_only(fx):
    fx.all_runs("CCC", "+2")
    fx.write()                                                             # today's own log, written before the page
    assert fx.payload(history=publish.recent_logs(fx.log_dir, 10))["so_meta"]["since"] is None
    earlier = dict(fx.log(), run_day="2026-12-01", publish_view=True,
                   second_order=[["AAA", 1, 0], ["BBB", 2, 0], ["CCC", 3, 0]] + fx.log()["second_order"][3:])
    earlier["names"]["BBB"]["vintage"] = "an-older-vintage"
    (fx.log_dir / "2026-12-01.json").write_text(json.dumps(earlier), encoding="utf-8")
    meta = fx.payload(history=publish.recent_logs(fx.log_dir, 10))["so_meta"]
    assert meta["since"] == {"prev_date": "2026-12-01", "read_again": ["BBB"], "changed_place": ["CCC", "AAA", "BBB"],
                             "newer_filing_waiting": []}
    assert meta["record"]["nights"] == 2 and meta["record"]["show_ledger"] is False and meta["record"]["ledger"] == []
    many = [dict(earlier, run_day=f"2026-11-{i:02d}") for i in range(20, 8, -1)]
    rec = fx.payload(history=many)["so_meta"]["record"]
    assert rec["show_ledger"] is True and len(rec["ledger"]) == 10 and rec["ledger"][0]["d"] == "2026-11-20"
    assert rec["ledger"][0] == {"d": "2026-11-20", "read": 3, "higher": 1, "lower": 0, "same": 2, "unread": 22}


def test_the_attention_lines(fx, tmp_path):
    status = tmp_path / "status.json"
    w = lambda **kw: fx.write("2026-12-30", status_path=status, **kw)       # a Wednesday    # noqa: E731
    assert "ATTENTION" not in w()
    for body, words in (({"auth_problem": True}, "could not sign in"), ({"usage_limit": True}, "usage limit"),
                        ({"stopped_early": "sec_refused"}, "SEC refused"), ({"names_failed": list("ABCDEF")}, "6 names failed")):
        status.write_text(json.dumps(body), encoding="utf-8")
        out = w()
        assert f"\n  {publish.ATTENTION}" in out and words in out, out
    status.write_text(json.dumps({"names_failed": list("ABCDE"), "stopped_early": "call_cap"}), encoding="utf-8")
    assert "ATTENTION" not in w()
    # no read in 36 hours: said on a weekday, not at the weekend
    fx.edit(lambda d: d.update(finished_at_local="2026-12-20T21:30:00"))
    assert "ATTENTION - SECOND OPINION no read from the last 36 hours" in w()
    assert fx.log("2026-12-30")["latest"]["reason_unused"] == "stale" and fx.log("2026-12-30")["names"] == {}
    assert fx.log("2026-12-30")["dist"]["not_read"] == 25
    assert "ATTENTION" not in fx.write("2026-12-26", status_path=status)   # a Saturday
    fx.latest_path.unlink()
    assert "no read on this PC yet" in w() and fx.log("2026-12-30")["latest"]["present"] is False
    assert publish.ATTENTION.startswith("ATTENTION - ")                    # the morning brief lifts these
