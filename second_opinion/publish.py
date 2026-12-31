"""The tracked daily log (BUILD-SPEC.md 3.6): one small file per run day, written by the 02:00 run.

It records what the second opinion said on the day it said it, so the commit timestamps the
scores. It is written whether or not the view is published. It is not a context log and nothing
that scores reads it.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from . import atomic, paths, settings, view

ATTENTION = "ATTENTION - SECOND OPINION "
MAX_FAILED = 5


def recent_logs(log_dir=None, n: int = 10) -> list[dict]:
    """The newest ``n`` daily logs, newest first; a file that does not read is skipped."""
    folder = Path(log_dir or paths.LOG_DIR)
    out = []
    for p in sorted(folder.glob("????-??-??.json"), reverse=True) if folder.is_dir() else []:
        try:
            row = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(row, dict) and row.get("schema") == 1:
            out.append(row)
        if len(out) >= n:
            break
    return out


def _table(run_dir: Path) -> list[dict]:
    """The run's own ranking. Step 11.5 runs before the page is generated, so this is the scored
    frame, not the payload."""
    import pandas as pd
    df = pd.read_parquet(run_dir / "05_final_scored.parquet", columns=["Ticker", "Rank", "Composite"])
    df = df[df["Rank"].notna()]
    return [{"Ticker": str(t), "Rank": int(r), "Composite": None if c != c else round(float(c), 2)}
            for t, r, c in zip(df["Ticker"], df["Rank"], df["Composite"])]


def _json(path: Path) -> dict:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def new_read_hashes(data_dir: Path, since) -> dict:
    """sha256 of every frozen read written after ``since`` (all of them when there is no earlier log)."""
    cut = view._parse(since)
    out = {}
    for sub in ("vintages", "eval/reads"):
        base = Path(data_dir) / sub
        for p in sorted(base.rglob("*.json")) if base.is_dir() else []:
            if cut is None or datetime.fromtimestamp(p.stat().st_mtime) > cut:
                out[p.relative_to(data_dir).as_posix()] = atomic.sha256_file(p)
    return out


def build_log(run_dir, run_day: str, *, latest_path=None, log_dir=None, data_dir=None, now=None) -> dict:
    run_dir = Path(run_dir)
    meta = _json(run_dir / "meta.json")
    # The page's run_timestamp is meta.json's start_time; where the run has not written it yet, now.
    run_ts = meta.get("start_time") or (now or datetime.now()).isoformat()    # clock: only without meta.json
    latest, reason, age = view.load_latest(latest_path or paths.LATEST, run_ts)
    top = view.top_rows(_table(run_dir))
    used = reason is None
    names_in = (latest or {}).get("names") or {} if used else {}
    order = view.second_order(top, names_in)
    names = {}
    for x in order:
        e = names_in.get(x["ticker"]) or {}
        if x["state"] != "read":
            continue
        firm = view.firm_level(x["dims"], kept=(e.get("monitors") or {}).get("points_kept") or 0,
                               total=(e.get("monitors") or {}).get("points_total") or 0,
                               main_read=any(str(f.get("form", "")).upper().startswith(("10-K", "10-Q"))
                                             for f in e.get("filings_read") or []))
        names[x["ticker"]] = {
            "vintage": e.get("vintage"), "prompt_version": (latest or {}).get("prompt_version"),
            "q": None if x["q"] is None else round(x["q"], 5), "a": None if x["a"] is None else round(x["a"], 5),
            "places": x["own"], "dims": {d: x["dims"][d][1] for d in view.DIMS},
            "plain_q": (e.get("plain") or {}).get("q"), "prior_q": (e.get("prior") or {}).get("q"),
            "firm": firm["level"], "flags": sorted({f.get("code") for f in e.get("flags") or [] if f.get("code")})}
    previous = recent_logs(log_dir, 2)
    previous = [h for h in previous if h.get("run_day") != run_day][:1]
    return {"schema": 1, "run_day": run_day, "source_run_id": meta.get("run_id"), "freshness_now": run_ts,
            "latest": {"present": latest is not None, "status": (latest or {}).get("status"), "run_id": (latest or {}).get("run_id"),
                       "finished_at_local": (latest or {}).get("finished_at_local"),
                       "age_hours": None if age is None else round(age, 1), "used": used, "reason_unused": reason},
            "reorder_hidden": bool(settings.REORDER_HIDDEN), "publish_view": bool(settings.PUBLISH_VIEW),
            "published_top": [[r["Ticker"], int(r["Rank"]), r.get("Composite")] for r in top],
            "second_order": [[x["ticker"], x["pos"], x["move"]] for x in order],
            "dist": view.distribution(order), "names": names,
            "new_read_hashes": new_read_hashes(data_dir or paths.DATA_DIR, previous[0].get("freshness_now") if previous else None)}


def attention(log: dict, status: dict) -> list[str]:
    out = []
    try:
        weekday = date.fromisoformat(log["run_day"]).weekday() < 5
    except (KeyError, ValueError):
        weekday = False
    lt = log.get("latest") or {}
    if weekday and (not lt.get("present") or lt.get("reason_unused") == "stale"):
        out.append("no read from the last 36 hours" if lt.get("present") else "no read on this PC yet")
    if status.get("auth_problem"):
        out.append("the last night could not sign in to Claude Code")
    if status.get("usage_limit"):
        out.append("the last night hit a usage limit")
    if status.get("stopped_early") == "sec_refused":
        out.append("the SEC refused requests on the last night")
    failed = status.get("names_failed")
    n = len(failed) if isinstance(failed, list) else int(failed or 0)
    if n > MAX_FAILED:
        out.append(f"{n} names failed on the last night")
    return out


def summary(log: dict) -> str:
    d, lt = log["dist"], log["latest"]
    if not lt.get("used"):
        return f"Second opinion: no read used ({lt.get('reason_unused')}); {d['of']} names not read"
    read = d["of"] - d["not_read"]
    when = str(lt.get("finished_at_local") or "")[:16].replace("T", " ")
    line = f"Second opinion: {read} of {d['of']} read (last read {when}, {lt.get('age_hours'):.0f}h old)"
    return line + (f"; {d['not_read']} not read yet" if d["not_read"] else "")


def write_daily_log(run_dir, run_day: str, *, latest_path=None, log_dir=None, data_dir=None, status_path=None,
                    subset: bool = False, mid_session: str | None = None, now=None) -> str:
    """Write the day's log and return the lines step 11.5 prints. Skipped on subset and mid-session runs."""
    if subset:
        return "Second opinion: log not written (a subset run)"
    if mid_session:
        return f"Second opinion: log not written (a mid-session run: {mid_session})"
    log = build_log(run_dir, run_day, latest_path=latest_path, log_dir=log_dir, data_dir=data_dir, now=now)
    folder = Path(log_dir or paths.LOG_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    atomic.write_text_atomic(folder / f"{run_day}.json", json.dumps(log, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    status = _json(status_path or (Path(data_dir or paths.DATA_DIR) / "status" / "last_run.json"))
    lines = [summary(log)] + [ATTENTION + a for a in attention(log, status)]
    return "\n  ".join(lines)
