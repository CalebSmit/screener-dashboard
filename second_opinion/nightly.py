"""The night (BUILD-SPEC.md section 7): which names are read, within which budgets, and the one
file the 02:00 run reads afterwards.

Order: stand-down checks and the lock; tonight's top 30 from the published page; filings, flags,
facts and falsifier resolution by code; headlines and their screen; the choice of full reads; the
reads; ``latest.json``. A run cut short still writes a complete ``latest.json``: every name
carries tonight's read, its frozen read, or a state that says why it has none. A crash writes
only the status file.

Official records (stage A2), followed names, the evaluation track and the investor feed arrive
with later milestones; their fields are written empty here.
"""

import hashlib
import json
import os
import time
from datetime import datetime, timezone

from . import atomic, combine, falsifiers, llm, measure, news, paths, prompting, settings, stages
from .models import DIMENSIONS

EXIT_OK, EXIT_CRASH, EXIT_PARTIAL, EXIT_AUTH, EXIT_SEC, EXIT_USAGE = 0, 1, 2, 3, 4, 5
TOP_LIST_TRIES = 3
TOP_LIST_WAIT_S = 60
NEWS_SCREEN_RESERVE = 1               # a headline screen is one call (two with its retry)
READ_REASONS = ("new_vintage", "first_read", "hard_flag", "forced")


def _iso(dt) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(s) -> datetime | None:
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


# --- preflight -------------------------------------------------------------------------------------

def usage_marker_age_h(now) -> float | None:
    """Hours since the usage-limit marker was written, when that is under a day; else None."""
    try:
        age = (now.timestamp() - paths.USAGE_MARKER.stat().st_mtime) / 3600
    except OSError:
        return None
    return age if 0 <= age < settings.USAGE_MARKER_HOURS else None


def acquire_lock(now, log=lambda *_: None) -> bool:
    """Take ``logs/.second-opinion.lock``. A lock under four hours old belongs to another run."""
    path = paths.LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in (1, 2):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age_h = (now.timestamp() - path.stat().st_mtime) / 3600
            except OSError:
                continue
            if age_h < settings.LOCK_STALE_HOURS:
                return False
            log(f"WARNING: replacing a lock {age_h:.1f}h old")
            try:
                path.unlink()
            except OSError:
                return False
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {_iso(now)}\n")
        os.utime(path, (now.timestamp(), now.timestamp()))
        return True
    return False


def release_lock() -> None:
    try:
        paths.LOCK.unlink()
    except OSError:
        pass


def parse_payload(text: str) -> dict:
    head = "window.SCREENER_DATA = "
    return json.loads(text[text.index(head) + len(head):].rstrip().rstrip(";"))


def top_list(data: dict, top_n=None) -> dict:
    """Tonight's names by the row's own ``Rank`` field, never by list position."""
    top_n = top_n or settings.TOP_N_READ
    rows = [r for r in data.get("table_data") or [] if isinstance(r.get("Rank"), (int, float)) and r["Rank"] <= top_n]
    rows.sort(key=lambda r: r["Rank"])
    kpis = data.get("kpis") or {}
    detail = data.get("stock_detail") or {}
    return {"rows": [{"ticker": r["Ticker"], "rank": int(r["Rank"]), "composite": r.get("Composite"),
                      "company": r.get("Company") or "", "sector": r.get("Sector") or ""} for r in rows],
            "source_run": {"run_id": kpis.get("run_id"), "run_timestamp": kpis.get("run_timestamp")},
            "earn": {r["Ticker"]: (detail.get(r["Ticker"]) or {}).get("earn") for r in rows},
            "published": data}


def read_top_list(path=None, *, sleep=time.sleep, log=lambda *_: None) -> dict | None:
    path = path or (paths.SHARED_ROOT / "dashboard_data.js")
    for attempt in range(1, TOP_LIST_TRIES + 1):
        try:
            got = top_list(parse_payload(path.read_text(encoding="utf-8")))
            if got["rows"]:
                return got
            log("top list: no ranked rows")
        except (OSError, ValueError) as e:
            log(f"top list unreadable ({type(e).__name__}), try {attempt} of {TOP_LIST_TRIES}")
        if attempt < TOP_LIST_TRIES:
            sleep(TOP_LIST_WAIT_S)
    return None


def call_cap(cli_value=None, local=None, log=lambda *_: None) -> int:
    """The night's call cap: the setting, lowered by ``--max-calls`` or ``settings.local.json``,
    never raised above it."""
    cap = settings.MAX_CALLS_PER_NIGHT
    lv = (local or {}).get("max_calls_per_night")
    if lv is not None:
        if not isinstance(lv, int) or isinstance(lv, bool) or lv < 0 or lv > settings.MAX_CALLS_PER_NIGHT:
            log(f"ERROR: settings.local.json max_calls_per_night={lv!r} refused; the cap stays {cap}")
        else:
            cap = lv
    if cli_value is not None:
        cap = max(0, min(cap, int(cli_value)))
    return cap


# --- stored reads ----------------------------------------------------------------------------------

def vintage_path(ticker, vintage, pv=None):
    return paths.VINTAGES_DIR / ticker / f"{vintage}__{pv or settings.PROMPT_VERSION}.json"


def _load(path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def frozen_read(ticker, vintage) -> dict | None:
    return _load(vintage_path(ticker, vintage)) if vintage else None


def stored_reads(ticker=None) -> list[dict]:
    """Every frozen file (one ticker's, or all), newest read first."""
    folder = paths.VINTAGES_DIR
    files = (folder / ticker).glob("*.json") if ticker else folder.glob("*/*.json")
    out = [d for d in (_load(p) for p in sorted(files)) if d and isinstance(d.get("read"), dict)] if folder.exists() else []
    out.sort(key=lambda d: d["read"].get("read_at_utc") or "", reverse=True)
    return out


def last_read(ticker) -> dict | None:
    got = stored_reads(ticker)
    return got[0] if got else None


def hard_flag_keys(flags) -> set:
    return {(f.get("code"), f.get("accession")) for f in flags or [] if f.get("level") == "hard"}


def choose(built, last, now, *, forced=False) -> str:
    """Why a name is, or is not, read tonight (7.3). News is not an input."""
    if forced:
        return "forced"
    if last is None:
        return "first_read"
    if last.get("vintage") == built.vintage and last.get("prompt_version") == settings.PROMPT_VERSION:
        return "carried"
    if frozen_read(built.ticker, built.vintage) is not None:
        return "carried"
    read_at = _parse_utc(last["read"].get("read_at_utc"))
    if read_at is None or (now - read_at).days >= settings.REREAD_MIN_DAYS:
        return "new_vintage"
    if hard_flag_keys(built.flags) - hard_flag_keys(last["read"].get("flags")):
        return "hard_flag"
    return "min_days_wait"


def newer_filing(built, old: dict | None) -> dict | None:
    """The newest filing in tonight's set that the stored read did not rest on."""
    if not old or old.get("vintage") == built.vintage:
        return None
    had = set(old.get("material") or [f.get("accession") for f in old["read"].get("filings_read") or []])
    rows = [f for f in (getattr(built.selection, "visible", None) or [])
            if f.get("accession") in set(built.material) - had]
    if not rows:
        return {"form": None, "filed": None}
    f = max(rows, key=lambda f: f.get("filed") or "")
    return {"form": f.get("form"), "filed": f.get("filed")}


def previous_block(old: dict | None) -> dict | None:
    if not old:
        return None
    r = old["read"]
    keys = [hashlib.sha256(p["quote"].encode("utf-8")).hexdigest() for side in ("bull", "bear") for p in r.get(side) or []]
    return {"vintage": old.get("vintage"), "read_at_utc": r.get("read_at_utc"), "first_read_at_utc": r.get("read_at_utc"),
            "dims": {d: {"status": v.get("status"), "combined": v.get("combined")}
                     for d, v in (r.get("dimensions") or {}).items()},
            "point_keys": keys, "places": r.get("places")}


def insider_block(line) -> dict | None:
    if line is None or getattr(line, "data_gap", None):
        return None
    return {"window_days": settings.INSIDER_WINDOW_DAYS, "open_market_buys": line.purchases,
            "buy_value_usd": round(line.purchase_value), "open_market_sales": line.sales,
            "sale_value_usd": round(line.sale_value), "dropped_plan": line.dropped_plan,
            "dropped_small": line.dropped_small}


def refresh_code_fields(entry: dict, built, news_line, news_checked: bool, newer, records=None) -> dict:
    """The fields code owns are set again every night; everything a model wrote stays as frozen."""
    if built is not None:
        entry["flags"], entry["flags_checked"] = built.flags, built.flags_checked
        entry["insider"] = insider_block(built.insider)
    else:
        entry.setdefault("flags", [])
        entry.setdefault("flags_checked", {})
        entry.setdefault("insider", None)
    entry["news"], entry["news_checked"] = news_line, bool(news_checked)
    records = records or {}                                       # stage A2: shown beside the read, never scored
    entry["records"], entry["records_checked"] = records.get("records") or [], records.get("records_checked") or {}
    entry["records_line"] = records.get("records_line")           # "not set up for this company yet", or None
    entry["newer_filing_since_read"] = newer
    entry["falsifier_status"] = falsifier_status(entry)
    return entry


def falsifier_status(entry: dict) -> dict:
    """``{"side:point_id": {status, form, filed}}`` for this read's stated tests, from the stored rows."""
    try:
        rows = falsifiers.load(entry.get("ticker") or "")
    except Exception:
        return {}
    return {f"{r.get('side')}:{r.get('point_id')}": {"status": r.get("status"), "form": r.get("resolved_form"),
                                                     "filed": r.get("resolved_filed")}
            for r in rows if r.get("vintage") == entry.get("vintage") and r.get("prompt_version") == settings.PROMPT_VERSION}


def read_accession(entry: dict) -> str | None:
    rows = [f for f in entry.get("filings_read") or [] if str(f.get("form", "")).upper().startswith(("10-K", "10-Q"))]
    return max(rows, key=lambda f: f.get("filed") or "")["accession"] if rows else None


# --- monitors --------------------------------------------------------------------------------------

def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy), 4)


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def _share(n, d):
    return None if not d else round(n / d, 4)


def monitors_night(reads, *, composites=None, falsifier_rows=(), model_mismatches=0, test1_running=False) -> tuple[dict, list]:
    """The night monitors over the trailing reads (entries, newest first) and the alerts they raise."""
    reads = [r for r in reads if r.get("state") == "read"][:settings.MONITOR_READS]
    n = len(reads)
    enough = n >= settings.MONITOR_MIN_READS
    mon = [r.get("monitors") or {} for r in reads]
    scored = [r for r in reads if r.get("q") is not None]
    pairs = sum(m.get("swap_pairs") or 0 for m in mon)
    composites = composites or {}
    with_comp = [(r["q"], composites[r["ticker"]]) for r in scored if composites.get(r["ticker"]) is not None]
    with_prior = [(r["q"], r["prior"]["q"]) for r in scored if (r.get("prior") or {}).get("q") is not None]
    runs = []
    for r in reads:
        for k in ("run1", "run2", "run3"):
            order = (r.get("judge_order") or {}).get(k)
            if order:
                runs.append((r["ticker"] + "|" + str(r.get("vintage")),
                             {"order": order, "stated": {d: (r["dimensions"][d].get(k) or "cannot_assess") for d in DIMENSIONS}}))
    pos = measure.position_effect(runs) if runs else {"first_minus_last": None, "by_dimension": {}}
    points = [p for r in reads for side in ("bull", "bear") for p in r.get(side) or []]
    not_checkable = sum(1 for p in points if p.get("falsifier") is not None and not p["falsifier"].get("checkable"))
    with_f = sum(1 for p in points if p.get("falsifier") is not None)
    settled = {"bull": {"broken": 0, "held": 0}, "bear": {"broken": 0, "held": 0}}
    for row in falsifier_rows:
        if row.get("status") in ("broken", "held") and row.get("side") in settled:
            settled[row["side"]][row["status"]] += 1
    better = [v for m in mon for v in (m.get("better_supported") or {}).values() if v]
    up = sum(1 for r in scored if (r.get("places") or 0) > 0)
    down = sum(1 for r in scored if (r.get("places") or 0) < 0)
    skew = {"share_q_positive": _share(sum(1 for r in scored if r["q"] > 0), len(scored)),
            "moved_up": up, "moved_down": down, "moved_up_share": _share(up, up + down),
            "better_supported_bull_share": _share(sum(1 for v in better if v == "bull"), len(better))}
    hi = settings.SKEW_ALERT_SHARE
    skew["skew_alert"] = bool(enough and any(
        v is not None and (v > hi or v < round(1 - hi, 4))
        for v in (skew["share_q_positive"], skew["moved_up_share"], skew["better_supported_bull_share"])))
    out = {
        "reads": n,
        "bear_conceded_rate": _share(sum(1 for m in mon if m.get("bear_conceded")), n),
        "swap_disagreement_rate": _share(sum(m.get("swap_differences") or 0 for m in mon), pairs),
        "spearman_q_vs_composite": _pearson(_ranks([a for a, _b in with_comp]), _ranks([b for _a, b in with_comp])),
        "corr_q_vs_length_gap": _pearson([r["q"] for r in scored],
                                         [(r.get("monitors") or {}).get("bull_chars", 0)
                                          - (r.get("monitors") or {}).get("bear_chars", 0) for r in scored]),
        "corr_q_vs_prior": _pearson([a for a, _b in with_prior], [b for _a, b in with_prior]),
        "position_effect": pos.get("first_minus_last"),
        "position_effect_by_dimension": {d: v.get("first_minus_last") for d, v in (pos.get("by_dimension") or {}).items()},
        "third_run_rate": _share(sum(1 for m in mon if m.get("third_run")), n),
        "falsifier_broken_rate": {s: _share(v["broken"], v["broken"] + v["held"]) for s, v in settled.items()},
        "falsifier_not_checkable_share": _share(not_checkable, with_f),
        "model_mismatches": model_mismatches,
        "skew": skew,
    }
    alerts = []

    def alert(name, value, bad, limit):
        if value is not None and enough and bad:
            alerts.append(f"{name} {value} (limit {limit}, last {n} reads)")
    v = out["bear_conceded_rate"]
    alert("bear_conceded_rate", v, v is not None and v > settings.BEAR_CONCEDED_ALERT, settings.BEAR_CONCEDED_ALERT)
    v = out["swap_disagreement_rate"]
    alert("swap_disagreement_rate", v, v is not None and v > settings.SWAP_DISAGREEMENT_ALERT, settings.SWAP_DISAGREEMENT_ALERT)
    v = out["spearman_q_vs_composite"]
    alert("spearman_q_vs_composite", v, v is not None and abs(v) > settings.Q_VS_COMPOSITE_ALERT, settings.Q_VS_COMPOSITE_ALERT)
    v = out["corr_q_vs_length_gap"]
    alert("corr_q_vs_length_gap", v, v is not None and v > settings.Q_VS_LENGTH_ALERT, settings.Q_VS_LENGTH_ALERT)
    v = out["corr_q_vs_prior"]
    alert("corr_q_vs_prior", v, v is not None and v > settings.PRIOR_CORR_ALERT, settings.PRIOR_CORR_ALERT)
    v = out["position_effect"]
    alert("position_effect", v, v is not None and abs(v) > settings.POSITION_EFFECT_ALERT, settings.POSITION_EFFECT_ALERT)
    v = out["falsifier_not_checkable_share"]
    alert("falsifier_not_checkable_share", v, v is not None and v > settings.FALSIFIER_NOT_CHECKABLE_ALERT,
          settings.FALSIFIER_NOT_CHECKABLE_ALERT)
    if skew["skew_alert"]:
        alerts.append(f"skew: share_q_positive {skew['share_q_positive']}, moved up {up} down {down}, "
                      f"better_supported bull share {skew['better_supported_bull_share']} (limit {hi}, last {n} reads)")
    if model_mismatches and test1_running:
        alerts.append(f"model_mismatches {model_mismatches}")
    return out, alerts


# --- the night -------------------------------------------------------------------------------------

class _Usage:
    def __init__(self):
        self.calls = self.failed = 0
        self.by_stage: dict = {}
        self.tokens = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
        self.cost: dict = {}
        self.models: dict = {}
        self.third_runs = self.prior_calls = 0

    def add_stage_log(self, log):
        for s in log or []:
            base = llm.base_stage(s["label"])
            self.calls += s["attempts"]
            self.failed += len(s["failures"])
            self.by_stage[base] = self.by_stage.get(base, 0) + s["attempts"]
            if s["label"] == "judge.3":
                self.third_runs += 1
            if base == "prior":
                self.prior_calls += s["attempts"]
            t = s.get("tokens") or {}
            self.tokens["input_tokens"] += t.get("input_tokens", 0) + t.get("cache_creation_input_tokens", 0)
            self.tokens["output_tokens"] += t.get("output_tokens", 0)
            self.tokens["cache_read_tokens"] += t.get("cache_read_input_tokens", 0)
            for k, v in (s.get("cost_usd_by_model") or {}).items():
                self.cost[k] = round(self.cost.get(k, 0.0) + v, 6)
            if s.get("models"):
                self.models.setdefault(base, s["models"][-1])

    def add_results(self, stage, results):
        log = {"label": stage, "attempts": len(results), "failures": [r.failure for r in results if not r.ok],
               "tokens": {}, "cost_usd_by_model": {}, "models": [r.model_observed for r in results if r.model_observed]}
        for r in results:
            stages.Reader._count({"attempts": 0, "seconds": 0.0, "models": [], "cost_usd_by_model": log["cost_usd_by_model"],
                                  "tokens": log["tokens"]}, r)
        self.add_stage_log([log])


def _default_build(sec_client):
    from . import pack

    def build(ticker, as_of, previous_metrics=None):
        return pack.build_full(ticker, as_of, "top25", client=sec_client, previous_metrics=previous_metrics)
    return build


def plan_lines(selection) -> list[str]:
    words_for = {"first_read": "read tonight: never read", "new_vintage": "read tonight: new filings since its last read",
                 "hard_flag": "read tonight: a hard flag appeared", "forced": "read tonight: forced",
                 "carried": "kept: its read is current", "min_days_wait": "kept: new filings, last read under 7 days ago",
                 "budget_skipped": "not read: the budget ran out", "no_cik": "not read: no SEC number",
                 "no_filing_text": "not read: no usable filing text", "build_failed": "not read: its filings could not be built"}
    return [f'{s["rank"]:>3}  {s["ticker"]:<6} {words_for.get(s["reason"], s["reason"])}' for s in selection]


def run(*, dry_run=False, max_calls=None, force=(), client=None, build=None, sec_client=None, news_fetch=None,
        events=None, facts_for=None, top=None, now=None, monotonic=time.monotonic, sleep=time.sleep, argv=(), out=print,
        local=None) -> int:
    """One night. Everything that touches the outside world can be handed in; the defaults are the
    real SEC client, the real news fetcher and the real CLI."""
    now = now or (lambda: datetime.now(timezone.utc))
    started, t0 = now(), monotonic()
    force = {t.upper() for t in force}
    lines: list[str] = []

    def log(msg):
        lines.append(f"{_iso(now())} {msg}")
        out(msg)

    run_id = f"{started.astimezone():%Y-%m-%dT%H%M}-{hashlib.sha256(_iso(started).encode()).hexdigest()[:6]}"
    status = {"run_id": run_id, "started_at_utc": _iso(started), "finished_at_utc": None, "exit_code": None, "ok": False,
              "stopped_early": None, "stood_down": None, "names_read": 0, "names_carried": 0, "names_failed": [],
              "calls": 0, "failed_calls": 0, "sec_requests": 0, "sec_refusals": 0, "news_requests": 0,
              "events_requests": 0, "events_not_checked": [], "auth_problem": False, "usage_limit": False,
              "claude_exe": None, "claude_version_line": None, "cost_usd_by_model": {}, "third_runs": 0,
              "prior_calls": 0, "eval_reads": 0, "test1_reads": 0, "model_mismatches": 0, "alerts": []}
    code = EXIT_CRASH
    have_lock = False
    started_client = False
    try:
        age = usage_marker_age_h(started)
        if age is not None:
            log(f"Standing down: usage limit marker {age:.1f}h old")
            status["stood_down"] = "usage_marker"
            code = EXIT_OK
            return code
        if not acquire_lock(started, log):
            log("Standing down: another run holds the lock")
            status["stood_down"] = "lock"
            code = EXIT_OK
            return code
        have_lock = True
        if not dry_run:
            client = client if client is not None else llm.ClaudeCodeClient(run_dir=paths.RUNS_DIR / run_id, log=log)
            if hasattr(client, "start"):
                try:
                    client.start()
                    started_client = True
                except llm.CliProblem as e:
                    log(f"ATTENTION - SECOND OPINION: the Claude Code CLI cannot be used ({e.failure})")
                    status["stopped_early"] = "cli_missing"
                    code = EXIT_AUTH
                    return code
            status["claude_exe"] = getattr(client, "exe", None)
            status["claude_version_line"] = getattr(client, "version_line", None)
        top = top or read_top_list(sleep=sleep, log=log)
        if top is None:
            log("The published top list could not be read; nothing changed")
            code = EXIT_CRASH
            return code
        code = _night(top, status, run_id, started, t0, dry_run=dry_run, max_calls=max_calls, force=force,
                      client=client, build=build, sec_client=sec_client, news_fetch=news_fetch, events=events,
                      facts_for=facts_for,
                      now=now, monotonic=monotonic, argv=argv, log=log, local=local)
        return code
    finally:
        status["finished_at_utc"] = _iso(now())
        status["exit_code"] = code
        status["ok"] = code == EXIT_OK
        if started_client and hasattr(client, "close"):
            client.close()
        if have_lock:
            release_lock()
        if not dry_run:
            try:
                atomic.write_json_atomic(paths.STATUS_DIR / "last_run.json", status)
                with open(paths.STATUS_DIR / "nightly.log", "a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
            except OSError:
                pass


def _night(top, status, run_id, started, t0, *, dry_run, max_calls, force, client, build, sec_client, news_fetch,
           events, facts_for, now, monotonic, argv, log, local) -> int:
    from . import edgar, facts as facts_mod
    as_of = f"{started.astimezone():%Y-%m-%d}"
    rows = top["rows"]
    if build is None:
        sec_client = sec_client or edgar.Client()
        build = _default_build(sec_client)
    facts_for = facts_for or facts_mod.load_facts
    cap = call_cap(max_calls, llm._local_settings() if local is None else local, log)
    usage = _Usage()
    stopped = None

    # A and B: filings, flags, facts, falsifier resolution. No model.
    builds, last, fals = {}, {}, {"pending": 0, "held": 0, "broken": 0, "not_resolvable": 0}
    log(f"Filings, flags and facts for {len(rows)} names")
    for row in rows:
        t = row["ticker"]
        last[t] = last_read(t)
        try:
            prev_metrics = ((last[t] or {}).get("read") or {}).get("headline_metrics")
            builds[t] = build(t, as_of, prev_metrics)
        except Exception as e:  # noqa: BLE001 - one name's build never ends the night
            log(f"{t}: build failed ({type(e).__name__}: {e})"[:300])
            builds[t] = None
            continue
        b = builds[t]
        if b.stopped_early == "sec_refused":
            stopped = "sec_refused"
        try:
            got = falsifiers.resolve(t, getattr(b.selection, "visible", None) or [], facts_for(t), now_utc=_iso(now()))
            for k, v in got.items():
                fals[k] += v
        except Exception as e:  # noqa: BLE001
            log(f"{t}: falsifier resolution failed ({type(e).__name__})")
    if sec_client is not None:
        status["sec_requests"] = getattr(sec_client, "requests", 0)
        status["sec_refusals"] = int(bool(getattr(sec_client, "stopped_early", None)))
    if stopped == "sec_refused":
        log("ATTENTION - SECOND OPINION: SEC refused the requests; the rest of the night reads the cache only")

    # A2: official records. No model; its own 120-second budget; a failed source is "not checked".
    records, events_log = {}, {"requests": 0, "refusals": 0, "new": 0, "merged": 0, "shown": 0, "not_checked": []}
    if not dry_run:
        if events is None:
            from .events import run as events_run
            events = events_run.run
        try:
            got = events([r["ticker"] for r in rows], as_of=as_of, now_utc=_iso(now()),
                         flags_by_ticker={t: b.flags for t, b in builds.items() if b is not None},
                         filings_by_ticker={t: getattr(b.selection, "visible", None) or []
                                            for t, b in builds.items() if b is not None}, log=log)
            records, events_log = got["by_ticker"], got["log"]
        except Exception as e:  # noqa: BLE001 - records are context; they never end the night
            log(f"official records: stage failed ({type(e).__name__})")
            events_log["not_checked"] = ["stage"]
        status["events_requests"] = events_log.get("requests", 0)
        status["events_not_checked"] = list(events_log.get("not_checked") or [])
        log(f"Official records: {events_log.get('requests', 0)} requests, {events_log.get('new', 0)} new, "
            f"{events_log.get('shown', 0)} lines; not checked: {', '.join(events_log.get('not_checked') or []) or 'none'}")

    # C: headlines. No model.
    fetcher = None
    if news_fetch is None:
        fetcher = news.Fetcher()
        news_fetch = fetcher.fetch
    headlines, n_headlines = {}, 0
    for row in rows:
        t = row["ticker"]
        got = news.load_day(t, as_of)
        if got is None:
            got = news_fetch(t, row["company"])
            if got is not None:
                news.save_day(t, as_of, got)
        headlines[t] = got
        n_headlines += len(got or [])
    status["news_requests"] = getattr(fetcher, "requests", 0) if fetcher else 0
    not_checked = [t for t, h in headlines.items() if h is None]
    log(f"Headlines: {n_headlines} kept for {len(rows) - len(not_checked)} names; {len(not_checked)} not checked"
        + (" (the news source refused; stopped asking)" if getattr(fetcher, "gave_up", False) else ""))
    screened = news.load_screened()

    # E (planned before D so a dry run can print it): which names get a full read
    selection = []
    for row in rows:
        t, b = row["ticker"], builds[row["ticker"]]
        if b is None:
            reason = "build_failed"
        elif not b.cik:
            reason = "no_cik"
        elif b.pack is None or not any(s.get("accession") for s in b.pack.source_map.values()):
            reason = "no_filing_text"
        else:
            reason = choose(b, last[t], started, forced=t in force)
        selection.append({"ticker": t, "rank": row["rank"], "reason": reason})
    to_screen = [r["ticker"] for r in rows if builds[r["ticker"]] is not None and news.unscreened(headlines[r["ticker"]], screened)]
    if dry_run:
        wanted = [s for s in selection if s["reason"] in READ_REASONS]
        fit = min(len(wanted), max(0, min(cap - len(to_screen), settings.TOP25_CALL_BUDGET)) // settings.max_calls_per_read())
        log(f"DRY RUN for {as_of}: source run {top['source_run']['run_id']}, {len(rows)} names, call cap {cap}")
        for line in plan_lines(selection):
            log(line)
        log(f"Headline screens needed: {len(to_screen)} (one call each). Full reads wanted: {len(wanted)}; "
            f"{fit} fit the budget at {settings.max_calls_per_read()} calls a read.")
        log(f"Falsifiers: {fals}")
        return EXIT_OK

    hard = None                                  # a usage limit or a sign-in problem: stop everything
    # D: the headline screen, one call a name
    n_screened = 0
    for t in to_screen:
        if usage.calls + NEWS_SCREEN_RESERVE > cap:
            break
        try:
            got = news.screen(client, builds[t], headlines[t], screened, now_utc=_iso(now()))
        except llm.UsageLimitReached:
            hard = "usage_limit"
            break
        except llm.AuthProblem:
            hard = "auth"
            break
        usage.add_results("news", got["results"])
        n_screened += int(got["ok"])
    news.save_screened(screened)

    # F: the reads, in rank order
    tonight, failed, top25_calls = {}, {}, 0
    worst = settings.max_calls_per_read()
    for s in selection:
        if s["reason"] not in READ_REASONS:
            continue
        t = s["ticker"]
        if hard:
            s["reason"] = "budget_skipped"
            continue
        if usage.calls + worst > cap or top25_calls + worst > settings.TOP25_CALL_BUDGET:
            stopped = stopped or "call_cap"
            s["reason"] = "budget_skipped"
            continue
        if monotonic() - t0 > settings.TIME_BUDGET_S:
            stopped = stopped or "time_budget"
            s["reason"] = "budget_skipped"
            continue
        if settings.JUDGE_DESIGN != "two_plus_adaptive_third":
            raise RuntimeError("the nightly read is built for two runs plus an adaptive third only (milestone 4 kept it)")
        b = builds[t]
        log(f"{t}: reading ({s['reason']}); pack {b.pack.chars:,} chars, vintage {b.vintage}")
        atomic.write_text_atomic(paths.RUNS_DIR / run_id / "packs" / f"{t}.xml", b.pack.text)
        try:
            result = stages.full_read(b, client, read_at_utc=_iso(now()), log=None)
        except llm.UsageLimitReached:
            hard = "usage_limit"
            failed[t] = "usage limit reached during the read"
            continue
        except llm.AuthProblem:
            hard = "auth"
            failed[t] = "not signed in"
            continue
        before = usage.calls
        usage.add_stage_log(result.get("stage_log"))
        top25_calls += usage.calls - before
        entry = result["entry"]
        if entry["state"] != "read":
            failed[t] = entry.get("reason") or entry["state"]
            log(f"{t}: {entry['state']} ({failed[t]})")
            continue
        old = last[t] if (last[t] or {}).get("vintage") != b.vintage else None
        entry["previous"] = previous_block(old)
        entry["call_dir"] = f"runs/{run_id}/calls/{t}"
        refresh_code_fields(entry, b, None, False, None, records.get(t))
        path = stages.freeze(result, pack_sha256=prompting.sha256_text(b.pack.text), written_at_utc=_iso(now()))
        frozen = _load(path)
        if frozen is not None and "material" not in frozen:
            frozen["material"] = list(b.material)
            atomic.write_json_atomic(path, frozen)
        falsifiers.append(t, falsifiers.rows_for(entry, prompt_version=settings.PROMPT_VERSION, read_date=as_of,
                                                 read_accession=read_accession(entry)))
        tonight[t] = entry
        log(f"{t}: read, Q {entry['q']}, places {entry['places']}, {usage.calls - before} calls")
    if hard:
        stopped = hard

    # I: one entry per name, whatever happened
    names = {}
    carried = 0
    for row, s in zip(rows, selection):
        t, b = row["ticker"], builds[row["ticker"]]
        line = news.line(headlines[t], screened) if headlines[t] is not None else None
        if news.line_text(line) is None:
            line = None
        checked = headlines[t] is not None and not news.unscreened(headlines[t], screened)
        if t in tonight:
            entry, newer = tonight[t], None
        else:
            current = frozen_read(t, b.vintage) if b is not None else None
            stored = current or last[t]
            if stored is not None:
                entry = dict(stored["read"])
                newer = newer_filing(b, stored) if b is not None else None
                carried += 1
                if t in failed:
                    entry["read_failed_tonight"] = failed[t]
            else:
                state = {"no_cik": "no_cik", "no_filing_text": "no_filing_text"}.get(s["reason"],
                                                                                     "failed" if t in failed or b is None else "not_read_yet")
                entry = {"ticker": t, "cik": getattr(b, "cik", None), "company": row["company"], "sector": row["sector"],
                         "state": state, "vintage": getattr(b, "vintage", None) or None}
                if state == "failed":
                    entry["reason"] = failed.get(t, "build: failed")
                newer = None
        names[t] = refresh_code_fields(entry, b, line, checked, newer, records.get(t))

    made = getattr(client, "calls", 0)                # the client's own count sees a read a hard stop cut short
    made = len(made) if isinstance(made, list) else int(made or 0)
    usage.calls = max(usage.calls, made)
    all_reads = [d["read"] for d in stored_reads()]
    mism = getattr(client, "model_mismatches", 0) or 0
    monitors, alerts = monitors_night(all_reads, composites={r["ticker"]: r["composite"] for r in rows},
                                      falsifier_rows=falsifiers.all_rows(), model_mismatches=mism)
    finished = now()
    latest = {
        "schema": 1, "status": "complete", "run_id": run_id, "prompt_version": settings.PROMPT_VERSION,
        "started_at_utc": _iso(started), "finished_at_utc": _iso(finished),
        "finished_at_local": f"{finished.astimezone():%Y-%m-%dT%H:%M:%S}",
        "source_run": top["source_run"], "early": bool(settings.EARLY_LABEL), "stopped_early": stopped,
        "rubric": {"weights": dict(settings.WEIGHTS), "places_scale": settings.PLACES_SCALE,
                   "places_cap": settings.PLACES_CAP, "min_usable_dims": settings.MIN_USABLE_DIMS},
        "models_observed": {k: usage.models.get(k) for k in settings.MODEL_ALIASES},
        "cli": {"version_line": getattr(client, "version_line", None), "effort": dict(settings.EFFORT)},
        "judge_design": settings.JUDGE_DESIGN,
        "usage": {"calls": usage.calls, "failed_calls": usage.failed, **usage.tokens,
                  "cost_usd_estimate": round(sum(usage.cost.values()), 4), "cost_usd_by_model": usage.cost},
        "tracked_since": settings.TRACKED_SINCE,
        "monitors": {"skew": monitors["skew"]},
        "names": names,
    }
    run_json = {
        "run_id": run_id, "argv": list(argv), "source_run": top["source_run"], "selection": selection,
        "budgets": {"max_calls": cap, "top25_call_budget": settings.TOP25_CALL_BUDGET, "calls_per_read_worst": worst,
                    "time_budget_s": settings.TIME_BUDGET_S, "top25_calls_used": top25_calls},
        "calls_by_stage": usage.by_stage, "usage_by_model": usage.cost,
        "sec": {"requests": status["sec_requests"], "refusals": status["sec_refusals"],
                "bytes": getattr(sec_client, "bytes", 0) if sec_client is not None else 0},
        "news": {"requests": status["news_requests"], "headlines": n_headlines, "screened": n_screened,
                 "not_checked": [t for t, h in headlines.items() if h is None]},
        "falsifiers": fals, "monitors_night": monitors,
        "events": events_log,
        "alerts": alerts,
    }
    atomic.write_json_atomic(paths.RUNS_DIR / run_id / "run.json", run_json)
    atomic.write_json_atomic(paths.LATEST, latest)
    status.update({"stopped_early": stopped, "names_read": len(tonight), "names_carried": carried,
                   "names_failed": [{"ticker": t, "reason": r} for t, r in failed.items()],
                   "calls": usage.calls, "failed_calls": usage.failed, "auth_problem": hard == "auth",
                   "usage_limit": hard == "usage_limit", "cost_usd_by_model": usage.cost,
                   "third_runs": usage.third_runs, "prior_calls": usage.prior_calls,
                   "model_mismatches": mism, "alerts": alerts})
    # H: Test 1, always the night's last work and only in the time left (EVALUATION-SPEC.md 4.5).
    # Off while the setting is 0; the page's file is already written, so nothing here can touch it.
    # The top-25 call cap is not Test 1's: it has its own count (4.5). A refusal or the clock does stop it.
    if settings.TEST1_FILINGS_PER_NIGHT > 0 and not hard and stopped in (None, "call_cap"):
        from .evaluation import test1
        try:
            t1 = test1.stage(client=client, sec_client=sec_client, now=now, log=log,
                             out_of_time=lambda: monotonic() - t0 > settings.TIME_BUDGET_S)
        except llm.UsageLimitReached:
            t1, hard = {"read": 0, "stopped": "usage_limit"}, "usage_limit"
        except llm.AuthProblem:
            t1, hard = {"read": 0, "stopped": "auth"}, "auth"
        status.update({"test1_reads": t1.get("read", 0), "test1": t1,
                       "usage_limit": hard == "usage_limit", "auth_problem": hard == "auth"})
        log(f"Test 1: {t1.get('read', 0)} read, {t1.get('failed', 0)} failed, {t1.get('calls', 0)} calls"
            + (f", stopped: {t1['stopped']}" if t1.get("stopped") else ""))
    log(f"Night done: {len(tonight)} read, {carried} carried, {len(failed)} failed, {usage.calls} calls"
        + (f", stopped early: {stopped}" if stopped else "") + f"; model mismatches: {mism}")
    for a in alerts:
        log(f"ATTENTION - SECOND OPINION {a}")
    if hard == "usage_limit":
        return EXIT_USAGE
    if hard == "auth":
        log("ATTENTION - SECOND OPINION: Claude Code is not signed in on this PC")
        return EXIT_AUTH
    if stopped == "sec_refused":
        return EXIT_SEC
    return EXIT_PARTIAL if failed else EXIT_OK


assert combine  # the read's arithmetic lives there; this module only schedules it
