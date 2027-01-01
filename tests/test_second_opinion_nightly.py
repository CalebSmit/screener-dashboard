"""The night runner (BUILD-SPEC.md section 7), on a fake model, fake filings and a fixed clock."""

import json
import os
from datetime import timedelta

import pytest

from second_opinion import __main__ as cli
from second_opinion import llm, nightly, paths, settings
from second_opinion.models import DIMENSIONS
from tests import so_night, so_read
from tests.so_night import NOW, Night

NAME_KEYS = {  # BUILD-SPEC.md 3.2, the per-name entry of a read
    "ticker", "cik", "company", "sector", "state", "vintage", "read_at_utc", "early", "filings_read", "summary",
    "bull", "bear", "dimensions", "q", "a", "usable_dims", "places", "plain", "prior", "judge_order", "text_change",
    "earnings_quality", "headline_metrics", "metrics_dropped", "flags", "flags_checked", "news", "insider",
    "records", "records_checked", "previous", "data_gaps", "pre_mortem", "monitors", "newer_filing_since_read",
    "call_dir", "industry_context", "xchk_note"}
EXTRA_NAME_KEYS = {"falsifier_status", "records_line", "news_checked"}            # the page must tell "no news" from "not checked tonight"
TOP_KEYS = {"schema", "status", "run_id", "prompt_version", "started_at_utc", "finished_at_utc", "finished_at_local",
            "source_run", "early", "stopped_early", "rubric", "models_observed", "cli", "judge_design", "usage",
            "tracked_since", "names", "monitors"}
STATUS_KEYS = {"run_id", "started_at_utc", "finished_at_utc", "exit_code", "ok", "stopped_early", "names_read",
               "names_carried", "names_failed", "calls", "failed_calls", "sec_requests", "sec_refusals",
               "news_requests", "events_requests", "events_not_checked", "auth_problem", "usage_limit", "claude_exe",
               "claude_version_line", "cost_usd_by_model", "third_runs", "prior_calls", "eval_reads", "test1_reads",
               "model_mismatches"}


@pytest.fixture()
def b(tmp_path, monkeypatch):
    built = so_read.build(tmp_path, monkeypatch)
    so_night.dirs(tmp_path, monkeypatch)
    return built


def night(b, tmp_path, monkeypatch, tickers=("AAA", "BBB"), **kw):
    return Night(tmp_path, monkeypatch, b, tickers, **kw)


def new_filing(n, ticker, vintage="feedfacecafe", flags=None):
    """The same company a filing later: a new vintage, one more accession in its set."""
    old = n.builds[ticker]
    n.builds[ticker] = so_night.as_ticker(n.b, ticker, vintage=vintage, material=list(old.material) + ["0000111111-27-000001"],
                                          flags=old.flags if flags is None else flags)


def test_reads_top_list_by_rank_field(tmp_path):
    rows = [{"Ticker": "ZZZ", "Rank": 2, "Composite": 70, "Company": "Z", "Sector": "S"},
            {"Ticker": "AAA", "Rank": 31, "Composite": 60, "Company": "A", "Sector": "S"},
            {"Ticker": "MMM", "Rank": 1, "Composite": 75, "Company": "M", "Sector": "S"},
            {"Ticker": "QQQ", "Rank": 30, "Composite": 61, "Company": "Q", "Sector": "S"},
            {"Ticker": "NNN", "Rank": None, "Composite": None, "Company": "N", "Sector": "S"}]
    data = {"kpis": {"run_id": "r1", "run_timestamp": "2026-12-30T02:00:03"}, "table_data": rows,
            "stock_detail": {"MMM": {"earn": {"d": "2027-01-28", "est": True}}}}
    path = tmp_path / "dashboard_data.js"
    path.write_text("window.SCREENER_DATA = " + json.dumps(data) + ";\n", encoding="utf-8")
    got = nightly.read_top_list(path, sleep=lambda s: None)
    assert [(r["ticker"], r["rank"]) for r in got["rows"]] == [("MMM", 1), ("ZZZ", 2), ("QQQ", 30)]   # by Rank, not position
    assert got["source_run"] == {"run_id": "r1", "run_timestamp": "2026-12-30T02:00:03"}
    assert got["earn"]["MMM"] == {"d": "2027-01-28", "est": True} and got["earn"]["ZZZ"] is None
    waits = []
    path.write_text("window.SCREENER_DATA = {broken", encoding="utf-8")
    assert nightly.read_top_list(path, sleep=waits.append) is None and waits == [60, 60]          # two retries, 60 s apart


def test_an_unreadable_top_list_is_exit_1_and_changes_nothing(b, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "SHARED_ROOT", tmp_path / "nowhere")
    n = night(b, tmp_path, monkeypatch)
    assert n.run(top=None) == 1
    assert not paths.LATEST.exists() and n.status()["exit_code"] == 1 and n.client.calls == []


def test_selection_rules(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch)
    assert n.run() == 0 and n.reasons() == {"AAA": "first_read", "BBB": "first_read"}
    assert len(n.client.calls) == 22

    # the next night: nothing new, nothing read, and news alone never causes a read
    n.later(days=1)
    n.headlines = {"AAA": [so_night.headline(1)]}
    n.client.responses[("news", "AAA", 1)] = so_night.news_answer(1)
    assert n.run() == 0 and n.reasons() == {"AAA": "carried", "BBB": "carried"}
    assert [c["stage"] for c in n.client.calls] == ["news"]
    assert n.latest()["names"]["AAA"]["news"]["category"] == "regulatory_or_legal"

    # a new filing two days after the read: under the 7-day minimum, the old read is kept and marked
    n.later(days=1)
    new_filing(n, "AAA")
    assert n.run() == 0 and n.reasons()["AAA"] == "min_days_wait" and n.client.calls == []
    kept = n.latest()["names"]["AAA"]
    assert kept["state"] == "read" and kept["vintage"] == b.vintage and kept["newer_filing_since_read"] is not None
    assert n.latest()["names"]["BBB"]["newer_filing_since_read"] is None

    # ... unless a hard flag came with it
    hard = dict(b.flags[0], code="restatement", level="hard", accession="0000111111-27-000001") if b.flags else \
        {"code": "restatement", "level": "hard", "accession": "0000111111-27-000001", "text": "x", "filed": "2026-12-31"}
    new_filing(n, "BBB", vintage="0123456789ab", flags=list(b.flags) + [hard])
    assert n.run() == 0 and n.reasons() == {"AAA": "min_days_wait", "BBB": "hard_flag"}
    assert {c["ticker"] for c in n.client.calls} == {"BBB"}
    assert n.latest()["names"]["BBB"]["vintage"] == "0123456789ab"

    # seven days after its last read the waiting name is read, and remembers the read before
    n.later(days=6)
    assert n.run() == 0 and n.reasons() == {"AAA": "new_vintage", "BBB": "carried"}
    entry = n.latest()["names"]["AAA"]
    assert entry["vintage"] == "feedfacecafe" and entry["newer_filing_since_read"] is None
    prev = entry["previous"]
    assert prev["vintage"] == b.vintage and prev["read_at_utc"] == "2026-12-30T03:15:00Z" == prev["first_read_at_utc"]
    assert set(prev["dims"]) == set(DIMENSIONS) and len(prev["point_keys"]) == 6 and all(len(k) == 64 for k in prev["point_keys"])

    # force reads whatever the rules say
    n.later(hours=1)
    assert n.run(force={"BBB"}) == 0 and n.reasons() == {"AAA": "carried", "BBB": "forced"}


def test_budgets_stop_new_reads_and_finish_current(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch, tickers=("AAA", "BBB", "CCC"))
    assert n.run(max_calls=20) == 0
    assert n.reasons() == {"AAA": "first_read", "BBB": "budget_skipped", "CCC": "budget_skipped"}
    latest = n.latest()
    assert latest["stopped_early"] == "call_cap" and latest["status"] == "complete" and len(latest["names"]) == 3
    assert latest["names"]["AAA"]["state"] == "read" and latest["names"]["BBB"]["state"] == "not_read_yet"
    assert n.status()["names_read"] == 1 and n.status()["calls"] == 11 and n.status()["stopped_early"] == "call_cap"
    assert n.run_json()["budgets"]["max_calls"] == 20
    # carry-over: the next night reads the next name
    n.later(days=1)
    assert n.run(max_calls=20) == 0 and n.reasons() == {"AAA": "carried", "BBB": "first_read", "CCC": "budget_skipped"}
    # the time budget stops new reads the same way
    n.later(days=1)
    ticks = iter([0.0] + [settings.TIME_BUDGET_S + 1.0] * 50)
    assert n.run(monotonic=lambda: next(ticks)) == 0
    assert n.reasons()["CCC"] == "budget_skipped" and n.latest()["stopped_early"] == "time_budget" and n.client.calls == []
    # and so does the top-25 budget on its own
    monkeypatch.setattr(settings, "TOP25_CALL_BUDGET", 11)
    assert n.later(days=1).run() == 0 and n.reasons()["CCC"] == "budget_skipped"


@pytest.mark.parametrize("design,worst,starts", [("two_plus_adaptive_third", 12, True), ("four_runs", 13, False)])
def test_name_starts_only_if_worst_case_fits(b, tmp_path, monkeypatch, design, worst, starts):
    monkeypatch.setattr(settings, "JUDGE_DESIGN", design)
    assert settings.max_calls_per_read() == worst
    n = night(b, tmp_path, monkeypatch, tickers=("AAA",))
    assert n.run(max_calls=12) == 0
    assert (n.reasons()["AAA"] == "first_read") is starts and bool(n.client.calls) is starts
    n2 = night(b, tmp_path, monkeypatch, tickers=("BBB",))
    assert n2.later(hours=1).run(max_calls=worst - 1) == 0 and n2.client.calls == [] and n2.reasons()["BBB"] == "budget_skipped"


def test_usage_limit_stops_and_still_writes_complete_latest(b, tmp_path, monkeypatch):
    over = {("advocate.bull", "BBB", 1): llm.UsageLimitReached("limit")}
    n = night(b, tmp_path, monkeypatch, tickers=("AAA", "BBB", "CCC"), over=over)
    assert n.run() == 5
    latest, status = n.latest(), n.status()
    assert latest["status"] == "complete" and latest["stopped_early"] == "usage_limit" and set(latest["names"]) == {"AAA", "BBB", "CCC"}
    assert latest["names"]["AAA"]["state"] == "read" and latest["names"]["BBB"]["state"] == "failed"
    assert latest["names"]["CCC"]["state"] == "not_read_yet" and not [c for c in n.client.calls if c["ticker"] == "CCC"]
    assert status["usage_limit"] is True and status["exit_code"] == 5 and status["ok"] is False
    assert status["calls"] == len(n.client.calls) > 11                       # the cut-short read's calls are counted


def test_auth_problem_exit_3_and_status(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch, over={("lens.business_quality", "AAA", 1): llm.AuthProblem("x")})
    assert n.run() == 3
    status = n.status()
    assert status["auth_problem"] is True and status["exit_code"] == 3 and status["stopped_early"] == "auth"
    assert n.latest()["stopped_early"] == "auth" and not [c for c in n.client.calls if c["ticker"] == "BBB"]
    assert any("not signed in" in line for line in n.out)

    class NoCli(llm.FakeClient):
        def start(self):
            raise llm.CliProblem("cli_missing", "no claude executable found")

    n = night(b, tmp_path, monkeypatch)
    n.client = NoCli({})
    before = paths.LATEST.read_text(encoding="utf-8")
    assert n.later(days=1).run() == 3 and n.status()["stopped_early"] == "cli_missing"
    assert paths.LATEST.read_text(encoding="utf-8") == before and not paths.LOCK.exists()


def test_marker_under_24h_stands_down_with_no_calls(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch)
    paths.USAGE_MARKER.parent.mkdir(parents=True, exist_ok=True)
    paths.USAGE_MARKER.write_text("x", encoding="utf-8")
    stamp = (NOW - timedelta(hours=5)).timestamp()
    os.utime(paths.USAGE_MARKER, (stamp, stamp))
    assert n.run() == 0 and n.client.calls == [] and n.news_asked == [] and not paths.LATEST.exists()
    assert n.status()["stood_down"] == "usage_marker" and any("usage limit marker 5.0h old" in line for line in n.out)
    stamp = (NOW - timedelta(hours=25)).timestamp()
    os.utime(paths.USAGE_MARKER, (stamp, stamp))
    assert n.run() == 0 and len(n.client.calls) == 22


def test_lock_held_and_stale_lock(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch)
    paths.LOCK.parent.mkdir(parents=True, exist_ok=True)
    paths.LOCK.write_text("999 someone", encoding="utf-8")
    stamp = (NOW - timedelta(hours=1)).timestamp()
    os.utime(paths.LOCK, (stamp, stamp))
    assert n.run() == 0 and n.client.calls == [] and n.status()["stood_down"] == "lock"
    assert paths.LOCK.read_text(encoding="utf-8") == "999 someone"                 # another run's lock is left alone
    stamp = (NOW - timedelta(hours=5)).timestamp()
    os.utime(paths.LOCK, (stamp, stamp))
    assert n.run() == 0 and len(n.client.calls) == 22 and any("replacing a lock 5.0h old" in line for line in n.out)
    assert not paths.LOCK.exists()                                                  # removed in finally


def test_crash_leaves_latest_untouched_and_status_written(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch)
    assert n.run() == 0
    before = paths.LATEST.read_bytes()

    def boom(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(nightly, "monitors_night", boom)
    with pytest.raises(RuntimeError):
        n.later(days=1).run()
    assert paths.LATEST.read_bytes() == before
    status = n.status()
    assert status["exit_code"] == 1 and status["ok"] is False and status["started_at_utc"] == "2026-12-31T03:15:00Z"
    assert not paths.LOCK.exists()


def test_one_names_build_failure_does_not_end_the_night(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch)
    n.builds["AAA"] = RuntimeError("bad filing")
    assert n.run() == 0
    names = n.latest()["names"]
    assert names["AAA"]["state"] == "failed" and names["AAA"]["reason"] == "build: failed" and names["BBB"]["state"] == "read"
    assert n.reasons()["AAA"] == "build_failed"


def test_latest_json_shape(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch, headlines={"AAA": [so_night.headline(1)]},
              over={("news", "AAA", 1): so_night.news_answer(1)})
    assert n.run(argv=["nightly"]) == 0
    raw = paths.LATEST.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and not paths.LATEST.with_name("latest.json.tmp").exists()
    latest = json.loads(raw.decode("utf-8"))
    assert set(latest) == TOP_KEYS
    assert latest["schema"] == 1 and latest["status"] == "complete" and latest["stopped_early"] is None
    assert latest["prompt_version"] == settings.PROMPT_VERSION and latest["judge_design"] == settings.JUDGE_DESIGN
    assert latest["source_run"] == {"run_id": "run-abc", "run_timestamp": "2026-12-30T02:00:03"}
    assert latest["started_at_utc"] == latest["finished_at_utc"] == "2026-12-30T03:15:00Z"
    assert latest["rubric"] == {"weights": settings.WEIGHTS, "places_scale": 2.5, "places_cap": 5, "min_usable_dims": 3}
    assert set(latest["models_observed"]) == set(settings.MODEL_ALIASES) and latest["models_observed"]["judge"] == "fake-opus"
    assert latest["models_observed"]["news"] == "fake-haiku"
    assert latest["cli"] == {"version_line": None, "effort": settings.EFFORT}
    assert set(latest["usage"]) == {"calls", "failed_calls", "input_tokens", "output_tokens", "cache_read_tokens",
                                    "cost_usd_estimate", "cost_usd_by_model"}
    assert latest["usage"]["calls"] == 23 and latest["usage"]["failed_calls"] == 0
    assert set(latest["monitors"]) == {"skew"} and latest["run_id"].startswith("2026-12-")
    entry = latest["names"]["AAA"]
    assert set(entry) == NAME_KEYS | EXTRA_NAME_KEYS
    assert entry["state"] == "read" and entry["call_dir"] == f"runs/{latest['run_id']}/calls/AAA"
    assert entry["previous"] is None and entry["records"] == [] and entry["records_checked"] == {}
    assert set(entry["judge_order"]) == {"run1", "run2", "run3"} and entry["judge_order"]["run3"] is None
    assert set(entry["prior"]) == {"dimensions", "q"} and set(entry["plain"]) == {"dimensions", "q"}
    assert set(entry["earnings_quality"]) == {"accruals_to_assets", "cash_conversion"}
    assert set(entry["dimensions"]) == set(DIMENSIONS)
    assert set(entry["dimensions"][DIMENSIONS[0]]) >= {"run1", "run2", "run3", "status", "combined", "weight", "deciding",
                                                       "reason", "contested_note"}
    assert set(entry["monitors"]) >= {"bull_points", "bear_points", "bear_conceded", "bull_chars", "bear_chars",
                                      "swap_differences", "third_run", "points_total", "points_kept", "better_supported"}
    assert entry["news"] == {"date": "2026-12-28", "category": "regulatory_or_legal", "outlets": ["reuters.com"],
                             "count": 1, "already_in_filings": False} and entry["news_checked"] is True
    assert latest["names"]["BBB"]["news"] is None and latest["names"]["BBB"]["news_checked"] is True
    assert entry["insider"] is None or set(entry["insider"]) == {"window_days", "open_market_buys", "buy_value_usd",
                                                                 "open_market_sales", "sale_value_usd", "dropped_plan",
                                                                 "dropped_small"}
    point = entry["bull"][0]
    assert set(point) >= {"side", "point_id", "dimension", "claim", "quote", "source_label", "url", "speaker", "entity",
                          "support", "issues", "falsifier", "cited_by_judge"}
    assert STATUS_KEYS <= set(n.status()) and n.status()["names_read"] == 2 and n.status()["prior_calls"] == 2
    run = n.run_json()
    assert set(run) >= {"run_id", "argv", "source_run", "selection", "budgets", "calls_by_stage", "usage_by_model", "sec",
                        "news", "monitors_night", "events", "alerts"}
    assert run["calls_by_stage"] == {"news": 1, "prior": 2, "lens": 6, "advocate": 4, "support": 4, "judge": 4, "plain_judge": 2}
    assert run["news"]["headlines"] == 1 and run["news"]["screened"] == 1 and run["argv"] == ["nightly"]
    # the frozen file, the pack sent and the stored falsifiers
    frozen = json.loads(nightly.vintage_path("AAA", b.vintage).read_text(encoding="utf-8"))
    assert set(frozen) == {"vintage", "prompt_version", "pack_sha256", "written_at_utc", "read", "raw_stage_outputs",
                           "judge_order", "point_maps", "material", "measures"}
    assert frozen["read"]["summary"] == entry["summary"] and frozen["material"] == b.material
    assert (paths.RUNS_DIR / latest["run_id"] / "packs" / "AAA.xml").read_text(encoding="utf-8") == b.pack.text
    from second_opinion import falsifiers
    assert len(falsifiers.load("AAA")) == 6 and {r["status"] for r in falsifiers.load("AAA")} == {"pending"}
    assert "Northfield" not in json.dumps(latest["names"]["AAA"]["news"])


def test_frozen_read_reused_without_calls(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch)
    assert n.run() == 0
    first = n.latest()
    frozen_bytes = nightly.vintage_path("AAA", b.vintage).read_bytes()
    n.later(days=1)
    n.builds["AAA"] = so_night.as_ticker(b, "AAA", flags=[])              # code-only fields are refreshed
    assert n.run() == 0 and n.client.calls == []
    second = n.latest()
    a1, a2 = first["names"]["AAA"], second["names"]["AAA"]
    for key in ("summary", "bull", "bear", "dimensions", "q", "places", "read_at_utc", "pre_mortem", "prior", "plain"):
        assert a1[key] == a2[key], key
    assert a2["flags"] == [] and (a1["flags"] != [] or b.flags == [])
    assert second["run_id"] != first["run_id"] and n.status()["names_carried"] == 2 and n.status()["names_read"] == 0
    assert nightly.vintage_path("AAA", b.vintage).read_bytes() == frozen_bytes          # written once, never rewritten
    from second_opinion import falsifiers
    assert len(falsifiers.load("AAA")) == 6                                             # and no row twice


def test_newer_filing_since_read_marked_when_read_fails(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch, tickers=("AAA",))
    assert n.run() == 0
    n.later(days=8)
    new_filing(n, "AAA")
    bad = llm.CallResult(ok=False, structured=None, failure="timeout", model_observed=None)
    n.client.responses[("lens.business_quality", "AAA", 1)] = bad
    n.client.responses[("lens.business_quality", "AAA", 2)] = bad
    assert n.run() == 2                                                    # partial: a name failed
    entry = n.latest()["names"]["AAA"]
    assert entry["state"] == "read" and entry["vintage"] == b.vintage      # the older read stands
    assert entry["newer_filing_since_read"] is not None and entry["read_failed_tonight"] == "lens: timeout"
    assert n.status()["names_failed"] == [{"ticker": "AAA", "reason": "lens: timeout"}]
    assert not nightly.vintage_path("AAA", "feedfacecafe").exists()
    # a name with no older read is simply failed
    n2 = night(b, tmp_path, monkeypatch, tickers=("BBB",))
    n2.client.responses[("lens.business_quality", "BBB", 1)] = bad
    n2.client.responses[("lens.business_quality", "BBB", 2)] = bad
    assert n2.later(days=9).run() == 2
    assert n2.latest()["names"]["BBB"]["state"] == "failed" and n2.latest()["names"]["BBB"]["reason"] == "lens: timeout"


def read(i, q=0.5, places=1, prior=0.0, **mon):
    """A stored read as the monitors see it."""
    order = {"dims": list(DIMENSIONS), "anchors": "up"}
    monitors = {"bull_points": 5, "bear_points": 4, "bear_conceded": False, "bull_chars": 1000, "bear_chars": 1000,
                "swap_differences": 0, "swap_pairs": 5, "third_run": False,
                "better_supported": {"run1": "bull", "run2": "bear"}}
    monitors.update(mon)
    f = {"checkable": True}
    return {"ticker": f"T{i:02d}", "vintage": "v", "state": "read", "q": q, "places": places, "prior": {"q": prior},
            "judge_order": {"run1": order, "run2": dict(order, dims=list(reversed(DIMENSIONS))), "run3": None},
            "dimensions": {d: {"run1": "0", "run2": "0", "run3": None} for d in DIMENSIONS},
            "bull": [{"falsifier": f}], "bear": [{"falsifier": f}], "monitors": monitors}


def quiet(n=20):
    """Twenty reads no alert should fire on: Q spread both ways, unrelated to anything else."""
    qs = [0.5, -0.5, 0.25, -0.25, 0.75, -0.75, 0.1, -0.1, 0.4, -0.4]
    return [read(i, q=qs[i % 10], places=1 if qs[i % 10] > 0 else -1, prior=[0.2, 0.2, -0.2, -0.2][i % 4]) for i in range(n)]


def test_monitors_and_alerts():
    mon, alerts = nightly.monitors_night(quiet())
    assert alerts == [] and mon["reads"] == 20 and mon["bear_conceded_rate"] == 0.0 and mon["swap_disagreement_rate"] == 0.0
    assert mon["third_run_rate"] == 0.0 and mon["falsifier_not_checkable_share"] == 0.0 and mon["position_effect"] == 0.0
    assert mon["falsifier_broken_rate"] == {"bull": None, "bear": None} and mon["model_mismatches"] == 0

    def fired(reads, **kw):
        return [a.split(" ")[0] for a in nightly.monitors_night(reads, **kw)[1]]

    rs = quiet()
    for r in rs[:15]:
        r["monitors"]["bear_conceded"] = True
    assert fired(rs) == ["bear_conceded_rate"]                                         # 0.75 > 0.70
    for r in rs[14:15]:
        r["monitors"]["bear_conceded"] = False
    assert fired(rs) == []                                                             # 0.70 is not above 0.70
    rs = quiet()
    for r in rs[:5]:
        r["monitors"]["swap_differences"] = 5
    assert fired(rs) == ["swap_disagreement_rate"] and nightly.monitors_night(rs)[0]["swap_disagreement_rate"] == 0.25
    rs = quiet()
    comps = {r["ticker"]: 50 + 10 * r["q"] for r in rs}
    assert fired(rs, composites=comps) == ["spearman_q_vs_composite"]
    assert fired(rs, composites={t: -c for t, c in comps.items()}) == ["spearman_q_vs_composite"]     # either sign
    assert fired(rs, composites={r["ticker"]: i % 7 for i, r in enumerate(rs)}) == []
    rs = quiet()
    for r in rs:
        r["monitors"]["bull_chars"] = 1000 + int(1000 * r["q"])
    assert fired(rs) == ["corr_q_vs_length_gap"]
    rs = quiet()
    for r in rs:
        r["prior"]["q"] = r["q"] * 0.8
    assert fired(rs) == ["corr_q_vs_prior"] and nightly.monitors_night(rs)[0]["corr_q_vs_prior"] == 1.0
    rs = quiet()
    for r in rs:                                        # whatever is shown first scores a point higher
        r["dimensions"][DIMENSIONS[0]]["run1"] = "+1"
        r["dimensions"][DIMENSIONS[-1]]["run2"] = "+1"
    mon, alerts = nightly.monitors_night(rs)
    assert mon["position_effect"] > settings.POSITION_EFFECT_ALERT and [a.split(" ")[0] for a in alerts] == ["position_effect"]
    rs = quiet()
    for r in rs[:11]:
        r["bull"] = [{"falsifier": {"checkable": False}}]
        r["bear"] = [{"falsifier": {"checkable": False}}]
    assert fired(rs) == ["falsifier_not_checkable_share"]                              # 22 of 40
    rows = [{"side": "bull", "status": "broken"}, {"side": "bull", "status": "held"}, {"side": "bear", "status": "held"},
            {"side": "bear", "status": "pending"}]
    mon, alerts = nightly.monitors_night(quiet(), falsifier_rows=rows)
    assert mon["falsifier_broken_rate"] == {"bull": 0.5, "bear": 0.0} and alerts == []          # logged, never an alert
    assert fired(quiet(), model_mismatches=2) == [] and fired(quiet(), model_mismatches=2, test1_running=True) == ["model_mismatches"]
    # too few reads: a share of three reads is not a finding
    rs = quiet(5)
    for r in rs:
        r["monitors"]["bear_conceded"] = True
    assert fired(rs) == [] and nightly.monitors_night(rs)[0]["bear_conceded_rate"] == 1.0
    # only the trailing twenty count
    old = [read(100 + i, q=0.5, **{"bear_conceded": True}) for i in range(30)]
    assert nightly.monitors_night(quiet() + old)[0]["bear_conceded_rate"] == 0.0


def test_skew_monitor():
    def skew(reads):
        return nightly.monitors_night(reads)[0]["skew"]

    def with_positive(k):
        rs = quiet()
        for i, r in enumerate(rs):
            r["q"] = 0.3 if i < k else -0.3
            r["places"] = 1 if i % 2 else -1
        return rs

    s = skew(with_positive(17))
    assert s["share_q_positive"] == 0.85 and s["skew_alert"] is True
    assert any(a.startswith("skew:") for a in nightly.monitors_night(with_positive(17))[1])
    s = skew(with_positive(16))
    assert s["share_q_positive"] == 0.8 and s["skew_alert"] is False               # 0.80 is not above 0.80
    assert skew(with_positive(3))["skew_alert"] is True and skew(with_positive(4))["skew_alert"] is False
    # the bull share of better_supported is counted over runs, not reads
    rs = quiet()
    for r in rs[:14]:
        r["monitors"]["better_supported"] = {"run1": "bull", "run2": "bull", "run3": "bull"}
    s = skew(rs)
    assert s["better_supported_bull_share"] == round(48 / 54, 4) and s["skew_alert"] is True      # 14 of 20 reads, 48 of 54 runs
    rs = quiet()
    for r in rs:
        r["places"] = 1
    s = skew(rs)
    assert (s["moved_up"], s["moved_down"], s["moved_up_share"]) == (20, 0, 1.0) and s["skew_alert"] is True
    assert set(skew(quiet())) == {"share_q_positive", "moved_up", "moved_down", "moved_up_share",
                                  "better_supported_bull_share", "skew_alert"}


def test_call_cap_can_only_be_lowered():
    said = []
    assert nightly.call_cap() == settings.MAX_CALLS_PER_NIGHT == 130
    assert nightly.call_cap(40) == 40 and nightly.call_cap(500) == 130 and nightly.call_cap(None, {"max_calls_per_night": 60}) == 60
    assert nightly.call_cap(40, {"max_calls_per_night": 60}) == 40 and nightly.call_cap(90, {"max_calls_per_night": 60}) == 60
    assert nightly.call_cap(None, {"max_calls_per_night": 131}, said.append) == 130 and "refused" in said[0]
    assert nightly.call_cap(None, {"max_calls_per_night": "200"}, said.append) == 130 and len(said) == 2


def test_dry_run_makes_no_calls(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch, headlines={"AAA": [so_night.headline(1)]})
    assert n.run(dry_run=True) == 0
    assert n.client.calls == [] and not paths.LATEST.exists() and not (paths.STATUS_DIR / "last_run.json").exists()
    assert not paths.RUNS_DIR.exists() and not paths.VINTAGES_DIR.exists() and not paths.LOCK.exists()
    text = "\n".join(n.out)
    assert "DRY RUN for 2026-12-" in text and "AAA    read tonight: never read" in text
    assert "Headline screens needed: 1" in text and "Full reads wanted: 2; 2 fit the budget" in text
    assert n.news_asked == ["AAA", "BBB"]                                   # stages A to C do run
    n.news_asked.clear()
    assert n.run(dry_run=True, max_calls=13) == 0 and "1 fit the budget" in "\n".join(n.out)
    assert n.news_asked == []                                               # today's headlines came from the cache


def test_news_not_checked_is_told_apart_from_no_news(b, tmp_path, monkeypatch):
    n = night(b, tmp_path, monkeypatch)
    n.fetch = lambda ticker, company: None if ticker == "AAA" else []
    assert n.run() == 0
    names = n.latest()["names"]
    assert names["AAA"]["news"] is None and names["AAA"]["news_checked"] is False
    assert names["BBB"]["news"] is None and names["BBB"]["news_checked"] is True
    assert n.run_json()["news"]["not_checked"] == ["AAA"]


def test_status_and_falsifiers_commands(b, tmp_path, monkeypatch, capsys):
    assert cli.main(["status"]) == 0 and "No night has run" in capsys.readouterr().out
    assert cli.main(["falsifiers"]) == 0 and "No stored falsifiers" in capsys.readouterr().out
    n = night(b, tmp_path, monkeypatch, headlines={"AAA": [so_night.headline(1)]},
              over={("news", "AAA", 1): so_night.news_answer(1)})
    assert n.run() == 0
    capsys.readouterr()
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "2 read, 0 carried, 0 failed; 23 calls" in out and "latest.json: run 2026-12-" in out
    assert "AAA    read 2026-12-30, Q " in out and "News, Dec 28, 2026: a regulatory or legal development" in out
    assert cli.main(["falsifiers", "--ticker", "aaa"]) == 0
    out = capsys.readouterr().out
    assert "6 stored: 6 cannot be tested" in out and out.count("AAA") == 6


def test_test1_runs_last_after_a_call_cap_and_not_after_the_clock(b, tmp_path, monkeypatch):
    from second_opinion.evaluation import test1
    seen = []

    def stage(**kw):
        seen.append(sorted(kw))
        assert paths.LATEST.exists()                       # the page's file is already written
        return {"read": 2, "failed": 0, "calls": 21, "stopped": None}
    monkeypatch.setattr(test1, "stage", stage)
    n = night(b, tmp_path, monkeypatch, tickers=("AAA", "BBB", "CCC"))
    monkeypatch.setattr(settings, "TEST1_FILINGS_PER_NIGHT", 0)
    assert n.run(max_calls=20) == 0 and seen == []         # off at 0
    monkeypatch.setattr(settings, "TEST1_FILINGS_PER_NIGHT", 30)
    n.later(days=1)
    assert n.run(max_calls=20) == 0 and n.latest()["stopped_early"] == "call_cap"
    assert len(seen) == 1 and {"client", "sec_client", "now", "out_of_time", "log"} <= set(seen[0])
    assert n.status()["test1_reads"] == 2 and n.status()["test1"]["calls"] == 21
    n.later(days=1)
    ticks = iter([0.0] + [settings.TIME_BUDGET_S + 1.0] * 50)
    assert n.run(monotonic=lambda: next(ticks)) == 0 and len(seen) == 1     # out of time: Test 1 does not start

    def limited(**kw):
        raise llm.UsageLimitReached("judge")
    monkeypatch.setattr(test1, "stage", limited)
    n.later(days=1)
    code = n.run(max_calls=200)
    assert n.status()["usage_limit"] is True and code == nightly.EXIT_USAGE and n.latest()["status"] == "complete"
