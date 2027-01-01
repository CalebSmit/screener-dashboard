"""The evaluation's arithmetic (plan/second-opinion/EVALUATION-SPEC.md sections 1 and 4). No network, no model."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from second_opinion.evaluation import controls, metrics, returns, sample


def _panel(seed, n_cohorts=12, per=25, signal=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cohorts):
        ctrl = rng.normal(size=per)
        q = rng.normal(size=per) + 0.5 * ctrl
        ret = signal * q + 0.8 * ctrl + rng.normal(size=per)
        rows += [{"cohort": f"2026-W{30 + c:02d}", "q": q[i], "ret": ret[i], "ctrl": ctrl[i],
                  "Sector": "AB"[i % 2]} for i in range(per)]
    return pd.DataFrame(rows)


def test_sample_is_deterministic():
    acc = [f"0000{i:06d}-26-{i * 7:06d}" for i in range(1, 1001)]
    a, b = sample.debate_sample(acc), sample.debate_sample(list(reversed(acc)))
    assert a == b and len(a) == 300 and len(set(a)) == 300
    keys = [sample.hash_key(x) for x in a]
    assert keys == sorted(keys) and max(keys) <= min(sample.hash_key(x) for x in set(acc) - set(a))
    assert sample.plain_x3_sample(acc) == a[:150]
    assert sample.hash_key("0000320193-26-000071") == "e" * 0 + __import__("hashlib").sha256(b"0000320193-26-000071").hexdigest()


def test_random_fifth_selection():
    acc = [f"0001000000-27-{i:06d}" for i in range(20000)]
    share = sum(sample.in_debate_arm(a) for a in acc) / len(acc)
    assert 0.19 < share < 0.21
    assert [sample.in_debate_arm(a) for a in acc[:50]] == [sample.in_debate_arm(a) for a in acc[:50]]
    a = acc[0]
    assert sample.in_debate_arm(a) == (int(sample.hash_key(a)[:8], 16) / 2 ** 32 < 0.2)


def test_eligible_filings_and_the_order_of_work():
    rows = {"AAA": [{"accession": "a-1", "form": "10-Q", "accepted": "2026-08-04T16:31:07.000Z"},
                    {"accession": "a-2", "form": "10-Q/A", "accepted": "2026-08-20T10:00:00.000Z"},
                    {"accession": "a-3", "form": "10-K", "accepted": "2026-09-01T10:00:00.000Z"},
                    {"accession": "a-4", "form": "10-Q", "accepted": "2026-06-30T10:00:00.000Z"},
                    {"accession": "a-5", "form": "10-Q", "accepted": "2026-12-01T10:00:00.000Z"}],
            "BBB": [{"accession": "b-1", "form": "10-Q", "accepted": "2026-07-01T09:00:00.000Z"},
                    {"accession": "b-2", "form": "10-Q", "accepted": "2026-11-30T17:00:00.000Z"}]}
    members = lambda day: {"AAA", "BBB"} if day < "2026-11-01" else {"AAA"}                 # noqa: E731
    got = sample.eligible(rows, members)
    assert [(f["ticker"], f["accession"]) for f in got] == [("AAA", "a-1"), ("BBB", "b-1")]   # b-2: no longer a member
    assert [f["accession"] for f in sample.eligible(rows, members, start="2026-08-01")] == ["a-1"]
    many = [{"accession": f"x-{i:04d}", "accepted": f"2026-08-{1 + i % 28:02d}T10:00:00Z"} for i in range(400)]
    order = sample.work_order(many)
    debate = set(sample.debate_sample(f["accession"] for f in many))
    assert {f["accession"] for f in order[:300]} == debate
    for part in (order[:300], order[300:]):
        assert [f["accepted"] for f in part] == sorted(f["accepted"] for f in part)


DAYS = [date(2026, 11, d) for d in (23, 24, 25, 27, 30)] + [date(2026, 12, 1)]      # Thanksgiving the 26th; weekend 28-29


def test_entry_day_is_first_close_after_acceptance_et():
    assert returns.entry_day("2026-11-24T15:59:00-05:00", DAYS) == date(2026, 11, 24)        # before the close
    assert returns.entry_day("2026-11-24T16:00:00-05:00", DAYS) == date(2026, 11, 25)        # at the close: next day
    assert returns.entry_day("2026-11-24T20:59:00.000Z", DAYS) == date(2026, 11, 24)         # 15:59 New York
    assert returns.entry_day("2026-11-24T21:31:07.000Z", DAYS) == date(2026, 11, 25)         # 16:31 New York
    assert returns.entry_day("2026-11-26T10:00:00-05:00", DAYS) == date(2026, 11, 27)        # a holiday
    assert returns.entry_day("2026-11-28T10:00:00-05:00", DAYS) == date(2026, 11, 30)        # a Saturday
    assert returns.entry_day("2026-11-27T17:00:00-05:00", DAYS) == date(2026, 11, 30)        # Friday after the close
    assert returns.entry_day("2026-12-01T17:00:00-05:00", DAYS) is None                      # the calendar ends


def test_forward_return_and_the_delisted_case():
    idx = pd.to_datetime([str(d) for d in DAYS])
    prices = pd.DataFrame({"SPY": [1, 1, 1, 1, 1, 1.0], "AAA": [10, 11, 12, 13, 14, 15.0],
                           "GONE": [10, 11, 12, None, None, None]}, index=idx)
    assert returns.trading_days(prices) == DAYS
    assert returns.forward_return(prices, "AAA", DAYS[1], 2) == {"ret": pytest.approx(13 / 11 - 1), "delisted": False}
    assert returns.forward_return(prices, "GONE", DAYS[1], 3) == {"ret": pytest.approx(12 / 11 - 1), "delisted": True}
    assert returns.forward_return(prices, "AAA", DAYS[4], 5)["ret"] is None                  # horizon not reached
    assert returns.forward_return(prices, "NONE", DAYS[1], 2)["ret"] is None
    wide = pd.DataFrame(1.0, index=idx, columns=[f"T{i}" for i in range(450)])
    wide.iloc[2, :100] = None                                                               # 350 priced: not a trading day
    assert returns.trading_days(wide) == [d for i, d in enumerate(DAYS) if i != 2]


def test_controls_from_nearest_snapshot_within_7_days():
    days = ["2026-07-20", "2026-07-27", "2026-08-11"]
    assert controls.nearest_snapshot("2026-07-27", days) == date(2026, 7, 27)
    assert controls.nearest_snapshot("2026-08-03", days) == date(2026, 7, 27)                # exactly 7 days
    assert controls.nearest_snapshot("2026-08-04", days) is None                             # 8 days: no_snapshot
    assert controls.nearest_snapshot("2026-07-19", days) is None                             # never a later snapshot
    snap = pd.DataFrame({"Ticker": ["A", "B", "C"], "Sector": ["X", "X", "Y"], "Composite": [70.0, 50.0, 40.0],
                         "Rank": [1, 2, 3], **{c: [60.0, 40.0, 55.0] for c in controls.CATEGORY_COLS},
                         "beta_pct": [10.0, 20.0, 30.0], "return_12_1_pct": [1.0, 2.0, 3.0]})
    got = controls.snapshot_controls(snap, "A")
    assert got["Composite"] == 70.0 and got["quality_score_dm"] == 10.0 and got["size_score"] == 60.0
    assert controls.snapshot_controls(snap, "C")["quality_score_dm"] == 0.0 and controls.snapshot_controls(snap, "Z") is None
    assert controls.cohort_of("2026-08-03") == "2026-W32" and controls.cohort_of("2027-01-01") == "2026-W53"
    filled = controls.fill_with_flag(pd.DataFrame({"x": [1.0, None]}), "x")
    assert filled["x"].tolist() == [1.0, 0.0] and filled["x_missing"].tolist() == [0.0, 1.0]
    assert controls.eps_seasonal_surprise(1.5, 1.0, 50.0) == pytest.approx(0.01)
    assert controls.eps_seasonal_surprise(1.5, None, 50.0) is None
    assert controls.announcement_return(0.05, [0.01, 0.02, None, 0.03]) == pytest.approx(0.03)


def test_cohort_merge_below_15():
    s = pd.Series(["W1"] * 20 + ["W2"] * 5 + ["W3"] * 6 + ["W4"] * 9 + ["W5"] * 30 + ["W6"] * 4)
    merged = metrics.merge_cohorts(s)
    assert merged.value_counts().to_dict() == {"W1": 20, "W4": 20, "W6": 34}                 # 5+6+9; the last joins backward
    assert metrics.merge_cohorts(pd.Series(["W1"] * 3 + ["W2"] * 4)).nunique() == 1          # never enough: one cohort
    assert (metrics.merge_cohorts(pd.Series(["W1"] * 15 + ["W2"] * 15)) == pd.Series(["W1"] * 15 + ["W2"] * 15)).all()


def test_incremental_ic_on_synthetic_data():
    planted = [metrics.incremental_ic(_panel(s, signal=0.5), "q", "ret", ["ctrl"]) for s in range(5)]
    assert all(r["ic"] > 0.25 and r["t"] > 3 for r in planted), [r["ic"] for r in planted]
    noise = [metrics.incremental_ic(_panel(100 + s), "q", "ret", ["ctrl"])["ic"] for s in range(40)]
    assert abs(float(np.mean(noise))) < 0.03 and max(abs(x) for x in noise) < 0.2
    # the control is what makes it incremental: Q built from the control alone shows nothing beyond it
    df = _panel(7)
    df["q"] = df["ctrl"] + np.random.default_rng(1).normal(scale=0.01, size=len(df))
    assert metrics.raw_ic(df, "q", "ret")["ic"] > 0.3
    r = metrics.incremental_ic(df, "q", "ret", ["ctrl"])
    assert abs(r["ic"]) < 0.15 and r["k"] == 12 and r["n"] == 300 and r["n_eff"] == 300
    df.loc[0, "q"] = None
    assert metrics.incremental_ic(df, "q", "ret", ["ctrl"])["dropped"] == 1


def test_hide_rule():
    assert metrics.hide_rule(-0.031, 150) is True
    assert metrics.hide_rule(-0.029, 150) is False
    assert metrics.hide_rule(-0.031, 149) is False
    assert metrics.hide_rule(-0.03, 300) is False and metrics.hide_rule(None, 300) is False
    import inspect
    assert list(inspect.signature(metrics.hide_rule).parameters) == ["ic", "n_usable"]       # the primary alone


def test_primary_controls_unchanged():
    assert controls.PRIMARY_CONTROLS == [
        "Composite", "valuation_score_dm", "quality_score_dm", "growth_score_dm", "momentum_score_dm",
        "risk_score_dm", "revisions_score_dm", "size_score_dm", "investment_score_dm", "size_score", "beta_pct",
        "return_12_1_pct", "eps_seasonal_surprise", "eps_seasonal_surprise_missing", "announcement_return",
        "announcement_return_missing"]
    extra = {c for cols in controls.EXTRA_CONTROLS.values() for c in cols}
    assert not extra & set(controls.PRIMARY_CONTROLS)
    assert set(controls.EXTRA_CONTROLS) == {"q_code", "prior_and_text"}


def test_up_down_split_recomputes_cohorts():
    df = _panel(3, n_cohorts=10, per=20, signal=0.3)
    df.loc[df.index[:5], "q"] = 0.0
    up, down = df[df["q"] > 0], df[df["q"] < 0]
    assert len(up) + len(down) == len(df) - 5                                               # Q = 0 is in neither half
    for half in (up, down):
        p = metrics.prepare(half, "q", "ret", ["ctrl"])
        sizes = p["rows"]["_c"].value_counts()
        assert sizes.min() >= 15 and sizes.sum() == len(half)
        ranks = p["rows"].groupby("_c")["_rq"].agg(["min", "max"])
        assert (ranks["min"] > 0).all() and (ranks["max"] < 1).all()                        # ranked inside the half


def _stored(chars, *, empty=False, filed="2026-11-04", q=0.2):
    pts = [] if empty else [{"falsifier": {"metric": "operating_margin"}}, {"falsifier": {"metric": "not_checkable"}}]
    return {"read": {"q": None if empty else q, "filings_read": [{"filed": filed, "period": "quarter ended 2026-09-30"}],
                     "bull": pts, "bear": [],              # the stored shape: a list a side
                     "monitors": {"bull_points": 0 if empty else 2, "bear_points": 0}},
            "measures": {"pack_chars": chars,
                         "gates": {"advocate.bull": {"total": 5, "kept": 3, "dropped": {"quote_not_found": 1, "advice_word": 1}}},
                         "support": {"points": {"yes": 2, "partly": 1, "no": 1, "total": 4}, "recheck": {"sent": 1, "dropped": 0}}}}


def test_gate_report_by_length_and_age():
    from second_opinion.evaluation import gate_report
    reads = ([_stored(50_000 + i, empty=True, filed="2026-10-20") for i in range(4)]       # short: all empty
             + [_stored(120_000 + i) for i in range(4)] + [_stored(170_000 + i, filed="2026-11-20") for i in range(4)])
    r = gate_report.report(reads)
    g = r["gates"]["advocate_gate_empty_both"]
    assert r["reads"] == 12 and g["unit"] == "read" and g["all"]["share"] == pytest.approx(4 / 12)
    assert g["by_length"]["low"]["share"] == 1.0 and g["by_length"]["mid"]["share"] == 0.0 and g["by_length"]["high"]["share"] == 0.0
    assert g["by_age"]["low"]["share"] == 1.0 and g["short_minus_long_points"] == 100.0
    assert "advocate_gate_empty_both" in r["flagged"] and "min_usable_dims" in r["flagged"]
    assert "quote_gate" not in r["flagged"] and r["gates"]["quote_gate"]["all"] == {"dropped": 12, "total": 60, "share": 0.2}
    assert r["gates"]["support_gate"]["all"]["share"] == 0.25 and r["gates"]["words_gate"]["all"]["dropped"] == 12
    assert r["gates"]["falsifier_gate"]["all"] == {"dropped": 8, "total": 16, "share": 0.5}
    assert r["lines"] and all("shortest third" in x for x in r["lines"]) and r["length_basis"] == "pack_chars"
    assert set(r["gates"]) == set(gate_report.GATES)
    assert gate_report.report([_stored(1), _stored(2)])["flagged"] == []                    # under three reads: no split


def test_prior_and_plain_x3_samples():
    from second_opinion import combine
    from second_opinion.evaluation import plain
    from second_opinion.models import DIMENSIONS as D
    acc = [f"0000{i:06d}-26-{i:06d}" for i in range(1, 901)]
    debate = sample.debate_sample(acc)
    assert sample.plain_x3_sample(acc) == debate[:150] and len(debate) == 300       # the prior runs on these 300 only
    run = lambda *s: {"dimensions": dict(zip(D, s))}                                   # noqa: E731
    out = plain.x3([run("+1", "0", "-1", "+2", "cannot_assess"), run("+1", "+1", "cannot_assess", "0", "cannot_assess"),
                    run("0", "+2", "cannot_assess", "+1", "-1")])
    # three scored: the median; two scored: their mean; one scored: excluded
    assert out["dims"] == {D[0]: 1.0, D[1]: 1.0, D[2]: None, D[3]: 1.0, D[4]: None} and out["usable_dims"] == 3
    assert out["q"] == pytest.approx(1.0)
    two = plain.x3([run("+1", "0", "0", "0", "0"), run("+2", "0", "0", "0", "0")])
    assert two["dims"][D[0]] == 1.5
    assert plain.x3([run("+1", "0", "0", "0", "0")])["q"] is None                      # one run scores nothing
    same = plain.x3([run("+1", "0", "-1", "+2", "0")] * 3)
    single = combine.q_and_a(combine.single_run(dict(zip(D, (1, 0, -1, 2, 0)))))[0]
    assert same["q"] == pytest.approx(single)                                          # the same scale as every other Q


# --- the as-of pack and the Test 1 runner, on the fake night -------------------------------------

Q3 = {"ticker": "NFP", "accession": "0000111111-26-000048", "form": "10-Q", "accepted": "2026-11-05T16:15:03.000Z"}


def _as_of_build(tmp_path, monkeypatch):
    from second_opinion import pack, paths
    from second_opinion.evaluation import test1
    from tests import so_fakes
    client, _http, kw = so_fakes.night(tmp_path)
    monkeypatch.setattr(paths, "SHARED_ROOT", kw.pop("root"))
    monkeypatch.setattr(paths, "EVAL_DIR", tmp_path / "eval")
    f = dict(Q3, ticker=so_fakes.TICKER)

    def build(ticker, as_of, mode, published=None):
        return pack.build_full(ticker, as_of, mode, client=client, **dict(kw, published=published or kw.get("published")))
    return f, build, test1


def test_as_of_pack_excludes_later_filings(tmp_path, monkeypatch):
    f, build, test1 = _as_of_build(tmp_path, monkeypatch)
    cut = test1.acceptance(f)
    b = build(f["ticker"], cut, "filings_only")
    seen = {x["accession"] for x in b.selection.visible}
    assert f["accession"] in seen and b.selection.tenq["accession"] == f["accession"]
    later = {"0000111111-26-000060", "0000111111-26-000055", "0000111111-26-000052", "0000111111-26-000050"}
    assert not seen & later                                                     # filed after the acceptance
    assert all(x["filed"] <= "2026-11-05" for x in b.selection.visible)
    assert b.insider is None and b.industry is None                             # never in a filings-only pack
    assert not [x for x in b.flags if x.get("filed", "") > "2026-11-05"]
    earlier = build(f["ticker"], cut.replace(hour=16, minute=15, second=2), "filings_only")   # one second before
    assert f["accession"] not in {x["accession"] for x in earlier.selection.visible}
    today = {"table_data": [{"Ticker": f["ticker"], "Company": "N", "Sector": "Utilities", "Composite": 71.0}],
             "stock_detail": {f["ticker"]: {"xchk": {"x": 1}}}, "kpis": {"revenue_source": {"left_out": {f["ticker"]: 1}}}}
    assert test1.as_of_published(today, f["ticker"]) == {"table_data": [{"Ticker": f["ticker"], "Company": "N", "Sector": "Utilities"}]}


def test_the_test1_runner_reads_each_filing_once(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from tests import so_read
    f, build, test1 = _as_of_build(tmp_path, monkeypatch)
    built = build(f["ticker"], test1.acceptance(f), "filings_only")
    client = so_read.fake(built, {f"plain_judge.{n}": so_read.plain_answer() for n in (2, 3)})
    now = lambda: datetime(2027, 1, 4, 3, 0, tzinfo=timezone.utc)                # noqa: E731
    assert test1.arms([f]) == {f["accession"]: {"debate": True, "x3": True}}
    done = test1.work([f], 30, client=client, build=build, now=now)
    assert done["read"] == 1 and done["failed"] == 0 and done["calls"] == 13 and done["model_mismatches"] == 0
    import json
    rec = json.loads(test1.read_path(f["ticker"], f["accession"]).read_text(encoding="utf-8"))
    assert rec["arm"] == "debate" and rec["state"] == "read" and rec["prompt_version"] == "v1" and rec["test"] == "test1"
    assert rec["debate"]["q"] == 0.0 and rec["plain"]["q"] == 0.0 and rec["plain_x3"]["q"] == 0.0 and rec["plain_x3"]["runs"] == 3
    assert rec["prior"] is not None and rec["pack_sha256"] and rec["accepted"] == f["accepted"]
    assert set(rec["judge_order"]) >= {"judge.1", "judge.2", "plain_judge", "plain_judge.2", "plain_judge.3", "prior"}
    calls = len(client.calls)
    again = test1.work([f], 30, client=client, build=build, now=now)
    assert again["read"] == 0 and len(client.calls) == calls                     # never read twice
    assert test1.work([f], 30, client=client, build=build, now=now, out_of_time=lambda: True)["stopped"] is None
    other = dict(f, accession="0000111111-26-000030", accepted="2026-08-06T16:15:03.000Z")
    stopped = test1.work([other], 30, client=client, build=build, now=now, out_of_time=lambda: True)
    assert stopped["stopped"] == "time_budget" and len(client.calls) == calls


def test_track_log_written_nightly():
    # The tracked daily log is the 02:00 run's (publish.write); its own tests hold its shape and that a
    # second run the same day overwrites it. Here: the evaluation reads its hashes from the place it writes.
    import inspect
    from second_opinion import publish
    assert "LOG_DIR" in inspect.getsource(publish) and "eval/reads" in inspect.getsource(publish)


def test_the_night_runs_test1_last_and_only_when_switched_on(tmp_path, monkeypatch):
    import inspect
    from second_opinion import nightly, settings
    from second_opinion.evaluation import test1
    assert settings.TEST1_FILINGS_PER_NIGHT in (0, 30)                            # a pace change is the owner's to agree (4.5)
    src = inspect.getsource(nightly._night)
    at = src.index("settings.TEST1_FILINGS_PER_NIGHT > 0")
    assert src.index("atomic.write_json_atomic(paths.LATEST, latest)") < at      # the page's file is written first
    assert 'not hard and stopped in (None, "call_cap")' in src[at:at + 120]   # the top-25 cap does not stop it; SEC or the clock does
    f, build, _ = _as_of_build(tmp_path, monkeypatch)
    logged = []
    none = test1.stage(client=None, sec_client=None, now=None, out_of_time=lambda: False, log=logged.append)
    assert none["stopped"] == "no_sample" and "no registered sample" in logged[0]
    import json
    test1.sample_path().parent.mkdir(parents=True)
    test1.sample_path().write_text(json.dumps({"filings": [f]}), encoding="utf-8")
    assert test1.load_sample() == [f]
    monkeypatch.setattr(settings, "TEST1_FILINGS_PER_NIGHT", 0)
    off = test1.stage(client=None, sec_client=None, now=None, out_of_time=lambda: False, build=build)
    assert off["read"] == 0 and off["calls"] == 0                                 # a limit of 0 reads nothing


def test_registry_matches_code(tmp_path):
    from second_opinion import settings
    from second_opinion.evaluation import q_code, registry
    code = registry.from_code()
    assert code["variants_count"] == len(code["test1"]["variants"]) == 14
    assert code["prompt_version"] == "v1" and set(code["pinned_models"]) == set(settings.MODEL_ALIASES)
    assert code["test1"]["baseline"]["components"] == q_code.COMPONENTS and code["effort"] == settings.EFFORT
    assert code["judge_design"] == settings.JUDGE_DESIGN and code["rubric_weights"] == settings.WEIGHTS
    assert code["falsifier_metrics"] == list(settings.FALSIFIER_METRICS) and code["ordering"]["scheme"] == "judge_order_v1"
    assert "rubric_head.txt" in code["prompt_sha256"] and "judge.json" in code["schema_sha256"]
    # a written registry reads back equal to the code; any drift is named
    observed = {"registered_at": "2027-01-04", "models_observed": dict(settings.PINNED_MODELS),
                "cli_version_line": "2.1.326 (Claude Code)", "fallback_model_in_user_settings": False,
                "knowledge_boundary": {"opus": {"published_cutoff": "2026-01", "behavioural_boundary": "2026-02",
                                                "test1_window_start": "2026-07-01"}}}
    path = registry.write(observed, path=tmp_path / "r.yaml")
    assert registry.differences(registry.load(path)) == []
    drifted = registry.load(path)
    drifted["rubric_weights"]["business_quality"] = 0.3
    drifted["prompt_sha256"]["judge_user.txt"] = "0" * 64
    del drifted["cli_version_line"]
    assert registry.differences(drifted) == ["prompt_sha256", "rubric_weights", "missing: cli_version_line"]
    moved = registry.write(observed, window_start="2026-08-01", path=tmp_path / "m.yaml")
    assert registry.differences(registry.load(moved)) == [] and "2026-08-01.." in registry.load(moved)["test1"]["filings"]
    # the committed registry, once it exists, is held to the code; no Test 1 read may run without it
    committed = registry.load()
    if committed is None:
        assert settings.TEST1_FILINGS_PER_NIGHT == 0, "Test 1 is switched on with no committed registry"
    else:
        assert registry.differences(committed) == []
