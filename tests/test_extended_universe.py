"""The extended universe and the universe test that reads it (2026-12-03).

`research/experiments/registry.yaml`, ``universe_tests: only-size-extended`` - the survivorship
test of Size's 2012-2019 lead (`plan/research-engine.md` item 4(d);
`research/2026-10-20-free-survivorship-sources.md` section 8). Pinned here:

* **admission is by the registered list and by nothing else** - a departed member is built only in
  a month the list names, a symbol that collides with today's universe or with a price series the
  build already has is refused, and a stray row never becomes a member by being present;
* **an ordinary build is untouched** - no list, no change; and an extended build writes its own
  metrics directory, scores and census, never the files every ledger row reads;
* **the reading is the registered one and one-sided** - at or above +0.020 falsifies, below +0.014
  is recorded as consistent and never as a confirmation, and nothing else is a result;
* **a universe test is not an experiment** - it is not in the multiple-testing denominator;
* the row says whether the two builds differ by added rows alone, and whether the lead on the
  current months reproduces the ledger's own row.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import backtest_v2 as v2  # noqa: E402
import pit_record as pr  # noqa: E402
import v2_experiments as X  # noqa: E402

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
MONTH = "2024-06-28"
REAL_EXTENDED_DIR = v2.EXTENDED_METRICS_DIR      # before the fixture below points it at a temp folder


@pytest.fixture(autouse=True)
def _no_writes_to_the_real_caches(monkeypatch, tmp_path):
    monkeypatch.setattr(v2, "METRICS_DIR", tmp_path / "v2_metrics")
    monkeypatch.setattr(v2, "EXTENDED_METRICS_DIR", tmp_path / "v2_metrics_extended")


def _series(ticker, start="2023-01-02", end="2025-12-31"):
    days = pd.bdate_range(start, end)
    px = np.linspace(20, 30, len(days))
    return pd.DataFrame({"ticker": ticker, "date": days, "close": px, "adj_close": px * 0.97, "volume": 2e6})


def _fact(ticker, concept="NetIncomeLoss", val=50.0):
    return {"ticker": ticker, "concept": concept, "start": pd.Timestamp("2023-01-01"),
            "end": pd.Timestamp("2023-12-31"), "filed": pd.Timestamp("2024-02-10"),
            "form": "10-K", "fp": "FY", "val": val}


def _extended(symbol="GONE", months=(MONTH,), sector="Energy"):
    return {"symbols": {symbol: {"cik": 1, "via_symbol": symbol, "months": {
                m: {"sector": sector, "_gics_sector": sector, "_gics_sub": None, "longName": "Gone Corp"}
                for m in months}}},
            "daily": _series(symbol),
            "splits": pd.DataFrame(columns=["ticker", "date", "ratio"]),
            "facts": pd.DataFrame([_fact(symbol)])}


def _inputs(extended=None, tickers=("AAA",)):
    daily = pd.concat([_series(t) for t in tickers], ignore_index=True)
    idx_days = pd.bdate_range("2019-01-02", "2025-12-31")
    index = pd.concat([pd.DataFrame({"ticker": s, "date": idx_days,
                                     "close": np.linspace(1000, 2000, len(idx_days)) if s != "^IRX" else 5.0})
                       for s in ("^SP500TR", "^GSPC", "^IRX")])
    facts = pd.DataFrame([_fact(t, val=100.0) for t in tickers])
    base = {t: {"Ticker": t, "sector": "Industrials"} for t in tickers}
    return v2.Inputs(daily, index, pd.DataFrame(columns=["ticker", "date", "ratio"]), facts, base,
                     extended=extended)


# --------------------------------------------------------------------------- admission
def test_a_departed_member_is_built_only_in_a_month_the_list_names():
    inp = _inputs(_extended(months=(MONTH,)))
    rec, why = v2.record_at("GONE", inp, pd.Timestamp(MONTH))
    assert why is None and rec["Ticker"] == "GONE" and rec["netIncome"] == 50.0
    assert rec["sector"] == "Energy" and rec["industry"] == ""
    # the month before has the same prices and the same filings - and is not on the list
    assert v2.record_at("GONE", inp, pd.Timestamp("2024-05-31")) == (None, "no_current_record")


def test_the_static_record_of_an_admitted_member_has_exactly_the_static_fields():
    inp = _inputs(_extended())
    base = inp.extended_base("GONE", MONTH)
    assert set(base) == set(pr.FIELD_CLASSES["static"])
    assert inp.extended_base("GONE", "2024-05-31") is None and inp.extended_base("AAA", MONTH) is None


def test_without_a_list_nothing_changes():
    plain, ext = _inputs(), _inputs(_extended())
    assert plain.admitted == {} and plain.extended_base("GONE", MONTH) is None
    assert v2.record_at("GONE", plain, pd.Timestamp(MONTH)) == (None, "no_current_record")
    a, _ = v2.record_at("AAA", plain, pd.Timestamp(MONTH))
    b, _ = v2.record_at("AAA", ext, pd.Timestamp(MONTH))
    assert a.keys() == b.keys()
    for k in a:                                   # a current member's record is the same either way
        x, y = a[k], b[k]
        assert (x == y) or (isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y)) \
            or str(x) == str(y), k


def test_a_symbol_of_todays_universe_is_refused():
    with pytest.raises(ValueError, match="tickers of today's universe"):
        _inputs(_extended(symbol="AAA"))


def test_a_symbol_that_already_has_a_price_series_is_refused():
    """The symbol-reuse case: today's holder of the symbol is another company, and its series would
    be read as the departed member's (or the other way round)."""
    ext = _extended(symbol="REUSED")
    inp_daily = pd.concat([_series("AAA"), _series("REUSED")], ignore_index=True)
    with pytest.raises(ValueError, match="already have a price series"):
        v2._with_extended(inp_daily, pd.DataFrame(columns=["ticker", "date", "ratio"]),
                          pd.DataFrame([_fact("AAA")]), {"AAA": {}}, ext)


@pytest.mark.parametrize("frame", ["daily", "splits", "facts"])
def test_a_row_for_a_symbol_the_list_does_not_name_is_refused(frame):
    """A series must never become a member by being present (the INFO lesson)."""
    ext = _extended()
    stray = {"daily": _series("STRAY"),
             "splits": pd.DataFrame([{"ticker": "STRAY", "date": pd.Timestamp("2020-01-02"), "ratio": 2.0}]),
             "facts": pd.DataFrame([_fact("STRAY")])}[frame]
    ext[frame] = pd.concat([ext[frame], stray], ignore_index=True)
    with pytest.raises(ValueError, match="does not name"):
        _inputs(ext)


def test_the_census_names_the_members_built_from_the_list(monkeypatch):
    inp = _inputs(_extended(months=(MONTH,)))

    class Snap:
        tickers = ("AAA", "GONE", "LOST")
        n_members = 3
        staleness_days = 0
    monkeypatch.setattr(v2.uh, "members_on", lambda as_of, allow_network=False: Snap)
    out, census = v2.build_month(MONTH, inp, v2.v2_config(CFG), None, v2.EXTENDED_METRICS_DIR)
    assert census["extended"] == ["GONE"] and census["extended_listed"] == 1
    assert census["not_scoreable"] == {"no_current_record": ["LOST"]}
    assert census["built"] + sum(len(v) for v in census["not_scoreable"].values()) == census["members"]
    assert (v2.EXTENDED_METRICS_DIR / f"{MONTH}.parquet").is_file()
    assert not (v2.METRICS_DIR / f"{MONTH}.parquet").exists(), "an extended month went to the ordinary cache"
    plain_out, plain = v2.build_month(MONTH, _inputs(), v2.v2_config(CFG))
    assert "extended" not in plain and plain["not_scoreable"] == {"no_current_record": ["GONE", "LOST"]}


def test_the_extended_build_has_its_own_outputs_and_refuses_an_ordinary_tag(monkeypatch, capsys):
    assert v2.EXTENDED_METRICS_DIR.name == "v2_metrics_extended"
    assert v2.EXTENDED_TAG not in ("", "_presample", "_lookahead")
    for tag in ("_presample", "_lookahead"):
        monkeypatch.setattr(sys, "argv", ["backtest_v2.py", "--extended", "--tag", tag])
        with pytest.raises(SystemExit, match="its own --tag"):
            v2.main()
    monkeypatch.setattr(sys, "argv", ["backtest_v2.py", "--extended", "--diagnostic-filings-as-of", "2026-10-25"])
    with pytest.raises(SystemExit, match="point-in-time"):
        v2.main()


def test_all_four_inputs_or_none(tmp_path):
    with pytest.raises(SystemExit, match="not built"):
        v2.load_extended(tmp_path)
    assert set(v2.EXTENDED_INPUTS) == {"daily", "splits", "facts", "static"}


def test_the_rebuild_tool_knows_the_extended_era_and_never_builds_it_by_default():
    import rebuild_months as R
    assert R.era_args("extended") == ["--start", "2012-01-31", "--end", "2019-12-31",
                                      "--extended", "--tag", v2.EXTENDED_TAG]
    assert R.ERAS["extended"][3] == v2.EXTENDED_TAG
    src = (ROOT / "scripts" / "rebuild_months.py").read_text(encoding="utf-8")
    assert 'default: presample main' in src


# --------------------------------------------------------------------------- the registration
def _entry():
    tests = X.load_universe_tests()
    assert [e["id"] for e in tests] == ["only-size-extended"]
    return tests[0]


def test_the_registration_fixes_the_reading_and_the_rule():
    e = _entry()
    assert e["kind"] == "universe_test" and e["experiment"] == "only-size"
    assert [str(d) for d in e["window"]] == ["2012-01-31", "2019-12-31"] == list(X.PRESAMPLE)
    r = e["reading"]
    assert (r["falsified_at_or_above"], r["not_confirming_below"]) == (0.020, 0.014)
    assert "ONE-SIDED" in r["words"] and "never as a confirmation" in " ".join(r["words"].split())
    for k in ("hypothesis", "source", "prediction", "statistic", "limits", "reading_on_file"):
        assert e.get(k), k
    ext = e["extended_universe"]
    assert ext["metrics"] == "cache/v2_metrics_extended"
    assert Path(ext["metrics"]) == REAL_EXTENDED_DIR.relative_to(v2.ROOT)
    assert ext["built_by"].split()[:3] == ["python", "backtest_v2.py", "--extended"]
    for name in ("PCS", "SAIC", "CMCSK"):
        assert name in ext["admits"]


def test_a_universe_test_is_not_an_experiment_and_does_not_raise_the_bar():
    ids = {e["id"] for e in X.load_registry()}
    assert "only-size-extended" not in ids and "only-size" in ids
    assert "only-size-extended" not in {e["id"] for e in X.load_controls()}
    assert all("transform" not in e for e in X.load_universe_tests())


def test_the_registration_is_older_than_the_code_that_builds_an_extended_month():
    """Rule 1: the reading was fixed before the thing it reads could exist."""
    def first(*args):
        out = subprocess.run(["git", "log", "--format=%ct", *args], capture_output=True, text=True, cwd=ROOT)
        return min((int(x) for x in out.stdout.split()), default=None) if out.returncode == 0 else None
    registered = X.registered_at("only-size-extended")
    built = first("-S", "EXTENDED_METRICS_DIR", "--", "backtest_v2.py")
    if registered is None or built is None:
        pytest.skip("MISSING DATA: git history for the registration or the build code is not available here")
    assert registered < built


# --------------------------------------------------------------------------- the reading
def _row(lead_extended, lead_current=0.030, change=None):
    return {"id": "only-size-extended", "months": 96,
            "summary": {"lead_current": {"mean": lead_current, "t": 2.1},
                        "lead_extended": {"mean": lead_extended, "t": 1.5},
                        "change": change or {"mean": round(lead_extended - lead_current, 5), "t": -1.0,
                                             "ci95": [-0.02, 0.01]},
                        "n_common_current": 320, "n_common_extended": 380}}


@pytest.mark.parametrize("lead, outcome", [
    (0.030, "falsified"), (0.020, "falsified"),               # "at +0.020 or more"
    (0.0199, "neither"), (0.014, "neither"),                  # "below +0.014" does not include it
    (0.0139, "consistent, not confirming"), (-0.01, "consistent, not confirming")])
def test_the_reading_is_the_registered_one_at_its_exact_thresholds(lead, outcome):
    v = X.universe_verdict(_entry(), _row(lead))
    assert v["ran"] and v["outcome"] == outcome


def test_no_outcome_is_ever_worded_as_a_confirmation():
    e = _entry()
    for lead in (0.03, 0.017, 0.0, -0.02):
        words = X.universe_verdict(e, _row(lead))["words"].lower()
        assert "confirmed" not in words
        assert ("not confirming" in words) == (lead < 0.014)
    assert X.universe_verdict(e, {"summary": {}}) == {"ran": False, "words": "not run"}


def test_the_row_is_checked_against_the_ledgers_own_only_size_row():
    e = _entry()
    ledger = {"only-size": {"summary": {"presample": {"ic_vs_baseline": {"mean": 0.03043}}}}}
    assert X.universe_verdict(e, _row(0.02, lead_current=0.03043), ledger)["reproduces_ledger"] is True
    assert X.universe_verdict(e, _row(0.02, lead_current=0.0290), ledger)["reproduces_ledger"] is False


def test_the_report_states_the_prediction_the_reading_and_both_validity_checks(monkeypatch):
    e = _entry()
    row = _row(0.021, lead_current=0.03043)
    row["universe_data"] = {"metrics": "cache/v2_metrics_extended", "month_file_count": 96,
                            "month_files": "abc", "built_by": "x", "base_run": "r1", "inputs": {"daily": "d1"}}
    row["only_rows_were_added"] = {"months": 96, "current_rows": 100, "extended_rows": 120, "added_rows": 20,
                                   "current_rows_missing_from_extended": 0, "common_rows_differing": 0,
                                   "columns_differing": {}}
    latest = {"only-size-extended": row,
              "only-size": {"summary": {"presample": {"ic_vs_baseline": {"mean": 0.03043}}}}}
    text = "\n".join(X._universe_lines(latest))
    assert "Predicted, before the build:" in text and "How it is read, fixed before the build:" in text
    assert "What it cannot see:" in text and "falsified" in text
    assert "reproduces the ledger's own `only-size` row" in text
    assert "by the added members and by nothing else" in text
    row["only_rows_were_added"]["common_rows_differing"] = 7
    row["only_rows_were_added"]["columns_differing"] = {"roic": 7}
    row["summary"]["lead_current"]["mean"] = 0.02
    text = "\n".join(X._universe_lines(latest))
    assert "7 shared rows differ" in text and "does NOT reproduce" in text
    assert "not run" in "\n".join(X._universe_lines({}))


def test_only_added_rows_is_measured_not_assumed():
    cur = {"m1": (pd.DataFrame({"Ticker": ["A", "B"], "roic": [1.0, np.nan], "_stmt_age_days": [5, 6]}), {})}
    ext = {"m1": (pd.DataFrame({"Ticker": ["A", "B", "GONE"], "roic": [1.0, np.nan, 3.0],
                                "_stmt_age_days": [9, 9, 9]}), {})}
    o = X.only_rows_were_added(cur, ext)
    assert (o["added_rows"], o["common_rows_differing"], o["current_rows_missing_from_extended"]) == (1, 0, 0)
    ext["m1"][0].loc[0, "roic"] = 2.0
    o = X.only_rows_were_added(cur, ext)
    assert o["common_rows_differing"] == 1 and o["columns_differing"] == {"roic": 1}
    o = X.only_rows_were_added(cur, {"m1": (ext["m1"][0].iloc[1:], {})})
    assert o["current_rows_missing_from_extended"] == 1


# --------------------------------------------------------------------------- the rerun tool
def test_an_unbuilt_extended_universe_is_reported_never_run(monkeypatch):
    import rerun_experiments as R

    class Engine:
        @staticmethod
        def load_universe_tests():
            return [{"id": "u1"}]

        @staticmethod
        def universe_data(e):
            return {"metrics": "cache/none", "built_by": "build it", "month_file_count": 0}
    todo, blocked = R.stale_universe(Engine, {}, {k: 1 for k in R.PROVENANCE_KEYS})
    assert todo == [] and blocked and "not built - run: build it" in blocked[0]
    assert R.stale_universe(object(), {}, {}) == ([], []), "an engine without universe tests has none"


def test_a_rebuilt_extended_month_or_input_stales_the_row():
    import rerun_experiments as R
    cur = {k: 1 for k in R.PROVENANCE_KEYS}
    data = {"metrics": "m", "month_file_count": 96, "month_files": "h1", "inputs": {"daily": "d1"}}

    class Engine:
        now = dict(data)

        @classmethod
        def load_universe_tests(cls):
            return [{"id": "u1"}]

        @classmethod
        def universe_data(cls, e):
            return cls.now
    level = {"u1": {**cur, "universe_data": dict(data)}}
    assert R.stale_universe(Engine, level, cur) == ([], [])
    assert R.stale_universe(Engine, {}, cur)[0] == ["u1"]
    assert R.stale_universe(Engine, {"u1": {**cur, "code_hash": 2, "universe_data": dict(data)}}, cur)[0] == ["u1"]
    Engine.now = {**data, "month_files": "h2"}
    assert R.stale_universe(Engine, level, cur)[0] == ["u1"]
    Engine.now = {**data, "inputs": {"daily": "d2"}}
    assert R.stale_universe(Engine, level, cur)[0] == ["u1"]


# --------------------------------------------------------------------------- the inputs, as built
def _builder():
    p = ROOT / "research" / "measurements" / "2026-12-03-extended-inputs.py"
    spec = importlib.util.spec_from_file_location("extended_inputs_2026_12_03", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_builders_table_is_the_registered_table():
    B = _builder()
    admits = " ".join(_entry()["extended_universe"]["sector"].split())
    for gics, label in B.SECTOR_LABEL.items():
        assert gics in admits and label in admits, (gics, label)
    assert set(B.REFUSED_BY_NAME) == {"PCS", "SAIC", "CMCSK"}
    assert (B.CLOSE_WITHIN_DAYS, B.MIN_ROWS_13_MONTHS) == (7, 240)
    assert B.WINDOW == X.PRESAMPLE


def test_the_inputs_on_disk_obey_the_registered_rule():
    """Clauses (1), (2), (3) and (5), checked on the files the build reads - skipped loudly where
    they are absent (all are gitignored)."""
    B = _builder()
    need = [v2.ROOT / p for p in v2.EXTENDED_INPUTS.values()] + [B.CENSUS, v2.ROOT / "cache" / "v2_daily.parquet"]
    if not all(p.is_file() for p in need):
        pytest.skip("MISSING DATA: the extended inputs or the census they were admitted against are not "
                    f"on this machine - run: {v2.EXTENDED_BUILT_BY}")
    ext = v2.load_extended()
    symbols = ext["symbols"]
    accepted = B.accepted_symbols()
    assert set(symbols) <= set(accepted) - set(B.REFUSED_BY_NAME)
    for name in ("daily", "splits", "facts"):
        assert set(ext[name]["ticker"]) <= set(symbols), name
    assert set(ext["daily"]["ticker"]) == set(symbols), "every admitted symbol has its series"
    v2_daily = set(pd.read_parquet(v2.ROOT / "cache" / "v2_daily.parquet", columns=["ticker"])["ticker"])
    assert not set(symbols) & v2_daily
    listed = {(t, m) for t, a in symbols.items() for m in a["months"]}
    census = {r["month"]: set(r["not_scoreable"].get("no_current_record", [])) for r in B.census_months()}
    stray = sorted((t, m) for t, m in listed if t not in census.get(m, ()))
    assert not stray, f"{len(stray)} admitted member-months the current census does not list as no_current_record"
    assert all(B.WINDOW[0] <= m <= B.WINDOW[1] for _, m in listed)
    labels = {v["sector"] for a in symbols.values() for v in a["months"].values()}
    assert labels <= set(B.SECTOR_LABEL.values())
    summary = json.loads(B.SUMMARY.read_text(encoding="utf-8"))
    assert summary["admitted_member_months"] == len(listed) and summary["admitted_symbols"] == len(symbols)


def test_the_predicted_ranges_are_the_numbers_in_the_registered_sentence():
    """`prediction_range` was added after the run so the report can say whether the prediction held.
    It may only repeat the sentence committed before any extended input existed."""
    e = _entry()
    prose = " ".join(e["prediction"].split())
    lo, hi = e["prediction_range"]["lead_extended"]
    assert f"L_extended lands between {lo:+.3f} and {hi:+.3f}" in prose
    lo, hi = e["prediction_range"]["change"]
    assert f"D-bar is negative, between {lo:+.3f} and {hi:+.3f}" in prose


def _ch(mean):
    return {"mean": mean, "t": -1.0, "ci95": [-0.04, -0.01]}


def test_a_missed_prediction_is_said_in_words_and_changes_no_reading():
    e = _entry()
    inside = X.universe_verdict(e, _row(0.018, change=_ch(-0.010)))
    assert inside["prediction_held"] is True and inside["outcome"] == "neither"
    missed = X.universe_verdict(e, _row(0.003, change=_ch(-0.027)))
    assert missed["prediction_held"] is False
    assert missed["outcome"] == "consistent, not confirming"
    assert missed["prediction"]["lead_extended"]["held"] is False
    half = X.universe_verdict(e, _row(0.018, change=_ch(-0.027)))
    assert half["prediction_held"] is False and half["prediction"]["lead_extended"]["held"] is True
    no_band = {k: v for k, v in e.items() if k != "prediction_range"}
    assert "prediction_held" not in X.universe_verdict(no_band, _row(0.003, change=_ch(-0.027)))
    wrong = " ".join(X._universe_lines({"only-size-extended": _row(0.003, change=_ch(-0.027))}))
    assert "**The prediction was wrong:**" in wrong and "+0.014 to +0.024 was predicted" in wrong
    assert "unchanged by it" in wrong
    right = " ".join(X._universe_lines({"only-size-extended": _row(0.018, change=_ch(-0.010))}))
    assert "The prediction held:" in right and "was wrong" not in right
