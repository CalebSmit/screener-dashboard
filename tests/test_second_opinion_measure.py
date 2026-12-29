"""The milestone-4 measures, the plain-text cards and the ``read`` command, on fakes."""

import json

import pytest

from second_opinion import __main__ as cli
from second_opinion import cards, llm, measure, pack, paths, settings, stages
from second_opinion.models import DIMENSIONS
from tests import so_read
from tests.so_fakes import TICKER

BQ, FS, RR, FM, CA = DIMENSIONS
ONE = {BQ: ("+1", "A1"), FS: ("+1", "A1"), RR: ("-1", "A1"), FM: ("+1", "A1"), CA: ("0", "A1")}
TWO = {BQ: ("0", "A1"), FS: ("+1", "A1"), RR: ("-1", "A1"), FM: ("+1", "A1"), CA: ("cannot_assess", "none")}


@pytest.fixture()
def b(tmp_path, monkeypatch):
    return so_read.build(tmp_path, monkeypatch)


def extras(first=None, sonnet=None):
    over = {f"judge.b{n}": so_read.judge_answer(first) for n in (1, 2)}
    over.update({f"judge_sonnet.{n}": so_read.judge_answer(sonnet) for n in (1, 2, 3, 4)})
    return over


def full(b, over=None):
    return stages.full_read(b, so_read.fake(b, over), concurrency=1, bias_check=True, steadiness=True)


def test_measures_of_steady_reads(b):
    s = measure.summarise({"AAA": full(b, extras()), "BBB": full(b, extras())})
    assert s["names_asked"] == 2 and s["names_read"] == 2 and s["states"] == {"read": 2}
    assert s["quote_match"]["advocate"] == {"items": 12, "kept": 12, "quote_checked": 12, "strict": 12, "strict_rate": 1.0,
                                            "loose_only": 0, "not_found": 0, "other_refusals": 0, "dropped_by_reason": {}}
    assert s["quote_match"]["lens"]["strict_rate"] == 1.0 and s["quote_match"]["lens"]["items"] == 12
    assert s["support"]["points"]["yes_rate"] == 1.0 and s["support"]["findings"]["checked"] == 12
    assert s["case_order"]["swap"] == {"pairs": 10, "differ": 0, "rate": 0.0}
    assert s["case_order"]["same_order"] == {"pairs": 30, "differ": 0, "rate": 0.0}
    assert s["case_order"]["better_supported_case"]["judge"]["share_A"] == 1.0
    assert s["case_order"]["better_supported_case"]["judge"]["runs"] == 8
    assert s["case_order"]["better_supported_case"]["four_runs"]["runs"] == 8
    assert s["third_run"] == {"reads": 2, "ran": 0, "changed_places": 0, "names": [], "rate": 0.0,
                              "same_order_repeats_as_third": {"repeats": 0, "would_change_places": 0}}
    pe = s["position_effect"]["judge"]
    assert pe["runs"] == 8 and pe["scores"] == 40 and pe["first_minus_last"] == 0.0 and pe["above_alert"] is False
    d = s["judge_design"]
    assert d["two_plus_adaptive_third"]["share_settled"] == 1.0 and d["four_runs"]["split"] == 0
    assert d["chosen"] == "two_plus_adaptive_third" and "tie" in d["why"]
    assert s["falsifiers"] == {"points": 12, "checkable": 0, "not_checkable": 12, "removed": 0,
                               "not_checkable_share": 1.0, "reasons": {"stated_not_checkable": 12}}
    assert s["names"]["AAA"]["calls"] == 17 and s["totals"]["calls"] == 34
    assert s["names"]["AAA"]["calls_by_stage"] == {"prior": 1, "lens": 3, "advocate": 2, "support": 2, "judge": 4,
                                                   "judge_sonnet": 4, "plain_judge": 1}
    assert s["q_against_prior"]["AAA"] == {"q": 0.0, "q_prior": 0.0, "q_plain": 0.0, "places": 0}
    assert s["models_observed"]["judge"] == {"fake-opus": 8} and s["models_observed"]["judge_sonnet"] == {"fake-sonnet": 8}
    json.dumps(s)


def test_measures_see_a_swap_difference_a_third_run_and_the_design_rule(b):
    over = dict(extras(first=ONE, sonnet=ONE), **{"judge.1": so_read.judge_answer(ONE), "judge.2": so_read.judge_answer(TWO),
                                                  "judge.3": so_read.judge_answer(ONE)})
    r = full(b, over)
    s = measure.summarise({"MU": r})
    assert s["case_order"]["swap"] == {"pairs": 4, "differ": 1, "rate": 0.25}         # capital allocation scored once
    assert s["case_order"]["swap_stated"] == {"pairs": 4, "differ": 1, "rate": 0.25}
    assert s["case_order"]["same_order"]["differ"] == 0 and s["case_order"]["same_order"]["pairs"] == 15
    t = s["third_run"]
    assert t["ran"] == 1 and t["rate"] == 1.0 and t["names"][0]["dims"] == [BQ]
    assert t["names"][0] == {"ticker": "MU", "dims": [BQ], "places_before": 1, "places_after": r["entry"]["places"]}
    assert t["changed_places"] == int(r["entry"]["places"] != 1)
    assert t["same_order_repeats_as_third"]["repeats"] == 2
    d = s["judge_design"]
    assert d["two_plus_adaptive_third"]["split"] == 1 and d["two_plus_adaptive_third"]["settled_by_third"] == 1
    assert d["four_runs"]["split"] == 0 and d["four_runs"]["agreed"] == 5
    # fewer splits, and (on a fake, where nothing costs anything) no dearer: the rule picks four runs
    assert d["chosen"] == "four_runs"
    costly = json.loads(json.dumps(r))
    for st in costly["stage_log"]:
        if st["label"].startswith("judge_sonnet."):
            st["cost_usd_by_model"] = {"m-sonnet": 0.30}
        elif st["label"] in ("judge.1", "judge.2", "judge.3"):
            st["cost_usd_by_model"] = {"m-opus": 0.20}
    d = measure.summarise({"MU": costly})["judge_design"]
    assert d["four_runs"]["cost_usd_per_read"] == 1.2 and d["two_plus_adaptive_third"]["cost_usd_per_read"] == 0.6
    assert d["chosen"] == "two_plus_adaptive_third" and "cost more" in d["why"]
    for st in costly["stage_log"]:
        if st["label"].startswith("judge_sonnet."):
            st["cost_usd_by_model"] = {"m-sonnet": 0.10}
    d = measure.summarise({"MU": costly})["judge_design"]
    assert d["chosen"] == "four_runs" and "fewer split" in d["why"]


def test_position_effect_is_centred_on_each_name_and_dimension():
    order = lambda dims, anchors="up": {"dims": list(dims), "anchors": anchors}
    rot = lambda k: DIMENSIONS[k:] + DIMENSIONS[:k]
    run = lambda k, bump: {"order": order(rot(k), "up" if k % 2 else "down"),
                           "stated": {d: str({BQ: 2, FS: -2, RR: 0, FM: 1, CA: -1}[d] + (bump if rot(k)[0] == d else 0))
                                      for d in DIMENSIONS}}
    flat = measure.position_effect([("X", run(k, 0)) for k in range(5)])
    assert flat["first_minus_last"] == 0.0 and flat["above_alert"] is False       # levels differ by dimension, not by place
    lifted = measure.position_effect([("X", run(k, 1)) for k in range(5)])        # one point more wherever shown first
    assert lifted["first_minus_last"] > 0.3 and lifted["above_alert"] is True
    assert lifted["mean_centred_score_by_position"]["1"] == 0.8 and lifted["n_by_position"]["1"] == 5
    assert measure.position_effect([])["first_minus_last"] is None


def test_a_failed_name_is_counted_and_not_measured(b):
    bad = llm.CallResult(ok=False, structured=None, failure="timeout", model_observed=None)
    failed = stages.full_read(b, so_read.fake(b, {"lens.business_quality": bad, ("lens.business_quality", 2): bad}), concurrency=1)
    s = measure.summarise({"AAA": full(b, extras()), "BAD": failed})
    assert s["names_read"] == 1 and s["states"] == {"read": 1, "failed": 1}
    assert s["names"]["BAD"]["state"] == "failed" and s["names"]["BAD"]["reason"] == "lens: timeout"
    assert s["names"]["BAD"]["calls"] == 3 and s["wording"]["retries_after_failure"] == {"timeout": 2}
    assert "Not read: failed (lens: timeout)" in cards.render(failed["entry"])


def test_the_card_shows_the_read_in_plain_text(b):
    over = {"judge.1": so_read.judge_answer(ONE), "judge.2": so_read.judge_answer(TWO), "judge.3": so_read.judge_answer(ONE)}
    entry = stages.full_read(b, so_read.fake(b, over), concurrency=1)["entry"]
    text = cards.render(entry)
    assert text.startswith(f"{TICKER}  {b.company}  (Utilities)")
    assert "Business quality     +1 / 0 / +1    settled by a third read -> +1.0" in text
    assert "Use of cash          0 / n/a / 0    contested" in text
    assert "For (3 point(s) survived; top 3):" in text and "Against (3 point(s) survived; top 3):" in text
    assert entry["bull"][0]["quote"] in text and "https://www.sec.gov/Archives/" in text
    assert "cannot be tested from reported figures: stated_not_checkable" in text
    assert "hard flag in filings" in text and "Non-reliance on earlier financial statements" in text
    assert "Logged, never shown: name-only prior Q +0.000" in text
    assert f'Q {entry["q"]:+.3f}' in text and f'places {entry["places"]:+d}' in text


def test_read_command_writes_each_read_resumes_and_measures(b, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(paths, "MEASUREMENTS_DIR", tmp_path / "measurements")
    made = []

    class Client(llm.FakeClient):
        version_line, usage_marker = "9.9.9 (fake)", tmp_path / "marker"

        def __init__(self, run_dir=None, log=None):
            super().__init__(so_read.responses(b, extras()))
            made.append(self)

        def close(self):
            pass

    monkeypatch.setattr(llm, "ClaudeCodeClient", Client)
    monkeypatch.setattr(pack, "build_full", lambda t, as_of, mode: b)
    argv = ["read", "--tickers", TICKER, "--bias-check", "--steadiness", "--as-of", "2026-12-29", "--run-id", "read-test"]
    assert cli.main(argv) == 0
    stored = json.loads((tmp_path / "runs" / "read-test" / "reads" / f"{TICKER}.json").read_text(encoding="utf-8"))
    assert stored["entry"]["state"] == "read" and len(stored["pack_sha256"]) == 64 and len(made[0].calls) == 17
    m = json.loads((tmp_path / "measurements" / "steadiness-2026-12-29.json").read_text(encoding="utf-8"))
    assert m["names_read"] == 1 and m["run"] == "read-test" and m["prompt_version"] == settings.PROMPT_VERSION
    assert m["judge_design"]["chosen"] == "two_plus_adaptive_third" and m["bias_check"] and m["steadiness"]
    assert cli.main(argv) == 0 and made[1].calls == []                       # already read: no call the second time
    assert "already read in read-test" in capsys.readouterr().out
    assert cli.main(["status", "--cards", "--run-id", "read-test"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Reads of read-test (1 name(s)); nothing here is published.") and f"{TICKER}  {b.company}" in out
    # a stop is an exit code, never a failed name
    Client.__init__ = lambda self, run_dir=None, log=None: llm.FakeClient.__init__(self, {("prior", TICKER, 1): llm.AuthProblem("prior")})
    (tmp_path / "runs" / "read-test" / "reads" / f"{TICKER}.json").unlink()
    assert cli.main(argv) == 3
    assert not (tmp_path / "runs" / "read-test" / "reads" / f"{TICKER}.json").exists()
