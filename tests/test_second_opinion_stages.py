"""The full read (BUILD-SPEC.md 7.2) on the fake night's pack and a fake model: which calls are
made, in what order, and what each one is and is not shown."""

import json
import re

import pytest

from second_opinion import combine, llm, ordering, prompting, settings, stages
from second_opinion.models import DIMENSIONS, LENSES
from tests import so_read
from tests.so_fakes import TICKER

BQ, FS, RR, FM, CA = DIMENSIONS
ELEVEN = (["prior"] + [f"lens.{x}" for x in LENSES] + ["advocate.bull", "advocate.bear", "support.points",
          "support.findings", "judge.1", "judge.2", "plain_judge"])
CA_NONE = ("cannot_assess", "none")
# the trial's MU: business quality +1/0 is pivotal, the capital-allocation split is not (9.6)
MU1 = {BQ: ("+1", "A1"), FS: ("+1", "A1"), RR: ("-1", "A1"), FM: ("+1", "A1"), CA: ("0", "A1")}
MU2 = {BQ: ("0", "A1"), FS: ("+1", "A1"), RR: ("-1", "A1"), FM: ("+1", "A1"), CA: CA_NONE}


@pytest.fixture()
def b(tmp_path, monkeypatch):
    return so_read.build(tmp_path, monkeypatch)


def read(b, over=None, **more):
    client = so_read.fake(b, over, **more)
    return client, stages.full_read(b, client, concurrency=1)


def test_full_read_makes_eleven_calls_in_order(b):
    client, out = read(b)
    assert so_read.labels(client) == ELEVEN
    assert [llm.base_stage(x) for x in so_read.labels(client)] == (
        ["prior"] + ["lens"] * 3 + ["advocate"] * 2 + ["support"] * 2 + ["judge"] * 2 + ["plain_judge"])
    for call in client.calls:
        base = llm.base_stage(call["stage"])
        assert call["model_alias"] == settings.MODEL_ALIASES[base] and call["effort"] == settings.EFFORT[base]
        assert call["attempt"] == 1 and call["ticker"] == TICKER and call["timeout_s"] == settings.CALL_TIMEOUT_S
    assert so_read.sent(client, "prior")["model_alias"] == settings.MODEL_ALIASES["judge"]
    assert so_read.sent(client, "advocate.bull")["system_prompt_path"].endswith("bull_system.txt")
    assert so_read.sent(client, "advocate.bear")["system_prompt_path"].endswith("bear_system.txt")
    entry = out["entry"]
    assert entry["state"] == "read" and entry["q"] == 0.0 and entry["a"] == 1.0 and entry["places"] == 0
    assert entry["usable_dims"] == 5 and entry["monitors"]["third_run"] is False
    assert len(entry["bull"]) == 3 and len(entry["bear"]) == 3 and entry["monitors"]["points_total"] == 6
    assert entry["plain"]["q"] == 0.0 and entry["prior"]["q"] == 0.0
    assert set(out["raw_stage_outputs"]) == set(ELEVEN) and [s["attempts"] for s in out["stage_log"]] == [1] * 11
    json.dumps(out)                                              # everything a read returns can be stored
    assert settings.max_calls_per_read() == 12


def test_the_same_read_run_two_at_a_time_gives_the_same_entry(b):
    one = stages.full_read(b, so_read.fake(b), concurrency=1)["entry"]
    client = so_read.fake(b)
    two = stages.full_read(b, client, concurrency=2)["entry"]
    assert one == two and sorted(so_read.labels(client)) == sorted(ELEVEN)


def test_third_judge_run_only_when_needed(b):
    client, out = read(b, {"judge.1": so_read.judge_answer(MU1), "judge.2": so_read.judge_answer(MU2),
                             "judge.3": so_read.judge_answer(dict(MU1, **{RR: ("+2", "A1")}))})
    assert so_read.labels(client) == ELEVEN[:10] + ["judge.3", "plain_judge"]
    entry = out["entry"]
    assert entry["monitors"]["third_run"] is True and entry["monitors"]["third_dims"] == [BQ]
    dims = entry["dimensions"]
    assert dims[BQ]["status"] == "settled_by_third" and dims[BQ]["combined"] == 1.0 and dims[BQ]["run3"] == "+1"
    assert dims[BQ]["weight"] == pytest.approx(2 / 3)
    assert dims[RR]["status"] == "agreed" and dims[RR]["combined"] == -1.0 and dims[RR]["run3"] == "+2"   # not disturbed
    assert dims[CA]["status"] == "split" and dims[CA]["run2"] == "cannot_assess"
    # the third run's case order comes from the |3 seed, with labels and a rubric order of its own
    third = out["point_maps"]["judge.3"]
    assert third["A"] == ("bull" if stages.third_is_bull(TICKER, b.vintage, settings.PROMPT_VERSION) else "bear")
    assert out["judge_order"]["judge.3"] == ordering.judge_order(TICKER, b.vintage, settings.PROMPT_VERSION, "judge", 3)
    assert entry["judge_order"]["run3"] == out["judge_order"]["judge.3"]
    # no third run when nothing could change places; and a failed third run leaves the two-run result
    assert "judge.3" not in so_read.labels(read(b)[0])
    bad = llm.CallResult(ok=False, structured=None, failure="timeout", model_observed=None)
    client, out = read(b, {"judge.1": so_read.judge_answer(MU1), "judge.2": so_read.judge_answer(MU2),
                             "judge.3": bad, ("judge.3", 2): bad})
    assert out["entry"]["state"] == "read" and out["entry"]["dimensions"][BQ]["status"] == "one_apart"
    assert out["entry"]["dimensions"][BQ]["run3"] is None and so_read.labels(client).count("judge.3") == 2


def test_prior_sees_no_evidence(b):
    client, out = read(b, prior=so_read.prior_answer("+1"))
    sent = so_read.sent(client, "prior")
    text = sent["user_text"]
    assert b.company in text and b.sector in text and "10-Q" in text and "2026-11-05" in text
    assert prompting.render_rubric(out["judge_order"]["prior"]) in text
    for absent in ("<evidence_pack", "<source", "<quote", "<point", "<finding", "<code_flags", "Non-reliance",
                   "<computed_facts", "<sector_notes", TICKER, "S01", "150.0 million"):
        assert absent not in text, absent
    assert sent["system_prompt_path"].endswith("prior_system.txt")
    assert list(sent["schema"]["properties"])[:5] == out["judge_order"]["prior"]["dims"]
    assert out["entry"]["prior"] == {"dimensions": {d: "+1" for d in DIMENSIONS}, "q": 1.0}
    # it is a control: failing twice costs the read nothing
    bad = llm.CallResult(ok=False, structured=None, failure="timeout", model_observed=None)
    client, out = read(b, {"prior": bad, ("prior", 2): bad})
    assert out["entry"]["state"] == "read" and out["entry"]["prior"] is None


def test_judge_computed_facts_block_is_not_a_point(b):
    facts_quote = "Net income, quarter ended 2026-09-30: 150.0 million USD"
    bull = so_read.advocate_answer(b, "bull")
    bull["points"][0].update(source_id="S01", quote=facts_quote, speaker="computed_from_xbrl",
                             claim="Net income was 150.0 million USD in the quarter ended 2026-09-30.")
    client, out = read(b, {"advocate.bull": bull})
    assert out["entry"]["bull"][0]["source_label"] == "Computed facts"            # the gate keeps such a point
    text = so_read.sent(client, "judge.1")["user_text"]
    block = re.search(r"<computed_facts>\n(.*?)\n</computed_facts>", text, re.S).group(1)
    sm = b.pack.source_map
    assert block == sm["S01"]["text"] + "\n" + sm["S02"]["text"]
    assert "<point" not in block and "<source" not in block and not re.search(r"\b[AB][1-5]\b|\bS\d\d\b", block)
    # a deciding point that is not one of the run's labels cannot score
    labels = {"A1": {"support": "yes"}, "B1": {"support": "yes"}}
    run = {d: {"score": "+1", "deciding_point": "A1"} for d in DIMENSIONS}
    for wrong in ("S12", "computed_facts", "F1", "A3"):
        run[FS] = {"score": "+1", "deciding_point": wrong}
        assert combine.run_score(run, FS, labels) is None and combine.run_score(run, BQ, labels) == 1
    # and the model's own answer naming one is refused, retried, and fails the stage
    wrong = so_read.judge_answer({FS: ("+1", "A5")})
    client, out = read(b, {"judge.1": wrong, ("judge.1", 2): wrong})
    assert out["entry"]["state"] == "failed" and out["entry"]["reason"] == "judge: invalid"
    assert "<previous_attempt_problem>" in so_read.sent(client, "judge.1", 2)["user_text"]


def test_judge_order_is_seeded_stored_and_applied(b):
    client, out = read(b)
    for n in (1, 2):
        label = f"judge.{n}"
        order = ordering.judge_order(TICKER, b.vintage, settings.PROMPT_VERSION, "judge", n)
        assert out["judge_order"][label] == order == out["entry"]["judge_order"][f"run{n}"]
        sent = so_read.sent(client, label)
        assert f"<rubric>\n{prompting.render_rubric(order)}\n</rubric>" in sent["user_text"]
        assert list(sent["schema"]["properties"])[:5] == order["dims"]
        assert sent["schema"]["required"] == prompting.schema("judge")["required"]
    plain = so_read.sent(client, "plain_judge")
    assert list(plain["schema"]["properties"])[:5] == out["judge_order"]["plain_judge"]["dims"]
    assert out["judge_order"]["plain_judge"] == ordering.judge_order(TICKER, b.vintage, settings.PROMPT_VERSION, "plain_judge", 1)
    assert out["judge_order"]["judge.1"] != out["judge_order"]["judge.2"]
    again = stages.full_read(b, so_read.fake(b), concurrency=1)
    assert again["judge_order"] == out["judge_order"] and again["point_maps"] == out["point_maps"]
    assert out["entry"]["judge_order"]["run3"] is None


def test_judge_runs_are_swapped_and_reshuffled(b):
    client, out = read(b)
    one, two = out["point_maps"]["judge.1"], out["point_maps"]["judge.2"]
    assert one["A"] == two["B"] and one["B"] == two["A"] and {one["A"], one["B"]} == {"bull", "bear"}
    assert one["A"] == ("bull" if stages.first_is_bull(TICKER, b.vintage, settings.PROMPT_VERSION) else "bear")
    every = {f"{side}:P{i}" for side in ("bull", "bear") for i in (1, 2, 3)}
    assert set(one["labels"].values()) == every == set(two["labels"].values())
    for m in (one, two):
        for label, ref in m["labels"].items():
            assert ref.split(":")[0] == m[label[0]]                         # an A label is a point of the A side
    quotes = {f'{p["side"]}:{p["point_id"]}': p["quote"] for side in ("bull", "bear") for p in out["entry"][side]}
    for label_run, m in (("judge.1", one), ("judge.2", two)):
        text = so_read.sent(client, label_run)["user_text"]
        for label, ref in m["labels"].items():
            block = re.search(rf'<point id="{label}".*?</point>', text, re.S).group(0)
            assert f"<quote>{quotes[ref]}</quote>" in block                 # labels map back to the same points
    order_of = lambda m, letter: [m["labels"][f"{letter}{i}"] for i in (1, 2, 3)]
    assert order_of(one, "A") != order_of(two, "B") or order_of(one, "B") != order_of(two, "A")
    # scores are read through each run's own labels
    bull_label_1 = next(k for k, v in one["labels"].items() if v == "bull:P1")
    bull_label_2 = next(k for k, v in two["labels"].items() if v == "bull:P1")
    _c, out = read(b, {"judge.1": so_read.judge_answer({BQ: ("+2", bull_label_1)}),
                         "judge.2": so_read.judge_answer({BQ: ("+2", bull_label_2)})})
    assert out["entry"]["dimensions"][BQ]["deciding"] == [{"side": "bull", "point_id": "P1"}]
    assert out["entry"]["bull"][0]["cited_by_judge"] == 2 and out["entry"]["dimensions"][BQ]["combined"] == 2.0
    assert out["entry"]["monitors"]["better_supported"] == {"run1": one["A"], "run2": two["A"]}


def test_advocates_never_see_each_other(b):
    client, _out = read(b)
    bull_sent, bear_sent = (so_read.sent(client, f"advocate.{s}")["user_text"] for s in ("bull", "bear"))
    for mine, theirs_side in ((bull_sent, "bear"), (bear_sent, "bull")):
        for p in so_read.advocate_answer(b, theirs_side)["points"]:
            assert p["claim"] not in mine
        assert f'Set side to "{theirs_side}"' not in mine and stages.STEP_ONE[theirs_side] not in mine
    assert bull_sent.replace(stages.STEP_ONE["bull"], "").replace('"bull"', "") == \
        bear_sent.replace(stages.STEP_ONE["bear"], "").replace('"bear"', "")     # one template, one pack
    notes = re.search(r"<lens_notes>\n(.*?)\n</lens_notes>", bull_sent, re.S).group(1)
    lines = notes.split("\n")[1:]
    assert len(lines) == 6 and lines[0].startswith("L01 [business_quality, strength, S13] The filing describes")
    for lens in LENSES:
        for f in so_read.lens_answer(b, lens)["findings"]:
            assert f["quote"] not in notes                                  # pointers only: an advocate quotes the pack
    assert bull_sent.startswith(b.pack.text)


def test_judge_never_sees_side_names_pack_or_rank(b):
    client, out = read(b, {"judge.1": so_read.judge_answer(MU1), "judge.2": so_read.judge_answer(MU2),
                             "judge.3": so_read.judge_answer(MU1)})
    for label in ("judge.1", "judge.2", "judge.3", "plain_judge"):
        text = so_read.sent(client, label)["user_text"]
        mine = so_read.own_words(text).lower()
        for word in ("bull", "composite", "rank", "advocate.", "p1", "price"):
            assert word not in mine, (label, word)
        assert not re.findall(r"\bbear\b(?! on)", mine) and "bearish" not in mine   # the prompt's own "bear on" is a verb
        assert "<evidence_pack" not in text and "<source " not in text and TICKER not in so_read.own_words(text)
        assert "Non-reliance on earlier financial statements (8-K Item 4.02), filed 2025-12-15." in text
        assert "<industry_context>" in text and "<sector_notes" in text
    text = so_read.sent(client, "judge.1")["user_text"]
    assert text.count("<point id=") == 6 and 'support="yes"' in text and "<falsifier metric=" in text
    assert re.search(r'<case id="A">\n<point id="A1"', text) and re.search(r'<case id="B">\n<point id="B1"', text)
    plain = so_read.sent(client, "plain_judge")["user_text"]
    assert plain.count("<finding id=") == 6 and "<point" not in plain and "<case" not in plain
    assert "plain" not in json.dumps(out["entry"]["dimensions"]) and out["entry"]["plain"] is not None


def test_retry_then_drop_on_advice_word(b):
    lens = "risks_red_flags"
    worded = so_read.lens_answer(b, lens)
    worded["findings"][0]["finding"] = "The shares are a buy despite regulatory exposure."
    client, out = read(b, {f"lens.{lens}": worded, (f"lens.{lens}", 2): worded,
                             "support.findings": so_read.support_answer(5)})
    again = so_read.sent(client, f"lens.{lens}", 2)["user_text"]
    first = so_read.sent(client, f"lens.{lens}", 1)["user_text"]
    assert again.startswith(first) and "<wording_problem>" in again and 'findings[0].finding: "buy"' in again
    assert "The shares are a buy" not in again                              # never echo the model's text
    assert out["measures"]["gates"][f"lens.{lens}"]["dropped"] == {"words": 1}
    assert out["measures"]["findings_kept"] == 5 and out["entry"]["state"] == "read"
    log = next(s for s in out["stage_log"] if s["label"] == f"lens.{lens}")
    assert log["attempts"] == 2 and log["words_hits"][0] and log["used_attempt"] == 2


def test_a_second_clean_answer_replaces_the_first_and_judge_words_are_removed(b):
    lens = "risks_red_flags"
    worded = so_read.lens_answer(b, lens)
    worded["findings"][0]["finding"] = "Analysts expect a rating change."
    client, out = read(b, {f"lens.{lens}": worded, (f"lens.{lens}", 2): so_read.lens_answer(b, lens)})
    assert out["measures"]["findings_kept"] == 6 and out["measures"]["gates"][f"lens.{lens}"]["dropped"] == {}
    bad = so_read.judge_answer()
    bad[BQ]["reason"] = "Undervalued on A1."
    bad["summary"] = "A stock to buy."
    bad["pre_mortem"] = ["The price target falls, as A1 warns.", "Costs rise, as A1 warns."]
    client, out = read(b, {"judge.1": bad, ("judge.1", 2): bad})
    entry = out["entry"]
    assert "<wording_problem>" in so_read.sent(client, "judge.1", 2)["user_text"]
    assert entry["state"] == "read" and entry["summary"] is None and entry["dimensions"][BQ]["reason"] is None
    assert entry["dimensions"][FS]["reason"] == "Decided on A1." and entry["pre_mortem"] == ["Costs rise, as A1 warns."]
    assert entry["dimensions"][BQ]["combined"] == 0.0                       # the score stands; only the words go


def test_a_number_outside_the_quote_asks_once_then_drops_the_point(b):
    bull = so_read.advocate_answer(b, "bull")
    bull["points"][0]["claim"] = "Margins widened by 40% on the rate plan."
    client, out = read(b, {"advocate.bull": bull, ("advocate.bull", 2): bull, "support.points": so_read.support_answer(5)})
    again = so_read.sent(client, "advocate.bull", 2)["user_text"]
    assert "<number_problem>" in again and "points[0].claim" in again and "40%" not in again
    assert [p["point_id"] for p in out["entry"]["bull"]] == ["P2", "P3"]
    assert out["measures"]["gates"]["advocate.bull"]["dropped"] == {"numbers": 1}


def test_stage_failure_marks_name_failed(b):
    bad = llm.CallResult(ok=False, structured=None, failure="timeout", model_observed=None)
    client, out = read(b, {"advocate.bear": bad, ("advocate.bear", 2): bad})
    assert out["entry"] == {"ticker": TICKER, "cik": b.cik, "company": b.company, "sector": b.sector,
                            "state": "failed", "vintage": b.vintage, "reason": "advocate: timeout"}
    assert so_read.labels(client) == ELEVEN[:5] + ["advocate.bear", "advocate.bear"]      # nothing after it
    assert so_read.sent(client, "advocate.bear", 2)["user_text"] == so_read.sent(client, "advocate.bear", 1)["user_text"]
    # one failure, then a good answer: the read goes on
    client, out = read(b, {"advocate.bear": bad, ("advocate.bear", 2): so_read.advocate_answer(b, "bear")})
    assert out["entry"]["state"] == "read" and len(client.calls) == 12
    # an answer that breaks a limit is retried with the problems, never the text
    wrong = so_read.advocate_answer(b, "bull")
    wrong["side"] = "bear"
    client, out = read(b, {"advocate.bull": wrong, ("advocate.bull", 2): wrong})
    assert out["entry"]["reason"] == "advocate: invalid"
    block = so_read.sent(client, "advocate.bull", 2)["user_text"].split("<previous_attempt_problem>")[1]
    assert "side must be bull" in block and "The filing shows" not in block
    # a usage limit or a sign-in problem is not a failed name: it stops the night
    for stop in (llm.UsageLimitReached("lens"), llm.AuthProblem("lens")):
        with pytest.raises(type(stop)):
            read(b, {"lens.business_quality": stop})


def test_no_points_either_side_skips_judge(b):
    empty = lambda side: {"side": side, "points": [], "dimensions_without_evidence": list(DIMENSIONS)}
    unquoted = so_read.advocate_answer(b, "bear")
    for p in unquoted["points"]:
        p["quote"] = "words that are nowhere in the filing at all, not even once"
    client, out = read(b, {"advocate.bull": empty("bull"), "advocate.bear": unquoted})
    assert so_read.labels(client) == ELEVEN[:6] + ["support.findings", "plain_judge"]
    entry = out["entry"]
    assert entry["state"] == "read" and entry["q"] is None and entry["places"] == 0 and entry["usable_dims"] == 0
    assert all(d["status"] == "cannot_assess" and d["combined"] is None for d in entry["dimensions"].values())
    assert entry["bull"] == [] and entry["bear"] == [] and entry["plain"]["q"] == 0.0
    assert out["measures"]["gates"]["advocate.bear"]["dropped"] == {"quote": 3}
    # one side with points: the judge still runs, on an empty case
    bull_first = stages.first_is_bull(TICKER, b.vintage, settings.PROMPT_VERSION)
    bear_label = {1: "B1" if bull_first else "A1", 2: "A1" if bull_first else "B1"}
    answer = lambda n: so_read.judge_answer({d: ("-1", bear_label[n]) for d in DIMENSIONS}, better=bear_label[n][0])
    client, out = read(b, {"advocate.bull": empty("bull"), "support.points": so_read.support_answer(3),
                           "judge.1": answer(1), "judge.2": answer(2)})
    for n in (1, 2):
        empty_case = "A" if bear_label[n][0] == "B" else "B"
        assert f'<case id="{empty_case}"></case>' in so_read.sent(client, f"judge.{n}")["user_text"]
    entry = out["entry"]
    assert entry["monitors"]["bull_points"] == 0 and entry["state"] == "read" and entry["q"] == -1.0
    assert entry["monitors"]["better_supported"] == {"run1": "bear", "run2": "bear"}


def test_extra_runs_for_the_bias_check_and_the_steadiness_measure(b):
    over = {f"judge.b{n}": so_read.judge_answer() for n in (1, 2)}
    over.update({f"judge_sonnet.{n}": so_read.judge_answer() for n in (1, 2, 3, 4)})
    client = so_read.fake(b, over)
    out = stages.full_read(b, client, concurrency=1, bias_check=True, steadiness=True)
    assert so_read.labels(client) == ELEVEN[:10] + ["judge.b1", "judge.b2"] + [f"judge_sonnet.{n}" for n in (1, 2, 3, 4)] + ["plain_judge"]
    maps, orders = out["point_maps"], out["judge_order"]
    assert maps["judge.b1"] == maps["judge.1"] == maps["judge.b2"]          # the same case order and labels
    assert len({json.dumps(orders[k]) for k in ("judge.1", "judge.b1", "judge.b2")}) >= 2    # fresh rubric orders
    sides = [maps[f"judge_sonnet.{n}"]["A"] for n in (1, 2, 3, 4)]
    assert sides[0] == sides[2] == maps["judge.1"]["A"] and sides[1] == sides[3] == maps["judge.2"]["A"]
    for n in (1, 2, 3, 4):
        sent = so_read.sent(client, f"judge_sonnet.{n}")
        assert sent["model_alias"] == "sonnet" and sent["system_prompt_path"].endswith("judge_system.txt")
    assert so_read.sent(client, "judge.b1")["model_alias"] == settings.MODEL_ALIASES["judge"]
    assert len(out["extras"]["bias"]) == 2 and len(out["extras"]["four_runs"]) == 4
    assert out["entry"]["dimensions"][BQ]["run3"] is None                   # the extras never touch the read


def test_a_name_without_filing_text_or_a_cik_is_not_read(b):
    import dataclasses
    assert stages.full_read(dataclasses.replace(b, cik=None), so_read.fake(b))["entry"]["state"] == "no_cik"
    bare = dataclasses.replace(b.pack, source_map={k: v for k, v in b.pack.source_map.items() if not v["accession"]})
    client = so_read.fake(b)
    assert stages.full_read(dataclasses.replace(b, pack=bare), client)["entry"]["state"] == "no_filing_text"
    assert client.calls == []


def test_the_vintage_file_is_written_once(b, tmp_path, monkeypatch):
    from second_opinion import paths
    monkeypatch.setattr(paths, "VINTAGES_DIR", tmp_path / "vintages")
    out = stages.full_read(b, so_read.fake(b), concurrency=1)
    path = stages.freeze(out, pack_sha256="abc", written_at_utc="2026-12-29T20:00:00Z")
    assert path == tmp_path / "vintages" / TICKER / f"{b.vintage}__{settings.PROMPT_VERSION}.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["read"]["q"] == 0.0 and set(stored) == {"vintage", "prompt_version", "pack_sha256", "written_at_utc",
                                                          "read", "raw_stage_outputs", "judge_order", "point_maps", "measures"}
    assert set(stored["measures"]) >= {"gates", "support", "pack_chars"}
    out["entry"]["q"] = 9.9
    stages.freeze(out, pack_sha256="other", written_at_utc="later")
    assert json.loads(path.read_text(encoding="utf-8")) == stored           # never rewritten


def test_plain_x3_adds_two_plain_runs_with_their_own_rubric_orders(b):
    over = {f"plain_judge.{n}": so_read.plain_answer({BQ: ("+1", "L01")}) for n in (2, 3)}
    client = so_read.fake(b, over)
    out = stages.full_read(b, client, concurrency=1, plain_x3=True)
    assert so_read.labels(client) == ELEVEN + ["plain_judge.2", "plain_judge.3"]
    runs = out["extras"]["plain_x3"]
    same = lambda x, y: x["dimensions"] == y["dimensions"] and x["q"] == y["q"]      # noqa: E731
    assert len(runs) == 3 and same(runs[0], out["entry"]["plain"]) and runs[1]["dimensions"][BQ] == "+1"
    for n in (2, 3):
        sent = so_read.sent(client, f"plain_judge.{n}")
        assert sent["model_alias"] == settings.MODEL_ALIASES["plain_judge"]
        assert out["judge_order"][f"plain_judge.{n}"] == ordering.judge_order(TICKER, b.vintage, settings.PROMPT_VERSION, "plain_judge", n)
    plain_only = stages.full_read(b, so_read.fake(b), concurrency=1)
    assert "plain_x3" not in plain_only["extras"] and plain_only["entry"] == out["entry"]   # the arm never touches the read


def test_the_plain_read_is_five_calls_and_seven_with_x3(b):
    client = so_read.fake(b)
    out = stages.plain_read(b, client, concurrency=1)
    five = [f"lens.{x}" for x in LENSES] + ["support.findings", "plain_judge"]
    assert so_read.labels(client) == five and out["plain"]["q"] == 0.0 and len(out["plain_runs"]) == 1
    full = stages.full_read(b, so_read.fake(b), concurrency=1)
    assert out["plain"]["dimensions"] == full["entry"]["plain"]["dimensions"] and out["plain"]["q"] == full["entry"]["plain"]["q"]                               # a debate read's plain output is the plain setup
    over = {f"plain_judge.{n}": so_read.plain_answer() for n in (2, 3)}
    client = so_read.fake(b, over)
    assert len(stages.plain_read(b, client, concurrency=1, x3=True)["plain_runs"]) == 3
    assert so_read.labels(client) == five + ["plain_judge.2", "plain_judge.3"]
