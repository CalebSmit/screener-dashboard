"""Rendering: the rubric in a run's order, sector notes, the lens and prior messages, retry blocks."""

import re

import pytest

from second_opinion import models, prompting, words

DIMS = list(models.DIMENSIONS)


def test_render_rubric_follows_order():
    head = prompting.load("rubric_head.txt")
    blocks = {d: prompting.load(f"rubric_{d}.txt") for d in DIMS}
    # default: the head, then the five blocks as the files hold them, blank lines between
    assert prompting.render_rubric() == "\n\n".join([head] + [blocks[d] for d in DIMS])
    assert prompting.render_rubric({"dims": DIMS, "anchors": "up"}) == prompting.render_rubric()
    assert "neither order means anything. Score each dimension by its name." in head
    assert "lower-quality earnings" in head
    order = {"dims": ["risk_red_flags", "capital_allocation", "business_quality",
                      "fundamental_momentum", "financial_strength"], "anchors": "down"}
    text = prompting.render_rubric(order)
    assert [text.index("\n" + d) for d in order["dims"]] == sorted(text.index("\n" + d) for d in order["dims"])
    for d in DIMS:
        lines = blocks[d].split("\n")
        flipped = "\n".join([lines[0]] + lines[1:][::-1])
        assert flipped in text
        marks = [ln.split()[0] for ln in flipped.split("\n")[1:]]
        assert marks == ["+2", "+1", "0", "-1", "-2"]
        assert [ln.split()[0] for ln in lines[1:]] == ["-2", "-1", "0", "+1", "+2"]
    up = prompting.render_rubric(dict(order, anchors="up"))
    assert sorted(up.split("\n")) == sorted(text.split("\n")) and up != text
    with pytest.raises(ValueError):
        prompting.render_rubric({"dims": DIMS[:4], "anchors": "up"})


def test_no_prompt_refers_to_a_dimension_by_position():
    for name in list(prompting.SYSTEM_PROMPTS.values()) + ["rubric_head.txt", "judge_user.txt",
                                                            "plain_judge_user.txt", "prior_user.txt"]:
        assert not re.search(r"\b(first|second|third|fourth|fifth|last) dimension", prompting.load(name)), name


def test_sector_key_and_notes():
    key = prompting.sector_key
    assert key("Utilities", 4911) == "utilities" and key("Real Estate", "6798") == "real_estate"
    assert key("Energy", None) == "energy"
    assert key("Financials", 6331) == "insurers" and key("Financials", "6411") == "insurers"
    assert key("Financials", 6021) == "banks" and key("Financials", 6712) == "banks"
    assert key("Financials", 6141) == "banks" and key("Financials", 6211) == "financials_other"
    assert key("Financials", "") == "financials_other" and key("Financials", None) == "financials_other"
    assert key("Information Technology", 7372) is None and key(None, None) is None
    assert prompting.sector_notes("Industrials", 3550) == ""
    note = prompting.sector_notes("Utilities", 4911)
    assert note.startswith('<sector_notes sector="Utilities">\nThis company is a regulated utility.')
    assert note.endswith("</sector_notes>")


def test_lens_user_fills_every_slot():
    for lens in models.LENSES:
        text = prompting.lens_user("<evidence_pack>PACK {{NOT_A_SLOT}} {brace}</evidence_pack>", "", lens)
        assert text.startswith("<evidence_pack>PACK {{NOT_A_SLOT}} {brace}</evidence_pack>\n\n")
        assert f'<lens name="{lens}">\n' + prompting.load(f"lens_{lens}.txt") in text
        assert text.rstrip().endswith("Answer only through the structured output.\n</instructions>")
        assert not re.search(r"\{\{(PACK|SECTOR_NOTES|LENS_NAME|LENS_BLOCK)\}\}", text)
    assert "headline_metrics" in prompting.load("lens_business_quality.txt")
    with pytest.raises(ValueError):
        prompting.lens_user("p", "", "valuation")


def test_fill_refuses_a_missing_or_unused_slot():
    with pytest.raises(KeyError):
        prompting.fill("a {{ONE}} b {{TWO}}", {"ONE": "1"})
    with pytest.raises(KeyError):
        prompting.fill("a {{ONE}}", {"ONE": "1", "TWO": "2"})
    assert prompting.fill("a {{ONE}} {{ONE}}", {"ONE": "{{TWO}} {x}"}) == "a {{TWO}} {x} {{TWO}} {x}"


def test_prior_input_holds_no_evidence():
    order = {"dims": DIMS[::-1], "anchors": "down"}
    text = prompting.prior_user(company="Northfield Pumps Inc", sector="Industrials", form="10-Q",
                                filed="2026-11-05", period="2026-09-30", order=order)
    assert "<source" not in text and "<evidence_pack" not in text and "NFP" not in text
    assert "sector_notes" not in text and "code_flags" not in text and '"' + "quote" not in text
    assert prompting.render_rubric(order) in text
    outside = text.replace(prompting.render_rubric(order), "")
    assert re.findall(r"\d[\d.,-]*", outside) == ["10-", "2026-11-05", "2026-09-30"] or \
        set(re.findall(r"\d{4}-\d{2}-\d{2}", outside)) == {"2026-11-05", "2026-09-30"}
    assert not re.search(r"\$|\d%|\bmillion\b|\bbillion\b", outside)


def test_retry_blocks():
    block = prompting.retry_previous_attempt(["points[2].point_id: point_id must not repeat"])
    assert block.startswith("<previous_attempt_problem>\n") and block.endswith("</previous_attempt_problem>")
    assert "points[2].point_id: point_id must not repeat" in block
    w = prompting.retry_wording([("points[1].claim", "selling")])
    assert f'points[1].claim: "selling" -> {words.hint_for("selling")}' in w
    assert w.startswith("<wording_problem>") and "{{" not in w
    n = prompting.retry_number(["findings[0].finding", "points[0].falsifier.threshold"])
    assert n.startswith("<number_problem>") and "findings[0].finding\npoints[0].falsifier.threshold" in n
