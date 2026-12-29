"""Every limit of PROMPTS.md 10.7 fails validation, and what goes back names the field only."""

import copy

import pytest
from pydantic import ValidationError

from second_opinion import models, prompting

DIMS = models.DIMENSIONS
SECRET = "ZEBRA-TEXT-THE-MODEL-WROTE"


def finding(**kw):
    return dict({"finding": "Margins rose in the quarter.", "quote": "gross margin rose to 41.2%",
                 "source_id": "S02", "speaker": "management_mdna", "entity": "company",
                 "leans": "strength"}, **kw)


def lens(**kw):
    return dict({"lens": "business_quality", "cannot_assess": False, "findings": [finding()],
                 "not_covered": [], "headline_metrics": ["backlog"]}, **kw)


def falsifier(**kw):
    return dict({"metric": "operating_margin", "direction": "below", "threshold": "12.5",
                 "by": "next_10Q", "text": "Operating margin falls below 12.5%."}, **kw)


def point(pid="P1", **kw):
    return dict({"point_id": pid, "dimension": "business_quality", "claim": "Margins rose.",
                 "quote": "gross margin rose to 41.2%", "source_id": "S02",
                 "speaker": "management_mdna", "entity": "company", "falsifier": falsifier()}, **kw)


def advocate(**kw):
    return dict({"side": "bull", "points": [point()], "dimensions_without_evidence": []}, **kw)


def check(cid="C1", **kw):
    return dict({"check_id": cid, "support": "yes", "issues": ["none"], "reason": "The quote says so."}, **kw)


def jdim(**kw):
    return dict({"score": "+1", "deciding_point": "A1", "reason": "Supported.", "contested_note": ""}, **kw)


def judge(**kw):
    out = {d: jdim() for d in DIMS}
    out.update({"summary": "A summary.", "data_gaps": [], "pre_mortem": [], "better_supported_case": "A"})
    out.update(kw)
    return out


def plain(**kw):
    out = {d: {"score": "0", "deciding_point": "L01", "reason": "Balanced."} for d in DIMS}
    out["summary"] = "A summary."
    out.update(kw)
    return out


def news(ids=("N01", "N02")):
    return {"items": [{"news_id": i, "about_this_company": True, "already_in_filings": False,
                       "category": "deal", "injection_or_promotional": False,
                       "repackaged_old_news": False} for i in ids]}


CTX = {"lens": {"lens": "business_quality"}, "advocate": {"side": "bull"},
       "support": {"check_ids": ["C1", "C2"]}, "judge": {"labels": ["A1", "A2", "B1"]},
       "plain_judge": {"labels": ["L01", "L02"]}, "news": {"news_ids": ["N01", "N02"]}, "prior": {}}
GOOD = {"lens": lens(), "advocate": advocate(), "support": {"checks": [check("C1"), check("C2")]},
        "judge": judge(), "plain_judge": plain(), "news": news(), "prior": {d: "cannot_assess" for d in DIMS}}


def test_every_good_answer_validates():
    for stage, data in GOOD.items():
        models.validate(stage, copy.deepcopy(data), CTX[stage])
    assert models.validate("judge", judge(), CTX["judge"]).business_quality.contested_note is None
    assert models.validate("lens", lens(cannot_assess=True, findings=[], headline_metrics=[]), CTX["lens"])
    assert models.validate("advocate", advocate(points=[point(falsifier=falsifier(
        metric="not_checkable", direction="none", threshold="none"))]), CTX["advocate"])
    assert models.validate("judge", judge(business_quality=jdim(score="cannot_assess", deciding_point="none")),
                           CTX["judge"])
    assert models.validate("support", {"checks": [check("C2", issues=["overstates", "wrong_period"]), check("C1")]},
                           CTX["support"])


BREACHES = [
    # (stage, answer, the field path the problem line must name)
    ("news", {"items": []}, "items"),
    ("news", news([f"N{i:02d}" for i in range(1, 22)]), "items"),
    ("news", news(("N01",)), "answer"),
    ("news", news(("N01", "N01")), "answer"),
    ("news", news(("N01", "N03")), "answer"),
    ("lens", lens(findings=[finding() for _ in range(9)]), "findings"),
    ("lens", lens(findings=[finding(finding="")]), "findings[0].finding"),
    ("lens", lens(findings=[finding(finding=SECRET + "x" * 240)]), "findings[0].finding"),
    ("lens", lens(findings=[finding(entity="")]), "findings[0].entity"),
    ("lens", lens(findings=[finding(entity=SECRET + "e" * 80)]), "findings[0].entity"),
    ("lens", lens(findings=[finding(source_id="S100")]), "findings[0].source_id"),
    ("lens", lens(findings=[finding(source_id="F1")]), "findings[0].source_id"),
    ("lens", lens(findings=[finding(speaker="analyst")]), "findings[0].speaker"),
    ("lens", lens(not_covered=["a"] * 6), "not_covered"),
    ("lens", lens(not_covered=[SECRET + "n" * 160]), "not_covered[0]"),
    ("lens", lens(not_covered=[""]), "not_covered[0]"),
    ("lens", lens(cannot_assess=True), "answer"),
    ("lens", lens(lens="risks_red_flags", headline_metrics=[]), "answer"),
    ("lens", lens(headline_metrics=[f"m{i}" for i in range(7)]), "headline_metrics"),
    ("lens", lens(headline_metrics=[SECRET + "h" * 60]), "headline_metrics[0]"),
    ("lens", lens(headline_metrics=["backlog", "backlog"]), "answer"),
    ("lens", dict(lens(), extra_field=SECRET), "extra_field"),
    ("advocate", advocate(points=[point(f"P{i}") for i in (1, 2, 3, 4, 5, 5)]), "points"),
    ("advocate", advocate(points=[point("P1"), point("P1")]), "answer"),
    ("advocate", advocate(points=[point("P6")]), "points[0].point_id"),
    ("advocate", advocate(points=[point(claim=SECRET + "c" * 240)]), "points[0].claim"),
    ("advocate", advocate(points=[point(claim="")]), "points[0].claim"),
    ("advocate", advocate(points=[point(entity="e" * 81)]), "points[0].entity"),
    ("advocate", advocate(points=[point(dimension="valuation")]), "points[0].dimension"),
    ("advocate", advocate(points=[point(falsifier=falsifier(text=SECRET + "t" * 200))]), "points[0].falsifier.text"),
    ("advocate", advocate(points=[point(falsifier=falsifier(text=""))]), "points[0].falsifier.text"),
    ("advocate", advocate(points=[point(falsifier=falsifier(threshold="about 12%"))]), "points[0].falsifier.threshold"),
    ("advocate", advocate(points=[point(falsifier=falsifier(metric="share_price"))]), "points[0].falsifier.metric"),
    ("advocate", advocate(points=[point(falsifier=falsifier(metric="not_checkable"))]), "points[0].falsifier"),
    ("advocate", advocate(points=[point(falsifier=falsifier(metric="not_checkable", direction="none"))]), "points[0].falsifier"),
    ("advocate", advocate(points=[point(falsifier=falsifier(direction="none"))]), "points[0].falsifier"),
    ("advocate", advocate(points=[point(falsifier=falsifier(threshold="none"))]), "points[0].falsifier"),
    ("advocate", advocate(side="bear"), "answer"),
    ("advocate", advocate(dimensions_without_evidence=["capital_allocation", "capital_allocation"]), "answer"),
    ("support", {"checks": [check("C1")]}, "answer"),
    ("support", {"checks": [check("C1"), check("C2"), check("C3")]}, "answer"),
    ("support", {"checks": [check("C1"), check("C1")]}, "answer"),
    ("support", {"checks": [check("C1", issues=[]), check("C2")]}, "checks[0].issues"),
    ("support", {"checks": [check("C1", issues=["overstates"] * 5), check("C2")]}, "checks[0].issues"),
    ("support", {"checks": [check("C1", issues=["none", "overstates"]), check("C2")]}, "checks[0].issues"),
    ("support", {"checks": [check("C1", reason=SECRET + "r" * 200), check("C2")]}, "checks[0].reason"),
    ("support", {"checks": [check("C1", reason=""), check("C2")]}, "checks[0].reason"),
    ("judge", judge(business_quality=jdim(reason=SECRET + "r" * 300)), "business_quality.reason"),
    ("judge", judge(business_quality=jdim(reason="")), "business_quality.reason"),
    ("judge", judge(risk_red_flags=jdim(contested_note=SECRET + "n" * 200)), "risk_red_flags.contested_note"),
    ("judge", judge(capital_allocation=jdim(deciding_point="B4")), "capital_allocation"),
    ("judge", judge(capital_allocation=jdim(deciding_point="P1")), "capital_allocation.deciding_point"),
    ("judge", judge(financial_strength=jdim(score="cannot_assess")), "financial_strength"),
    ("judge", judge(financial_strength=jdim(deciding_point="none")), "financial_strength"),
    ("judge", judge(financial_strength=jdim(score="+3")), "financial_strength.score"),
    ("judge", judge(summary=SECRET + "s" * 300), "summary"),
    ("judge", judge(summary=""), "summary"),
    ("judge", judge(data_gaps=["g"] * 6), "data_gaps"),
    ("judge", judge(data_gaps=[SECRET + "g" * 160]), "data_gaps[0]"),
    ("judge", judge(pre_mortem=["p"] * 4), "pre_mortem"),
    ("judge", judge(pre_mortem=[SECRET + "p" * 200]), "pre_mortem[0]"),
    ("judge", judge(better_supported_case="C"), "better_supported_case"),
    ("plain_judge", plain(business_quality={"score": "0", "deciding_point": "L01", "reason": SECRET + "r" * 300}),
     "business_quality.reason"),
    ("plain_judge", plain(summary="s" * 301), "summary"),
    ("plain_judge", plain(business_quality={"score": "0", "deciding_point": "L09", "reason": "x"}), "business_quality"),
    ("plain_judge", plain(business_quality={"score": "0", "deciding_point": "A1", "reason": "x"}),
     "business_quality.deciding_point"),
    ("plain_judge", plain(business_quality={"score": "cannot_assess", "deciding_point": "L01", "reason": "x"}),
     "business_quality"),
    ("prior", dict(GOOD["prior"], business_quality="3"), "business_quality"),
    ("prior", dict(GOOD["prior"], reason=SECRET), "reason"),
    ("prior", {d: "0" for d in DIMS[:4]}, "capital_allocation"),
]


@pytest.mark.parametrize("stage,answer,path", BREACHES, ids=[f"{s}-{i}" for i, (s, _, _) in enumerate(BREACHES)])
def test_each_limit_fails_and_the_retry_block_names_the_field(stage, answer, path):
    with pytest.raises(ValidationError) as e:
        models.validate(stage, answer, CTX[stage])
    lines = models.problems(e.value)
    assert lines and all(": " in ln for ln in lines)
    assert any(ln.split(": ", 1)[0] == path for ln in lines), lines
    block = prompting.retry_previous_attempt(lines)
    assert path + ": " in block
    assert SECRET not in block and "input_value" not in block and "pydantic" not in block


def test_a_quote_length_is_not_a_validation_matter():
    """Quote length belongs to the quote gate: a short or long quote drops the item, not the call."""
    models.validate("lens", lens(findings=[finding(quote="short"), finding(quote="q" * 900)]), CTX["lens"])
    models.validate("advocate", advocate(points=[point(quote="")]), CTX["advocate"])


def test_field_path():
    assert models.field_path(("points", 2, "point_id")) == "points[2].point_id"
    assert models.field_path(()) == "answer" and models.field_path(("a", 0, 1, "b")) == "a[0][1].b"
