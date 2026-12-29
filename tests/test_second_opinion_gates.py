"""The code gate between stages (BUILD-SPEC.md 8.4): every drop reason, and what code overwrites."""

import pytest
from pydantic import ValidationError

from second_opinion import gates, models

MDNA = ("Revenue rose because delivery rates increased under the approved rate plan. "
        "Operating expenses were higher on storm restoration work, which the company expects to recover. "
        "The subsidiary Northfield Gas Company completed its main replacement programme for the year. "
        "us-gaap:RevenuesMember context: c-12 Revenues of the segment were reported in the table above.")
FACTS = "Operating margin, quarter ended 2026-09-30: 19.4%. Same quarter a year earlier: 18.0%."
SM = {
    "S01": {"text": FACTS, "speaker": "computed_from_xbrl", "label": "Computed facts", "url": "", "kind": "facts"},
    "S03": {"text": MDNA, "speaker": "management_mdna", "label": "10-Q filed Nov 5, 2026, Part I Item 2",
            "url": "https://www.sec.gov/x.htm", "kind": "10-Q Part I Item 2"},
}
Q1 = "Revenue rose because delivery rates increased under the approved rate plan."
Q2 = "Operating expenses were higher on storm restoration work, which the company expects to recover."
NC = {"metric": "not_checkable", "direction": "none", "threshold": "none", "by": "next_10Q", "text": "No figure tests this."}


def finding(**over):
    out = {"finding": "Delivery rates increased under the rate plan.", "quote": Q1, "source_id": "S03",
           "speaker": "management_mdna", "entity": "company", "leans": "strength"}
    out.update(over)
    return out


def point(pid="P1", **over):
    out = {"point_id": pid, "dimension": "business_quality", "claim": "Delivery rates increased under the rate plan.",
           "quote": Q1, "source_id": "S03", "speaker": "management_mdna", "entity": "company", "falsifier": dict(NC)}
    out.update(over)
    return out


def run(items, kind="finding", **kw):
    return gates.run(items, kind=kind, source_map=SM, **kw)


def reasons(g):
    return [d["reason"] for d in g.dropped]


def test_a_sound_item_is_kept_with_its_source_label_and_exact_span():
    g = run([finding(quote="revenue rose because delivery rates   increased under the approved rate plan")])
    assert len(g.kept) == 1 and not g.dropped
    kept = g.kept[0]
    assert kept["quote"] == Q1.rstrip(".") and kept["quote"] in MDNA           # the source's own text, not the model's
    assert kept["source_label"] == SM["S03"]["label"] and kept["url"] == SM["S03"]["url"]
    assert g.counts["total"] == 1 and g.counts["kept"] == 1 and g.counts["quote_strict"] == 1


def test_bad_source_is_dropped():
    g = run([finding(source_id="S77"), finding(source_id="F1")])
    assert reasons(g) == ["bad_source", "bad_source"] and not g.kept


def test_unverified_quote_is_dropped_and_its_tier_logged():
    g = run([finding(quote="Revenue rose because delivery rates increased sharply under the plan."),
             finding(quote="Revenue rose because ... the approved rate plan."),
             finding(quote="Revenue rose because Delivery Rates increased under the approved rate plan")])
    assert reasons(g) == ["quote", "quote", "quote"]
    assert [d["detail"] for d in g.dropped] == ["not_found", "ellipsis", "loose_only"]
    assert g.counts["quote_strict"] == 0 and g.counts["quote_loose_only"] == 1 and g.counts["quote_checked"] == 3
    assert not g.retryable                                    # a second attempt is not asked for a quote


def test_xbrl_junk_is_dropped():
    g = run([finding(quote="us-gaap:RevenuesMember context: c-12 Revenues of the segment were reported")])
    assert reasons(g) == ["quote"] and g.dropped[0]["detail"] == "xbrl_rendering"


def test_number_mismatch_is_dropped_and_asks_for_a_retry():
    g = run([finding(finding="Revenue rose 12% on higher delivery rates."),
             finding(finding="Operating margin was 19.4% in the quarter.", quote=Q2)])
    assert reasons(g) == ["numbers"] and g.dropped[0]["detail"] == ["12%"]
    assert g.retry_numbers == ["findings[0].finding"] and g.retryable
    assert len(g.kept) == 1                                   # a number of the computed facts is allowed


def test_advice_word_is_dropped_and_asks_for_a_retry():
    g = run([finding(finding="A reason to buy while rates rise.")])
    assert reasons(g) == ["words"] and g.retry_words == [("findings[0].finding", "buy")]


def test_duplicate_quote_is_dropped_within_a_call():
    g = run([finding(), finding(finding="Said again.", quote=Q1.upper()[0] + Q1[1:].replace("  ", " ")), finding(quote=Q2)])
    assert reasons(g) == ["duplicate_quote"] and len(g.kept) == 2


def test_speaker_is_overwritten_from_the_source():
    g = run([finding(speaker="risk_factors")])
    assert g.kept[0]["speaker"] == "management_mdna"
    assert g.changes == [{"index": 0, "field": "speaker", "from": "risk_factors", "to": "management_mdna"}]


def test_entity_is_company_for_a_single_filer():
    g = run([finding(entity="Northfield Gas Company"), finding(entity="not_stated", quote=Q2)])
    assert [k["entity"] for k in g.kept] == ["company", "company"]


def test_entity_in_a_combined_filer_must_be_in_the_source_or_the_registrants():
    items = [finding(entity="Northfield Gas Company"), finding(entity="Southfield Water", quote=Q2),
             finding(entity="NORTHFIELD POWER CO OF NEW YORK", quote=MDNA.split(". ")[2] + "."),
             finding(entity="Company", quote="Revenues of the segment were reported in the table above")]
    g = run(items, combined_filer=True, registrants=["Northfield Power Holdings", "Northfield Power Co of New York"])
    assert [k["entity"] for k in g.kept] == ["Northfield Gas Company", "not_stated",
                                              "NORTHFIELD POWER CO OF NEW YORK", "company"]


def test_points_citing_the_computed_facts_are_kept():
    g = run([point(source_id="S01", quote="Operating margin, quarter ended 2026-09-30: 19.4%",
                   claim="Operating margin was 19.4% in the quarter ended 2026-09-30.",
                   speaker="computed_from_xbrl")], kind="point")
    assert len(g.kept) == 1 and g.kept[0]["speaker"] == "computed_from_xbrl"


def test_a_falsifier_sentence_that_fails_a_check_is_removed_and_the_point_stays():
    bad_number = dict(NC, text="Revenue growth falls below 7% in the next 10-Q.")
    bad_word = dict(NC, text="The shares look overvalued after the next 10-Q.")
    g = run([point("P1", falsifier=bad_number), point("P2", quote=Q2, falsifier=bad_word), point("P3", quote=MDNA.split(". ")[2] + ".")],
            kind="point")
    assert len(g.kept) == 3
    assert [k["falsifier"] is None for k in g.kept] == [True, True, False]
    assert [k["falsifier_removed"] for k in g.kept] == [True, True, False]
    assert g.retry_numbers == ["points[0].falsifier.text"]            # "the next 10-Q" names a form, not a figure
    assert g.retry_words and g.retry_words[0][0] == "points[1].falsifier.text"
    assert g.kept[2]["falsifier"]["checkable"] is False and g.kept[2]["falsifier"]["reason"] == "stated_not_checkable"


def test_side_mismatch_and_repeated_point_ids_make_the_stage_invalid():
    answer = {"side": "bear", "points": [point("P1"), point("P2", quote=Q2)], "dimensions_without_evidence": []}
    models.validate("advocate", answer, {"side": "bear"})
    with pytest.raises(ValidationError):
        models.validate("advocate", answer, {"side": "bull"})
    answer["points"][1]["point_id"] = "P1"
    with pytest.raises(ValidationError):
        models.validate("advocate", answer, {"side": "bear"})


def test_a_falsifier_may_say_below_zero_without_a_quoted_zero():
    zero = {"metric": "net_income", "direction": "below", "threshold": "0", "by": "next_10Q",
            "text": "Net income in the next 10-Q is negative, below 0."}
    g = gates.run([point(falsifier=zero)], kind="point", source_map=SM, values={"ni_q": 230e6})
    f = g.kept[0]["falsifier"]
    assert f is not None and f["checkable"] is True and f["threshold"] == "0" and not g.retryable
    other = dict(zero, text="Net income in the next 10-Q is below 0 or under 55 million USD.")
    g = gates.run([point(falsifier=other)], kind="point", source_map=SM, values={"ni_q": 230e6})
    assert g.kept[0]["falsifier"] is None and g.retry_numbers == ["points[0].falsifier.text"]
