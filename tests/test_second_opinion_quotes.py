"""The quote check (plan/second-opinion/BUILD-SPEC.md 8.1, "Required tests").

``CASES`` is one row per required case: the quote, the one source it cites, and the verdict.
The same rows print the quote-test table shown to the owner at milestone 1.
"""

import pytest

from second_opinion import pack, quotes

SRC = ("The company\u2019s \u201clong transition\u201d plan \u2014 approved in 2025\u2013 2026 \u2014 covers "
       "Operations & Maintenance costs of\xa0$148 million. Higher delivery rates added $240 million to revenues.")
FOOT = "Net income rose 8.3%(1) in the year, the fifty-first increase* in as many years."
ORD = "The company ranked in the 75 th percentile of its peer group for reliability."
DASH = "Management watches delivery revenues -- revenues less purchased power -- which rose in the year."
PCT = "Delivery revenues showed an increase of 12 percent over the prior year."
GAPPED = ("Storm restoration cost $148 million and the company charged $17 million to expense."
          "\n\n[[GAP]]\n\n"
          "Cash flow from operating activities was $2,310 million, compared with $2,540 million.")
OTHER = "The union contract expires in March 2028 and covers about two thirds of employees."

# (case, quote, cited source text, ok, reason)
CASES = [
    ("curly quotes", 'The company\'s "long transition" plan', SRC, True, "strict"),
    ("en and em dashes", "plan - approved in 2025- 2026 - covers", SRC, True, "strict"),
    ("non-breaking space", "Maintenance costs of $148 million", SRC, True, "strict"),
    ("ampersand entity", "covers Operations &amp; Maintenance costs", SRC, True, "strict"),
    ("added final period", "covers Operations & Maintenance costs of $148 million.", SRC, True, "strict"),
    ("lowered first letter", "higher delivery rates added $240 million", SRC, True, "strict"),
    ("raised first letter", "Covers Operations & Maintenance costs", SRC, True, "strict"),
    ("wrapped in quotation marks", '"Higher delivery rates added $240 million to revenues"', SRC, True, "strict"),
    ("footnote mark", "Net income rose 8.3% in the year, the fifty-first increase in as many years", FOOT,
     False, "loose_only"),
    ("split ordinal 75 th", "ranked in the 75th percentile of its peer group", ORD, False, "loose_only"),
    ("double hyphen", "delivery revenues - revenues less purchased power - which rose", DASH, False, "loose_only"),
    ("percent against %", "an increase of 12% over the prior year", PCT, False, "loose_only"),
    ("spans a gap", "charged $17 million to expense. Cash flow from operating activities", GAPPED,
     False, "not_found"),
    ("spliced from two segments", "Storm restoration cost $148 million, compared with $2,540 million", GAPPED,
     False, "not_found"),
    ("two fragments of one segment", "Storm restoration cost $148 million to expense", GAPPED, False, "not_found"),
    ("XBRL member rendering", "Companyof New York Inc.Member", SRC, False, "xbrl_rendering"),
    ("bare XBRL concept", "us-gaap:Revenues", SRC, False, "too_short"),
    ("XBRL member inside a longer quote", "revenues of Companyof New York Inc.Member rose in the year", SRC,
     False, "xbrl_rendering"),
    ("XBRL concept inside a longer quote", "the us-gaap:Revenues line rose by a large amount", SRC,
     False, "xbrl_rendering"),
    ("ellipsis", "The company's ... covers Operations & Maintenance costs", SRC, False, "ellipsis"),
    ("ellipsis character", "The company\u2019s \u2026 covers Operations & Maintenance costs", SRC, False, "ellipsis"),
    ("gap marker typed in", "expense. [[GAP]] Cash flow from operating activities", GAPPED, False, "gap_marker"),
    ("too short", "costs of $148", SRC, False, "too_short"),
    ("too long", "Higher delivery rates added " + "x" * 300, SRC, False, "too_long"),
    ("from a different source", "Higher delivery rates added $240 million to revenues", OTHER, False, "not_found"),
    ("not in the filing", "Management expects margins to widen next year", SRC, False, "not_found"),
]


@pytest.mark.parametrize("case,quote,source,ok,reason", CASES, ids=[c[0] for c in CASES])
def test_required_case(case, quote, source, ok, reason):
    v = quotes.verify(quote, source)
    assert (v.ok, v.reason) == (ok, reason)
    assert v.reason in quotes.REASONS
    assert (v.span is not None) == ok
    if ok:
        assert v.span in source                      # what is stored is the filing's own text


def test_a_quote_from_a_different_source_id_fails_even_though_the_pack_holds_it():
    p = pack.assemble("NFP", "Northfield Power Holdings, Inc.", "Utilities", "2026-12-29", [
        pack.SourceIn("10-K Item 7", SRC, form="10-K", filed="2026-02-19"),
        pack.SourceIn("10-K Item 1", OTHER, form="10-K", filed="2026-02-19"),
    ])
    quote = "Higher delivery rates added $240 million to revenues"
    by_kind = {m["kind"]: m for m in p.source_map.values()}
    assert quote in p.text
    assert quotes.verify(quote, by_kind["10-K Item 7"]["text"]).ok
    wrong = quotes.verify(quote, by_kind["10-K Item 1"]["text"])
    assert (wrong.ok, wrong.reason) == (False, "not_found")


def test_the_stored_quote_is_the_original_span():
    source = "Costs for Operations &amp; Maintenance rose, the company\u2019s \u201clong\xa0transition\u201d began."
    v = quotes.verify("costs for Operations & Maintenance rose", source)
    assert v.ok and v.span == "Costs for Operations &amp; Maintenance rose"
    v = quotes.verify('the company\'s "long transition" began.', source)
    assert v.ok and v.span == "the company\u2019s \u201clong\xa0transition\u201d began"
    # The map: every normalised character knows where in the original it came from.
    text, spans = quotes.norm_mapped("  A &amp;  B\u200b\u2014C ")
    assert text == "A & B-C" and len(spans) == len(text)
    assert "  A &amp;  B\u200b\u2014C "[spans[2][0]:spans[2][1]] == "&amp;"
    assert spans[3] == (9, 11)                      # the two spaces collapsed into one kept space
    assert quotes.norm_strict("AT&T and R&D") == "AT&T and R&D"        # not entities: left alone


def test_fullwidth_angle_brackets_in_pack_text_still_verify():
    body = "Operating margin was <5% in the quarter and >3% a year earlier, management said."
    p = pack.assemble("NFP", "Northfield", "Utilities", "2026-12-29",
                      [pack.SourceIn("10-Q Part I Item 2", body, form="10-Q", filed="2026-11-05")])
    text = p.source_map["S01"]["text"]
    assert "<" not in text and ">" not in text and "\uff1c5%" in text and "\uff1e3%" in text
    v = quotes.verify("margin was <5% in the quarter and >3% a year earlier", text)
    assert v.ok and v.span == "margin was \uff1c5% in the quarter and \uff1e3% a year earlier"
    assert quotes.verify("margin was \uff1c5% in the quarter and \uff1e3% a year earlier", text).ok


def test_ordinary_prose_is_not_xbrl_junk():
    for prose in ("every member state approved the rule", "a Member of the board resigned",
                  "The context of the decision: rates were set in 2025", "note: revenue rose"):
        assert not quotes.XBRL_JUNK.search(prose), prose
    for junk in ("Companyof New York Inc.Member", "us-gaap:Revenues", "srt:ConsolidatedEntities",
                 "ElectricDeliveryMember", "context: c1", "xbrli"):
        assert quotes.XBRL_JUNK.search(junk), junk


def table() -> str:
    """The quote-test table: strict passes, loose-only cases, refusals."""
    rows = ["| Case | Verdict | Reason |", "|---|---|---|"]
    for case, quote, source, _ok, _reason in CASES:
        v = quotes.verify(quote, source)
        rows.append(f"| {case} | {'pass' if v.ok else 'refused'} | {v.reason} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(table())
