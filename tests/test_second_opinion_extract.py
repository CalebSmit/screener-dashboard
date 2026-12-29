"""Filing HTML to clean text and sections (plan/second-opinion/BUILD-SPEC.md 4.3 and 4.4).

Everything here reads hand-made fixtures under ``tests/fixtures/second_opinion/``. No network.
"""

import difflib
from pathlib import Path

import pytest

from second_opinion import extract

FIX = Path(__file__).resolve().parent / "fixtures" / "second_opinion"


def _doc(name):
    return extract.html_to_text((FIX / name / "primary.htm").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tenk():
    return _doc("tenk")


@pytest.fixture(scope="module")
def tenq():
    return _doc("tenq")


def test_hidden_xbrl_and_scripts_are_dropped(tenk):
    for planted in ("HIDDENFACT-ALPHA", "RESOURCE-BETA", "HIDDEN-DIV-GAMMA", "nested hidden paragraph",
                    "HIDDEN-DIV-DELTA", "SCRIPT-EPSILON", "STYLE-TEXT-THETA", "nfp-20251231",
                    "dei:AmendmentFlag", "0000111111"):
        assert planted not in tenk.text, planted
    # An inline ix: tag outside the header is unwrapped: its text stays.
    assert "were 6,410 in total, as the table shows." in tenk.text
    # The unclosed <p> inside the hidden div did not swallow the rest of the document.
    assert "FORM 10-K" in tenk.text


def test_tables_become_gap_markers(tenk, tenq):
    for cell in ("TABLECELL-ZETA", "NESTED-CELL-ETA", "Companyof New York Inc.Member",
                 "us-gaap:Revenues", "4,812", "1,511"):
        assert cell not in tenk.text, cell
    assert tenk.tables_dropped == 1                  # a nested table is part of the one it sits in
    gap_lines = [ln for ln in tenk.text.split("\n") if ln == extract.GAP]
    assert len(gap_lines) == 1 and tenk.text.count(extract.GAP) == 1
    assert tenq.tables_dropped == 1 and tenq.text.count(extract.GAP) == 1
    assert tenk.chars == len(tenk.text)


def test_entities_and_spaces_are_cleaned(tenk):
    assert "Operations & Maintenance costs" in tenk.text
    assert "&amp;" not in tenk.text and "&#" not in tenk.text
    assert "\xa0" not in tenk.text
    assert "about $5.4 billion over the three years" in tenk.text          # the NBSP became a space
    assert "\u201clong transition\u201d" in tenk.text                       # curly quotes are kept as filed
    assert "after 2030 \u2014 a decline" in tenk.text                       # so is the em dash
    lines = tenk.text.split("\n")
    assert "Table of Contents" not in lines
    assert not [ln for ln in lines if ln.isdigit()]                         # page numbers
    assert not [ln for ln in lines if ln.startswith("Page 10")]
    assert tenk.text.count(extract.GAP) == tenk.tables_dropped              # furniture leaves no gap
    assert "\n\n\n" not in tenk.text and "  " not in tenk.text


def test_sections_take_the_body_not_the_table_of_contents(tenk):
    secs = extract.sections(tenk, "10-K")
    assert list(secs) == ["Item 1", "Item 1A", "Item 3", "Item 7", "Item 9A"]
    opening = {
        "Item 1": "Northfield Power Holdings, Inc. is a holding company",
        "Item 1A": "Our rates are set by regulators",
        "Item 3": "The company and its subsidiary are parties to the proceedings",
        "Item 7": "Net income for common stock was $1,062 million in 2025",
        "Item 9A": "This item covers both registrants.",
    }
    for key, sec in secs.items():
        assert sec.status == "ok" and sec.data_gap is None, key
        assert sec.chars > 2000 and sec.chars == len(sec.text), key
        assert sec.candidates == 2, key                    # the contents line and the body heading
        assert opening[key] in sec.text, key
    # Headings written with an em dash, a colon and capitals, and with non-breaking spaces.
    assert secs["Item 3"].text.startswith("Item 3 \u2014 Legal Proceedings")
    assert secs["Item 9A"].text.startswith("ITEM 9A: CONTROLS AND PROCEDURES")
    assert secs["Item 1"].text.startswith("Item 1. Business")
    # Each slice stops at its end heading.
    assert "Item 1A. Risk Factors" not in secs["Item 1"].text
    assert "Unresolved Staff Comments" not in secs["Item 1A"].text
    assert "Mine Safety" not in secs["Item 3"].text
    assert "Quantitative and Qualitative" not in secs["Item 7"].text
    assert "Other Information" not in secs["Item 9A"].text


def test_short_or_pointer_sections_are_marked(tenk, tenq):
    pointer = (
        "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations\n\n"
        "The information required by this item is incorporated by reference to the section headed "
        "Management's Discussion and Analysis in the 2025 Annual Report to Shareholders, which is filed "
        "as Exhibit 13 to this report.\n\n"
        "Item 7A. Quantitative and Qualitative Disclosures About Market Risk\n\nSee Exhibit 13.")
    sec = extract.sections(extract.Document(pointer, 0, len(pointer)), "10-K")["Item 7"]
    assert 250 < sec.chars < 400
    assert sec.status == "mdna_not_in_primary_doc"       # checked before the 2,000-character floor
    assert sec.data_gap == "code: 10-K Item 7 (MD&A) is incorporated by reference; not in the primary document"

    short = ("Item 7. Management\u2019s Discussion and Analysis\n\nResults improved in the year.\n\n"
             "Item 8. Financial Statements\n\nThey follow.")
    sec = extract.sections(extract.Document(short, 0, len(short)), "10-K")["Item 7"]
    assert sec.status == "missing"
    assert sec.data_gap == "code: 10-K Item 7 not found in the primary document"
    absent = extract.sections(extract.Document("Nothing here.", 0, 13), "10-K")["Item 3"]
    assert (absent.status, absent.chars, absent.candidates) == ("missing", 0, 0)
    assert absent.data_gap == "code: 10-K Item 3 not found in the primary document"

    q = extract.sections(tenq, "10-Q")
    assert list(q) == ["Part I Item 2", "Part II Item 1", "Part II Item 1A"]
    assert q["Part I Item 2"].status == "ok" and q["Part I Item 2"].chars > 2000
    assert q["Part II Item 1"].status == "ok" and "dismissed the purported class action" in q["Part II Item 1"].text
    risk = q["Part II Item 1A"]
    assert 300 <= risk.chars < 2000 and "Annual Report on Form 10-K" in risk.text
    assert risk.status == "pointer" and risk.data_gap is None
    tiny = "Item 1A. Risk Factors\n\nSee our Annual Report on Form 10-K.\n\nItem 2. Unregistered Sales"
    sec = extract.sections(extract.Document(tiny, 0, len(tiny)), "10-Q")["Part II Item 1A"]
    assert sec.status == "missing"                       # a pointer under 300 characters
    assert sec.data_gap == "code: 10-Q Part II Item 1A not found in the primary document"

    # A cross-reference inside a paragraph does not end a section: patterns are anchored at line start.
    secs = extract.sections(tenk, "10-K")
    assert "as discussed in Item 7 below" in secs["Item 1"].text
    assert "see Item 1A for the risks" in secs["Item 1"].text
    assert "The company competes with no other utility" in secs["Item 1"].text      # the paragraph after both
    assert "see Item 8, note 4." in secs["Item 7"].text
    assert "The common dividend was raised by 3.6%" in secs["Item 7"].text


def test_item1a_change_marking(tenk):
    current = extract.sections(tenk, "10-K")["Item 1A"].text
    prior = extract.sections(_doc("prior_tenk"), "10-K")["Item 1A"].text
    marks = extract.item1a_marks(current, prior)
    paras = extract.paragraphs(current)
    assert [m["index"] for m in marks] == list(range(len(paras)))
    assert [m["chars"] for m in marks] == [len(p) for p in paras]
    by_start = {p[:28]: m for p, m in zip(paras, marks)}
    assert by_start["Our rates are set by regulat"]["status"] == "same"
    assert by_start["We depend on access to the c"]["status"] == "same"
    edited = by_start["Storms and other severe weat"]
    assert edited["status"] == "changed" and extract.NEW_BELOW <= edited["ratio"] < extract.SAME_FROM
    added = by_start["A data centre customer accou"]
    assert added["status"] == "new" and added["ratio"] < extract.NEW_BELOW
    assert sorted({m["status"] for m in marks}) == ["changed", "new", "same"]
    assert (extract.NEW_BELOW, extract.SAME_FROM) == (0.60, 0.90)

    # Why autojunk=False: with the default, the edited paragraph would read as new.
    a = next(p for p in paras if p.startswith("Storms and other severe"))
    b = next(p for p in extract.paragraphs(prior) if p.startswith("Storms and other severe"))
    assert len(a) > 200
    assert difflib.SequenceMatcher(None, a, b).ratio() < extract.NEW_BELOW
    assert edited["ratio"] == round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 4)

    # A paragraph with no prior candidate within 40% of its length is new; bare gap lines are not paragraphs.
    assert extract.item1a_marks("A short line.", "x" * 500)[0]["status"] == "new"
    assert extract.paragraphs("one\n\n[[GAP]]\n\n\n two \n\n") == ["one", "two"]


def test_the_form_is_read_from_the_cover(tenk, tenq):
    assert extract.detect_form(tenk.text) == "10-K"
    assert extract.detect_form(tenq.text) == "10-Q"
    release = _doc("release")
    assert extract.detect_form(release.text) == "8-K EX-99.1"
    assert extract.detect_form("An ordinary page.") is None
    sec = extract.sections(release, "8-K EX-99.1")["Release"]
    assert sec.status == "ok" and sec.text == release.text and sec.chars > 2000
    with pytest.raises(ValueError):
        extract.sections(release, "8-K")


def test_a_table_holding_only_a_heading_is_kept_as_the_heading():
    """Some filers set every Item heading as a two-cell table. Dropped with the tables, no section is found."""
    def body(n):
        return "".join(f"<p>Sentence {i} of the section, long enough to be prose and not a pointer.</p>" for i in range(n))
    html = ("<html><body><p>FORM 10-K</p>"
            "<table><tr><td>Item&#160;1A.</td><td><b>Risk Factors</b></td></tr></table>" + body(40)
            + "<table><tr><td>Item 1B.</td><td>Unresolved Staff Comments</td></tr></table><p>None.</p>"
            + "<table><tr><td>Item 7.</td><td>Management\u2019s Discussion and Analysis</td></tr></table>" + body(40)
            + "<table><tr><td>Revenue</td><td>1,344.0</td></tr><tr><td>Item 7 total</td><td>9</td></tr></table>"
            + "<table><tr><td>Item 7A.</td><td>Quantitative and Qualitative Disclosures</td></tr></table><p>None.</p>"
            + "<table><tr><td>PART II</td></tr></table>"
            + "<table><tr><td>Item 9A. " + "long cell text " * 20 + "</td></tr></table>"
            + "</body></html>")
    doc = extract.html_to_text(html)
    lines = doc.text.split("\n")
    assert "Item 1A. Risk Factors" in lines and "Item 7. Management\u2019s Discussion and Analysis" in lines
    assert "PART II" in lines
    assert doc.tables_dropped == 2 and doc.text.count(extract.GAP) == 2      # the figures and the long one still go
    assert "1,344.0" not in doc.text and "long cell text" not in doc.text
    got = extract.sections(doc, "10-K")
    assert got["Item 1A"].status == "ok" and got["Item 7"].status == "ok"
    assert got["Item 1A"].text.startswith("Sentence 0") or "Sentence 0 of the section" in got["Item 1A"].text
    assert "Unresolved" not in got["Item 1A"].text
    # A hidden block inside a table never becomes a heading.
    hidden = "<table><tr><td><script>Item 7. x</script></td><td>12</td></tr></table>"
    assert extract.html_to_text(hidden).text == extract.GAP


def test_a_heading_may_name_its_part_first():
    body = "".join(f"<p>Sentence {i} of the section, long enough to be prose and not a pointer.</p>" for i in range(40))
    html = ("<html><body><p>FORM 10-Q</p><p>Part I. Item 1. Consolidated Financial Statements</p><p>Notes.</p>"
            "<p>Part I. Item 2. Management\u2019s Discussion and Analysis of Financial Condition</p>" + body
            + "<p>Part I. Item 3. Quantitative and Qualitative Disclosures About Market Risk</p><p>None.</p>"
            "<p>PART II \u2014 Item 1. Legal Proceedings</p>" + body[:900]
            + "<p>Part II, Item 1A. Risk Factors</p>" + body + "<p>Part II. Item 2. Unregistered Sales</p></body></html>")
    got = extract.sections(extract.html_to_text(html), "10-Q")
    assert [got[k].status for k in ("Part I Item 2", "Part II Item 1", "Part II Item 1A")] == ["ok", "ok", "ok"]
    assert "Market Risk" not in got["Part I Item 2"].text and "Unregistered" not in got["Part II Item 1A"].text
    # A sentence that merely mentions a part and an item mid-line is still not a heading.
    prose = "<p>FORM 10-Q</p><p>See the risks described in Part II, Item 1A. Risk Factors of this report.</p>"
    assert extract.sections(extract.html_to_text(prose), "10-Q")["Part II Item 1A"].candidates == 0
