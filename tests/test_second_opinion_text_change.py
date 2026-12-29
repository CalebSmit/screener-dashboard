"""What changed against a year earlier (plan/second-opinion/BUILD-SPEC.md 4.6)."""

from second_opinion import extract, numbers, text_change, words
from tests.so_fakes import fixture, para

TOPICS = ["Weather events may damage the distribution network", "Fuel cost recovery depends on regulators",
          "Cyber attacks could disrupt grid operations", "Interest rates affect the cost of capital",
          "Pension obligations may require more funding", "Storm restoration costs may not be recovered"]


def _tenk(titles, lead="b"):
    body = "".join(f"<p><{lead}>{t}</{lead}></p><p>{t.lower()} and the company describes it at length here.</p>"
                   for t in titles)
    return f"<html><body><p>ITEM 1A. RISK FACTORS</p>{body}</body></html>"


def _item1a(titles):
    return "\n\n".join(f"{t}\n\n{t.lower()} and the company describes it at length here." for t in titles)


def test_similarity_identical_and_disjoint():
    a = "Revenue rose on higher volumes and the company repaid debt."
    same = text_change.similarity(a, a)
    assert same["cos_tf"] == 1.0 and same["jaccard"] == 1.0 and same["words_a"] == same["words_b"] == 10
    none = text_change.similarity(a, "Quarterly dividends were unchanged")
    assert none["cos_tf"] == 0 and none["jaccard"] == 0
    assert text_change.similarity("", "") == {"cos_tf": 0.0, "jaccard": 0.0, "words_a": 0, "words_b": 0}
    part = text_change.similarity("alpha beta gamma", "alpha beta delta")
    assert 0 < part["jaccard"] == 0.5 and round(part["cos_tf"], 4) == 0.6667
    assert text_change.similarity("Revenue 2026: 1,344.0", "revenue")["cos_tf"] == 1.0        # words only


def test_rf_diff_one_added_one_removed():
    prior, cur = TOPICS[:5], TOPICS[1:5] + [TOPICS[5]]
    for lead in ("b", "strong", "i", "em"):
        heads = text_change.rf_headings(_tenk(cur, lead), _item1a(cur))
        assert heads == cur
    styled = "".join(f'<p><span style="FONT-WEIGHT: 700">{t}</span></p><p>body text for it</p>' for t in cur)
    assert text_change.rf_headings(styled, _item1a(cur)) == cur
    d = text_change.rf_diff(cur, prior)
    assert d == {"added": 1, "removed": 1, "total": 5, "added_titles": [TOPICS[5]], "basis": "headings",
                 "data_gap": None}
    # A bold run outside Item 1A, one too short and one too long are not headings.
    html = _tenk(cur) + "<p><b>Selected Financial Data for the Five Years</b></p><p><b>Short one</b></p>"
    assert text_change.rf_headings(html + f"<b>{'x' * 401}</b>", _item1a(cur) + "\n\n" + "x" * 401) == cur


def test_reworded_heading_is_not_added():
    prior = TOPICS[:5]
    cur = ["Severe weather events may damage the distribution network"] + TOPICS[1:5]     # ratio at least 0.80
    d = text_change.rf_diff(cur, prior)
    assert d["added"] == 0 and d["removed"] == 0 and d["added_titles"] == []
    assert text_change._best(cur[0], prior) >= 0.80 > text_change._best(TOPICS[5], prior)


def test_few_headings_fall_back_to_paragraph_marks():
    marks = [{"index": 0, "status": "new"}, {"index": 1, "status": "same"}, {"index": 2, "status": "new"},
             {"index": 3, "status": "changed"}]
    d = text_change.rf_diff(TOPICS[:4], TOPICS[:6], marks=marks)        # four headings: under five
    assert d == {"added": 2, "removed": None, "total": 4, "added_titles": [], "basis": "paragraphs",
                 "data_gap": text_change.HEADINGS_FALLBACK_GAP}
    assert d["data_gap"] == "code: Item 1A headings not parsed; paragraph marks used"
    assert text_change.rf_diff(TOPICS[:6], TOPICS[:2])["basis"] == "paragraphs"
    assert text_change.rf_diff([], [])["added"] is None                 # no marks either: unknown, not zero
    cur = {"html": "<p>no bold here</p>", "item1a": "plain", "filed": "2026-02-19", "marks": marks}
    tc = text_change.record({"form": "10-K", "accession": "a", "period": "2025-12-31", "text": "x y", "sections": {}},
                            {"accession": "b", "text": "x y", "sections": {}}, (cur, {"html": "", "item1a": ""}))
    assert tc.rf_added == 2 and tc.rf_removed is None and tc.rf_basis == "paragraphs"
    assert tc.data_gaps == [text_change.HEADINGS_FALLBACK_GAP]
    assert "2 risk-factor paragraphs new against the prior 10-K." in text_change.fact_line(tc)


def test_q_update_cases():
    assert text_change.q_update("") is None and text_change.q_update(None) is None and text_change.q_update("  ") is None
    assert text_change.q_update("There have been no material changes to the risk factors in our Form 10-K.") is False
    assert text_change.q_update("There have not been any material changes from the Annual Report.") is False
    assert text_change.q_update(para(1000, "risk")) is True                               # a 6,000-character section
    assert len(para(1000, "risk")) > 6000
    long_no_change = "There have been no material changes except as follows. " + para(400, "new")
    assert len(long_no_change) > 1500 and text_change.q_update(long_no_change) is True
    assert text_change.q_update("A new tariff risk is described below.") is True


def test_tables_do_not_change_similarity():
    with_table = fixture("tenk")
    assert "<table" in with_table
    start, end = with_table.index("<table"), with_table.index("</table>") + len("</table>")
    without = with_table[:start] + with_table[end:]
    a, b = extract.html_to_text(with_table), extract.html_to_text(without)
    assert a.tables_dropped == 1 and b.tables_dropped == 0
    s = text_change.similarity(a.text, b.text)
    assert s["cos_tf"] == 1.0 and s["words_a"] == s["words_b"]
    other = "<table><tr><td>Totally different numbers 123 and words zebra</td></tr></table>"
    assert text_change.similarity(a.text, extract.html_to_text(without + other).text)["cos_tf"] == 1.0
    assert text_change._GAP_MARK == extract.GAP


def _tc(**kw):
    base = dict(form="10-Q", accession="0000111111-26-000048", comp_accession="0000111111-25-000048",
                period="2026-09-30", cos_tf_doc=0.912, rf_10q_updated=True, rf_added=2, rf_removed=1, rf_total=30,
                rf_basis="headings", rf_tenk_filed="2026-02-19")
    base.update(kw)
    return text_change.TextChange(**base)


def test_fact_line_passes_word_and_number_checks():
    line = text_change.fact_line(_tc(ref_pctile_doc=31, ref_period="Jul-Nov 2026"))
    assert line == ("What changed, 10-Q for the quarter ended 2026-09-30 against the same quarter a year earlier: "
                    "word-use similarity 0.912 (a lower number means more change; 31st percentile of S&P 500 10-Qs "
                    "filed Jul-Nov 2026). Risk factors updated in this 10-Q: yes. 10-K filed 2026-02-19: "
                    "2 risk-factor headings added and 1 removed against the prior 10-K.")
    plain = text_change.fact_line(_tc())                                 # no reference yet: no base rate is claimed
    assert "percentile" not in plain and "(a lower number means more change)." in plain
    for ln in (line, plain, text_change.fact_line(_tc(form="10-K", rf_10q_updated=None, period="2025-12-31",
                                                      rf_added=1, rf_removed=0))):
        assert words.find_banned(ln) == [] and numbers.check(ln, ln).ok, ln
        assert "predict" not in ln.lower() and "return" not in ln.lower()
    tenk = text_change.fact_line(_tc(form="10-K", rf_10q_updated=None, period="2025-12-31", rf_added=1, rf_removed=0))
    assert tenk.startswith("What changed, 10-K for the fiscal year ended 2025-12-31 against the prior year's 10-K: ")
    assert tenk.endswith("1 risk-factor heading added and 0 removed against the prior 10-K.")
    assert text_change.fact_line(text_change.TextChange(form="10-Q")) == ""          # parts with no value are left out
    assert text_change.fact_line(_tc(cos_tf_doc=None, rf_added=None)) == "Risk factors updated in this 10-Q: yes."
    assert text_change._percentile(0.5, [0.1, 0.2, 0.9, 0.95]) == 50 and text_change._percentile(0.5, []) is None


def test_record_reads_both_filings():
    scored = {"form": "10-Q", "accession": "s", "period": "2026-09-30", "text": "alpha beta gamma delta",
              "sections": {"Part I Item 2": "alpha beta", "Part II Item 1A": "no material changes"}}
    comp = {"form": "10-Q", "accession": "c", "text": "alpha beta gamma epsilon",
            "sections": {"Part I Item 2": "alpha beta", "Part II Item 1A": "gamma"}}
    cur = {"html": _tenk(TOPICS[1:6]), "item1a": _item1a(TOPICS[1:6]), "filed": "2026-02-19", "marks": []}
    prior = {"html": _tenk(TOPICS[:5]), "item1a": _item1a(TOPICS[:5])}
    tc = text_change.record(scored, comp, (cur, prior), ref={"values": [0.5, 0.6, 0.9], "period": "Jul-Nov 2026"})
    assert (tc.cos_tf_doc, tc.jaccard_doc, tc.cos_tf_mdna, tc.cos_tf_1a) == (0.75, 0.6, 1.0, 0.0)
    assert tc.comp_accession == "c" and tc.rf_10q_updated is False and tc.ref_pctile_doc == 67
    assert (tc.rf_added, tc.rf_removed, tc.rf_total, tc.added_titles) == (1, 1, 5, [TOPICS[5]])
    assert text_change.added_headings_text(tc) == TOPICS[5] and tc.data_gaps == []
    assert text_change.TextChange(**tc.as_dict()) == tc                          # round-trips through the cache
    alone = text_change.record(scored, None)
    assert alone.cos_tf_doc is None and alone.data_gaps == ["code: no comparison filing a year earlier"]
    assert alone.rf_10q_updated is False and alone.rf_added is None
    many = text_change.record(scored, comp, ({"html": _tenk([f"{t} number {i}" for i, t in enumerate(TOPICS * 2)]),
                                              "item1a": _item1a([f"{t} number {i}" for i, t in enumerate(TOPICS * 2)]),
                                              "filed": "2026-02-19"},
                                             {"html": _tenk(["Entirely unrelated heading about nothing %d" % i
                                                             for i in range(5)]),
                                              "item1a": _item1a(["Entirely unrelated heading about nothing %d" % i
                                                                 for i in range(5)])}))
    assert many.rf_added == 12 and len(many.added_titles) == 5                   # at most five titles are carried


def test_extractor_version_unchanged():
    assert extract.EXTRACTOR_VERSION == "1"        # 4.6 parses bold runs itself; html_to_text was not touched
    assert "<b>" not in extract.html_to_text("<p><b>Bold heading here</b> text</p>").text
