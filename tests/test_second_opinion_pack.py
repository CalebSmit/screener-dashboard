"""The pure layer of the evidence pack (plan/second-opinion/BUILD-SPEC.md section 5).

Every test builds its own ``SourceIn``s by hand. No file, no network, no clock.
"""

import re

import pytest

from second_opinion import models, pack, quotes, settings
from second_opinion.extract import EXTRACTOR_VERSION, GAP, paragraphs

TEXT = "Plain filing prose for this source, long enough to read as a paragraph."


def _src(kind, text=TEXT, **kw):
    return pack.SourceIn(kind, text, **kw)


def _assemble(sources, **kw):
    return pack.assemble("NFP", "Northfield Power Holdings, Inc.", "Utilities", "2026-12-29", sources, **kw)


def test_source_ids_follow_the_order_table():
    kinds = list(pack.ORDER)
    assert list(settings.SECTION_CAPS) == kinds and len(kinds) == 15       # one list of keys, fifteen kinds
    assert set(pack.SPEAKER) == set(pack.SECTION_NAME) == set(kinds)
    assert set(pack.SPEAKER.values()) <= set(models.SPEAKERS)
    p = _assemble([_src(k, f"{TEXT} [{k}]") for k in reversed(kinds)])     # handed over backwards
    ids = list(p.source_map)
    assert ids == [f"S{i:02d}" for i in range(1, 16)]
    assert all(re.fullmatch(models.SOURCE_ID_PATTERN, i) for i in ids)
    assert [p.source_map[i]["kind"] for i in ids] == kinds
    got = [m["kind"] for m in p.source_map.values()]
    assert got.index("10-K Item 3") + 1 == got.index("10-Q Part II Item 1")   # Item 3 first within order 8
    assert re.findall(r'<source id="(S\d\d)"', p.text) == ids
    for sid, m in p.source_map.items():
        assert set(m) == {"form", "filed", "period", "section", "speaker", "accession", "url", "label", "kind", "text"}
        assert f"\n{m['text']}\n</source>" in p.text                        # the exact body the model reads
    assert p.chars == len(p.text) and p.data_gaps == [] and p.dropped_sources == []
    assert p.text.startswith('<evidence_pack ticker="NFP" company="Northfield Power Holdings, Inc." '
                             'sector="Utilities" built="2026-12-29">\n')
    assert p.text.endswith("\n</evidence_pack>")
    # An empty source is left out, and an unknown kind is an error rather than a silent drop.
    assert list(_assemble([_src("10-K Item 7"), _src("10-K Item 1", "  \n ")]).source_map) == ["S01"]
    with pytest.raises(ValueError):
        _assemble([_src("10-K Item 99")])


def test_source_tag_and_label_shapes():
    p = _assemble([
        _src("10-Q Part I Item 2", form="10-Q", filed="2026-11-05", period="Q3 2026",
             accession="0000111111-26-000031", url="https://www.sec.gov/Archives/edgar/data/111111/x.htm"),
        _src("facts", period="to 2026-09-30"),
        _src("Release", filed="2026-11-04"),
        _src("10-K Item 1A new_changed", form="10-K", filed="2026-02-19"),
    ])
    assert ('<source id="S01" form="computed" period="to 2026-09-30" section="Computed facts" '
            'speaker="computed_from_xbrl">') in p.text
    assert ('<source id="S02" form="10-Q" period="Q3 2026" filed="2026-11-05" section="Part I Item 2 MD&A" '
            'speaker="management_mdna">') in p.text
    labels = [m["label"] for m in p.source_map.values()]
    assert labels == ["Computed facts", "10-Q filed Nov 5, 2026, Part I Item 2",
                      "10-K filed Feb 19, 2026, Item 1A (new or changed)",
                      "8-K filed Nov 4, 2026, Exhibit 99.1 (earnings release)"]
    assert p.source_map["S02"]["accession"] == "0000111111-26-000031"
    assert p.source_map["S03"]["section"] == "Item 1A Risk Factors (new or changed since prior 10-K)"


def test_pack_labels_new_kinds():
    assert pack.ORDER["text_change"] == 1.5 and pack.ORDER["10-K Item 1A added_headings"] == 2.5
    tc = _src("text_change")
    assert pack.label(tc) == "What changed vs a year earlier"              # a kind with no space is not split
    added = _src("10-K Item 1A added_headings", form="10-K", filed="2026-02-19")
    assert pack.label(added) == "10-K filed Feb 19, 2026, Item 1A headings added since prior 10-K"
    p = _assemble([added, tc])
    assert [(m["kind"], m["section"], m["speaker"]) for m in p.source_map.values()] == [
        ("text_change", "What changed", "computed_from_filing_text"),
        ("10-K Item 1A added_headings", "Risk-factor headings added", "risk_factors")]
    assert "computed_from_filing_text" in models.SPEAKERS
    assert pack.label(_src("insider")) == "Insider transactions"


def test_prepared_remarks_kind_sorts_at_4_5():
    assert pack.ORDER["Release"] < pack.ORDER["Prepared remarks"] == 4.5 < pack.ORDER["10-K Item 7"]
    assert settings.SECTION_CAPS["Prepared remarks"] == settings.PREPARED_REMARKS_CAP == 15_000
    assert "prepared_remarks" in models.SPEAKERS
    p = _assemble([_src("10-K Item 7", form="10-K", filed="2026-02-19"),
                   _src("Prepared remarks", filed="2026-11-04", exhibit="99.2"),
                   _src("Release", filed="2026-11-04")])
    assert [m["kind"] for m in p.source_map.values()] == ["Release", "Prepared remarks", "10-K Item 7"]
    remarks = p.source_map["S02"]
    assert remarks["label"] == "8-K filed Nov 4, 2026, Exhibit 99.2 (prepared remarks)"
    assert (remarks["section"], remarks["speaker"]) == ("Prepared remarks", "prepared_remarks")
    assert ('<source id="S02" form="8-K" filed="2026-11-04" section="Prepared remarks" '
            'speaker="prepared_remarks">') in p.text
    long = "\n\n".join(f"Paragraph {i:03d} of the prepared remarks. " + "word " * 60 for i in range(80))
    trimmed = _assemble([_src("Prepared remarks", long, filed="2026-11-04", exhibit="99.3")])
    assert len(trimmed.source_map["S01"]["text"]) <= 15_000
    assert trimmed.data_gaps == ["code: 8-K filed Nov 4, 2026, Exhibit 99.3 (prepared remarks) trimmed to 15,000 "
                                 "characters (head and tail kept)"]


def test_angle_brackets_become_fullwidth_and_verify():
    body = "Leverage stayed <3.0x and coverage >4.5x through the year, management said in the filing."
    p = _assemble([_src("10-K Item 7", body, form="10-K", filed="2026-02-19")])
    text = p.source_map["S01"]["text"]
    assert text == body.replace("<", "\uff1c").replace(">", "\uff1e") and len(text) == len(body)
    # No source text can open or close a tag: the only angle brackets left are the pack's own markup.
    assert sorted(set(re.findall(r"</?([a-z_]+)", p.text))) == ["evidence_pack", "source"]
    v = quotes.verify("Leverage stayed <3.0x and coverage >4.5x through the year", text)
    assert v.ok and v.reason == "strict"
    assert quotes.norm_strict(text) == quotes.norm_strict(body)             # NFKC maps them back
    assert "&lt;" not in p.text and "&amp;" not in p.text                    # no entity or JSON encoding


def test_trimming_keeps_whole_paragraphs_around_one_gap():
    paras = [f"Paragraph {i:02d}. " + "filler " * 12 + "end." for i in range(40)]
    text = "\n\n".join(paras)
    cap = 1000
    out, trimmed = pack.trim(text, cap)
    assert trimmed and len(out) <= cap and out.count(GAP) == 1
    head, tail = out.split(f"\n\n{GAP}\n\n")
    kept_head, kept_tail = paragraphs(head), paragraphs(tail)
    assert kept_head == paras[:len(kept_head)] and kept_tail == paras[-len(kept_tail):]    # whole, in order
    budget = cap - len(GAP) - 4
    assert len(head) <= int(budget * 0.70) < len(head) + len(paras[len(kept_head)]) + 2     # about 70% before
    assert len(tail) <= budget - len(head) < len(tail) + len(paras[-len(kept_tail) - 1]) + 2  # the rest after
    assert len(kept_head) > len(kept_tail) >= 1
    # At or under the cap, and with no cap, nothing changes.
    assert pack.trim(text, len(text)) == (text, False)
    assert pack.trim(text, None) == (text, False)
    # A paragraph too long for the room is cut at a space, head and tail alike, and never overlaps.
    one = "word " * 400
    out, trimmed = pack.trim(one.strip(), 300)
    head, tail = out.split(f"\n\n{GAP}\n\n")
    assert trimmed and len(out) <= 300 and not head.endswith(" ") and set(head.split()) == {"word"}
    assert set(tail.split()) == {"word"} and len(head) + len(tail) < len(one)
    for cap in (60, 137, 500, 999, 2500):
        assert len(pack.trim(text, cap)[0]) <= cap


def test_a_trim_keeps_each_table_marker_in_its_place():
    paras = [f"Paragraph {i:02d}. " + "filler " * 12 + "end." for i in range(40)]
    paras.insert(1, GAP)                                               # a table sat between paragraphs 0 and 1
    out, trimmed = pack.trim("\n\n".join(paras), 1000)
    assert trimmed and len(out) <= 1000 and out.count(GAP) == 2
    assert out.startswith(f"{paras[0]}\n\n{GAP}\n\n{paras[2]}")
    across = paras[0][-30:] + " " + paras[2][:30]
    assert quotes.verify(across, out).ok is False                      # a quote cannot run across the table


def test_a_trim_is_recorded_as_a_code_data_gap():
    text = "\n\n".join(f"Paragraph {i:03d}. " + "filler " * 40 + "end." for i in range(60))
    p = _assemble([_src("10-K Item 3", text, form="10-K", filed="2026-02-19")])
    body = p.source_map["S01"]["text"]
    cap = settings.SECTION_CAPS["10-K Item 3"]                              # set from measurement at milestone 2
    assert len(text) > cap >= len(body) and body.count(GAP) == 1
    assert p.data_gaps == [f"code: 10-K filed Feb 19, 2026, Item 3 trimmed to {cap:,} characters (head and tail kept)"]
    untrimmed = _assemble([_src("facts", text), _src("insider", text)])     # a cap of None is never trimmed
    assert [m["text"] for m in untrimmed.source_map.values()] == [text, text] and untrimmed.data_gaps == []


def test_pack_cap_counts_markup_and_drops_from_the_bottom():
    sources = [_src("facts", "Fact line. " * 20), _src("10-K Item 7", "Discussion. " * 60, form="10-K", filed="2026-02-19"),
               _src("10-K Item 9A", "Controls. " * 60, form="10-K", filed="2026-02-19"),
               _src("10-K Item 1", "Business. " * 60, form="10-K", filed="2026-02-19")]
    full = _assemble(sources, flags=["Late-filing notice NT 10-Q filed 2026-11-15."])
    assert full.chars == len(full.text) and full.dropped_sources == []
    body_chars = sum(len(m["text"]) for m in full.source_map.values())
    assert full.chars > body_chars                                           # the markup is counted
    cap = full.chars - 1                                                     # one character too small
    p = _assemble(sources, flags=["Late-filing notice NT 10-Q filed 2026-11-15."], pack_cap=cap)
    assert p.chars == len(p.text) <= cap
    assert [m["kind"] for m in p.source_map.values()] == ["facts", "10-K Item 7", "10-K Item 9A"]
    assert p.dropped_sources == ["10-K filed Feb 19, 2026, Item 1"]
    assert p.data_gaps == [f"code: 10-K filed Feb 19, 2026, Item 1 left out to keep the pack under {cap:,} characters"]
    assert "F1: Late-filing notice NT 10-Q filed 2026-11-15." in p.text      # flags are never dropped
    # A cap that the text of the sources alone would meet, but not with markup, still drops one.
    assert _assemble(sources, pack_cap=body_chars + 50).dropped_sources != []
    tiny = _assemble(sources, pack_cap=10)
    assert tiny.source_map == {} and len(tiny.dropped_sources) == 4
    # Ids are renumbered after a drop, and at most nine flags are written.
    assert list(p.source_map) == ["S01", "S02", "S03"]
    many = _assemble(sources, flags=[f"Flag {i}." for i in range(1, 13)])
    assert "F9: Flag 9." in many.text and "F10" not in many.text


def test_the_pack_cap_takes_filing_text_before_the_codes_own_lines():
    sources = [_src("facts", "Fact line. " * 10), _src("10-K Item 7", "Discussion. " * 60, form="10-K", filed="2026-02-19"),
               _src("10-K Item 1", "Business. " * 60, form="10-K", filed="2026-02-19"),
               _src("insider", "Open-market purchases: 0.")]
    full = _assemble(sources)
    p = _assemble(sources, pack_cap=full.chars - 1)
    assert [m["kind"] for m in p.source_map.values()] == ["facts", "10-K Item 7", "insider"]
    assert p.dropped_sources == ["10-K filed Feb 19, 2026, Item 1"]
    # Only when no filing text is left do the code's own lines go, still from the bottom.
    assert _assemble(sources, pack_cap=10).dropped_sources[-2:] == ["Insider transactions", "Computed facts"]


def test_combined_filer_only_with_two_registrants():
    two = ["Northfield Power Holdings, Inc.", "Northfield Power Company of New York, Inc."]
    p = _assemble([_src("facts")], registrants=two)
    assert p.combined_filer is True
    assert p.text.split("\n")[0].endswith(' built="2026-12-29" combined_filer="true">')
    assert p.text.split("\n")[1] == "<registrants>" + "; ".join(two) + "</registrants>"
    for names in ([], two[:1]):
        p = _assemble([_src("facts")], registrants=names)
        assert p.combined_filer is False and "combined_filer" not in p.text and "<registrants>" not in p.text


def test_no_prior_year_marks_puts_the_whole_item_1a_at_order_9():
    risk = "\n\n".join(f"Risk paragraph {i}. " + "detail " * 30 for i in range(5))
    cur = _src("10-K Item 1A", risk, form="10-K", filed="2026-02-19")
    whole = pack.item1a_sources(cur, [])
    assert [(s.kind, s.text) for s in whole] == [("10-K Item 1A unchanged", risk)]
    p = _assemble(whole + [_src("10-K Item 3", form="10-K", filed="2026-02-19"), _src("10-K Item 1")])
    assert [m["kind"] for m in p.source_map.values()] == ["10-K Item 3", "10-K Item 1A unchanged", "10-K Item 1"]
    assert pack.ORDER["10-K Item 1A unchanged"] == 9
    assert p.source_map["S02"]["section"] == "Item 1A Risk Factors"
    assert not [m for m in p.source_map.values() if m["kind"] == "10-K Item 1A new_changed"]   # order 3 is empty
    # With marks, new and changed paragraphs go first as their own source.
    marks = [{"index": i, "status": s, "ratio": 0.0, "chars": 0}
             for i, s in enumerate(["same", "changed", "new", "same", "same"])]
    split = pack.item1a_sources(cur, marks)
    assert [s.kind for s in split] == ["10-K Item 1A new_changed", "10-K Item 1A unchanged"]
    paras = paragraphs(risk)
    assert split[0].text == "\n\n".join(paras[1:3]) and split[1].text == "\n\n".join([paras[0]] + paras[3:])
    assert split[0].filed == "2026-02-19" and split[0].form == "10-K"


def test_vintage_changes_on_a_material_accession_and_not_on_a_routine_one():
    used = ["0000111111-26-000007", "0000111111-26-000031", "0000111111-26-000030"]
    as_of = "2026-12-29"
    routine = [
        {"accession": "0000111111-26-000040", "form": "4", "filed": "2026-12-01", "items": ""},
        {"accession": "0000111111-26-000041", "form": "8-K", "filed": "2026-12-02", "items": "7.01,9.01"},
        {"accession": "0000111111-26-000042", "form": "8-K", "filed": "2026-06-02", "items": "5.07"},
        {"accession": "0000111111-26-000043", "form": "8-K", "filed": "2026-12-03", "items": "8.01"},
        {"accession": "0000111111-26-000044", "form": "8-K", "filed": "2026-08-01", "items": "2.02,9.01"},
        {"accession": "0000111111-26-000045", "form": "CORRESP", "filed": "2026-08-01", "items": ""},
    ]
    base = pack.material_accessions(used, [], as_of)
    assert base == sorted(used)
    assert pack.material_accessions(used, routine, as_of) == base            # a Form 4 or 7.01 8-K changes nothing
    v0 = pack.vintage(base)
    assert re.fullmatch(r"[0-9a-f]{12}", v0) and pack.vintage(list(reversed(base))) == v0

    def with_filing(form, filed, items=""):
        f = {"accession": "0000111111-26-000099", "form": form, "filed": filed, "items": items}
        return pack.material_accessions(used, routine + [f], as_of)

    officer = with_filing("8-K", "2026-12-10", "5.02,9.01")
    assert "0000111111-26-000099" in officer and pack.vintage(officer) != v0
    assert with_filing("8-K", "2025-12-10", "5.02") == base                  # 12-month lookback, 384 days old
    assert with_filing("8-K", "2025-12-10", "4.02") != base                  # 24 months for a 4.02
    assert with_filing("8-K", "2025-06-10", "2.05") != base                  # 24 months: not a flag item
    assert with_filing("8-K", "2024-12-10", "2.06") == base                  # older than 24 months
    assert with_filing("NT 10-Q", "2025-11-15") != base and with_filing("NT 10-K/A", "2025-03-20") != base
    assert with_filing("NT 10-Q", "2024-11-15") == base
    assert with_filing("8-K", "2027-01-05", "5.02") == base                  # filed after as_of
    assert with_filing("8-K", "2026-12-10", ["1.05", "9.01"]) != base        # items may arrive as a list
    # A new 10-Q changes the vintage; so does a new extractor version.
    assert pack.vintage(pack.material_accessions(used[:2] + ["0000111111-27-000002"], [], as_of)) != v0
    assert pack.vintage(base, extractor_version=EXTRACTOR_VERSION + "x") != v0
    assert pack.vintage(base, extractor_version=EXTRACTOR_VERSION) == v0


def test_industry_block_rendered_and_counted_in_cap():
    lines = ["I1: Sells natural gas and electricity distribution services. Researched from its 10-K.",
             "I2: Cost link: purchased power <passed through>. Researched from its 10-K."]
    sources = [_src("facts", "Fact line. " * 10), _src("10-K Item 7", "Discussion. " * 80, form="10-K", filed="2026-02-19"),
               _src("10-K Item 1", "Business. " * 80, form="10-K", filed="2026-02-19")]
    flags = ["Late-filing notice NT 10-Q filed 2026-11-15."]
    plain = _assemble(sources, flags=flags)
    p = _assemble(sources, flags=flags, industry_lines=lines)
    block = ("<industry_context>\n" + lines[0] + "\n"
             + lines[1].replace("<", "\uff1c").replace(">", "\uff1e") + "\n</industry_context>")
    assert block in p.text and "<industry_context>" not in plain.text
    # After the last </source>, before <code_flags>; context, not a source.
    assert p.text.rindex("</source>") < p.text.index("<industry_context>") < p.text.index("<code_flags>")
    assert list(p.source_map) == list(plain.source_map) == ["S01", "S02", "S03"]
    assert not [m for m in p.source_map.values() if "Sells natural gas" in m["text"]]
    assert quotes.verify("Sells natural gas and electricity distribution services", "\n".join(
        m["text"] for m in p.source_map.values())).ok is False               # so it can never be quoted
    # Counted in the cap: the pack is longer by exactly the block and its line break.
    assert p.chars == len(p.text) == plain.chars + len(block) + 1
    # A cap the pack met without the block now costs a source; the block itself is never dropped or trimmed.
    capped = _assemble(sources, flags=flags, industry_lines=lines, pack_cap=plain.chars)
    assert capped.chars <= plain.chars and block in capped.text
    assert capped.dropped_sources == ["10-K filed Feb 19, 2026, Item 1"]
    assert _assemble(sources, industry_lines=lines, pack_cap=10).text.count("I1: Sells") == 1
    assert "<industry_context>" not in _assemble(sources, industry_lines=[]).text


def test_pack_build_takes_only_the_three_modes():
    # Milestone 2 built it; the whole build is tested in tests/test_second_opinion_build.py.
    assert pack.MODES == ("top25", "followed", "filings_only")
    with pytest.raises(ValueError):
        pack.build("NFP", "2026-12-29", "everything")
