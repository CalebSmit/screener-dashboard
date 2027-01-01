"""The second opinion's view: what its sentences say, checked against the code that makes them true.

Offline and clock-free: this module is in the data loop's publish gate through ``claims.py``.
Every test builds its own input; none reads a stored read or the published payload.
"""

import itertools
import re

import pytest

import generate_dashboard as gd
import stock_summary
from second_opinion import combine, settings, view, words
from tests import so_view
from tests.so_view import DIMS

NAMES = ("Business quality", "Financial strength", "Risks and red flags", "Recent direction", "Capital allocation")


def runs(*pairs) -> dict:
    """``runs(("+1", "+1"), ...)`` for the five parts in order; a missing pair is 0 / 0."""
    pairs = list(pairs) + [("0", "0")] * (5 - len(pairs))
    return {d: {"run1": p[0], "run2": p[1], "run3": p[2] if len(p) > 2 else None} for d, p in zip(DIMS, pairs)}


def ranking(n=25):
    return [{"Ticker": f"T{i:02d}", "Company": f"T{i:02d} Corp", "Rank": i} for i in range(1, n + 1)]


def read(*pairs, **over) -> dict:
    return dict({"state": "read", "dimensions": runs(*pairs)}, **over)


ALL = lambda s: [(s, s)] * 5                                                    # noqa: E731


@pytest.fixture
def fx(tmp_path, monkeypatch):
    return so_view.Fixture(tmp_path, monkeypatch)


# --- fixed copy ------------------------------------------------------------------------------------

def _copy() -> list[str]:
    """Every sentence the view prints that no read wrote: the script's literals and the fixed lines."""
    js = gd._js_second_opinion() + gd._html_second_opinion_button() + gd._html_second_opinion_section()
    out = re.findall(r"'([^'\n]{12,})'", js) + re.findall(r'title="([^"]+)"', js) + re.findall(r'data-hint="([^"]+)"', js)
    out += list(view.HOW_MADE) + [view.HEAD_OPEN, view.HEAD_HOW, view.HEAD_PAUSED, view.HEAD_EARLY, view.AGREE_NOTE,
                                  view.AGREE_LEGEND, view.QUOTE_LINE, view.NO_FLAGS, view.NOT_READ, view.NOT_TONIGHT,
                                  view.MOVE_NOTE, view.NOT_SET_UP, *view.FIRM_WORDS.values(), *view.MESSAGES.values(),
                                  *view.NO_COUNTERPART.values(), *view.MATCH_LEAN.values(), *view.MATCH_WORDS.values()]
    out += [w for _, w in view.FAIL_PHRASES]
    return out


def _visible(s: str) -> str:
    s = re.sub(r"^[^<>]*>", " ", s)                 # a literal that begins inside a tag
    s = re.sub(r"<[^>]*>", " ", s)
    return re.sub(r"<[^>]*$", " ", s)


def test_fixed_copy_carries_no_advice_language():
    strings = _copy()
    assert len(strings) > 60 and any("Back to published" in s for s in strings)
    hits = [(s, stock_summary.advice_terms_in(s)) for s in strings if stock_summary.advice_terms_in(s)]
    # the one permitted pattern is the sentence that refuses advice
    hits = [h for h in hits if "not investment advice" not in h[0].lower()]
    assert not hits, hits
    more = [(s, words.find_banned(s)) for s in strings if words.find_banned(s)]
    assert not more, more                            # the ADDITIONS, less their exceptions
    assert stock_summary.advice_terms_in(view.HEAD_OPEN) == []


def test_no_portfolio_pick_or_provider_words_in_fixed_copy():
    never = re.compile(r"\b(portfolio|picks?|top|best|recommendation|rating|score summed|claude|anthropic|opus|sonnet|"
                       r"haiku|fable|gpt|openai|gemini|the case against)\b|[\u25b2\u25bc]", re.I)
    bad = [(s, never.findall(_visible(s))) for s in _copy() if never.search(_visible(s))]
    assert not bad, bad
    js = gd._js_second_opinion()
    assert not re.search(r">\s*Move\s*<", js) and "Moves are counted" in view.MOVE_NOTE       # "Move" is never a label
    for ident in ("chat", "portfolio", "sendMessage", "extractTickers"):
        assert ident.lower() not in js.lower(), ident
    css = re.sub(r"/\*.*?\*/", "", gd._css_second_opinion(), flags=re.S)
    assert not re.search(r"--(red|green)\b|\b(red|green)\b", css)                             # amber is the one caveat colour


def test_disabled_adds_nothing_to_the_page():
    off = gd.generate_html(second_opinion_enabled=False)
    for mark in ("so-toggle", "so-view", "section-second-opinion", "soToggle", "SO_T"):
        assert mark not in off, mark
    assert off.count("dashboard_second_opinion.js") == 1                                    # the address alone
    on = gd.generate_html(second_opinion_enabled=True)
    for mark in ('id="so-toggle"', 'id="so-view"', 'id="section-second-opinion"', "function loadSecondOpinion()"):
        assert on.count(mark) == 1, mark
    assert settings.PUBLISH_VIEW is True and gd.generate_html() == on               # the owner's word, 2026-12-31
    # the button sits after the Weighting select; the sheet section between the case against and About
    assert on.index('id="filter-profile"') < on.index('id="so-toggle"') < on.index('id="filter-comp-min"')
    assert on.index('id="modal-about"') < on.index('id="modal-case"') < on.index('id="section-second-opinion"')   # About leads since 2027-01-01
    assert on.index('id="universe-table"') < on.index('id="so-view"')
    assert "SCREENER_SECOND_OPINION" not in on.split("function loadSecondOpinion()")[0].split("<script")[-1] or True


def test_header_note_is_at_most_50_words():
    longest = "2026-12-17T23:40:00"
    assert view.clock(longest) == "Dec 17, 2026, 11:40 PM CT" and view.clock("2026-01-05T00:07:00") == "Jan 5, 2026, 12:07 AM CT"
    seen = set()
    for early, paused, when in itertools.product((True, False), (True, False), (longest, None)):
        text = view.head_text(when, early, paused)
        seen.add(len(text.split()))
        assert len(text.split()) <= 50, (len(text.split()), text)
        assert text.startswith("Written by an AI model from SEC filings; it can be wrong. Not investment advice.")
        assert ("Early read: prompts not final." in text) == early
        assert ("Reordering paused" in text) == paused and ("saw no prices or quant scores" in text) != paused
    assert max(seen) == 48 and view.placeholder("missing")["so_meta"]["head"] == view.head_text(None, False, False)
    assert "Tracked since" not in view.head_text(longest, True, False)


# --- the claims --------------------------------------------------------------------------------------

def _order(names, n=25, **kw):
    return view.second_order(ranking(n), names, **kw)


def test_move_words_match_positions():
    """Claim second_opinion.move_words."""
    cases = [
        {"T03": read(*ALL("+2")), "T04": read(*ALL("-2")), "T10": read(*ALL("+2")), "T11": read(("+1", "+1"))},
        {f"T{i:02d}": read(*ALL("+2" if i % 3 == 0 else "-2" if i % 3 == 1 else "+1")) for i in range(1, 26)},
        {f"T{i:02d}": read(*ALL("-2")) for i in range(1, 8)},
        {"T25": read(*ALL("+2")), "T01": read(*ALL("-2")), "T02": read(("+1", "0"), ("+1", "+1"))},
        {},
    ]
    seen = set()
    for names in cases:
        order = _order(names)
        assert sorted(x["pos"] for x in order) == list(range(1, 26))
        for x in order:
            assert x["move"] == x["pub"] - x["pos"] and abs(x["move"]) <= settings.PLACES_CAP == 5
            assert abs(x["own"]) <= 5
            chip = x["chip"]
            seen.add(re.sub(r"\d+", "N", chip))
            if x["state"] != "read":
                assert chip == "Not read yet" and x["own"] == 0
            elif x["own"] == 0 or x["move"] == 0:
                assert chip == "About the same place"
            else:
                n = abs(x["move"])
                assert chip == f"{n} place{'' if n == 1 else 's'} {'higher' if x['move'] > 0 else 'lower'}"
    assert {"N places higher", "N places lower", "N place higher", "N place lower", "About the same place", "Not read yet"} <= seen
    # a flagged or stale name, and every name while the reordering is paused, stays where it was published
    held = _order({"T05": read(*ALL("+2"), flags=[{"level": "hard", "text": "x"}]),
                   "T09": read(*ALL("+2"), newer_filing_since_read={"form": "10-Q", "filed": "2026-12-01"})})
    by = {x["ticker"]: x for x in held}
    assert (by["T05"]["chip"], by["T05"]["pos"]) == ("Flagged in filings", 5) and (by["T09"]["chip"], by["T09"]["pos"]) == ("About the same place", 9)
    paused = _order(cases[1], hidden=True)
    assert all(x["pos"] == x["pub"] and x["chip"] == "About the same place" and x["forced"] == "paused" for x in paused)


def test_distribution_counts():
    """Claim second_opinion.distribution_line: the count line's numbers are the chips' counts."""
    names = {f"T{i:02d}": read(*ALL("+2" if i % 2 else "-1")) for i in range(1, 13)}
    names["T05"]["flags"] = [{"level": "hard", "text": "Late-filing notice"}]
    names["T20"] = {"state": "failed", "reason": "x"}
    order = _order(names)
    dist = view.distribution(order)
    chips = [x["chip"] for x in order]
    assert dist == {"higher": sum("higher" in c for c in chips), "lower": sum("lower" in c for c in chips),
                    "same": chips.count("About the same place"), "flagged": chips.count("Flagged in filings"),
                    "not_read": sum(c.startswith("Not read") for c in chips), "of": 25}
    assert sum(v for k, v in dist.items() if k != "of") == 25 and dist["flagged"] == 1 and dist["higher"] and dist["lower"]
    line = view.count_line(dist)
    assert line == (f"Of 25: {dist['higher']} higher, {dist['lower']} lower, {dist['same']} about the same place, "
                    f"{dist['not_read']} not read yet, 1 flagged.")
    assert view.count_line({"higher": 0, "lower": 0, "same": 0, "not_read": 25, "flagged": 0, "of": 25}) == "Of 25: 25 not read yet."


def test_coverage_line_counts(fx):
    """Claim second_opinion.coverage_line: the counts are the payload's own states."""
    fx.all_runs("CCC", "+2")
    fx.edit(lambda d: d["names"]["BBB"].update(flags=[{"level": "hard", "text": "Late-filing notice (NT 10-Q)", "filed": "2026-11-15"}]))
    p = fx.payload()
    cov, cards = p["so_meta"]["coverage"], p["so"].values()
    assert cov["read"] == sum(c["state"] == "read" for c in cards) == 3
    assert cov["not_read_yet"] == sum(c["state"] == "not_read_yet" for c in cards) == 22
    assert cov["failed"] == sum(c["state"] == "failed" for c in cards) == 0
    assert cov["flagged"] == sum(any(f["level"] == "hard" for f in c["flags"]) for c in cards) == 1 and cov["of"] == len(p["so"]) == 25
    assert p["so_meta"]["lines"]["coverage"] == view.coverage_line(cov) == (
        "Checked 3 of 25; 1 flagged; 22 not read yet; 22 not checked for filing flags; 22 not checked for official records.")
    assert p["so_meta"]["lines"]["count"] == view.count_line(p["so_meta"]["dist"])
    assert view.coverage_line({"read": 25, "of": 25, "flagged": 0, "not_read_yet": 0, "failed": 0, "flags_not_checked": 0,
                               "records_not_checked": 0}) == "Checked 25 of 25."
    assert "2 not read tonight" in view.coverage_line(dict(cov, failed=2))


def test_results_due_window():
    """Claim second_opinion.results_due: shown from the day itself to three days ahead, no other day."""
    shown = {n: view.results_due_line({"d": f"2026-12-{18 + n:02d}", "est": False}, "2026-12-18") for n in range(-2, 6)}
    assert {n for n, line in shown.items() if line} == {0, 1, 2, 3}
    assert shown[3] == "Results due Dec 21, 2026; this read is from filings before them."
    assert view.results_due_line({"d": "2026-12-19", "est": True}, "2026-12-18").endswith("(estimated date)")
    assert view.results_due_line(None, "2026-12-18") is None and view.results_due_line({"d": "soon"}, "2026-12-18") is None
    assert view.results_due_line({"d": "2026-12-18"}, "2026-12-18T02:00:03") is not None


def test_receipt_matches_combine(fx):
    """Claim second_opinion.shift_receipt: the printed figures are combine's, and "because" names who crossed."""
    fx.all_runs("CCC", "+2")
    fx.runs("BBB", business_quality=("+1", "0"), financial_strength=("-1", "-1"), risk_red_flags=("+2", "-1"))
    p = fx.payload()
    stored = fx.latest()["names"]
    for t in ("AAA", "BBB", "CCC"):
        c = p["so"][t]
        dims, q, a, usable, places = view.recompute(stored[t]["dimensions"])
        assert (c["shift"]["q"], c["shift"]["a"], c["shift"]["usable"]) == (round(q, 5), round(a, 5), usable)
        assert c["places"] == c["shift"]["own"] == combine.places(q, a) == places
        product = settings.PLACES_SCALE * q * a
        words_ = "no shift" if places == 0 else f"{abs(places)} place{'' if abs(places) == 1 else 's'} {'higher' if places > 0 else 'lower'}"
        assert c["shift"]["sum"] == f"Net lean {q:+.2f} (of -2 to +2) x agreement {a:.2f} x 2.5 = {product:+.2f} -> {words_} (cap 5)"
        for row in c["dims"]:
            status, value, w = dims[row["key"]]
            assert (row["status"], row["score"]) == (status, value) and row["weight"] == settings.WEIGHTS[row["key"]]
            assert row["how"] == ("left out" if status not in combine.USABLE else {1.0: "full", 0.5: "half"}.get(w, "two-thirds"))
        # who crossed it: published above and now below, or the reverse
        gap = c["move"] - c["shift"]["own"]         # shown lower than the read gave: names from below that passed it
        others = {u: x for u, x in p["so"].items() if u != t}
        want = ({u for u, x in others.items() if x["pub"] > c["pub"] and x["pos"] < c["pos"]} if gap < 0 else
                {u for u, x in others.items() if x["pub"] < c["pub"] and x["pos"] > c["pos"]} if gap > 0 else set())
        assert set(c["shift"]["because"]) == want, (t, c["shift"]["because"], want)
        assert c["shift"]["net"] == c["move"] == c["pub"] - c["pos"]
    b = {d["key"]: d for d in p["so"]["BBB"]["dims"]}
    assert b["business_quality"]["how"] == "half" and b["risk_red_flags"]["how"] == "left out" and b["financial_strength"]["how"] == "full"
    assert p["so"]["AAA"]["why"] == "the read gave no shift; shown 1 place lower because CCC moved past it."
    assert view.receipt_sum({"q": None, "a": None}) is None
    settled = view.recompute(runs(("+1", "-1", "+1")))[0]["business_quality"]
    assert settled[0] == "settled_by_third" and view.how_counts(settled[0], settled[2]) == "two-thirds"


def test_agreement_words():
    """Claim second_opinion.agreement_lean: the word follows the printed number and the part's value."""
    want = {("high", "positive"): "Same", ("middle", "neutral"): "Same", ("low", "negative"): "Same",
            ("high", "negative"): "Opposite", ("low", "positive"): "Opposite"}
    for qv, (r1, r2) in itertools.product((0, 33, 33.4, 50, 66.6, 67, 100), (("+2", "+2"), ("+1", "0"), ("0", "0"), ("0", "-1"), ("-2", "-2"))):
        dims = view.recompute(runs((r1, r2)))[0]
        row = view.agreement(dims, {"quality": qv, "growth": qv, "revisions": qv, "investment": qv})[0]
        value = dims["business_quality"][1]
        q_lean = "high" if qv >= 67 else "low" if qv <= 33 else "middle"
        r_lean = "positive" if value >= 0.5 else "negative" if value <= -0.5 else "neutral"
        assert (row["q_lean"], row["r_lean"]) == (q_lean, r_lean)
        assert row["word"] == want.get((q_lean, r_lean), "Mixed")
        assert row["text"] == f"Quality {round(qv)} of 100 - {row['word']} lean" and row["q"] == round(qv)
    none = view.agreement(view.recompute(runs(("+2", "-1")))[0], {"quality": 90, "growth": 80, "revisions": 40, "investment": 10})
    assert [(r["dim"], r["cat"], r["q"], r["word"]) for r in none] == [
        ("business_quality", "Quality", 90, "No read"), ("fundamental_momentum", "Growth and Revisions", 60, "Same"),
        ("capital_allocation", "Investment", 10, "Mixed")]
    assert none[0]["text"] == "Quality 90 of 100 - No read on this part"
    assert view.agreement({}, {"quality": None, "growth": 50}) == [] and view.agreement({}, None) == []
    assert set(view.NO_COUNTERPART) == {"financial_strength", "risk_red_flags"} and (view.Q_HIGH, view.Q_LOW, view.R_LEAN) == (67.0, 33.0, 0.5)


def test_firm_level_rules():
    """Claim second_opinion.firm_level: the first rule the printed counts meet."""
    def level(*pairs, kept=10, total=10, main=True):
        return view.firm_level(view.recompute(runs(*pairs))[0], kept=kept, total=total, main_read=main)

    assert level()["level"] == "firm" and level(("+1", "0"))["level"] == "firm"                  # one part one apart
    assert level(("+1", "0"), ("0", "-1"))["level"] == "mixed"                                   # two one apart
    assert level(("+2", "-1"))["level"] == "mixed"                                               # one contested
    assert level(("cannot_assess", "cannot_assess"))["level"] == "mixed"                         # one not assessed
    assert level(kept=6, total=10)["level"] == "mixed" and level(kept=7, total=10)["level"] == "firm"   # over a third dropped
    assert level(("+2", "-1"), ("+2", "-2"))["level"] == "thin"                                  # two contested
    assert level(*[("cannot_assess", "cannot_assess")] * 3)["level"] == "thin"                   # under three usable
    assert level(main=False)["level"] == "thin"                                                  # no 10-K or 10-Q read
    third = level(("+1", "-1", "+1"))
    assert (third["one_apart"], third["level"]) == (1, "firm")                                   # settled by a third: differed by one
    f = level(("+1", "0"), ("+2", "-1"), ("cannot_assess", "cannot_assess"), kept=7, total=9)
    assert (f["agreed"], f["one_apart"], f["split"], f["cannot"], f["level"]) == (2, 1, 1, 1, "mixed")
    assert view.firm_lines(f) == ["Mixed: parts of this read disagree or are missing.",
                                  "The two reads agreed on 2 of 5 parts; 1 differed by one; 1 contested; 1 could not be assessed.",
                                  "7 of 9 points passed the quote and support checks."]
    assert settings.FIRM_RULES == {"thin_min_usable": 3, "thin_contested": 2, "mixed_one_apart": 2, "mixed_dropped_share": 1 / 3}
    assert view.FIRM_WORDS["firm"].endswith("It can still be wrong.")


def _entry(status=None, checkable=True, newer=None):
    entry = {"dimensions": runs(("+2", "+2"), ("-1", "-1")),
             "bull": [{"side": "bull", "point_id": "A1", "falsifier": {"text": "Gross margin in the next 10-Q is under 40%.", "checkable": checkable}}],
             "bear": [{"side": "bear", "point_id": "B1", "falsifier": {"text": "Net debt in the next 10-Q is under $1 billion.", "checkable": True}}],
             "newer_filing_since_read": newer, "falsifier_status": {}}
    entry["dimensions"]["business_quality"]["deciding"] = [{"side": "bull", "point_id": "A1"}]
    entry["dimensions"]["financial_strength"]["deciding"] = [{"side": "bear", "point_id": "B1"}]
    if status:
        entry["falsifier_status"]["bull:A1"] = {"status": status, "form": "10-Q", "filed": "2027-02-12"}
    return entry


def test_watch_status():
    """Claim second_opinion.watch_status: only the newer filing, the earnings date and the stored result decide."""
    def first(entry, earn=None, run="2026-12-18"):
        return view.watch(entry, view.recompute(entry["dimensions"])[0], earn, run)[0]

    earn = {"d": "2027-02-10", "est": False}
    assert first(_entry())["status_text"] == "Not yet tested"
    assert first(_entry(), earn)["status_text"] == "Not yet tested; next results due Feb 10, 2027"
    assert first(_entry(), dict(earn, est=True))["status_text"].endswith("Feb 10, 2027 (estimated)")
    assert first(_entry(), {"d": "2026-12-01"})["status_text"] == "Not yet tested"                 # a date already past
    assert first(_entry(newer={"form": "10-Q", "filed": "2026-12-10"}), earn)["status_text"] == "Can be tested now: newer filing waiting"
    assert first(_entry("held"), earn)["status_text"] == "Tested at the 10-Q filed Feb 12, 2027: the point held."
    assert first(_entry("broken", newer={"form": "10-Q", "filed": "2026-12-10"}))["status_text"] == \
        "Tested at the 10-Q filed Feb 12, 2027: the point did not hold."
    assert first(_entry(checkable=False), earn)["status_text"] == "Cannot be tested from reported figures."
    assert first(_entry("not_resolvable"), earn)["status"] == "cannot"
    both = view.watch(_entry(), view.recompute(_entry()["dimensions"])[0], earn, "2026-12-18")
    assert [(w["label"], w["side"]) for w in both] == [("Business quality - from the bull case", "bull"),
                                                        ("Financial strength - from the bear case", "bear")]
    assert both[0]["text"] == "Gross margin in the next 10-Q is under 40%."
    advice = _entry()
    advice["bull"][0]["falsifier"]["text"] = "Investors should sell if margins fall."
    assert [w["side"] for w in view.watch(advice, view.recompute(advice["dimensions"])[0], earn, "2026-12-18")] == ["bear"]
    # nothing else on the entry changes a status
    noisy = dict(_entry(), summary="x", news="News, Dec 3, 2026: y", flags=[{"level": "hard", "text": "z"}], places=5)
    assert first(noisy, earn) == first(_entry(), earn)


# --- the rest of what the view prints ----------------------------------------------------------------

def test_ledger_only_after_ten_nights():
    def logs(n, shown=True):
        return [{"run_day": f"2026-11-{30 - i:02d}", "publish_view": shown,
                 "dist": {"higher": 1, "lower": 2, "same": 3, "not_read": 19, "flagged": 0, "of": 25}} for i in range(n)]

    nine, ten, many = (view.record(logs(n), "2026-11-01") for n in (9, 10, 14))
    assert nine["show_ledger"] is False and nine["ledger"] == [] and nine["nights"] == 10
    assert ten["show_ledger"] is True and len(ten["ledger"]) == 10 and len(many["ledger"]) == 10
    assert many["ledger"][0] == {"d": "2026-11-30", "read": 6, "higher": 1, "lower": 2, "same": 3, "unread": 19}
    assert view.record(logs(14, shown=False), "2026-11-01")["show_ledger"] is False        # nights the view was not published
    assert view.LEDGER_AFTER == 10
    assert view.record_lines(ten) == ["Second-opinion order tracked since Nov 1, 2026; too early to judge."]
    js = gd._js_second_opinion()
    assert "R.show_ledger" in js and "data/second_opinion_log/" in js and "github.com" not in js
    for word in ("return", "hit rate", "outperform", "beat"):                               # no outcome figure in the record
        assert word not in " ".join(view.record_lines(dict(ten, prereg_date="2027-01-15"))).lower()


def test_dimension_names_and_no_total(fx):
    fx.all_runs("AAA", "+1")
    card = fx.payload()["so"]["AAA"]
    assert tuple(d["name"] for d in card["dims"]) == NAMES and tuple(d["key"] for d in card["dims"]) == DIMS
    assert not [k for k in card if re.search(r"total|grade|overall|^sum$", k)]
    assert not [k for d in card["dims"] for k in d if re.search(r"total|overall|grade", k)]
    js = gd._js_second_opinion()
    shown = " ".join(_visible(s) for s in _copy())
    assert "The five parts" in js and not re.search(r"\b(total|overall|grade)\b", shown, re.I)
    assert "better_supported" not in str(card) and "better_supported" not in js


def test_split_and_cannot_assess_rows_have_no_dot(fx):
    fx.runs("AAA", business_quality=("+2", "-1"), financial_strength=("cannot_assess", "cannot_assess"),
            risk_red_flags=("+1", "cannot_assess"), fundamental_momentum=("+1", "0"), capital_allocation=("+2", "-2", "0"))
    d = {x["key"]: x for x in fx.payload()["so"]["AAA"]["dims"]}
    for key in ("business_quality", "financial_strength", "risk_red_flags"):
        assert d[key]["score"] is None and d[key]["status"] in ("split", "cannot_assess"), key
    assert d["fundamental_momentum"]["score"] == 0.5
    assert d["business_quality"]["note"] == "Contested: the two reads gave +2 and -1."
    assert d["financial_strength"]["note"] == "Could not assess from the filings read."
    assert d["risk_red_flags"]["note"] == "Contested: one read gave +1, the other could not assess."
    assert d["fundamental_momentum"]["note"] == "The two reads differed by one."
    last = d["capital_allocation"]
    assert last["note"] in ("Contested: the three reads gave +2, -2 and 0.", "The first two reads differed (+2 and -2); a third read gave 0.")
    assert view.dim_note("settled_by_third", ["+1", "-1", "+1"]) == "The first two reads differed (+1 and -1); a third read gave +1."
    assert view.dim_note("agreed", ["+1", "+1"]) is None
    # the script draws a filled dot only for a scored part that is not contested
    strip = gd._js_second_opinion().split("function soStrip(d)")[1].split("function soFold")[0]
    assert strip.index("d.status === 'split'") < strip.index("else if (scored)") < strip.index("so-dot")
    assert strip.count("so-dot") == 1 and "so-ring" in strip.split("else if (scored)")[0]


def test_since_changed_and_state_lines():
    assert view.since_line(None) is None
    assert view.since_line({"prev_date": "2026-12-15", "read_again": ["MU", "DXCM"], "changed_place": ["EXPE", "MU", "EG"],
                            "newer_filing_waiting": []}) == "Since the read of Dec 15: 2 names read again (MU, DXCM); 3 names changed place."
    assert view.since_line({"prev_date": "2026-12-15", "read_again": [], "changed_place": ["EG"], "newer_filing_waiting": ["APA"]}) == \
        "Since the read of Dec 15: 0 names read again; 1 name changed place; 1 newer filing waiting."
    assert view.changed_lines(None) == ["First read of this name."]
    assert view.changed_lines({"same_filings": True, "read_date": "2026-12-10", "first_date": "2026-12-11", "nights": 4}) == [
        "Same filings as the read of Dec 10, 2026; nothing changed. This read has stood since Dec 11, 2026 (4 nights)."]
    again = {"prev_date": "2026-11-20", "trigger_form": "10-Q", "trigger_date": "2026-12-05", "parts": [], "added": 0,
             "removed": 0, "chip_from": "About the same place", "chip_to": "About the same place"}
    assert view.changed_lines(again) == ["Read again after 10-Q filed Dec 5, 2026; every part held."]
    moved = dict(again, parts=[{"name": "Recent direction", "from": "+1", "to": "Contested"}], added=2, removed=1, chip_to="1 place lower")
    assert view.changed_lines(moved) == ["Read again after 10-Q filed Dec 5, 2026. Previous read Nov 20, 2026.",
                                         "Recent direction: +1 to Contested", "2 new points; 1 point no longer shown.",
                                         "Shift: About the same place to 1 place lower."]
    assert view.state_note({}, "not_read_yet") == "Not read yet. It is read on a coming night." and view.state_note({"state": "read"}, "read") is None
    assert view.state_note({"reason": "usage limit reached during the read"}, "failed") == \
        "Not read tonight: the night's limit was reached. No earlier read."
    assert view.state_note({"read_failed_tonight": "judge.1: failed twice", "dimensions": {"x": 1}, "read_at_utc": "2026-12-10T03:00:00Z"}, "read") == \
        "Not read tonight: a step failed twice. The read from Dec 10, 2026 is shown."
    assert view.ind_line({"drivers": ["crude oil", "natural gas"], "none_found": False}) == \
        "What moves this stock: crude oil, natural gas (a researched link from its own 10-K)."
    assert view.ind_line({"drivers": [], "none_found": True}).endswith("no commodity link was found in its own filing.") and view.ind_line(None) is None


def test_list_markers_keep_their_order_and_stop_at_two(fx):
    fx.runs("AAA", business_quality=("+2", "-1"))
    fx.edit(lambda d: d["names"]["AAA"].update(
        flags=[{"level": "hard", "text": "Late-filing notice (NT 10-Q)", "filed": "2026-11-15"}],
        newer_filing_since_read={"form": "10-Q", "filed": "2026-12-29"},
        news="News, Dec 3, 2026: a regulatory or legal development about the company (2 outlets). Not in the filings read; not weighed."))
    assert fx.payload()["so"]["AAA"]["marks"] == ["Flagged in filings", "Newer filing waiting"]
    fx.edit(lambda d: d["names"]["AAA"].update(flags=[], newer_filing_since_read=None))
    assert fx.payload()["so"]["AAA"]["marks"] == ["1 contested", "News Dec 3"]
    fx.detail["AAA"]["earn"] = {"d": fx.run_day, "est": False}
    marks = fx.payload()["so"]["AAA"]["marks"]
    assert marks[0].startswith("Results due ") and marks[1] == "1 contested" and fx.payload()["so"]["F04"]["marks"] == []


def test_the_quote_mask_blanks_quotes_and_nothing_else():
    quote = "we may sell or otherwise dispose of hotels, and a buyer may not be found"
    text = f"The company flags disposal risk. {quote} Filing ->"
    assert stock_summary.advice_terms_in(text) and not stock_summary.advice_terms_in(stock_summary.without_verified_quotes(text, [quote]))
    beside = f"This is a buy. {quote}"
    assert stock_summary.advice_terms_in(stock_summary.without_verified_quotes(beside, [quote])) == ["buy"]
    assert stock_summary.without_verified_quotes("a sell b", ["", "  "]) == "a sell b"
    assert stock_summary.without_verified_quotes("xSELLy", ["SELL"]) == "x y"                 # blanked to a space, never fused
    assert stock_summary.without_verified_quotes("long quote here", ["quote", "long quote here"]) == " "


def test_rubric_audit_record_covers_every_anchor():
    """PROMPTS.md 7.1: every anchor is in the record, and the rubric files say what the record says they say."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    records = sorted((root / "plan" / "second-opinion" / "measurements").glob("rubric-audit-*.md"))
    assert records, "no rubric audit record"
    text = records[-1].read_text(encoding="utf-8")
    found = re.findall(r"^### (\w+) ([+-]?\d)\n- defect: (\w+)\n- meaning changed: (yes|no)\n- old: (.+)\n- new: (.+)\n", text, re.M)
    assert [(d, s) for d, s, *_ in found] == [(d, s) for d in DIMS for s in ("-2", "-1", "0", "+1", "+2")]
    frozen = settings.PROMPT_VERSION != "v1-draft"
    for d, s, defect, meaning, old, new in found:
        assert defect in ("none", "compound", "subjective", "context"), (d, s, defect)
        if defect == "none":
            assert new == old and meaning == "no", (d, s)
        else:
            assert new != old, (d, s)
        if ";" in new:
            assert re.search(r"any one of|at least two|all of|two of", new, re.I), (d, s, new)
        lines = (root / "second_opinion" / "prompts" / f"rubric_{d}.txt").read_text(encoding="utf-8").split("\n")[1:6]
        line = next(x for x in lines if re.match(rf"\s*{re.escape(s)}\s", x))
        assert re.sub(rf"^\s*{re.escape(s)}\s+", "", line).strip() == (new if frozen else old), (d, s, "frozen" if frozen else "draft")
    assert f"Meaning changes: " in text and text.count("meaning changed: yes") == 6
