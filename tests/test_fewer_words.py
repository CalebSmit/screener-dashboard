"""Fewer words (owner, 2026-12-09).

*"there is just way too many words everywhere. everything needs to be concise and to the point."*
Measured that morning at 1440px: 1,656 words on the home page as loaded, 2,225 on one stock's sheet,
1,241 in Market backdrop. The first pass cut the prose the page writes itself; this module is the
tripwire that keeps it cut. A note under a heading explains one thing in a few lines - when it needs
more, the extra goes behind a heading that opens (the Reporting table's legend), or it goes.

What these budgets must never be used to do: shorten a caveat until it stops saying the thing. "Read
with care", the hero's tested line, the track record's "too short to judge" and the disclaimers are
not notes and are not counted here.
"""

from __future__ import annotations

import html as html_lib
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402

# Explanatory notes: what a chart or a section is, how to read it. Not caveats.
NOTE_CLASSES = ("section-desc", "chart-note", "chart-desc", "hero-sub", "case-intro", "modal-chart-desc",
                "mk-howto", "summary-source", "footer-disclaimer", "msr-note", "rp-note", "t5-key", "sens-note")
NOTE_CEILING = 50
# The few with a budget of their own, set from what the 2026-12-09 pass left (words, measured below).
BUDGETS = {"hero-sub": 22, "footer-disclaimer": 20, "summary-source": 20, "case-intro": 26, "msr-note": 40,
           "mk-howto": 20}


@pytest.fixture(scope="module")
def page() -> str:
    return gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")


def _notes(page: str) -> list[tuple[str, str]]:
    found = []
    pattern = r'<(p|div) class="((?:%s)[^"]*)"[^>]*>(.*?)</\1>' % "|".join(NOTE_CLASSES)
    for m in re.finditer(pattern, page, re.S):
        text = re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", " ", m.group(3)))).strip()
        if text:
            found.append((m.group(2).split()[0], text))
    return found


def test_the_sweep_still_finds_the_notes(page):
    """A sweep that stops matching passes vacuously: it found 21 notes with text on 2026-12-09."""
    notes = _notes(page)
    assert len(notes) >= 18, len(notes)
    assert {"hero-sub", "footer-disclaimer", "summary-source", "case-intro", "msr-note", "rp-note"} <= {c for c, _ in notes}


def test_no_explanatory_note_runs_past_fifty_words(page):
    long = [(len(t.split()), c, t[:90]) for c, t in _notes(page) if len(t.split()) > NOTE_CEILING]
    assert not long, ("a note under a heading is over %d words - cut it, or put the detail behind a heading "
                      "that opens (see the Reporting legend): %r" % (NOTE_CEILING, long))


@pytest.mark.parametrize("cls, budget", sorted(BUDGETS.items()))
def test_the_notes_the_first_pass_cut_stay_cut(page, cls, budget):
    texts = [t for c, t in _notes(page) if c == cls]
    assert texts, cls
    for t in texts:
        assert len(t.split()) <= budget, (cls, len(t.split()), t)


def test_the_reporting_tables_legend_is_behind_a_heading_that_opens(page):
    """107 words of column definitions sat under the table. One line stays; the definitions open."""
    start = page.index('<p class="rp-note">Sorted by date, then rank.')
    block = page[start:page.index("</details>", start)]
    line, legend = block.split('<details class="why-panel rp-key"><summary>What the columns mean</summary>')
    assert len(re.sub(r"<[^>]+>", " ", line).split()) <= 30
    for term in ("est. date", "Options imply", "Last quarter", "Insiders"):
        assert "<b>%s</b>" % term in legend and term not in line
    # paper lays it out: opened before printing, closed again after
    assert "details.rp-key:not([open])" in page and "details.rp-key[data-print-opened]" in page


def test_the_stale_notice_is_two_short_sentences(page):
    """It dropped "A new run normally appears every weekday morning" and gained the reason a run was held back."""
    assert "normally appears" not in page
    assert "weekday runs since then have not published, so prices and scores may be behind the market." in page


def test_no_budget_covers_a_caveat():
    """The budgets are for explanation. A caveat is cut by an editor reading it, never by a word count."""
    for cls in NOTE_CLASSES:
        assert not re.search(r"caveat|disclaimer-strong|tr-caveats|hero-tested|kpi-caveat", cls) or cls == "footer-disclaimer"


# ---------------------------------------------------------------- Market backdrop (2026-12-09)
def test_a_market_reading_is_todays_figure_and_its_research_word_for_word():
    """The research under each reading was moved behind a heading, not shortened: every clause in it
    corrects something once printed wrong and has a test of its own. `text`, which those tests read,
    is still the two parts joined - so nothing they check can have left the page."""
    import market_context as mc
    summ = {"T10Y3M": {"last": -0.2}, "BAA10Y": {"last": 3.1, "pct_10y": 80.0},
            "VIXCLS": {"last": 31.0, "median_10y": 17.0}, "CPIAUCSL": {"last": 3.0, "date": "2026-10-01"},
            "UNRATE": {"last": 4.6}}
    rs = {r["k"]: r for r in mc.readings(summ, 0.6, "real-time")}
    assert set(rs) == {"curve", "credit", "vol", "inflation", "jobs"}
    for k, r in rs.items():
        assert r["text"] == (r["now"] + " " + r["why"]).strip(), k
        assert len(r["now"].split()) <= 30, (k, r["now"])          # today's figure is one or two lines
        assert ("(" not in r["now"]) or k in ("inflation", "jobs"), (k, r["now"])   # no citation in it
    assert rs["inflation"]["why"] == ""                             # nothing folded where nothing is cited
    for k in ("curve", "credit", "vol", "jobs"):
        assert len(rs[k]["why"].split()) >= 30, k


def test_the_research_is_open_when_the_reading_is_in_the_state_it_is_about():
    """Folded by default; at the state the research describes (an inverted curve, wide spreads,
    elevated volatility, a triggered Sahm rule) it is laid out beside the figure."""
    import market_context as mc
    calm = {"T10Y3M": {"last": 1.2}, "BAA10Y": {"last": 1.5, "pct_10y": 10.0},
            "VIXCLS": {"last": 14.0, "median_10y": 17.0}, "UNRATE": {"last": 4.0}}
    assert not [r["k"] for r in mc.readings(calm, 0.0, "real-time") if r.get("open")]
    alarm = {"T10Y3M": {"last": -0.2}, "BAA10Y": {"last": 3.1, "pct_10y": 80.0},
             "VIXCLS": {"last": 31.0, "median_10y": 17.0}, "UNRATE": {"last": 4.6}}
    assert {r["k"] for r in mc.readings(alarm, 0.6, "real-time") if r.get("open")} == {"curve", "credit", "vol", "jobs"}
    for k, state in mc.OPEN_WHEN.items():
        assert state in mc.READING_BANDS[k]["states"], (k, state)


def test_the_page_prints_the_figure_and_folds_the_research(page):
    js = page
    assert "<summary>What the research says</summary>" in js
    assert "'<p>' + escapeHtml(now) + '</p>'" in js
    assert "(r.open ? ' open' : '')" in js
    assert '<details class="why-panel mk-factors"><summary>How this connects to the factors</summary>' in js
    # paper lays out what the screen folds
    assert "details.mk-why:not([open]), details.mk-factors:not([open])" in js
    # and the three-line clamp it replaces is gone
    assert "m-clamped" not in js and "Read more" not in js


def test_the_payload_carries_each_reading_once():
    """`_market_block` rebuilds the words from the stored numbers with the function that wrote them
    and ships `now` and `why`, not a third copy joined."""
    import generate_dashboard as G
    import market_context as mc
    stored = mc.load()
    if not stored or not stored.get("readings"):
        pytest.skip("MISSING DATA: no stored market backdrop")
    block = G._market_block({})
    assert [(r["k"], r["state"], r["title"]) for r in block["readings"]] == \
           [(r["k"], r["state"], r["title"]) for r in stored["readings"]]
    for r in block["readings"]:
        assert "text" not in r and r["now"], r
    assert block["factor_notes"] == mc.FACTOR_NOTES


# ---------------------------------------------------------------- Before you decide (2026-12-10)
# The research under each reading, as the 13:00 session left it (words): the five-year card's first
# paragraph 82 -> 70, Trend 76 -> 60, Recent move 112 -> 96. Section median over every stock 833 ->
# 747 words (research/measurements/2026-12-10-before-you-decide-words.py). The options and insider
# paragraphs are concatenated with the reading's own figures and their clauses have tests of their own.
CTX_WHY_BUDGETS = {"The score compares this stock with its sector": 70,
                   "The 200-day average is the trend line": 60,
                   "Short-term winners and losers": 96}


def _static_why() -> dict:
    js = gd._js_context()
    out = {}
    for m in re.finditer(r'<p class="ctx-why">(.*?)</p>', js, re.S):
        t = m.group(1)
        if "' +" in t or "+ '" in t:
            continue
        out[t] = len(re.sub(r"<[^>]+>", " ", html_lib.unescape(t)).split())
    return out


@pytest.mark.parametrize("opening, budget", sorted(CTX_WHY_BUDGETS.items()))
def test_the_research_under_a_context_reading_stays_short(opening, budget):
    found = {t: n for t, n in _static_why().items() if t.startswith(opening)}
    assert len(found) == 1, ("the paragraph is gone or reworded - update the budget with it", opening)
    (t, n), = found.items()
    assert n <= budget, (n, t)


def test_the_cut_kept_what_the_research_says():
    """Shorter, not emptier: each paragraph keeps its sources and its 'not scored'."""
    js = gd._js_context()
    for cite in ("Cohen, Polk &amp; Vuolteenaho (2003)", "Faber 2007", "Avramov, Kaplanski &amp; Subrahmanyam 2021",
                 "Jegadeesh 1990", "Lehmann 1990", "Nagel 2012", "Da, Liu &amp; Schaumburg 2014",
                 "Lakonishok &amp; Lee 2001", "Cohen, Malloy &amp; Pomorski 2012", "about to fall"):
        assert cite in js, cite
    assert js.count("Recorded every run to test") == 2


# ---------------------------------------------------------------- Before you decide (2026-12-10)
def test_the_research_under_a_context_reading_is_folded_not_clamped():
    """Owner, 2026-12-09: the Market backdrop's treatment for a stock's Before you decide. The reading
    stays; its research is not on screen until its heading is opened. Print lays it out."""
    js = gd._js_context() + gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")
    rules = re.findall(r"(?<![\w-])\.ctx-why \{[^}]*\}", js)
    assert rules and "display: none" in rules[-1], rules      # the last one wins the cascade
    assert not [r for r in rules if "line-clamp" in r], rules
    assert ".ctx-why.open, .ctx-why.ctx-hend { display: block; }" in js
    assert "b.textContent = p.dataset.head || 'What the research says';" in js and "p.before(b);" in js
    assert "'Read the research'" not in js and "'Show less' : 'Read" not in js    # the old button text
    # paper: every paragraph open, the headings gone
    assert "html.print-sheet #stock-modal .ctx-why, html.print-sheet #stock-modal .about-text {" in js
    assert "why.forEach(p => p.classList.add('open'));" in js


def test_a_caveat_under_a_context_reading_is_never_folded():
    """"Not up to date" shares the paragraph's class and is a caveat, not research: always whole,
    no heading, not a toggle. (As three clamped lines it could be cut short on a phone.)"""
    js = gd._js_context() + gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")
    assert '<p class="ctx-why ctx-hend"><strong>Not up to date.</strong>' in js
    assert "querySelectorAll('#modal-context .ctx-why:not(.ctx-hend)')" in js
    assert "e.target.closest('.ctx-why:not(.ctx-hend)')" in js


def test_a_method_paragraph_is_headed_as_method():
    js = gd._js_context()
    assert '<p class="ctx-why" data-head="How this is worked out">From SEC filings as first reported' in js
    assert '<p class="ctx-why" data-head="Method and research">\' + (mv ? \'Expected move = ' in js


# ---------------------------------------------------------------- the tested page and the lab (2026-12-10)
def test_the_tested_page_and_the_lab_fold_at_every_width():
    """Item 4 of the owner's queue. No sentence on either page was cut - both are dense with tested
    caveats - so the words came off the screen the way the research did on the dashboard: behind a
    heading that opens. The browser tests hold the behaviour; this holds that the fold is not put
    back inside a phone-only rule."""
    import research_page as rp
    css, js = rp.PHONE_CSS, rp.PHONE_JS
    general = css.split("@media (max-width: 760px)")[0]
    assert "main > section.fold.shut > .sec-body { display: none; }" in general
    assert "arm(); onChange(); reveal(location.hash, true);" in js and "function disarm()" not in js
    assert "KEEP = { 'what-it-means': 1, 'limits': 1 }" in js                 # the caveats are never rows
    lab = (ROOT / "lab.html").read_text(encoding="utf-8")
    head = lab.split("@media (max-width: 719px) {\n    .cards { gap: 10px; }")[0]
    assert ".card:not(.open) .card-body { display: none; }" in head
    assert "const on = !!(PHONE && PHONE.matches);" not in lab
    assert "@media print { .card-body { display: flex !important; } .card-more { display: none !important; } }" in lab


# ---------------------------------------------------------------- the Methodology (2026-12-10, plan phase 1)
def test_the_methodologys_fold_is_at_every_width(page):
    """It opened to 15,947 words on a wide screen. Its sections fold at every width now, each of the
    eight categories a heading of its own; the browser test is
    tests/test_phone_pass.py::test_the_methodology_opens_to_its_headings_at_every_width. This holds
    that the fold does not go back inside the phone pass, and that paper still gets everything."""
    assert "m-folded" not in gd._css_phone() or "display: none" not in "".join(
        ln for ln in gd._css_phone().splitlines() if "m-folded" in ln)
    css = page[:page.rindex("</style>")]
    rule = css.index("#methodology-modal .methodology-body .m-folded3 { display: none !important; }")
    assert "@media screen and (max-width: 760px)" not in css[css.rindex("/* ---- Methodology: a section is a heading", 0, rule):rule]
    block = css[rule:css.index("display: revert !important", rule)]         # the print rule follows, in the same block
    assert "@media print" in block and "@media screen" not in block
    assert re.search(r"#methodology-modal \.methodology-body \.m-folded:not\(hr\),\s*"
                     r"#methodology-modal \.methodology-body \.m-folded3:not\(hr\) \{ display: revert !important; \}", css)
    assert "foldMethodology(); };" in page and "function phoneFoldMethodology" not in page
    assert "Open all sections" in page and "Close all sections" in page
