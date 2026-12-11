"""The Factor Lab's overview on a phone (2026-11-22, owner: "there is too much info and it got way too
long and hard to know where to go").

At 375 px the overview was 14,249 px: the introduction, a card per experiment at about 213 px each,
then three tables and a guide read one after another (about 6,500 px between them). Now the
introduction is set tighter, each card is a row with "What it found" under its count, and the four
sections after the cards fold under their headings - each heading and the sentence introducing it
left in place, the table behind a tap. What these tests hold:

* the overview is short on load, with every experiment still on it;
* the sentences that qualify the lab are on the page without a tap: "not investment advice", how
  many results were weaker after their paper, and that the lab sets no weight;
* nothing is removed - a tap on a heading, or an address naming it, opens its fold; paper shows all;
* since 2026-12-10 (owner, 2026-12-09: "there is just way too many words everywhere") **a wide screen
  folds the same four sections and its cards are as compact** - it showed 4,638 words down 11,550 px.

The bounds are per card and for the page's fixed parts, never one ceiling on a list that grows by an
experiment at a time (``test_lab_reading_and_access.py`` says why). Every wait is on a condition.

2026-12-08 (owner: "consider making things scrollable to the right and left, so it reduces how long
everything is"): the cards are two rows that scroll sideways, 456 px where the list was 2,895 px at
375 px. A card is 84% of the screen, so "What it found" sits under the count at every phone width -
it sat beside it from 372 px while the cards were a list of twenty and the line saved was twenty
lines. The per-card bound is therefore the one the narrow layout always had (215 px), the box the
cards scroll in is bounded on its own, and ``test_lab_reading_and_access.py``'s last test holds the
sideways rows themselves.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import factor_lab as fl  # noqa: E402

PAGE = ROOT / "lab.html"
WAIT = 8000
FOLDS = ["o-after", "o-score", "o-map", "o-how"]
READY = "window.LAB_STATE && window.LAB_STATE() && window.LAB_STATE().id === 'overview'"
PROBE = "document.querySelectorAll('.sec-body, .sec-t, section.fold, section.shut').length"


@pytest.fixture(scope="module")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")
    with sync_api.sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


def _open(browser, width=375, height=812, hash_="#overview"):
    ctx = browser.new_context(viewport={"width": width, "height": height})
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(PAGE.as_uri() + hash_, wait_until="load", timeout=60000)
    page.wait_for_function(READY, timeout=WAIT)
    return ctx, page, errors


def _shut(page) -> list[str]:
    return page.evaluate("[...document.querySelectorAll('section.fold.shut > h3')].map(h => h.id)")


@pytest.mark.parametrize("width", [375, 320])
def test_on_a_phone_the_overview_is_short_with_every_experiment_on_it(browser, width):
    ctx, page, errors = _open(browser, width)
    try:
        page.wait_for_function("document.querySelectorAll('section.fold.shut').length === 4", timeout=WAIT)
        assert _shut(page) == FOLDS
        n = len(fl.EXPERIMENTS)
        assert page.evaluate("[...document.querySelectorAll('.card .card-a strong')].filter(e => e.offsetParent).length") == n
        r = page.evaluate("""() => { const cards = [...document.querySelectorAll('.card')].map(c => c.offsetHeight);
            return { page: document.documentElement.scrollHeight, cards: cards.reduce((a, b) => a + b, 0),
                     box: document.querySelector('#o-exp ~ .cards').offsetHeight, tallest: Math.max(...cards),
                     hero: document.querySelector('.hero').offsetHeight,
                     folds: [...document.querySelectorAll('section.fold')].reduce((a, s) => a + s.offsetHeight, 0),
                     sideways: document.documentElement.scrollWidth > document.documentElement.clientWidth }; }""")
        assert not r["sideways"], r
        # per card where the list grows, a ceiling only on what does not: about 187 px a card with the
        # button under the count (it was 146 at 375 px while the button sat beside it - see the note
        # above), 620 px of introduction, 700 of folds; and the box the cards scroll in is two rows
        assert r["cards"] / n < 215, (r, n)
        assert r["box"] <= 2 * r["tallest"] + 40, r
        assert r["hero"] < (700 if width == 375 else 820), r
        assert r["folds"] < 900, r
        assert r["page"] - r["box"] < 3600, r                   # everything but the cards; it was 10,200
        # each fold's heading is a button of a comfortable size that says it is closed
        rows = page.evaluate("""[...document.querySelectorAll('section.fold > h3 > button.sec-t')].map(b =>
            [b.getBoundingClientRect().height, b.getAttribute('aria-expanded'), !!document.getElementById(b.getAttribute('aria-controls'))])""")
        assert len(rows) == 4 and all(h >= 44 and e == "false" and c for h, e, c in rows), rows
        assert errors == []
    finally:
        ctx.close()


def test_on_a_phone_what_it_found_sits_under_the_count_and_never_on_it(browser):
    """At every phone width the button is on the line under the count (2026-12-08; from 372 px it
    shared the count's line until the cards became sideways rows 84% of the screen wide). The two never
    overlap, the button keeps its 44 px, and it stays inside its card."""
    for width in (320, 360, 372, 375, 390):
        ctx, page, errors = _open(browser, width)
        try:
            page.wait_for_function("document.querySelectorAll('.card .card-more').length > 0", timeout=WAIT)
            rows = page.evaluate("""[...document.querySelectorAll('.card')].map(c => {
                const g = document.createRange(); g.selectNodeContents(c.querySelector('.m-l'));
                const l = g.getBoundingClientRect(), b = c.querySelector('.card-more').getBoundingClientRect();
                const sameLine = b.top < l.bottom && l.top < b.bottom;
                return { sameLine, gap: sameLine ? b.left - l.right : b.top - l.bottom, h: b.height,
                         inside: b.right <= c.getBoundingClientRect().right && b.bottom <= c.getBoundingClientRect().bottom + 1 }; })""")
            assert len(rows) == len(fl.EXPERIMENTS)
            assert all(r["h"] >= 44 and r["inside"] for r in rows), (width, rows)
            assert not any(r["sameLine"] for r in rows), (width, rows)
            assert min(r["gap"] for r in rows) >= 0, (width, rows)
            assert errors == []
        finally:
            ctx.close()


def test_on_a_phone_the_sentences_that_qualify_the_lab_need_no_tap(browser):
    ctx, page, _ = _open(browser)
    try:
        page.wait_for_function("document.querySelectorAll('section.fold.shut').length === 4", timeout=WAIT)
        shown = page.evaluate("document.body.innerText").replace("’", "'")
        for words in ("A teaching tool, not investment advice.", "were weaker once their paper's sample ended",
                      "The lab does not set the screener's weights", "Not investment advice."):
            assert words in shown, words
        # the introducing sentence is still the heading's next sibling, in view
        assert page.evaluate("document.querySelector('#o-after + p').getBoundingClientRect().height") > 0
        assert page.evaluate("document.querySelector('#o-score + p').getBoundingClientRect().height") > 0
    finally:
        ctx.close()


def test_a_tap_or_an_address_opens_a_fold_and_nothing_is_removed(browser):
    wide_ctx, wide, _ = _open(browser, 1280, 900)
    ctx, page, errors = _open(browser)
    try:
        page.wait_for_function("document.querySelectorAll('section.fold.shut').length === 4", timeout=WAIT)
        text = "document.getElementById('lab').textContent.replace(/\\s+/g, '')"
        assert page.evaluate(text) == wide.evaluate(text)                   # every word, folded or not
        n_after = page.evaluate("LAB_DATA.after_the_paper.length")
        assert page.evaluate("document.querySelectorAll('#o-after-body #t-after tbody tr').length") == n_after
        assert page.evaluate("document.getElementById('o-after-body').offsetHeight") == 0
        page.click("#o-after .sec-t")
        page.wait_for_function("document.getElementById('t-after').offsetHeight > 500", timeout=WAIT)
        assert page.get_attribute("#o-after .sec-t", "aria-expanded") == "true"
        assert page.evaluate("window.LAB_STATE().id") == "overview"
        assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
        page.click("#o-after .sec-t")
        page.wait_for_function("document.getElementById('o-after-body').offsetHeight === 0", timeout=WAIT)
        # an address that names a section opens it, and the scene's own address is kept
        page.evaluate("location.hash = '#o-map'")
        page.wait_for_function("!document.getElementById('o-map').closest('section').classList.contains('shut')", timeout=WAIT)
        page.wait_for_function("document.getElementById('t-map').offsetHeight > 200", timeout=WAIT)
        assert page.evaluate("window.LAB_STATE().id") == "overview"
        assert _shut(page) == ["o-after", "o-score", "o-how"]
        page.emulate_media(media="print")                                   # paper shows every fold
        assert page.evaluate("[...document.querySelectorAll('.sec-body')].filter(e => getComputedStyle(e).display === 'none').length") == 0
        assert errors == []
    finally:
        ctx.close()
        wide_ctx.close()


WIDE_WORDS = 1500            # words on screen at 1440 px on load; 4,638 before 2026-12-10, about 1,220 now


def test_on_a_wide_screen_the_same_four_sections_fold_and_open(browser):
    """Since 2026-12-10 the tables after the cards fold at every width: each heading and the sentence
    introducing it stay, the table opens from the heading, and a window narrowed and widened again is
    as it loaded."""
    ctx, page, errors = _open(browser, 1440, 900)
    try:
        page.wait_for_function("document.querySelectorAll('section.fold.shut').length === 4", timeout=WAIT)
        got = page.evaluate("""() => { const W = t => (t.trim().match(/\\S+/g) || []).length;
            return { words: W(document.body.innerText),
                     heads: [...document.querySelectorAll('section.fold > h3')].map(h => h.id),
                     lead: [...document.querySelectorAll('section.fold')].map(s => { const p = s.querySelector(':scope > p'); return !p || p.getClientRects().length > 0; }),
                     tables: ['t-after', 't-score', 't-map'].map(id => document.getElementById(id).getClientRects().length) }; }""")
        assert got["words"] <= WIDE_WORDS, got["words"]
        assert got["heads"] == FOLDS and all(got["lead"]) and got["tables"] == [0, 0, 0], got
        for hid, tid in (("o-after", "t-after"), ("o-score", "t-score"), ("o-map", "t-map")):
            page.click(f"#{hid} .sec-t")
            assert page.evaluate(f"document.getElementById('{tid}').offsetHeight") > 200, tid
            assert page.get_attribute(f"#{hid} .sec-t", "aria-expanded") == "true"
            page.click(f"#{hid} .sec-t")
        wide_html = page.evaluate("document.getElementById('lab').innerHTML")
        page.set_viewport_size({"width": 375, "height": 812})
        page.wait_for_function("getComputedStyle(document.querySelector('.cards')).gridAutoFlow === 'column'", timeout=WAIT)
        page.set_viewport_size({"width": 1440, "height": 900})
        page.wait_for_function("getComputedStyle(document.querySelector('.cards')).gridAutoFlow !== 'column'", timeout=WAIT)
        assert page.evaluate("document.getElementById('lab').innerHTML") == wide_html
        assert page.evaluate("document.querySelectorAll('section.fold.shut').length") == 4
        assert errors == []
    finally:
        ctx.close()
