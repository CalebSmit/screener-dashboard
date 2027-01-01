"""The phone pass: on a phone the page is short on arrival and everything long opens on request.

WHY THIS EXISTS - 2026-11-22 (owner, after reading the dashboard on his phone): *"there is too
much info and it got way too long and hard to know where to go."* Measured at 375px that day:

- the ranking began **4,514px** down the home page (five and a half screens);
- one stock's sheet was **9,819px** long, every one of its sections open;
- Market backdrop opened to **6,760px**;
- the Methodology was one **73,020px** column with no contents list (its rail hides below 900px).

The fix is one rule applied everywhere: **on a phone, a long part is a heading that says what is
inside it, and it opens with one tap.** Nothing leaves the page, no number or sentence changes,
and the desktop page is untouched - every rule is inside ``@media screen and (max-width: 760px)``
(``generate_dashboard._css_phone``) or behind ``isPhone()`` (``_js_phone``).

What these tests hold:

- the folding is **phone only** and **screen only** (a printed page shows everything);
- everything folded is **reachable**: by its heading, by any link that targets it, by the tabs;
- a folded filter is never a silent filter - the Filters button counts the ones in use;
- "Read with care" - the trap flags and the count of metrics behind the score - is never folded.

**The ranking's rows, 2026-11-23** (owner: "Yes, simplify rows"). A phone row carried nine numbers -
the composite and eight labelled scores, 450 figures in the first fifty rows, 80px a row. It is now
rank, move, ticker, the whole company name, any trap flag and the composite, 58px; the eight scores
are on the stock, or back on every row with one tap ("Show the 8 scores", which restores the earlier
row exactly). A list sorted by a category shows that category's score on each row, because an order
the row cannot explain is worse than a long row.

Heights are asserted as budgets per folded part, not as page totals: a total moves with the day's
data (how many chips a leader has, how long a headline runs) and a part's folded height does not.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402
from tests import examples  # noqa: E402 - the stock a browser test opens

try:
    from playwright import sync_api
except Exception:  # noqa: BLE001
    sync_api = None

PAGE = ROOT / "index.html"
PAYLOAD = ROOT / "dashboard_data.js"
EX = examples.stock("EXPE")  # a stock with every section of the sheet
FOLDED = ["section-categories", "section-context", "section-history"]  # price targets lead the sheet, open (owner, 2027-01-01)
# How it adds up starts folded at every width since 2027-01-01: the score tiles above it already print each category's points
ALWAYS_FOLDED = ["section-contribution", "section-snapshot", "section-peers", "section-provenance"]


# --------------------------------------------------------------------------- the source


def test_every_phone_rule_is_phone_only_and_screen_only():
    """The pass may not reach the desktop page or a printed one. Outside the one media block the
    stylesheet does a single thing: hide the three phone-only controls everywhere else."""
    css = gd._css_phone()
    assert css.count("@media") == 1 and "@media screen and (max-width: 760px)" in css
    outside = css.split("@media screen and (max-width: 760px)")[0]
    rules = re.findall(r"([^{}/]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", outside, flags=re.S))
    assert [(s.strip(), b.strip()) for s, b in rules] == [
        (".guide-open-m, .filters-more-m, .summary-more-m, .rows-scores-m", "display: none;")]


def test_the_phone_styles_and_script_are_emitted_last():
    """Emitted after every other block, so a phone rule wins a tie without ``!important``."""
    html = gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")
    assert html.index("THE STOCK SHEET (UI elevation, 2026-10-27)") < html.index("THE PHONE PASS (2026-11-22)")
    assert html.count("THE PHONE PASS (2026-11-22)") == 2  # the stylesheet and the script
    assert html.rindex("</style>") > html.index("THE PHONE PASS (2026-11-22)")


def test_every_folding_sheet_section_says_what_is_inside():
    """A folded section is a heading plus one line naming its contents; a heading alone sends a
    reader in to find out. The line is the heading's ``data-hint``, shown by CSS on a phone."""
    html = gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")
    for sid in FOLDED + ALWAYS_FOLDED:
        block = html[html.index(f'<div class="collapsible' , html.index(f'id="{sid}"') - 60):]
        m = re.search(r'<span class="collapsible-t" data-hint="([^"]+)">([^<]+)</span>', block[:900])
        assert m, f"{sid}: no hint on its heading"
        assert 15 <= len(m.group(1)) <= 60, f"{sid}: hint should be one short line, got {m.group(1)!r}"
        assert not re.search(r"\d", m.group(1)), f"{sid}: a hint describes, it never states a figure"


# --------------------------------------------------------------------------- the browser

needs_browser = pytest.mark.skipif(sync_api is None or not PAGE.exists() or not PAYLOAD.exists(),
                                   reason="playwright or the generated dashboard is not present")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


def _open(browser, width=375, height=812, hash_=""):
    phone = width <= 760
    ctx = browser.new_context(viewport={"width": width, "height": height}, is_mobile=phone, has_touch=phone)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(PAGE.as_uri() + hash_, wait_until="load", timeout=60000)
    page.wait_for_function("document.querySelectorAll('#universe-tbody tr[data-t]').length > 0", timeout=30000)
    return ctx, page, errors


def _open_sheet(page, ticker=EX):
    page.evaluate("t => openStockDetail(t)", ticker)
    page.wait_for_function("document.getElementById('stock-modal').style.display !== 'none' "
                           "&& document.querySelectorAll('#modal-summary-body p').length > 0", timeout=15000)
    # the workings' metric rows are drawn from the percentiles in dashboard_detail.js (2026-11-26)
    from tests import sheet_warm
    sheet_warm.detail_loaded(page)


def _shown(page, selector):
    """Is the first match laid out (not display:none, not inside something that is)?"""
    return page.evaluate("s => { const e = document.querySelector(s); return !!e && e.getClientRects().length > 0; }", selector)


def _no_sideways_scroll(page):
    return page.evaluate("document.documentElement.scrollWidth <= innerWidth")


@needs_browser
def test_on_a_phone_the_sheet_opens_short_and_every_section_is_one_tap_away(browser):
    ctx, page, errors = _open(browser)
    try:
        _open_sheet(page)
        state = page.evaluate("""ids => ids.map(id => { const e = document.getElementById(id);
            const t = e.querySelector('.collapsible-t');
            return { id, shown: e.style.display !== 'none', folded: e.classList.contains('collapsed'), h: e.offsetHeight,
                     hint: getComputedStyle(t, '::after').content, expanded: e.querySelector('.collapsible-header').getAttribute('aria-expanded') }; })""",
                              FOLDED + ALWAYS_FOLDED)
        for s in state:
            if not s["shown"]:
                continue  # Rank history is absent for a stock with no comparable run
            assert s["folded"], f"{s['id']} is open on arrival"
            assert s["expanded"] == "false", f"{s['id']}: aria-expanded should say it is folded"
            assert s["hint"] not in ("none", '""', "normal"), f"{s['id']}: the folded heading shows no hint"
            assert s["h"] <= 110, f"{s['id']}: a folded section is a heading and a line, not {s['h']}px"
        # every route in opens what it targets: the tabs (goToModal), a score tile, a case-against row
        page.evaluate("goToModal('section-context')")
        assert not page.evaluate("document.getElementById('section-context').classList.contains('collapsed')")
        assert _shown(page, "#modal-context .ctx-card")
        page.evaluate("openWorkings('valuation')")
        assert not page.evaluate("document.getElementById('section-categories').classList.contains('collapsed')")
        go = page.evaluate("""() => { const row = document.querySelector('#modal-case-list [onclick*="goToModal"], #modal-case-list [data-go]');
            if (!row) return null; row.click(); const m = (row.getAttribute('onclick') || '').match(/goToModal\\('([^']+)'\\)/);
            return m ? m[1] : (row.dataset.go || null); }""")
        if go:
            assert not page.evaluate("id => document.getElementById(id).classList.contains('collapsed')", go), go
        # the reader's choice stands from stock to stock, as it does on a wide screen
        page.evaluate("stepStock(1)")
        assert not page.evaluate("document.getElementById('section-context').classList.contains('collapsed')")
        assert _no_sideways_scroll(page)
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_on_a_wide_screen_nothing_is_folded_by_the_phone_pass(browser):
    ctx, page, errors = _open(browser, 1440, 900)
    try:
        _open_sheet(page)
        folded = page.evaluate("ids => ids.filter(id => document.getElementById(id).classList.contains('collapsed'))", FOLDED)
        assert folded == [], f"the phone pass folded {folded} at 1440px"
        for sel in ("#filters-more-m", "#rows-scores-m"):
            assert not _shown(page, sel), f"{sel} is a phone control and shows at 1440px"
        # since 2027-01-01 (owner: "I don't want so many words") the guide and the summary's sentences
        # open on request at every width - the visual-first layer's rules, not the phone pass's
        # Why it ranks here is off the sheet until a row of The case against asks for it (owner, 2027-01-01)
        assert not _shown(page, "#modal-summary"), "Why it ranks here shows on a sheet nobody asked it on"
        page.evaluate("document.getElementById('modal-summary').classList.add('vf-shown')")
        for sel in ("#guide-open-m", "#summary-more-m"):
            assert _shown(page, sel), f"{sel} opens its words at every width and is missing at 1440px"
        assert not _shown(page, "#guide .guide-steps")
        assert page.evaluate("document.getElementById('dist').className") == "dist" and _shown(page, "#dist-plot svg")
        care = page.evaluate("[...document.querySelectorAll('#modal-summary-body .summary-lead, #modal-summary-body .summary-flags, #modal-summary-body .summary-confidence')].map(e => e.getClientRects().length > 0)")
        assert care and all(care), "the lead line and Read with care never fold, at any width"
        page.click("#summary-more-m")
        hidden = page.evaluate("[...document.querySelectorAll('#modal-summary-body .summary-fold')].filter(e => e.getClientRects().length === 0).length")
        assert hidden == 0, "The reasons in words left a sentence folded at 1440px"
        assert page.evaluate("getComputedStyle(document.querySelector('#stock-modal .collapsible-t'), '::after').content") in ("none", "normal")
        row = page.evaluate("""() => { const r = document.querySelector('#universe-tbody tr[data-t]');
            return { h: r.getBoundingClientRect().height, sc: [...r.querySelectorAll('td.sc')].filter(c => c.getClientRects().length > 0).length }; }""")
        assert row == {"h": 40, "sc": 8}, f"the wide table's row changed: {row}"
        # (the Methodology is not in this list any more: its sections fold at every width since
        # 2026-12-10 - test_the_methodology_opens_to_its_headings_at_every_width)
        assert not errors, errors
    finally:
        ctx.close()


METH_OPEN_WORDS = 1100       # words on screen when the Methodology opens: 15,947 at 1440px before 2026-12-10, 950 after
METH_JS = """() => { const b = document.querySelector('#methodology-modal .methodology-body');
    const W = t => (t.trim().match(/\\S+/g) || []).length, on = e => e.getClientRects().length > 0;
    const hs = [...b.children].filter(e => e.tagName === 'H2');
    const cs = [...b.querySelectorAll('h3.m-acc3')].filter(h => /^\\d+\\.\\s/.test(h.textContent.trim()));    // the numbered categories
    return { n: hs.length, expanded: hs.map(h => h.getAttribute('aria-expanded')), headsOn: hs.filter(on).length,
             words: W(b.innerText), all: W(b.textContent),
             cats: cs.length, catsOn: cs.filter(on).length, catsOpen: cs.filter(h => h.getAttribute('aria-expanded') === 'true').length,
             catSec: cs.length ? cs[0].dataset.msec : null,
             inCats: [...b.querySelectorAll('[data-msub]')].filter(on).length,
             folded: b.querySelectorAll('.m-folded, .m-folded3').length,
             all_label: (b.querySelector('.method-all') || {}).textContent }; }"""


@needs_browser
@pytest.mark.parametrize("width, height", [(1440, 900), (375, 812)])
def test_the_methodology_opens_to_its_headings_at_every_width(browser, width, height):
    """Owner, 2026-12-09: "there is just way too many words everywhere." On a wide screen the
    Methodology opened to 15,947 words down 39,653px; a phone had folded it since 2026-11-22. Now
    both open to the Overview and a heading per section, and each of the eight categories is a
    heading of its own inside its section (plan/methodology-fewer-words.md, phase 1). Nothing is
    removed: a heading, the contents rail, a link in the text and "Open all sections" open what they
    name, and paper shows everything."""
    ctx, page, errors = _open(browser, width, height)
    try:
        page.evaluate("openMethodology()")
        page.wait_for_function("document.querySelectorAll('#methodology-modal .methodology-body h2.m-acc').length > 0", timeout=15000)
        got = page.evaluate(METH_JS)
        if got["n"] < 4 or not got["cats"]:
            pytest.skip("MISSING DATA: the methodology has fewer than four sections or no numbered categories; nothing to fold")
        n, cats, sec = got["n"], got["cats"], got["catSec"]
        assert got["expanded"] == ["true"] + ["false"] * (n - 1) and got["headsOn"] == n
        assert got["words"] <= METH_OPEN_WORDS, got["words"]
        assert got["all"] > 5 * got["words"], "the document is all still there, behind its headings"
        assert got["catsOn"] == 0 and got["inCats"] == 0
        # its section opened, the categories are a list of headings and none of their text
        page.click(f"#methodology-modal .methodology-body h2[data-msec-head='{sec}']")
        got = page.evaluate(METH_JS)
        assert got["catsOn"] == cats and got["catsOpen"] == 0 and got["inCats"] == 0, got
        # a category opens from its heading, by pointer and by keyboard, and only that one
        page.evaluate("document.querySelector('#methodology-modal h3[data-msub-head=\"0\"]').click()")
        shown = page.evaluate("""() => { const b = document.querySelector('#methodology-modal .methodology-body'), on = e => e.getClientRects().length > 0;
            // (the page never draws the rule between two categories: `hr` is display none in the methodology)
            return [[...b.querySelectorAll('[data-msub="0"]:not(hr)')].every(on), [...b.querySelectorAll('[data-msub="1"]')].some(on)]; }""")
        assert shown == [True, False]
        page.focus("#methodology-modal h3[data-msub-head='1']")
        page.keyboard.press("Enter")
        assert page.get_attribute("#methodology-modal h3[data-msub-head='1']", "aria-expanded") == "true"
        assert _shown(page, "#methodology-modal .methodology-body [data-msub='1']")
        # Open all sections / Close all sections
        assert got["all_label"] == "Open all sections"
        page.evaluate("document.querySelector('#methodology-modal .method-all').click()")
        got = page.evaluate(METH_JS)
        assert got["folded"] == 0 and got["catsOpen"] == cats and got["expanded"] == ["true"] * n
        assert page.evaluate("document.querySelectorAll('#methodology-modal .m-para:not(.m-open)').length") == 0
        assert got["all_label"] == "Close all sections" and got["words"] > 0.95 * got["all"]
        page.evaluate("document.querySelector('#methodology-modal .method-all').click()")
        got = page.evaluate(METH_JS)
        assert got["expanded"] == ["true"] + ["false"] * (n - 1) and got["catsOpen"] == 0 and got["words"] <= METH_OPEN_WORDS
        # a link in the text to a category opens its section and the category
        target = page.evaluate("""() => { const b = document.querySelector('#methodology-modal .methodology-body');
            const h = b.querySelector('h3[data-msub-head="2"]');
            const a = document.createElement('a'); a.href = '#' + methodSlug(h.textContent); a.textContent = 'x';
            b.querySelector('[data-msec="0"]').appendChild(a); a.click();
            return [b.querySelector('h2[data-msec-head="' + h.dataset.msec + '"]').getAttribute('aria-expanded'), h.getAttribute('aria-expanded'),
                    [...b.querySelectorAll('[data-msub="2"]:not(hr)')].every(e => e.getClientRects().length > 0)]; }""")
        assert target == ["true", "true", True], "a link to a folded category did not open it"
        if width > 900:                                                         # the contents rail is a wide-screen control
            last = page.evaluate("""() => { const b = document.querySelector('#methodology-modal .methodology-body');
                const links = b.querySelectorAll('.method-toc a'); links[links.length - 1].click();
                const hs = [...b.children].filter(e => e.tagName === 'H2'); return hs[hs.length - 1].getAttribute('aria-expanded'); }""")
            assert last == "true", "the contents rail did not open the section it names"
        # paper shows everything, and no chevron
        page.evaluate("methAll(false)")
        page.emulate_media(media="print")
        hidden = page.evaluate("[...document.querySelectorAll('#methodology-modal .m-folded:not(hr), #methodology-modal .m-folded3:not(hr)')].filter(e => getComputedStyle(e).display === 'none').length")
        assert hidden == 0, f"{hidden} folded parts of the methodology would not print"
        page.emulate_media(media="screen")
        assert _no_sideways_scroll(page)
        assert not errors, errors
    finally:
        ctx.close()


# Words on screen in an opened category with its long paragraphs behind their leads. Before
# 2026-12-10's second pass: Quality 1,101, Momentum 652, Valuation 663, Risk 514, Growth 804, Investment 795.
PARA_BUDGETS = {"1. Valuation": 360, "2. Quality": 600, "3. Growth": 290, "4. Momentum": 500, "5. Risk": 260, "8. Investment": 190}
PARA_JS = """() => { const b = document.querySelector('#methodology-modal .methodology-body');
    const W = t => (t.trim().match(/\\S+/g) || []).length, on = e => e.getClientRects().length > 0;
    // every section and sub-heading open, every long paragraph as the page leaves it
    b.querySelectorAll('h2.m-acc').forEach(h => methSetOpen(b, h.dataset.msecHead, true));
    b.querySelectorAll('h3.m-acc3').forEach(h => methSetSub(b, h.dataset.msubHead, true));
    const secOf = p => { let n = p; while (n.parentNode !== b) n = n.parentNode;
        return b.querySelector('h2[data-msec-head="' + n.dataset.msec + '"]').textContent.trim(); };
    const paras = [...b.querySelectorAll('.m-para')].map(p => { const lead = p.querySelector('.m-lead'), more = p.querySelector('.m-more'), tail = lead.querySelector('.m-tail');
        return { lead: lead.textContent.trim(), shown: p.innerText.replace(/\\s+/g, ' ').trim(), sec: secOf(p), moreOn: on(more), behind: W(more.textContent),
                 role: lead.getAttribute('role'), tab: lead.getAttribute('tabindex'), exp: lead.getAttribute('aria-expanded'),
                 leadH: lead.getBoundingClientRect().height, tailLines: tail.getClientRects().length }; });
    const cats = {};
    b.querySelectorAll('h3.m-acc3').forEach(h => { cats[h.textContent.trim()] =
        [...b.querySelectorAll('[data-msub="' + h.dataset.msubHead + '"]')].filter(e => e.parentNode === b && on(e)).reduce((s, e) => s + W(e.innerText), 0); });
    const whole = t => [...b.querySelectorAll('p, li')].filter(p => p.textContent.trim().indexOf(t) === 0).map(p => p.classList.contains('m-para') || !!p.closest('.m-para'));
    return { paras, cats, words: W(b.innerText), all: W(b.textContent), over: b.scrollWidth - b.clientWidth,
             caveats: [whole('Known weakness.'), whole('Among large companies, and lately.'), whole('Rationale.'), whole('Note on the limits of this data')] }; }"""


@needs_browser
@pytest.mark.parametrize("width, height", [(1440, 900), (375, 812)])
def test_inside_a_section_a_long_paragraph_opens_from_its_bold_lead(browser, width, height):
    """Plan phase 2. After the first pass an opened category was still 430 to 1,100 words, most of it
    two or three long paragraphs under the table. Each of those is now its bold lead - with its first
    sentence where that sentence is the page's verdict - and opens from it. The lists are the
    generator's (METHOD_FOLD, METHOD_KEEP); the document's side is tests/test_overview_reading_order.py."""
    ctx, page, errors = _open(browser, width, height)
    try:
        page.evaluate("openMethodology()")
        page.wait_for_function("document.querySelectorAll('#methodology-modal .methodology-body h2.m-acc').length > 0", timeout=15000)
        got = page.evaluate(PARA_JS)
        paras = got["paras"]
        if not paras:
            pytest.skip("MISSING DATA: the methodology on this page has none of the paragraphs METHOD_FOLD names")
        # one folded paragraph per rule, each a button that says it is closed, none in a section kept whole
        assert len(paras) == len(gd.METHOD_FOLD), [p["lead"] for p in paras]
        for p in paras:
            rules = [(lead, kept) for lead, kept in gd.METHOD_FOLD if p["lead"].startswith(lead)]
            assert rules, p["lead"]
            assert (p["role"], p["tab"], p["exp"], p["moreOn"]) == ("button", "0", "false", False), p
            assert p["sec"] not in gd.METHOD_WHOLE, p
            assert p["behind"] >= 80, f"{p['lead']!r} hides only {p['behind']} words: a paragraph this short is not folded"
            kept = [k for _, k in rules if k and p["shown"].endswith(k)]
            if all(k is None for _, k in rules):
                assert p["shown"] == p["lead"], p["shown"]
            else:
                assert len(kept) == 1 and len(p["shown"].split()) <= len(p["lead"].split()) + 30, p["shown"]
            assert p["tailLines"] == 1, f"the chevron of {p['lead']!r} sits alone on a line"
            if width <= 760:
                assert p["leadH"] >= 40, f"{p['lead']!r} is a {p['leadH']}px tap target"
        # the caveats and the Rationale are whole
        assert all(c and not any(c) for c in got["caveats"]), got["caveats"]
        # with every part open, nothing is wider than the column: a formula written as one long
        # token ('max(abs(Estimated),') pushed Analyst Revisions' table 6px past it at 375 (2026-12-13)
        assert got["over"] <= 0, f"the opened Methodology scrolls sideways by {got['over']}px at {width}px"
        assert got["all"] - got["words"] >= 3500, "the long paragraphs are not behind their leads"
        for cat, budget in PARA_BUDGETS.items():
            name = next(k for k in got["cats"] if k.startswith(cat))
            assert got["cats"][name] <= budget, f"{name} opens to {got['cats'][name]} words"
        # a sub-heading of a section the generator names opens like a category
        subs = page.evaluate("""names => { const b = document.querySelector('#methodology-modal .methodology-body');
            return [...b.querySelectorAll('h2.m-acc')].filter(h => names.includes(h.textContent.trim()))
                .map(h => [...b.querySelectorAll('h3.m-acc3[data-msec="' + h.dataset.msecHead + '"]')].length); }""", list(gd.METHOD_SUBHEADS))
        assert subs and all(n >= 3 for n in subs), subs
        # it opens from the lead by pointer, closes by keyboard, and "Open all sections" opens every one
        first = "#methodology-modal .m-para .m-lead"
        page.evaluate("document.querySelector('#methodology-modal .m-para .m-tail').click()")
        assert page.get_attribute(first, "aria-expanded") == "true"
        assert page.evaluate("document.querySelector('#methodology-modal .m-para .m-more').getClientRects().length") > 0
        page.focus(first)
        page.keyboard.press("Enter")
        assert page.get_attribute(first, "aria-expanded") == "false"
        page.evaluate("methAll(true)")
        assert page.evaluate("[...document.querySelectorAll('#methodology-modal .m-lead')].every(l => l.getAttribute('aria-expanded') === 'true')")
        page.evaluate("methAll(false)")
        assert page.evaluate("document.querySelectorAll('#methodology-modal .m-para.m-open').length") == 0
        # paper shows every paragraph whole
        page.emulate_media(media="print")
        assert page.evaluate("[...document.querySelectorAll('#methodology-modal .m-more')].every(m => getComputedStyle(m).display !== 'none')")
        page.emulate_media(media="screen")
        assert _no_sideways_scroll(page)
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_on_a_phone_the_summary_folds_its_sentences_and_never_read_with_care(browser):
    ctx, page, errors = _open(browser)
    try:
        _open_sheet(page)
        # off the sheet until asked for (owner, 2027-01-01); a case-against row that points at it shows it opened
        assert page.evaluate("document.getElementById('modal-summary').getClientRects().length") == 0
        page.evaluate("document.getElementById('modal-summary').classList.add('vf-shown')")
        got = page.evaluate("""() => { const b = document.getElementById('modal-summary-body');
            const vis = e => e.getClientRects().length > 0;
            const labels = [...b.querySelectorAll('.summary-group-label')].map(e => [e.textContent.trim(), vis(e), e.classList.contains('summary-fold')]);
            return { labels, lead: vis(b.querySelector('.summary-lead')),
                     care: [...b.querySelectorAll('.summary-flags, .summary-confidence')].map(vis),
                     folded: [...b.querySelectorAll('p.summary-fold')].map(vis),
                     btn: document.getElementById('summary-more-m').hidden ? null : document.getElementById('summary-more-m').textContent }; }""")
        assert got["lead"], "the lead sentence is hidden"
        assert got["care"] and all(got["care"]), "Read with care must never be folded: it carries the trap flags"
        for name, visible, fold in got["labels"]:
            assert fold == (name in ("What drives the score", "What changed", "Context")), f"{name}: wrong fold membership"
            assert visible != fold, f"{name}: should be {'folded' if fold else 'shown'} on arrival"
        if not got["folded"]:
            assert got["btn"] is None, "a button with nothing behind it"
            return
        assert not any(got["folded"]) and got["btn"] == "The reasons in words"
        # let the sheet's header fold before tapping, or the tap can land on what moved (tests/phone.py)
        from tests import phone as phone_taps
        phone_taps.bring_into_view(page, "#summary-more-m")
        page.click("#summary-more-m")
        after = page.evaluate("""() => [[...document.querySelectorAll('#modal-summary-body p.summary-fold')].every(e => e.getClientRects().length > 0),
            document.getElementById('summary-more-m').textContent, document.getElementById('summary-more-m').getAttribute('aria-expanded')]""")
        assert after == [True, "Show less", "true"]
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_on_a_phone_the_home_page_is_headings_until_asked(browser):
    ctx, page, errors = _open(browser)
    try:
        # the first-visit guide: one line, opened by its own button and by "How to read this"
        assert _shown(page, "#guide-open-m") and not _shown(page, "#guide .guide-steps")
        assert page.evaluate("document.getElementById('guide').offsetHeight") <= 70
        page.click("#guide-open-m")
        assert _shown(page, "#guide .guide-steps") and page.get_attribute("#guide-open-m", "aria-expanded") == "true"
        page.click("#guide-open-m")
        assert not _shown(page, "#guide .guide-steps")
        page.evaluate("showGuide()")
        assert _shown(page, "#guide .guide-steps"), "How to read this must show the guide open, not its one line"
        # the dot chart leads the phone's first screen, open (owner, 2027-01-01: "Visuals tell a thousand
        # words"); its title still closes it, and it reopens at the width it was drawn at
        page.wait_for_function("document.querySelectorAll('#dist-plot svg').length === 1", timeout=15000)
        first = page.evaluate("""() => { const d = document.getElementById('dist'), p = document.getElementById('dist-plot');
            return [p.offsetHeight > 100, getComputedStyle(p).visibility, d.querySelector('.dist-head').getAttribute('aria-expanded'),
                    p.getBoundingClientRect().top < innerHeight]; }""")
        assert first == [True, "visible", "true", True], first
        page.click("#dist .dist-head")
        page.wait_for_function("document.querySelectorAll('#dist-plot svg').length === 1", timeout=15000)
        dist = page.evaluate("""() => { const d = document.getElementById('dist'), p = document.getElementById('dist-plot');
            return { h: d.offsetHeight, plot: p.offsetHeight, hidden: getComputedStyle(p).visibility,
                     expanded: d.querySelector('.dist-head').getAttribute('aria-expanded'), w: p.querySelector('svg').getBoundingClientRect().width }; }""")
        assert dist["plot"] == 0 and dist["hidden"] == "hidden" and dist["expanded"] == "false" and dist["h"] <= 80, dist
        page.click("#dist .dist-head")
        opened = page.evaluate("""() => { const p = document.getElementById('dist-plot');
            return [p.offsetHeight > 100, getComputedStyle(p).visibility, p.querySelector('svg').getBoundingClientRect().width,
                    document.querySelector('#dist .dist-head').getAttribute('aria-expanded')]; }""")
        assert opened[0] and opened[1] == "visible" and opened[3] == "true", opened
        assert opened[2] == dist["w"] and 200 < opened[2] <= 375, "the chart must open at the width it was drawn at"
        # a leader's card: name, composite and reasons; the bars and run strip are in its sheet
        page.wait_for_function("document.querySelectorAll('#top5-row .top5-card .top5-ticker').length > 0", timeout=15000)
        assert _shown(page, "#top5-row .top5-card .traits") and not _shown(page, "#top5-row .top5-card .t5-fp")
        # the section tiles: a title and the headline, each a short row
        tiles = page.evaluate("""() => [...document.querySelectorAll('#sec-grid > .collapsible-section.collapsed')]
            .filter(e => e.offsetHeight > 0).map(e => [e.id, e.offsetHeight,
                [...e.querySelectorAll('.sec-blurb, .tile-viz')].filter(x => x.getClientRects().length > 0).length])""")
        assert len(tiles) >= 4, tiles
        for sid, h, extra in tiles:
            assert extra == 0, f"{sid}: its blurb or mini chart still shows on a phone"
            assert h <= 150, f"{sid}: a folded tile is {h}px"
        # opening a tile still shows the whole section
        page.evaluate("toggleSection('sec-changed')")
        assert page.evaluate("document.getElementById('sec-changed').offsetHeight") > 400
        assert _no_sideways_scroll(page)
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_on_a_phone_a_folded_filter_is_never_a_silent_one(browser):
    ctx, page, errors = _open(browser)
    try:
        vis = lambda sel: _shown(page, sel)  # noqa: E731
        assert vis("#filter-search") and vis("#sort-by") and vis("#filters-more-m")
        for sel in ("#filter-sector", "#filter-vt", "#filter-ctx", "#filter-profile", "#filter-comp-min"):
            assert not vis(sel), f"{sel} shows before Filters is opened"
        assert page.evaluate("document.getElementById('filters-more-n').hidden")
        # a filter set from elsewhere on the page (a link, a tile) while the group is folded
        total = page.evaluate("SCREENER_DATA.table_data.length")
        page.evaluate("""() => { const s = document.getElementById('filter-vt'); s.value = 'any';
            s.dispatchEvent(new Event('change', { bubbles: true })); }""")
        page.wait_for_function("!document.getElementById('filters-more-n').hidden", timeout=5000)
        assert page.inner_text("#filters-more-n") == "1"
        assert "1 in use" in page.get_attribute("#filters-more-m", "aria-label")
        assert vis("#filter-clear"), "Clear filters must stay in view while a folded filter is on"
        shown = page.evaluate("document.querySelectorAll('#universe-tbody tr[data-t]').length")
        assert 0 < shown < total and vis("#result-count")
        page.click("#filters-more-m")
        assert vis("#filter-sector") and page.get_attribute("#filters-more-m", "aria-expanded") == "true"
        page.click("#filter-clear")
        page.wait_for_function("document.getElementById('filters-more-n').hidden", timeout=5000)
        assert _no_sideways_scroll(page)
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_on_a_phone_market_backdrop_opens_to_labels_and_gauges(browser):
    ctx, page, errors = _open(browser)
    try:
        # the section draws itself when it is opened, once the context file has landed
        page.wait_for_function("!!window.SCREENER_CONTEXT", timeout=30000)
        if not page.evaluate("!!(window.SCREENER_CONTEXT.market && (window.SCREENER_CONTEXT.market.readings || []).length)"):
            pytest.skip("MISSING DATA: this run published no market backdrop")
        page.evaluate("if (document.getElementById('sec-market').classList.contains('collapsed')) toggleSection('sec-market')")
        page.wait_for_function("document.querySelectorAll('#sec-market .mk-reading').length > 0", timeout=20000)
        # Since 2026-12-09 a reading is its label, its gauge and today's figure in full; the research
        # behind it is a heading that opens, at every width (it was a three-line clamp on a phone).
        got = page.evaluate("""() => { const host = document.getElementById('sec-market');
            const rs = [...host.querySelectorAll('.mk-reading')], gs = [...host.querySelectorAll('.mk-group')];
            const M = window.SCREENER_CONTEXT.market.readings;
            return { readings: rs.length, withWhy: M.filter(r => r.why).length, alert: M.filter(r => r.open).length,
                     details: host.querySelectorAll('.mk-reading > details.mk-why').length,
                     open: host.querySelectorAll('.mk-reading > details.mk-why[open]').length,
                     heads1: [...new Set([...host.querySelectorAll('details.mk-why > summary')].map(s => s.textContent.trim()))],
                     gauges: rs.filter(r => r.querySelector('.mk-r-h').getClientRects().length > 0).length,
                     whole: rs.filter(r => { const p = r.querySelector(':scope > p'); return p && p.scrollHeight <= p.clientHeight + 2; }).length,
                     figures: rs.map((r, i) => r.querySelector(':scope > p').textContent === M[i].now).filter(Boolean).length,
                     tap: Math.min(...[...host.querySelectorAll('details.mk-why > summary')].map(s => s.getBoundingClientRect().height)),
                     groups: gs.length,
                     grids: gs.filter(g => g.querySelector('.mk-grid').getClientRects().length > 0).length,
                     heads: gs.filter(g => g.querySelector('.mk-group-h').getAttribute('aria-expanded') === 'false').length }; }""")
        assert got["readings"] == got["gauges"] == got["whole"] == got["figures"], got
        assert got["details"] == got["withWhy"] >= 1 and got["open"] == got["alert"], got
        assert got["heads1"] == ["What the research says"] and got["tap"] >= 40, got
        assert got["groups"] >= 1 and got["grids"] == 0 and got["heads"] == got["groups"], got
        page.evaluate("document.querySelector('#sec-market details.mk-why:not([open]) > summary').scrollIntoView({block: 'center'})")
        page.click("#sec-market details.mk-why:not([open]) > summary")
        assert page.evaluate("""() => { const d = [...document.querySelectorAll('#sec-market details.mk-why')].find(x => x.open);
            const p = d && d.querySelector('p'); const M = window.SCREENER_CONTEXT.market.readings;
            return !!p && p.getClientRects().length > 0 && M.some(r => r.why === p.textContent); }""")
        page.click("#sec-market .mk-group .mk-group-h")
        assert page.evaluate("""() => { const g = document.querySelector('#sec-market .mk-group');
            return g.querySelector('.mk-grid').getClientRects().length > 0 && g.querySelector('.mk-group-h').getAttribute('aria-expanded') === 'true'; }""")
        assert _no_sideways_scroll(page)
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_on_a_phone_the_methodology_is_its_section_headings_with_overview_open(browser):
    ctx, page, errors = _open(browser)
    try:
        page.evaluate("openMethodology()")
        page.wait_for_function("document.querySelectorAll('#methodology-modal .methodology-body h2').length > 0", timeout=15000)
        got = page.evaluate("""() => { const b = document.querySelector('#methodology-modal .methodology-body');
            const hs = [...b.children].filter(e => e.tagName === 'H2');
            const folded = b.scrollHeight;
            hs.forEach((h, i) => methSetOpen(b, i, true));
            const open = b.scrollHeight;
            hs.forEach((h, i) => methSetOpen(b, i, i === 0));
            return { n: hs.length, acc: hs.filter(h => h.classList.contains('m-acc')).length,
                     expanded: hs.map(h => h.getAttribute('aria-expanded')), folded, open,
                     headsShown: hs.filter(h => h.getClientRects().length > 0).length,
                     first: b.querySelector('[data-msec="0"]').getClientRects().length > 0,
                     last: b.querySelector('[data-msec="' + (hs.length - 1) + '"]').getClientRects().length > 0 }; }""")
        if got["n"] < 4:
            pytest.skip("MISSING DATA: the methodology has fewer than four sections; nothing to fold")
        assert got["acc"] == got["headsShown"] == got["n"], "every section heading stays in view as the contents list"
        assert got["expanded"] == ["true"] + ["false"] * (got["n"] - 1)
        assert got["first"] and not got["last"]
        assert got["folded"] < got["open"] / 3, f"folded {got['folded']}px of {got['open']}px: the fold is not folding"
        # a tap opens a section; a cross-reference into a folded section opens it before the jump
        page.click("#methodology-modal .methodology-body h2[data-msec-head='1']")
        assert page.get_attribute("#methodology-modal .methodology-body h2[data-msec-head='1']", "aria-expanded") == "true"
        assert _shown(page, "#methodology-modal .methodology-body [data-msec='1']")
        target = page.evaluate("""() => { const b = document.querySelector('#methodology-modal .methodology-body');
            const hs = [...b.children].filter(e => e.tagName === 'H2'), h = hs[hs.length - 1];
            const a = document.createElement('a'); a.href = '#' + methodSlug(h.textContent); a.textContent = 'x'; a.id = 'phone-test-link';
            b.querySelector('[data-msec="0"]').appendChild(a); a.click();
            return h.getAttribute('aria-expanded'); }""")
        assert target == "true", "a link into a folded section did not open it"
        assert _no_sideways_scroll(page)
        assert not errors, errors
    finally:
        ctx.close()


ROW_JS = """() => {
    const t = document.getElementById('universe-table'), r = t.querySelector('tbody tr[data-t]');
    const seen = s => [...r.querySelectorAll(s)].filter(c => c.getClientRects().length > 0);
    const co = r.querySelector('td.company');
    return { h: r.getBoundingClientRect().height, rowH: parseFloat(getComputedStyle(t).getPropertyValue('--row-h')),
             scores: seen('td.sc').map(c => c.dataset.l), rank: seen('td.rank').length, ticker: seen('td.ticker').length,
             comp: seen('td.comp').length, company: seen('td.company').length,
             nameCut: co.scrollWidth > co.clientWidth + 1, nameW: co.getBoundingClientRect().width,
             full: t.classList.contains('rows-full'), sortl: t.getAttribute('data-sortl') };
}"""


@needs_browser
def test_on_a_phone_a_ranking_row_is_identity_and_composite_and_the_scores_are_one_tap_away(browser):
    ctx, page, errors = _open(browser)
    try:
        row = page.evaluate(ROW_JS)
        assert row["scores"] == [], f"a phone row arrives with category scores on it: {row['scores']}"
        assert (row["rank"], row["ticker"], row["company"], row["comp"]) == (1, 1, 1, 1), row
        assert row["h"] == row["rowH"] <= 60, f"the compact row is {row['h']}px (it was 80)"
        assert row["nameW"] >= 200, f"the company name has {row['nameW']:.0f}px - it had ~140 beside the ticker"
        # the windowed table places its spacers by --row-h: the rows drawn must be that tall, all of them
        heights = page.evaluate("[...new Set([...document.querySelectorAll('#universe-tbody tr[data-t]')].map(r => r.getBoundingClientRect().height))]")
        assert heights == [row["rowH"]], heights

        btn = page.locator("#rows-scores-m")
        assert btn.is_visible() and btn.get_attribute("aria-pressed") == "false"
        assert btn.evaluate("e => e.getBoundingClientRect().height") >= 44
        btn.tap()
        full = page.evaluate(ROW_JS)
        assert full["full"] and full["scores"] == ["Val", "Qual", "Grow", "Mom", "Risk", "Rev", "Size", "Inv"]
        assert full["h"] == full["rowH"] == 80, "Show the 8 scores puts the earlier row back, at its own height"
        assert btn.get_attribute("aria-pressed") == "true" and "Hide" in btn.inner_text()
        assert _no_sideways_scroll(page)
        btn.tap()
        assert page.evaluate(ROW_JS)["scores"] == [] and btn.get_attribute("aria-pressed") == "false"
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_on_a_phone_the_choice_to_see_scores_is_remembered(browser):
    ctx, page, errors = _open(browser)
    try:
        page.locator("#rows-scores-m").tap()
        page.reload(wait_until="load")
        page.wait_for_function("document.querySelectorAll('#universe-tbody tr[data-t]').length > 0", timeout=30000)
        row = page.evaluate(ROW_JS)
        assert row["full"] and len(row["scores"]) == 8 and row["h"] == row["rowH"] == 80
        assert page.locator("#rows-scores-m").get_attribute("aria-pressed") == "true"
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_on_a_phone_a_list_sorted_by_a_category_shows_that_score_on_the_row(browser):
    """Sorted by Momentum, rank 467 can head the list: the row has to show the number it is sorted by.
    The score read off the row is the payload's own, for whichever stock the day's data puts first."""
    ctx, page, errors = _open(browser)
    try:
        for col, label in (("momentum_score", "Mom"), ("valuation_score", "Val"), ("investment_score", "Inv")):
            page.select_option("#sort-by", col)
            page.wait_for_function("l => document.getElementById('universe-table').getAttribute('data-sortl') === l", arg=label)
            row = page.evaluate(ROW_JS)
            assert row["scores"] == [label], f"sorted by {col}, the row shows {row['scores']}"
            assert row["h"] == row["rowH"] <= 60
            shown, want = page.evaluate("""([col, label]) => {
                const r = document.querySelector('#universe-tbody tr[data-t]');
                const d = window.SCREENER_DATA.table_data.find(x => x.Ticker === r.dataset.t);
                return [parseFloat(r.querySelector('td.sc[data-l="' + label + '"]').textContent), d[col]]; }""", [col, label])
            assert abs(shown - want) < 0.051, f"{col}: the row says {shown}, the payload {want}"
        page.select_option("#sort-by", "Rank")
        page.wait_for_function("!document.getElementById('universe-table').hasAttribute('data-sortl')")
        assert page.evaluate(ROW_JS)["scores"] == []
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_on_a_phone_a_trap_flag_stays_on_the_compact_row(browser):
    """A flag is the one thing on a row that says "read the detail first"; the compact row keeps it,
    spelled out, beside the ticker - and the company name keeps its whole line."""
    ctx, page, errors = _open(browser)
    try:
        from tests import phone as phone_taps
        phone_taps.open_filters(page)
        page.select_option("#filter-vt", "any")
        page.wait_for_function("document.querySelectorAll('#universe-tbody tr[data-t]').length > 0")
        n = page.evaluate("document.querySelectorAll('#universe-tbody tr[data-t]').length")
        flagged = page.evaluate("""() => [...document.querySelectorAll('#universe-tbody tr[data-t]')].map(r => {
            const f = [...r.querySelectorAll('.vt-cell .flag')], c = r.querySelector('td.company').getBoundingClientRect();
            const k = r.querySelector('td.ticker').getBoundingClientRect();
            return { n: f.length, seen: f.every(e => e.getClientRects().length > 0 && e.getBoundingClientRect().right <= innerWidth),
                     word: f.every(e => getComputedStyle(e, '::after').content.includes('trap')),
                     beside: f.every(e => e.getBoundingClientRect().left >= k.right - 1 && e.getBoundingClientRect().bottom <= c.top + 2),
                     nameW: c.width, h: r.getBoundingClientRect().height }; })""")
        assert n > 0 and all(r["n"] >= 1 for r in flagged), "the premise: the trap filter lists flagged stocks"
        bad = [r for r in flagged if not (r["seen"] and r["word"] and r["beside"] and r["nameW"] >= 200 and r["h"] <= 60)]
        assert bad == [], bad[:3]
        assert not errors, errors
    finally:
        ctx.close()


@needs_browser
def test_the_phone_page_still_fits_a_small_phone(browser):
    """320px: the new controls - the guide line, the Filters row, the folded headings and their
    hints - must not push the page or the sheet sideways."""
    ctx, page, errors = _open(browser, 320, 640)
    try:
        assert _no_sideways_scroll(page)
        over = page.evaluate("""() => ['#guide-open-m', '#filters-more-m', '.filter-sort-m', '#filter-search', '#rows-scores-m', '#universe-tbody tr[data-t]']
            .filter(s => { const e = document.querySelector(s); return e && e.getBoundingClientRect().right > innerWidth + 0.5; })""")
        assert over == [], over
        _open_sheet(page)
        wide = page.evaluate("""() => [...document.querySelectorAll('#stock-modal .collapsible-header, #stock-modal .modal-score-card, #summary-more-m')]
            .filter(e => e.getClientRects().length > 0 && e.getBoundingClientRect().right > innerWidth + 0.5).length""")
        assert wide == 0
        assert not errors, errors
    finally:
        ctx.close()
