"""The second opinion's view in a real browser, at 1440 px and at 375 px (BUILD-SPEC.md 13).

The committed page has the view off, so this module builds its own page once (``tests/so_page.py``):
the published payloads, and a second-opinion payload made of fake reads laid over the published top
names. Every figure the tests compare is read from that payload on the page; no stock is named.

Skips loudly where Playwright or a browser is not installed. Waits are conditions, never sleeps.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")

import stock_summary  # noqa: E402
from tests import advice_ban, phone, so_page  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "index.html").exists() or not (ROOT / "dashboard_data.js").exists(),
                                reason="generated dashboard not present")

READY = "document.querySelectorAll('#universe-tbody tr[data-t]').length > 0"
SHOWN = "window.SCREENER_SECOND_OPINION !== undefined && !document.getElementById('so-view').hidden"
WIDTHS = {"desktop": (1440, 900), "phone": (375, 812)}
SO = "window.SCREENER_SECOND_OPINION"
OPEN_ALL = """() => { document.querySelectorAll('.so-row').forEach(b => { if (b.getAttribute('aria-expanded') !== 'true' &&
    getComputedStyle(document.querySelector('.so-colhead')).display === 'none') b.click(); });
    document.querySelectorAll('#so-view details').forEach(d => { d.open = true; });
    document.querySelectorAll('#so-view .so-showq').forEach(b => { if (getComputedStyle(b).display !== 'none' &&
        b.getAttribute('aria-expanded') !== 'true') b.click(); }); }"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        yield so_page.build(tmp_path_factory.mktemp("night"), mp, tmp_path_factory.mktemp("page"))
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


def _open(browser, target: Path, size="desktop", block=False, no_fonts=False):
    w, h = WIDTHS[size]
    opts = {"viewport": {"width": w, "height": h}}
    if size == "phone":
        opts.update(is_mobile=True, has_touch=True)
    ctx = browser.new_context(**opts)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    if block:
        page.route("**/dashboard_second_opinion.js*", lambda route: route.abort())
    if no_fonts:                                          # one typeface on every load: the fallback
        page.route("**/*", lambda route: route.abort() if route.request.resource_type == "font"
                   or "fonts.g" in route.request.url else route.continue_())
    page.goto(target.as_uri(), wait_until="load", timeout=60000)
    page.wait_for_function(READY, timeout=30000)
    return ctx, page, errors


def _turn_on(page):
    phone.open_filters(page)
    page.click("#so-toggle")
    page.wait_for_function(SHOWN, timeout=30000)


@pytest.mark.parametrize("size", ["desktop", "phone"])
def test_the_button_shows_the_view_and_back_restores_the_table(browser, built, size):
    ctx, page, errors = _open(browser, built["page"], size)
    try:
        assert page.evaluate(f"{SO} === undefined"), "the page read the payload before it was asked for"
        assert page.evaluate("document.querySelectorAll('script[src*=\"dashboard_second_opinion\"]').length") == 0
        _turn_on(page)
        state = page.evaluate("""() => ({ table: document.querySelector('#sec-universe-body .table-section').hidden,
            tableShown: document.getElementById('universe-table').offsetParent !== null,
            sel: document.getElementById('filter-profile').disabled, val: document.getElementById('filter-profile').value,
            pressed: document.getElementById('so-toggle').getAttribute('aria-pressed'),
            note: document.getElementById('profile-note').innerText, head: document.querySelector('p.so-head').innerText,
            loads: document.querySelectorAll('script[src*="dashboard_second_opinion"]').length })""")
        assert state["table"] and not state["tableShown"] and state["sel"] and state["val"] == "balanced"
        assert state["pressed"] == "true" and state["loads"] == 1
        assert state["note"].startswith("Reordered by a second opinion.") and "Back to published" in state["note"]
        assert state["head"] == page.evaluate(f"{SO}.so_meta.head") and state["head"].startswith("Written by an AI model")
        was = page.evaluate("document.getElementById('filter-profile').getAttribute('data-so-was')")
        page.click(".so-back")
        page.wait_for_function("document.getElementById('so-view').hidden")
        back = page.evaluate("""() => ({ table: document.querySelector('#sec-universe-body .table-section').hidden,
            rows: document.querySelectorAll('#universe-tbody tr[data-t]').length,
            sel: document.getElementById('filter-profile').disabled, pressed: document.getElementById('so-toggle').getAttribute('aria-pressed'),
            note: document.getElementById('profile-note').hidden })""")
        assert not back["table"] and back["rows"] > 0 and back["pressed"] == "false" and back["note"]
        assert back["sel"] == (was == "1")
        page.click("#so-toggle")                          # on again: shown from memory, not fetched twice
        page.wait_for_function(SHOWN)
        assert page.evaluate("document.querySelectorAll('script[src*=\"dashboard_second_opinion\"]').length") == 1
        page.click("#profile-note .link-btn")             # the banner's own button does the same
        page.wait_for_function("document.getElementById('so-view').hidden")
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("size", ["desktop", "phone"])
def test_page_height_with_the_view_off_is_unchanged(browser, built, size):
    # The web font is kept out: whether it landed decided how many lines wrapped, so the same page measured
    # two heights on two loads (2026-12-31). Both pages are laid out in the fallback face.
    heights = []
    for target in (ROOT / "index.html", built["page"]):
        ctx, page, _ = _open(browser, target, size, no_fonts=True)
        try:
            # the page grows as the context file and the web font land; measure once both have
            page.wait_for_function("window.SCREENER_CONTEXT !== undefined", timeout=30000)
            page.evaluate("document.fonts.ready")
            # settled = the same height on five polls running (a late line once landed between two)
            page.wait_for_function("""() => { const h = document.documentElement.scrollHeight;
                window.__n = window.__h === h ? (window.__n || 0) + 1 : 0; window.__h = h; return window.__n >= 4; }""",
                polling=400, timeout=30000)
            heights.append(page.evaluate("[document.documentElement.scrollHeight, document.documentElement.scrollWidth]"))
        finally:
            ctx.close()
    assert heights[0] == heights[1], f"the page with the view off is not the size of the published page at {size}: {heights}"


def test_desktop_is_one_list_in_second_opinion_order_with_a_published_column(browser, built):
    ctx, page, errors = _open(browser, built["page"])
    try:
        _turn_on(page)
        got = page.evaluate("""() => [...document.querySelectorAll('#so-view .so-row')].map(b => ({ t: b.dataset.t,
            pos: b.querySelector('.so-c-pos').innerText, pub: b.querySelector('.so-c-pub').innerText,
            chip: b.querySelector('.so-chip').innerText, h: b.getBoundingClientRect().height,
            agw: [...b.querySelectorAll('.so-agw')].map(x => x.innerText), notes: b.querySelector('.so-c-notes').innerText }))""")
        so = page.evaluate(SO)
        assert [g["t"] for g in got] == so["so_meta"]["order"] and len(got) == 25
        assert page.evaluate("document.querySelectorAll('#so-view .so-list').length") == 1
        for g in got:
            c = so["so"][g["t"]]
            assert (g["pos"], g["pub"], g["chip"]) == (str(c["pos"]), f"#{c['pub']}", c["chip"]) and g["h"] >= 44
            assert g["notes"] == " \u00b7 ".join(c.get("marks") or []) and len(g["agw"]) == 3
            if c["state"] == "read":
                assert g["agw"] == [a["word"] for a in c["agree"]] or len(c["agree"]) < 3
        chips = {g["chip"] for g in got}
        assert {"Flagged in filings", "Not read yet", "Not read tonight"} <= chips and any("higher" in c for c in chips) and any("lower" in c for c in chips)
        heads = page.evaluate("[...document.querySelectorAll('.so-colhead > *')].map(x => x.innerText.trim().toUpperCase())")
        assert heads == ["#", "TICKER", "COMPANY", "PUBLISHED", "SHIFT", "QUALITY", "DIRECTION", "INVESTMENT", "NOTES"]
        page.click(".so-sortpub")
        by_pub = page.evaluate("[...document.querySelectorAll('#so-view .so-row')].map(b => Number(b.querySelector('.so-c-pub').innerText.slice(1)))")
        assert by_pub == sorted(by_pub) and page.evaluate("document.querySelector('.so-sortpub').getAttribute('aria-pressed')") == "true"
        page.click(".so-sortpub")
        assert page.evaluate("[...document.querySelectorAll('#so-view .so-row')].map(b => b.dataset.t)") == so["so_meta"]["order"]
        # the lines above the list are the payload's own
        lines = so["so_meta"]["lines"]
        assert page.inner_text(".so-count") == lines["count"] and page.inner_text(".so-cov") == lines["coverage"]
        assert page.inner_text(".so-move-note") == so["so_meta"]["move_note"]
        # one card per name, in the same order; the flagged block lists the flagged name
        assert page.evaluate("[...document.querySelectorAll('#so-view .so-cards > .so-card')].map(a => a.dataset.t)") == so["so_meta"]["order"]
        flagged = page.inner_text(".so-flagged")
        assert built["role"]["flag"] in flagged and "Late-filing notice (NT 10-Q)" in flagged and "Nov 15, 2026" in flagged
        assert page.evaluate("document.querySelector('.so-flagged a').href") == so_page.SEC
        # a row is a button: Enter on it goes to its card
        page.focus(f".so-row[data-t='{built['role']['lower']}']")
        page.keyboard.press("Enter")
        page.wait_for_function(f"document.getElementById('so-card-{built['role']['lower']}').classList.contains('so-flash')")
        assert not errors, errors
    finally:
        ctx.close()


def test_desktop_cards_show_both_sides_the_parts_and_never_fold_a_caveat(browser, built):
    ctx, page, errors = _open(browser, built["page"])
    try:
        _turn_on(page)
        role, so = built["role"], page.evaluate(SO)
        card = f"#so-card-{role['contested']}"
        widths = page.evaluate(f"[...document.querySelectorAll('{card} .so-case')].map(s => [s.getBoundingClientRect().width, s.getBoundingClientRect().top, s.querySelector('h4').innerText])")
        assert len(widths) == 2 and abs(widths[0][0] - widths[1][0]) < 1 and widths[0][1] == widths[1][1]
        assert widths[0][2].upper().startswith("BULL CASE - ") and widths[1][2].upper().startswith("BEAR CASE - ")
        # every shown quote is visible and has a link that opens the filing at the quote
        pts = page.evaluate("""() => [...document.querySelectorAll('#so-view .so-pt')].map(p => ({
            q: p.querySelector('.so-quote').innerText, shown: p.querySelector('.so-quote').offsetParent !== null,
            href: (p.querySelector('a.so-src') || {}).href || '', target: (p.querySelector('a.so-src') || {}).target,
            rel: (p.querySelector('a.so-src') || {}).rel }))""")
        assert len(pts) >= 12
        for p in pts:
            assert p["shown"] and p["q"] and p["target"] == "_blank" and p["rel"] == "noopener"
            assert re.fullmatch(r"https://www\.sec\.gov/Archives/edgar/data/[^#\s]+#:~:text=[^#\s]+", p["href"]), p["href"]
        assert "The quote supports this in part." in page.inner_text(card)
        # the five parts: names, a strip each, and no dot on a contested or unassessed part
        dims = page.evaluate(f"""[...document.querySelectorAll('{card} .so-dim')].map(li => ({{ n: li.querySelector('.so-dim-n').innerText,
            dot: li.querySelectorAll('.so-dot').length, ring: li.querySelectorAll('.so-ring').length, text: li.innerText }}))""")
        assert [d["n"] for d in dims] == ["Business quality", "Financial strength", "Risks and red flags", "Recent direction", "Capital allocation"]
        assert (dims[0]["dot"], dims[0]["ring"]) == (0, 2) and "Contested: the two reads gave +2 and -1." in dims[0]["text"]
        assert (dims[2]["dot"], dims[2]["ring"]) == (0, 1) and (dims[3]["dot"], dims[3]["ring"]) == (1, 0)
        assert "The two reads differed by one." in dims[3]["text"] and "No quant counterpart." in dims[1]["text"]
        for a in so["so"][role["contested"]]["agree"]:
            assert a["text"] in page.inner_text(card)
        # what never folds: the header, the results-due and newer-filing lines, the quote line
        never = page.evaluate("""() => ['p.so-head', '.so-due', '.so-stale', '.so-quote-line', '.so-flagline'].map(sel => {
            const all = [...document.querySelectorAll('#so-view ' + sel)];
            return [sel, all.length, all.filter(e => e.closest('details')).length, all.filter(e => e.offsetParent === null).length]; })""")
        for sel, n, folded, hidden in never:
            assert n >= 1 and folded == 0 and hidden == 0, (sel, n, folded, hidden)
        assert page.inner_text(f"#so-card-{role['due']} .so-due").startswith("Results due ")
        assert "came after this read; it is read on the next run." in page.inner_text(f"#so-card-{role['stale']} .so-stale")
        assert page.inner_text(f"#so-card-{role['stale']} .so-why summary") == "Why it sits here: no shift while a newer filing waits."
        assert page.inner_text(f"#so-card-{role['flag']} .so-why summary") == "Why it sits here: no shift while a filing flag stands."
        # folds are closed and say what is inside; the receipt is the payload's own line
        assert page.evaluate("[...document.querySelectorAll('#so-view details')].filter(d => d.open).length") == 0
        up = so["so"][role["higher"]]
        page.click(f"#so-card-{role['higher']} .so-why summary")
        assert page.inner_text(f"#so-card-{role['higher']} .so-rc-sum") == up["shift"]["sum"] and "Net lean +2.00" in up["shift"]["sum"]
        assert page.inner_text(f"#so-card-{role['higher']} .so-firm summary") == "How firm this read is: Firm"
        rec = page.inner_text(f"#so-card-{role['records']} .so-extra")
        assert "FDA device recall posted, Dec 30, 2026" in rec and "OFFICIAL RECORDS" in rec.upper()
        assert page.inner_text(f"#so-card-{role['failed']} .so-note") == "Not read tonight: the night's limit was reached. No earlier read."
        unread = next(t for t in built["top"] if t not in role.values())
        assert page.inner_text(f"#so-card-{unread} .so-note") == "Not read yet. It is read on a coming night."
        # credits
        credit = page.evaluate("[...document.querySelectorAll('.so-credits a')].map(a => [a.innerText, a.href])")
        assert ["GDELT Project", "https://www.gdeltproject.org/"] in credit and ["openFDA", "https://open.fda.gov/"] in credit
        page.evaluate(OPEN_ALL)
        assert page.evaluate("document.documentElement.scrollWidth") <= 1440
        assert not errors, errors
    finally:
        ctx.close()


def test_phone_is_one_list_of_chips_and_a_row_opens_its_card(browser, built):
    ctx, page, errors = _open(browser, built["page"], "phone")
    try:
        _turn_on(page)
        so, role = page.evaluate(SO), built["role"]
        rows = page.evaluate("""() => [...document.querySelectorAll('#so-view .so-row')].map(b => ({ t: b.dataset.t, h: b.getBoundingClientRect().height,
            chip: b.querySelector('.so-chip').innerText, line2: b.querySelector('.so-c-line2').innerText,
            agw: [...b.querySelectorAll('.so-agw')].filter(x => x.offsetParent !== null).length,
            pubcol: b.querySelector('.so-c-pub').offsetParent !== null }))""")
        assert [r["t"] for r in rows] == so["so_meta"]["order"]
        for r in rows:
            c = so["so"][r["t"]]
            marks = c.get("marks") or []
            assert r["h"] >= 56 and r["chip"] == c["chip"] and r["agw"] == 0 and not r["pubcol"]
            assert r["line2"] == f"Published #{c['pub']}" + (f" \u00b7 {marks[0]}" if marks else "")
        assert page.evaluate("getComputedStyle(document.querySelector('.so-colhead')).display") == "none"
        assert page.evaluate("[...document.querySelectorAll('#so-view .so-card')].filter(a => !a.hidden).length") == 0
        t = role["contested"]
        page.tap(f".so-row[data-t='{t}']")
        opened = page.evaluate(f"""() => {{ const row = document.querySelector(".so-row[data-t='{t}']"), card = document.getElementById('so-card-{t}');
            return [card.hidden, row.getAttribute('aria-expanded'), card.previousElementSibling === row, card.getBoundingClientRect().height]; }}""")
        assert opened[:3] == [False, "true", True]
        print(f"\nSECOND OPINION phone heights: view {page.evaluate('document.getElementById(\"so-view\").offsetHeight - ' + str(opened[3]))} px, "
              f"one open card with folds closed {opened[3]:.0f} px")
        page.tap(f".so-row[data-t='{role['higher']}']")       # several may be open
        assert page.evaluate("[...document.querySelectorAll('#so-view .so-card')].filter(a => !a.hidden).length") == 2
        # bull first, then bear, stacked, the same component
        cases = page.evaluate(f"[...document.querySelectorAll('#so-card-{t} .so-case')].map(s => [s.querySelector('h4').innerText.toUpperCase().slice(0, 4), s.getBoundingClientRect().top, s.getBoundingClientRect().width, s.querySelectorAll('.so-pt').length > 0 ? [...s.querySelector('.so-pt').children].map(x => x.className).join(',') : ''])")
        assert [c[0] for c in cases] == ["BULL", "BEAR"] and cases[0][1] < cases[1][1] and cases[0][2] == cases[1][2]
        # a quote is behind its button
        q = f"#so-card-{t} .so-pt"
        assert page.evaluate(f"document.querySelector('{q} .so-quote').offsetParent === null")
        page.tap(f"{q} .so-showq")
        assert page.evaluate(f"document.querySelector('{q} .so-quote').offsetParent !== null")
        assert page.inner_text(f"{q} .so-showq") == "Hide quote"
        assert "#:~:text=" in page.evaluate(f"document.querySelector('{q} a.so-src').href")
        # everything open: nothing scrolls sideways and everything that can be tapped is 44 px tall
        page.evaluate(OPEN_ALL)
        assert page.evaluate("document.documentElement.scrollWidth") <= 375
        wide = page.evaluate("[...document.querySelectorAll('#so-view *')].filter(e => e.offsetParent !== null && e.getBoundingClientRect().right > 376).map(e => e.className).slice(0, 5)")
        assert not wide, wide
        short = page.evaluate("""() => [...document.querySelectorAll('#so-view button, #so-view a, #so-view summary')]
            .filter(e => e.offsetParent !== null && e.getBoundingClientRect().height < 44)
            .map(e => [e.className || e.tagName, Math.round(e.getBoundingClientRect().height), e.innerText.slice(0, 30)]).slice(0, 8)""")
        assert not short, short
        never = page.evaluate("""() => ['p.so-head', '.so-due', '.so-stale', '.so-quote-line'].map(sel => {
            const all = [...document.querySelectorAll('#so-view ' + sel)];
            return [sel, all.length, all.filter(e => e.closest('details')).length]; })""")
        assert all(n >= 1 and folded == 0 for _, n, folded in never), never
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("size", ["desktop", "phone"])
def test_rendered_text_carries_no_advice_and_names_no_provider(browser, built, size):
    ctx, page, errors = _open(browser, built["page"], size)
    try:
        _turn_on(page)
        page.evaluate(OPEN_ALL)
        text = page.inner_text("#so-view")
        assert len(text) > 4000 and "Bull case".upper() in text.upper()
        masked = stock_summary.without_data_names(
            stock_summary.without_verified_quotes(text, advice_ban.so_quotes(page)), advice_ban.data_names(page))
        hits = stock_summary.advice_terms_in(masked)
        # the one permitted pattern is the sentence that refuses advice
        assert not [h for h in hits if h.lower() != "advice"], hits
        assert "Not investment advice." in text
        for word in ("claude", "anthropic", "opus", "sonnet", "haiku", "fable", "gpt", "openai", "gemini"):
            assert not re.search(rf"\b{word}\b", text, re.I), word
        assert not re.search(r"[\u25b2\u25bc]", text)
    finally:
        ctx.close()


@pytest.mark.parametrize("size", ["desktop", "phone"])
def test_the_stock_sheet_section_shows_the_same_card(browser, built, size):
    # detail: the section reads only the second opinion's own payload, never a detail file
    ctx, page, errors = _open(browser, built["page"], size)
    try:
        t = built["role"]["contested"]
        page.evaluate("t => openStockDetail(t)", built["beyond"])
        assert page.evaluate("document.getElementById('section-second-opinion').hidden"), "shown for a name outside the published 25"
        page.evaluate("t => openStockDetail(t)", t)
        sec = page.evaluate("""() => { const s = document.getElementById('section-second-opinion');
            return [s.hidden, s.classList.contains('collapsed'), document.getElementById('modal-second-opinion').innerHTML,
                    s.querySelector('.collapsible-t').innerText, window.SCREENER_SECOND_OPINION === undefined]; }""")
        assert sec == [False, True, "", "Second opinion (AI)", True]
        phone.open_section(page, "section-second-opinion")
        page.wait_for_function(f"document.getElementById('so-sheet-card-{t}') !== null", timeout=30000)
        so = page.evaluate(SO)
        c = so["so"][t]
        body = page.inner_text("#modal-second-opinion")
        assert body.startswith(so["so_meta"]["head"]) and f"Published #{c['pub']} \u00b7 Second-opinion order #{c['pos']}" in body
        assert "A quote shows the text is in the filing. It doesn't prove the point." in body and c["chip"] in body
        inside = page.evaluate("""() => ['p.so-head', '.so-quote-line', '.so-where'].map(s => { const e = document.querySelector('#modal-second-opinion ' + s);
            return !!e && !e.closest('details') && e.offsetParent !== null; })""")
        assert inside == [True, True, True]
        # the same renderer: the sheet's card reads as the view's card does
        _close = "closeModal()"
        sheet_card = page.evaluate(f"document.getElementById('so-sheet-card-{t}').innerHTML")
        page.evaluate(_close)
        _turn_on(page)
        if size == "phone":
            page.tap(f".so-row[data-t='{t}']")
        assert page.evaluate(f"document.getElementById('so-card-{t}').innerHTML") == sheet_card
        assert page.evaluate("document.querySelectorAll('script[src*=\"dashboard_second_opinion\"]').length") == 1
        assert not errors, errors
    finally:
        ctx.close()


def test_the_what_moves_button_opens_the_sheet_at_its_card(browser, built):
    # detail: the tie card is drawn from the context payload; this waits on that card itself
    if not built["linked"]:
        pytest.skip("MISSING PREMISE: no name in the published 25 has a researched link in industry_links.json")
    ctx, page, errors = _open(browser, built["page"])
    try:
        page.wait_for_function("window.SCREENER_CONTEXT !== undefined", timeout=30000)
        _turn_on(page)
        t = built["linked"]
        line = page.evaluate(f"{SO}.so['{t}'].ind.line")
        assert line.startswith("What moves this stock: ")
        assert page.inner_text(f"#so-card-{t} .so-ind").startswith(line)
        assert page.evaluate(f"!document.querySelector('#so-card-{t} .so-ind').closest('details')")
        page.click(f"#so-card-{t} .so-tie")
        page.wait_for_function("document.getElementById('stock-modal').style.display === 'flex' && document.getElementById('ctx-tie') !== null", timeout=30000)
        assert page.evaluate("document.getElementById('modal-ticker').textContent") == t
        assert page.evaluate("!document.getElementById('section-context').classList.contains('collapsed')")
        page.wait_for_function("""() => { const e = document.getElementById('ctx-tie'), b = e.closest('.modal-body').getBoundingClientRect(), r = e.getBoundingClientRect();
            return r.top >= b.top - 2 && r.top < b.bottom; }""", timeout=10000)
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("size", ["desktop", "phone"])
def test_a_payload_that_does_not_load_says_so_with_a_retry(browser, built, size):
    ctx, page, errors = _open(browser, built["page"], size, block=True)
    try:
        phone.open_filters(page)
        page.click("#so-toggle")
        page.wait_for_function("!document.getElementById('so-view').hidden && document.querySelector('#so-view .so-msg') !== null", timeout=30000)
        assert page.inner_text("#so-view .so-msg") == "The second opinion did not load."
        assert page.evaluate("document.getElementById('profile-note').hidden"), "the banner claims a reordering that did not load"
        assert page.evaluate("document.querySelector('#so-view .so-btn').innerText") == "Retry"
        assert page.evaluate("document.querySelector('#so-view .so-btn').getBoundingClientRect().height") >= (44 if size == "phone" else 30)
        page.unroute("**/dashboard_second_opinion.js*")
        page.click("#so-view .so-btn")
        page.wait_for_function("document.querySelectorAll('#so-view .so-row').length === 25", timeout=30000)
        assert page.evaluate("document.getElementById('so-toggle').getAttribute('aria-pressed')") == "true"
    finally:
        ctx.close()


def test_a_placeholder_shows_its_message_and_the_header_alone(browser, built, tmp_path):
    import shutil

    import generate_dashboard as gd
    from second_opinion import view
    out = tmp_path / "none"
    shutil.copytree(built["out"], out)
    gd.write_second_opinion_payload(out / gd.SECOND_OPINION_FILE, view.placeholder("stale"))
    ctx, page, errors = _open(browser, out / "index.html")
    try:
        _turn_on(page)
        assert page.inner_text("#so-view .so-msg") == "No second opinion tonight."
        assert page.inner_text("p.so-head") == view.head_text(None, False, False)
        assert page.evaluate("document.querySelectorAll('#so-view .so-row, #so-view .so-card').length") == 0
        assert page.evaluate("document.getElementById('profile-note').hidden")
        page.click(".so-back")
        page.wait_for_function("document.getElementById('so-view').hidden && !document.querySelector('#sec-universe-body .table-section').hidden")
        assert not errors, errors
    finally:
        ctx.close()
