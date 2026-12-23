"""What a phone reader taps before a control or a panel is in view (the phone pass, 2026-11-22).

On a phone the ranking's filters other than search and sort sit behind a Filters button, and the
stock sheet's long sections arrive folded (`generate_dashboard._js_phone`,
`tests/test_phone_pass.py`). A browser test at 375px that sets a filter, or reads a panel inside a
folded section, has to do what the reader does first. On a wide screen both helpers do nothing, so
a test that runs at both widths can call them unconditionally.
"""
from __future__ import annotations

# Tap Filters if it is showing and its group is still folded.
OPEN_FILTERS_JS = """() => {
    const b = document.getElementById('filters-more-m');
    if (!b || getComputedStyle(b).display === 'none') return 'wide';
    const bar = b.closest('.filters-bar');
    if (!bar.classList.contains('filters-open')) b.click();
    return bar.classList.contains('filters-open') ? 'open' : 'folded';
}"""


def open_filters(page) -> str:
    return page.evaluate(OPEN_FILTERS_JS)


def open_section(page, section_id: str) -> None:
    """Open one of the sheet's sections the way its tab does (``goToModal`` unfolds its target)."""
    page.evaluate("id => goToModal(id)", section_id)


# Put the eight category scores back on every ranking row (2026-11-23: a phone row is rank, ticker,
# name and composite until asked). Does nothing on a wide screen, where the columns are always there.
SHOW_ROW_SCORES_JS = """() => {
    const b = document.getElementById('rows-scores-m');
    if (!b || getComputedStyle(b).display === 'none') return 'wide';
    if (b.getAttribute('aria-pressed') !== 'true') b.click();
    return b.getAttribute('aria-pressed') === 'true' ? 'shown' : 'compact';
}"""


def show_row_scores(page) -> str:
    return page.evaluate(SHOW_ROW_SCORES_JS)


# Scroll a control inside the stock sheet into view and wait until the sheet's header has folded
# (2026-12-23). Scrolling the sheet's body past 140px folds the header to one line on the next
# animation frame (`sheetCompact`), which moves everything below it up - measured 161px for the
# summary's "Show what changed and context" at 375px, against a 44px button. `page.click` scrolls
# the target into view, computes a point and then dispatches; on a loaded machine the fold can land
# in between and the tap hits whatever moved under the point instead
# (`test_on_a_phone_the_summary_folds_two_groups_and_never_read_with_care`, gate 1 on 12-23, never
# seen alone). Call this first; the click then needs no scroll and the point stays put.
SETTLE_IN_SHEET_JS = """sel => new Promise(res => {
    const e = document.querySelector(sel);
    if (!e) return res(false);
    e.scrollIntoView({block: 'center'});
    requestAnimationFrame(() => requestAnimationFrame(() => res(true)));
})"""


def bring_into_view(page, selector: str) -> None:
    assert page.evaluate(SETTLE_IN_SHEET_JS, selector), f"{selector} is not on the page"
    # the fold may move the target off-centre but never out of view; re-centre once it has folded
    assert page.evaluate(SETTLE_IN_SHEET_JS, selector)
