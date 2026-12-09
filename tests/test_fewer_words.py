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
