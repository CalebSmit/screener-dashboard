"""The track record says its last holding period is still running (2026-11-06).

Each period runs from one month's ranking to the next, so the last has no successor: it ends on
the record's own last day. That night the Nov 3 period - three trading days old - was drawn and
counted like the month-long ones, with nothing to say so. The bar is now hatched and labelled
"so far", the caption says the count includes it, and the table's Held column says so. Checked on
the generator's own page with the published context; the period dates are swapped in and restored,
so the test asserts the rule, not which month is open.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
from tests.examples import payload_files as _payload_files  # noqa: E402 - every payload file, buckets included
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402

try:
    from playwright import sync_api
except Exception:  # noqa: BLE001
    sync_api = None


FONT_WAIT = 30000
_INTER_IN = "[...document.fonts].some(f => f.family.replace(/\"/g, '') === 'Inter' && f.status === 'loaded')"


def wait_for_inter(pg, failed: list) -> str:
    """Block until Inter is applied ("in") or its request is known to have failed ("failed").

    A font that cannot arrive must not jam the publish gate - the lab's rule
    (tests/test_lab_reading_and_access.py). On 2026-12-15 the connection dropped during the 02:00
    run's page tests, the wait below timed out in all eight tests here and a night of data was
    discarded. A failed request now ends the wait at once and the fallback face is measured; a
    request that neither answers nor fails still times out, as before.
    """
    waited = 0
    while waited < FONT_WAIT:
        if pg.evaluate(_INTER_IN):
            return "in"
        if failed:
            return "failed"
        pg.wait_for_timeout(100)
        waited += 100
    raise AssertionError(f"Inter neither loaded nor failed in {FONT_WAIT} ms")


@pytest.fixture(scope="module", params=[1280, 375])
def page(request, tmp_path_factory):
    if sync_api is None:
        pytest.skip("playwright not installed")
    for f in _payload_files():
        if not (ROOT / f).exists():
            pytest.skip(f"MISSING DATA: no published {f}")
    d = tmp_path_factory.mktemp("trackopen")
    (d / "index.html").write_text(gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t",
                                                   data_version="v"), encoding="utf-8")
    for f in _payload_files():
        shutil.copy(ROOT / f, d / f)
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        pg = b.new_page(viewport={"width": request.param, "height": 900})
        errors: list[str] = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        font_failed: list[str] = []
        pg.on("requestfailed", lambda r: font_failed.append(r.url) if "fonts.g" in r.url else None)
        pg.goto((d / "index.html").as_uri(), wait_until="load", timeout=60000)
        pg.wait_for_function("typeof renderTrack === 'function' && typeof D !== 'undefined' && D.track && "
                             "D.track.available && (D.track.periods || []).length >= 2", timeout=60000)
        pg.evaluate("toggleSection('sec-track')")
        # Measure in the page's own typeface: the fallback is narrower and clips nothing (the same
        # trap as the lab's phone budget, 2026-11-06 - fonts.status reads 'loaded' too early).
        pg.evaluate("document.fonts.ready.then(() => document.fonts.load('600 11px Inter')).then(() => 1)")
        wait_for_inter(pg, font_failed)
        yield pg
        b.close()
        assert not errors, errors


# Render with the last period's exit set to `exit` (None keeps it), then read what the panel says.
_JS = """([exit, pending]) => {
    const T = D.track, last = T.periods[T.periods.length - 1], keep = last.exit, pend = T.pending;
    try {
        // a list waiting for its first day changes what the last period says: stated, never inherited
        T.pending = pending;
        if (exit) last.exit = exit;
        renderTrack();
        const bars = [...document.querySelectorAll('#track-body .tr-lb')];
        const rows = [...document.querySelectorAll('#track-body .tr-periods tbody tr')];
        return {
            open: bars.map(b => b.classList.contains('open')),
            labels: bars.map(b => b.querySelector('.tr-lb-d').textContent.trim()),
            clipped: bars.map(b => { const e = b.querySelector('.tr-lb-d'), box = e.getBoundingClientRect();
                // each laid-out line of text, measured unrounded: an ellipsis clips a line wider than its box
                const r = document.createRange(); r.selectNodeContents(e);
                return [...r.getClientRects()].some(q => q.width > box.width + 0.25); }),
            caption: document.querySelector('#track-body .tr-lead-h span').textContent,
            held: rows.map(r => r.children[1].textContent.trim()),
            end: T.end, lastDate: last.date,
        };
    } finally { last.exit = keep; T.pending = pend; renderTrack(); } }"""


def test_the_last_period_is_marked_when_it_ends_on_the_records_last_day(page):
    end = page.evaluate("D.track.end")
    got = page.evaluate(_JS, [end, None])
    assert got["open"][-1] is True and not any(got["open"][:-1]), got["open"]
    assert got["labels"][-1].endswith("so far") and not any(l.endswith("so far") for l in got["labels"][:-1])
    assert "which is still running" in got["caption"], got["caption"]
    assert got["held"][-1].endswith(", so far") and not any(h.endswith("so far") for h in got["held"][:-1])


def test_a_last_period_that_has_ended_is_not_marked(page):
    got = page.evaluate(_JS, ["1999-01-01", None])          # an exit before the record's end: a closed period
    assert not any(got["open"]), got["open"]
    assert "still running" not in got["caption"]
    assert not any(h.endswith("so far") for h in got["held"])


def test_a_list_waiting_for_its_first_day_is_named_and_not_counted(page):
    """Before its entry close the old list is still held; at that close it has been sold."""
    end = page.evaluate("D.track.end")
    got = page.evaluate(_JS, [end, {"date": "2026-12-01", "entry": None}])
    assert got["open"][-1] is True and "which is still running" in got["caption"]
    assert "The list ranked Dec 1 is not counted: it has no return yet." in got["caption"]
    got = page.evaluate(_JS, [end, {"date": "2026-12-01", "entry": end}])
    assert not any(got["open"]) and "still running" not in got["caption"]
    assert "The list ranked Dec 1 is not counted" in got["caption"]
    assert "is not counted" not in page.evaluate(_JS, [end, None])["caption"]


def test_no_period_label_is_cut_off(page):
    got = page.evaluate(_JS, [None, None])
    assert not any(got["clipped"]), list(zip(got["labels"], got["clipped"]))
