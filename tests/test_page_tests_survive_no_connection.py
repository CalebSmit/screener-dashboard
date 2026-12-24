"""A page test's verdict may not depend on the test machine's internet connection (2026-12-15).

That night the connection dropped for a few minutes while the 02:00 data run was checking its
page. Every gate before it had passed. Two modules failed for the connection alone and the run was
discarded: `test_page_shell` asserted the page's "could not be downloaded" wording, which the page
chooses by `navigator.onLine`, and `test_track_open_period` waited 30 s for a web font that could
not arrive. CLAUDE.md's row "premise->red": a verdict may not depend on anything that moves without
a commit. The connection is one more such thing.
"""
from __future__ import annotations

import inspect
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
from tests.examples import payload_files as _payload_files  # noqa: E402 - every payload file, buckets included
sys.path.insert(0, str(ROOT))

import generate_dashboard as gd  # noqa: E402
from tests import test_page_shell, test_track_open_period  # noqa: E402

try:
    from playwright import sync_api
except Exception:  # noqa: BLE001
    sync_api = None


def test_the_download_failure_test_pins_the_connection_it_asserts():
    src = inspect.getsource(test_page_shell.test_a_payload_that_never_arrives_says_so_and_offers_a_reload)
    assert '"network"' in src, "the test no longer asserts the wording this guard is about - re-read both"
    assert "'onLine', { get: () => true }" in src, (
        "the page words a failed download by navigator.onLine; a test that asserts the 'network' "
        "wording must pin it, or it fails on a machine with no connection")


def test_the_font_wait_ends_at_once_when_the_font_cannot_arrive(tmp_path):
    if sync_api is None:
        pytest.skip("playwright not installed")
    for f in _payload_files():
        if not (ROOT / f).exists():
            pytest.skip(f"MISSING DATA: no published {f}")
        shutil.copy(ROOT / f, tmp_path / f)
    (tmp_path / "index.html").write_text(gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t",
                                                          data_version="v"), encoding="utf-8")
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        ctx = b.new_context(viewport={"width": 1280, "height": 900})
        ctx.set_offline(True)                    # the browser's own switch: no request leaves it
        pg = ctx.new_page()
        failed: list[str] = []
        pg.on("requestfailed", lambda r: failed.append(r.url) if "fonts.g" in r.url else None)
        pg.goto((tmp_path / "index.html").as_uri(), wait_until="load", timeout=60000)
        pg.wait_for_function("typeof renderTrack === 'function' && typeof D !== 'undefined'", timeout=60000)
        pg.evaluate("document.fonts.ready.then(() => document.fonts.load('600 11px Inter')).then(() => 1)")
        began = time.monotonic()
        got = test_track_open_period.wait_for_inter(pg, failed)
        took = time.monotonic() - began
        b.close()
    assert got == "failed" and failed, (got, failed)
    assert took < 10, f"the wait took {took:.1f} s with no connection; it must end when the request fails"
