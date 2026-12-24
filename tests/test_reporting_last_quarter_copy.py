"""Reporting soon's "Last quarter" from first paint (2026-12-24; `plan/universe-expansion.md` phase 1,
bucketing step 4).

The column prints one quarter of `eq4` - the latest with a surprise - and `eq4` lives in the detail
shard, which since step 3 is one file per bucket. Opening the panel therefore fetched the bucket file
of every row it showed. Measured (`research/measurements/2026-12-24-reporting-eq4-buckets.py`, the
published payloads 2026-10-01..12-24 against today's 17 files): **in earnings season every one of the
17 files, ~1,009 KB gzipped** (the 7-day window alone did so 2026-10-19..11-03), 4-9 files (300-570
KB) in an ordinary week. A copy of the one quarter for the rows inside the panel's longest window costs
~14 bytes gzipped a row - 4.6 KB at the busiest window sampled (347 rows, 2026-10-22). So the copy,
the `vol`/`hsum` precedent: `split_detail` keeps `lq = [date, surprise]` in first paint for a stock
reporting within `REPORTING_COPY_DAYS` of the run, and publishes that window as `lq_days`.

What has to hold, each checked here:

1. The copy is exactly the quarter the column printed from `eq4`, for exactly the stocks inside the
   window (0..14 days after the run, the page's own `daysUntil`), and nothing without a run date.
2. The page's longest Reporting window is the window the copy covers.
3. On the real page, with every detail file held: the rows inside the window print their figure and
   the panel asks for no file; a row inside it with no quarter prints "–", never "…"; a row past it
   (reachable only by widening the panel's own state) still waits and asks for its own file only.
   And the figure is the one the shard path prints once the files land.

The premise is the test's own: the report dates and buckets are set here, never read from the day.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_dashboard as gd  # noqa: E402
import check_run_health as h  # noqa: E402

from tests import sheet_warm  # noqa: E402

RUN = "2026-12-24T02:00:00"


def _q(date, s):
    return [date, 1.0, 0.9, s]


def _payload() -> dict:
    sd = {
        "IN0": {"earn": {"d": "2026-12-24"}, "eq4": [_q("2026-03-31", 0.1), _q("2026-09-30", -0.05)]},
        "IN14": {"earn": {"d": "2027-01-07"}, "eq4": [_q("2026-06-30", 0.2), _q("2026-09-30", None)]},
        "OUT15": {"earn": {"d": "2027-01-08"}, "eq4": [_q("2026-09-30", 0.3)]},
        "PAST": {"earn": {"d": "2026-12-23"}, "eq4": [_q("2026-09-30", 0.3)]},
        "NOQ": {"earn": {"d": "2026-12-30"}, "eq4": [_q("2026-09-30", None)]},
        "NOEARN": {"eq4": [_q("2026-09-30", 0.3)]},
    }
    return {"kpis": {"run_timestamp": RUN}, "stock_detail": sd,
            "table_data": [{"Ticker": t} for t in sd]}


# --------------------------------------------------------------------------- 1. the copy
def test_the_copy_is_the_columns_quarter_inside_the_window_only():
    data = _payload()
    gd.split_detail(data)
    sd = data["stock_detail"]
    assert data["lq_days"] == gd.REPORTING_COPY_DAYS == 14
    assert sd["IN0"]["lq"] == ["2026-09-30", -0.05]
    assert sd["IN14"]["lq"] == ["2026-06-30", 0.2]      # the latest quarter *with* a surprise
    for t in ("OUT15", "PAST", "NOQ", "NOEARN"):
        assert "lq" not in sd[t], t
    assert not any("eq4" in s for s in sd.values())     # the field itself still moved


def test_no_run_date_no_copy_and_no_window():
    data = _payload()
    data["kpis"] = {}
    data["lq_days"] = 14                                 # a stale one is removed, not trusted
    gd.split_detail(data)
    assert "lq_days" not in data
    assert not any("lq" in s for s in data["stock_detail"].values())


def test_lq_is_a_first_paint_copy_not_a_shard_key():
    assert "lq" in gd.FIRST_PAINT_COPIES and "lq" not in gd.DETAIL_KEYS and "eq4" in gd.DETAIL_KEYS


# --------------------------------------------------------------------------- 2. the window
def test_the_panels_longest_window_is_the_one_the_copy_covers():
    src = gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")
    m = re.search(r"seg\('days', \[(.*?)\]\)", src)
    assert m, "the Reporting panel's day options were not found"
    days = [int(x) for x in re.findall(r"\[(\d+),", m.group(1) + ",")]
    assert days and max(days) == gd.REPORTING_COPY_DAYS, days
    rep = src[src.index("function rpCopied("):][:400]
    assert "D.lq_days" in rep


# --------------------------------------------------------------------------- 3. the page
sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The published page with report dates set by this test: six stocks inside the window (one with
    no surprise quarter), two past it, every other stock with no date; buckets in runs of 40 by rank."""
    from tests import examples
    for f in examples.payload_files():
        if not (ROOT / f).exists():
            pytest.skip(f"MISSING DATA: no published {f}")
    text = (ROOT / "dashboard_data.js").read_text(encoding="utf-8")
    data = h.fold_shards(json.loads(text[text.index("{"):text.rindex("}") + 1]), h._dir_reader(ROOT))
    run_day = dt.date.fromisoformat(str(data["kpis"]["run_timestamp"])[:10])
    ctx = gd.split_context(data)
    sd = data["stock_detail"]
    ranked = sorted((r for r in data["table_data"] if r.get("Rank")), key=lambda r: (r["Rank"], r["Ticker"]))
    with_q = [r["Ticker"] for r in ranked
              if any(q[3] is not None for q in (sd[r["Ticker"]].get("eq4") or []))]
    if len(with_q) < 300:
        pytest.skip("MISSING DATA: fewer than 300 ranked stocks with a published surprise quarter")
    # Spread over buckets: every 40th stock with a quarter.
    inside = [with_q[i] for i in (0, 41, 82, 123, 164)]
    noq, beyond = with_q[205], [with_q[246], with_q[287]]
    for s in sd.values():
        s.pop("earn", None)
    for t, k in zip(inside, (0, 1, 3, 7, 14)):
        sd[t]["earn"] = {"d": (run_day + dt.timedelta(days=k)).isoformat()}
    sd[noq]["earn"] = {"d": (run_day + dt.timedelta(days=2)).isoformat()}
    sd[noq]["eq4"] = [[q[0], q[1], q[2], None] for q in sd[noq]["eq4"]]
    for t, k in zip(beyond, (15, 20)):
        sd[t]["earn"] = {"d": (run_day + dt.timedelta(days=k)).isoformat()}
    order = [r["Ticker"] for r in ranked] + sorted(set(sd) - {r["Ticker"] for r in ranked})
    for i, t in enumerate(order):
        sd[t]["db"] = i // 40
    d = tmp_path_factory.mktemp("reporting_lq")
    files, manifest = gd.split_detail_files(data)
    assert data["lq_days"] == gd.REPORTING_COPY_DAYS
    assert all("lq" in sd[t] for t in inside) and "lq" not in sd[noq] and not any("lq" in sd[t] for t in beyond)
    data["detail_files"] = {b: f"./{n}?v=t" for b, n in manifest.items()}
    (d / "dashboard_data.js").write_text("window.SCREENER_DATA = " + gd.payload_json(data) + ";", encoding="utf-8")
    (d / gd.CONTEXT_FILE).write_text("window.SCREENER_CONTEXT = " + gd.payload_json(ctx) + ";", encoding="utf-8")
    gd.write_detail_files(d, {n: gd.payload_json(s) for n, s in files.items()})
    (d / "index.html").write_text(gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t",
                                                   data_version="v"), encoding="utf-8")
    return d, inside, noq, beyond


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        yield b
        b.close()


CELLS = """() => Object.fromEntries([...document.querySelectorAll('#reporting-body tr.rp-row')]
    .map(tr => [tr.querySelector('.rp-tk').textContent, tr.children[4].textContent.trim()]))"""


def test_the_column_reads_first_paint_and_asks_for_nothing(browser, site):
    d, inside, noq, beyond = site
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    held: list = []
    hold = {"on": True}

    def route(r):
        if hold["on"]:
            held.append(r)
        else:
            r.continue_()
    page.route("**/dashboard_detail*", route)
    try:
        page.goto((d / "index.html").as_uri(), wait_until="load", timeout=60000)
        page.wait_for_function("typeof D !== 'undefined' && typeof renderReporting === 'function'", timeout=60000)
        sheet_warm.settle(page)
        # Spy on the panel's requests (the idle pre-warm asks for its own stock's file; that is not
        # the panel's doing and is not counted).
        page.evaluate("""() => { window.__rq = []; const o = requestDetail;
            requestDetail = function (t) { window.__rq.push([].concat(t || [])); return o.apply(this, arguments); }; }""")
        page.evaluate("() => { RP.days = 14; RP.scope = 'all'; RP_DONE = true; renderReporting(); }")
        copied = page.evaluate(CELLS)
        assert set(copied) == set(inside) | {noq}, copied
        for t in inside:
            assert copied[t] not in ("…", "–") and copied[t].endswith("%"), (t, copied[t])
        assert copied[noq] == "–", copied[noq]
        assert page.evaluate("window.__rq") == [], "the panel asked for a detail file inside the copied window"

        # Past the window (the panel's own state widened), a row still waits and asks for its file.
        page.evaluate("() => { RP.days = 400; renderReporting(); }")
        wide = page.evaluate(CELLS)
        assert all(wide[t] == "…" for t in beyond), wide
        asked = {t for call in page.evaluate("window.__rq") for t in call}
        assert asked == set(beyond), asked

        # The same figures by the shard path, once the files land: drop the window and redraw.
        hold["on"] = False
        for r in held:
            r.continue_()
        page.evaluate("() => { delete D.lq_days; }")
        assert sheet_warm.detail_loaded(page, inside + [noq] + beyond) == "loaded"
        page.evaluate("() => { RP.days = 14; renderReporting(); }")
        assert page.evaluate(CELLS) == copied
        assert errors == []
    finally:
        ctx.close()
