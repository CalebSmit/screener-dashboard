"""A daily price history that ends before the other stocks' is named where it is read.

2026-12-01: the source served no SanDisk close from its 8-for-1 split (Nov 20) to Nov 27, so the
stock ranked 4th carried a volatility, drawdown, momentum and trend ending Nov 19 beside a Nov 30
price, and its page said "Prices are the last close at the time of the run". The marked population
is usually empty, so every check here states its own stock; nothing depends on today's run.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
from tests.examples import payload_files as _payload_files  # noqa: E402 - every payload file, buckets included
sys.path.insert(0, str(ROOT))

import factor_engine as fe  # noqa: E402
import generate_dashboard as gd  # noqa: E402
from tests import sheet_warm  # noqa: E402

FILES = _payload_files()
HEND = {"end": "2026-11-19", "mkt": "2026-11-30", "m": list(gd.HISTORY_METRICS)}
SENTENCE = ("The source’s daily prices for this stock stop at Nov 19, 2026; "
            "most stocks’ run to Nov 30, 2026.")


def _stocks(*ends):
    return {f"T{i}": ({"ctx": {"pd": e}} if e else {}) for i, e in enumerate(ends)}


def test_only_a_history_that_ends_before_the_others_is_marked():
    sd = _stocks("2026-11-30", "2026-11-30", "2026-11-30", "2026-11-19", None, "2026-12-01")
    assert gd._attach_history_end(sd) == 1
    assert [t for t in sd if "hend" in sd[t]] == ["T3"]
    assert sd["T3"]["hend"] == HEND


def test_a_run_with_no_shared_day_marks_nobody():
    """Half on one day and half on the other is not a stock behind the rest; nor is a run with no
    context at all."""
    for sd in (_stocks("2026-11-30", "2026-11-27"), _stocks(None, None), {}):
        assert gd._attach_history_end(sd) == 0
        assert not any("hend" in s for s in sd.values())


def test_the_metrics_marked_are_the_ones_the_engine_takes_from_the_history():
    """Asked of the engine: cut seven sessions off a history and see which metrics move."""
    rng = np.random.default_rng(3)
    idx = pd.bdate_range(end="2026-11-30", periods=820)
    market = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, 820))), index=idx)
    # a fall that deepens to the last session, so the drawdown's trough is inside the cut
    path = np.cumsum(rng.normal(0.0003, 0.015, 820)) - np.r_[np.zeros(790), np.linspace(0, 0.6, 30)]
    hist = pd.DataFrame({"Close": 100 * np.exp(path), "Volume": 1e6}, index=idx)
    returns = np.log(market / market.shift(1)).dropna().iloc[-270:]

    def scored(h):
        rec = {"Ticker": "AAA", "shortName": "AAA", "sector": "Industrials", "marketCap": 5e10,
               "enterpriseValue": 6e10, "currentPrice": 90.0, "targetMeanPrice": 110.0, "numberOfAnalystOpinions": 12,
               "totalRevenue": 2e10, "netIncome": 2e9, "ebitda": 4e9, "operatingCashFlow": 3e9,
               "capex": -1e9, "totalAssets": 4e10, "totalAssets_prior": 3.8e10, "totalEquity": 1.5e10,
               "shortRatio": 2.0, "bookValue": 30.0, "sharesOutstanding": 5e8,
               **fe.price_history_fields(fe.risk_window(h)), **fe.residual_momentum_fields(h)}
        return fe.compute_metrics([rec], returns, cfg={}, market_closes=market).iloc[0]

    whole, cut = scored(hist), scored(hist.iloc[:-7])
    present = [m for m in fe.METRIC_COLS if m in whole.index and pd.notna(whole[m])]
    assert {"earnings_yield", "price_target_upside", "size_log_mcap"} <= set(present), present
    moved = {m for m in present if whole[m] != cut[m]}
    assert moved - set(gd.HISTORY_METRICS) <= UNSHOWN, moved
    assert set(gd.HISTORY_METRICS) <= moved, set(gd.HISTORY_METRICS) - moved


# computed for reference and carried at no weight, with no row of its own on the sheet
UNSHOWN = {"jensens_alpha", "return_12m"}


# ------------------------------------------------------------------------------- the page, rendered
@pytest.fixture(scope="module")
def page(tmp_path_factory):
    sync_api = pytest.importorskip("playwright.sync_api")
    for f in FILES:
        if not (ROOT / f).exists():
            pytest.skip(f"MISSING DATA: no published {f}")
    d = tmp_path_factory.mktemp("hend")
    (d / "index.html").write_text(
        gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v"), encoding="utf-8")
    for f in FILES:
        shutil.copy(ROOT / f, d / f)
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"no usable chromium: {exc}")
        pg = b.new_page(viewport={"width": 1280, "height": 900})
        errors: list[str] = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto((d / "index.html").as_uri(), wait_until="load", timeout=60000)
        pg.wait_for_function("typeof caseItems === 'function' && typeof D !== 'undefined' && window.SCREENER_CONTEXT",
                             timeout=60000)
        sheet_warm.settle(pg)
        sheet_warm.detail_loaded(pg)
        yield pg
        b.close()
        assert not errors, errors


# One stock the test states: every field a branch reads is set here, not inherited from the payload.
STOCK = {"metric_count": 25, "metric_total": 28, "data_source": "quarterly", "sector": "Industrials",
         "asof": {}, "inp": {}, "flags": {}, "raw": {}, "pct": {}, "price": 90.0, "price_date": "2026-11-30",
         "cat_scores": {}, "ctx": {"px": 80.0, "s200": 100.0, "s50": 90.0, "pd": "2026-11-19"}}

READ = """([s, metrics]) => {
    const text = h => { const d = document.createElement('div'); d.innerHTML = h; return d.textContent; };
    renderProvenance(s); const prov = document.getElementById('modal-provenance').textContent;
    renderContext('ZZZ', s); const ctx = document.getElementById('modal-context').textContent;
    const c = caseItems(s).items.find(x => x.k === 'trend');
    return { prov: prov, ctx: ctx, trend: c ? c.text : null,
             rows: Object.fromEntries(metrics.map(m => [m, text(metricDetailHtml(m, s, null))])) };
}"""


def _read(page, **over):
    metrics = page.evaluate("Object.keys(D.lineage)")
    got = page.evaluate(READ, [{**STOCK, **over}, metrics])
    sq = lambda t: re.sub(r"\s+", " ", t)                       # noqa: E731
    return {k: ({m: sq(x) for m, x in v.items()} if isinstance(v, dict) else v and sq(v)) for k, v in got.items()}


def test_each_history_metrics_row_says_so_and_no_other_does(page):
    rows = _read(page, hend=HEND)["rows"]
    said = {m for m, t in rows.items() if "price history stops early" in t}
    assert said == set(gd.HISTORY_METRICS) & set(rows)
    assert {"volatility", "beta", "return_12_1", "residual_momentum", "max_drawdown_1y"} <= said
    for m in said:
        assert SENTENCE in rows[m] and "leaves out every move since" in rows[m], rows[m]


def test_the_trend_card_the_case_and_provenance_say_so(page):
    got = _read(page, hend=HEND)
    assert SENTENCE in got["ctx"] and "as of that earlier day" in got["ctx"]
    assert got["trend"].startswith("Its last close is −20.0%") and got["trend"].endswith(SENTENCE), got["trend"]
    assert SENTENCE in got["prov"]
    assert "while the price on this page is from Nov 30, 2026" in got["prov"]
    # the price's own day is claimed only when it is later than the history's
    for pd_ in ("2026-11-19", None):
        prov = _read(page, hend=HEND, price_date=pd_)["prov"]
        assert SENTENCE in prov and "while the price on this page" not in prov


def test_a_stock_level_with_the_others_says_nothing(page):
    got = _read(page)
    assert "stops early" not in json.dumps(got) and "Not up to date" not in got["ctx"]
    assert got["trend"].startswith("Its last close is −20.0%") and "The source" not in got["trend"]


def test_it_never_reaches_a_score():
    for name in ("factor_engine.py", "calc_trace.py", "portfolio_constructor.py", "improvement_engine.py"):
        assert "hend" not in re.findall(r"\w+", (ROOT / name).read_text(encoding="utf-8")), name


def test_the_published_marks_are_the_payloads_own_dates():
    """Rebuilt from the published context dates: exactly the stocks behind are marked."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_run_health as health
    for f in FILES:
        if not (ROOT / f).exists():
            pytest.skip(f"MISSING DATA: no published {f}")
    data = health.load_payload(ROOT)
    if "late_histories" not in data:
        pytest.skip("MISSING DATA: the published payload was built before the mark existed")
    fresh = {t: ({"ctx": s["ctx"]} if s.get("ctx") else {}) for t, s in data["stock_detail"].items()}
    assert sum(1 for s in fresh.values() if s) >= 100, "the context layer was not folded back in"
    assert gd._attach_history_end(fresh) == data["late_histories"]
    assert ({t: s["hend"] for t, s in data["stock_detail"].items() if s.get("hend")}
            == {t: s["hend"] for t, s in fresh.items() if "hend" in s})
