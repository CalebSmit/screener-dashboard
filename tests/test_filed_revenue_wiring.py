"""Steps 2 and 3 of the filed-revenue build: the switch wired into the run, and the page saying so.

`research/2026-12-08-revenue-from-the-filings.md` section 9.5 (ACCEPTED 2026-12-09). Since the
02:00 run of 2026-12-08 Yahoo has served no "Total Revenue", so four weighted metrics were empty for
every stock and the health check refused every run. ``filed_revenue.wire`` reads every stock's
revenue from its own filings when Yahoo serves none for most of the universe, and for none
otherwise; the run records the state in ``meta.json`` and moves its methodology version, and the
page names the filings on every revenue row, in Data provenance and in the footer.

Nothing here depends on which morning's data is published: every record, state and stock is stated
in the test (CLAUDE.md row "premise->red"). The reader itself is ``tests/test_filed_revenue.py``.
"""
from __future__ import annotations

import ast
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

import filed_revenue as fr  # noqa: E402
import generate_dashboard as gd  # noqa: E402


def _facts_for(ticker: str, fy_rev=(100.0, 90.0, 80.0, 70.0)) -> pd.DataFrame:
    """Four fiscal years of 10-K revenue and net income, ending each 31 December 2022-2025."""
    rows = []
    for i, rev in enumerate(fy_rev):
        y = 2025 - i
        for concept, val in (("Revenues", rev), ("NetIncomeLoss", rev / 10)):
            rows.append({"ticker": ticker, "concept": concept, "start": f"{y}-01-01", "end": f"{y}-12-31",
                         "val": val, "form": "10-K", "filed": f"{y + 1}-02-15"})
    return pd.DataFrame(rows)


def _records(n_without: int, n: int = 4) -> list[dict]:
    recs = []
    for i in range(n):
        has = i >= n_without
        recs.append({"Ticker": f"T{i}", "totalRevenue": 50.0 if has else np.nan,
                     "totalRevenue_annual": 50.0 if has else np.nan, "_gp_a0": 20.0, "_ni_a0": 5.0})
    return recs


# ------------------------------------------------------------------------------------- the switch
def test_off_when_yahoo_serves_revenue_for_half_or_more_and_records_untouched():
    recs = _records(n_without=2)                     # exactly half missing: not "more than half"
    out, st = fr.wire(recs, "2026-12-10", facts=_facts_for("T0"))
    assert out is recs and st["active"] is False and st["source"] == "yahoo"
    assert fr.versioned("abc123", st) == "abc123"
    assert fr.page_state(st) == {"source": "yahoo"}


def test_on_reads_every_stock_from_the_filings_and_states_who_is_left_out():
    facts = pd.concat([_facts_for("T0"), _facts_for("T1"), _facts_for("T2"),
                       # a fragment: filed revenue below the same year's gross profit
                       _facts_for("T3", fy_rev=(10.0, 9.0, 8.0, 7.0))])
    recs = _records(n_without=4, n=5)                # T4 has no filing at all
    for r in recs:
        r["_gp_a0"] = 15.0
    out, st = fr.wire(recs, "2026-12-10", facts=facts)
    assert st["active"] and st["source"] == "sec" and st["as_of"] == "2026-12-10"
    assert list(st["guarded"]) == ["T3"] and st["no_filing"] == ["T4"]
    by = {r["Ticker"]: r for r in out}
    assert by["T0"]["totalRevenue_annual"] == 100.0 and by["T0"]["totalRevenue_annual_prior"] == 90.0
    assert by["T0"]["_beneish_revenue"] == 100.0
    # left out means empty, never Yahoo's figure and never partly filled
    for t in ("T3", "T4"):
        assert all(not np.isfinite(by[t][k]) for k in fr.FIELDS if not k.endswith("_date")), by[t]
    ps = fr.page_state(st)
    assert ps["source"] == "sec" and ps["note"] == fr.SOURCE_NOTE
    assert ps["left_out"] == {"T3": fr.GUARDED_NOTE, "T4": fr.NO_FILING_NOTE}
    assert set(ps["metrics"]) >= {"revenue_growth", "revenue_cagr_3yr", "ev_sales", "beneish_m_score"}
    json.dumps(st)                                   # it goes into meta.json as it is


def test_on_with_no_facts_cache_leaves_the_records_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(fr, "FACTS_PATH", tmp_path / "none.parquet")
    monkeypatch.setattr(fr, "load_facts", lambda path=None: None)
    recs = _records(n_without=4)
    out, st = fr.wire(recs, "2026-12-10")
    assert out is recs and st["active"] and st["source"] == "yahoo" and st.get("no_cache")


def test_the_methodology_version_moves_only_with_the_switch_on():
    on = {"active": True, "source": "sec"}
    v = fr.versioned("0123456789ab", on)
    assert v != "0123456789ab" and len(v) == 12 and v == fr.versioned("0123456789ab", on)
    assert fr.versioned("0123456789ab", {"active": False}) == "0123456789ab"
    assert fr.versioned(None, on) is None


def test_the_artifact_round_trips_and_overlays_the_page_inputs(tmp_path):
    facts = _facts_for("T0")
    out, st = fr.wire(_records(n_without=4, n=1), "2026-12-10", facts=facts)
    fr.artifact_frame(out).to_parquet(tmp_path / f"{fr.ARTIFACT}.parquet", index=False)
    yahoo = pd.DataFrame([{"Ticker": "T0", "totalRevenue": np.nan, "totalRevenue_annual": np.nan, "x": 1}])
    got = fr.overlay(yahoo, tmp_path).iloc[0]
    assert got["totalRevenue_annual"] == 100.0 and got["x"] == 1
    assert fr.overlay(yahoo, tmp_path / "nowhere").equals(yahoo)     # switch off: no artifact


# ------------------------------------------------------------------------------- the run's wiring
RUN = (ROOT / "run_screener.py").read_text(encoding="utf-8")


def test_the_run_switches_after_saving_yahoos_raw_fetch_and_before_scoring():
    """`00_raw_fetch` stays as Yahoo served it (``kpis.raw_sha256`` names that file), and the
    switch must reach ``compute_metrics``."""
    i_save, i_wire, i_score = (RUN.index('ctx.save_artifact("00_raw_fetch", raw_df)'),
                               RUN.index("_fr.wire(raw,"), RUN.index("df = compute_metrics(raw,"))
    assert i_save < i_wire < i_score
    assert 'stats["filed_revenue"] = _rev_state' in RUN
    assert "methodology_version = _fr.versioned(methodology_version" in RUN


def test_production_imports_neither_backtest():
    tree = ast.parse((ROOT / "filed_revenue.py").read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not names & {"pit_record", "backtest_v2", "backtest", "lookahead"}


def test_kpis_carry_the_state_the_run_recorded():
    st = {"active": True, "source": "sec", "as_of": "2026-12-10", "guarded": {"CPT": ["x"]}, "no_filing": ["SN"]}
    assert gd._revenue_source({"factor_engine_stats": {"filed_revenue": st}}) == fr.page_state(st)
    assert gd._revenue_source({}) == {"source": "yahoo"}
    assert gd._revenue_source({"factor_engine_stats": {"filed_revenue": {"active": False, "source": "yahoo"}}}) \
        == {"source": "yahoo"}


def test_the_published_page_states_a_source_its_run_used():
    """Premise-free: whichever run is published, its kpis say a source, and "sec" only with the
    sentence and the metrics it applies to."""
    p = ROOT / "dashboard_data.js"
    if not p.exists():
        pytest.skip("MISSING DATA: no published dashboard_data.js")
    txt = p.read_text(encoding="utf-8")
    payload = json.loads(txt[txt.index("=") + 1:].rstrip().rstrip(";"))
    rs = payload["kpis"].get("revenue_source")
    if rs is None:
        pytest.skip("published page predates the revenue switch (2026-12-10)")
    assert rs["source"] in ("yahoo", "sec")
    if rs["source"] == "sec":
        assert rs["note"] == fr.SOURCE_NOTE and set(rs["metrics"]) == set(fr.REVENUE_METRICS)
        assert set(rs["left_out"].values()) <= {fr.GUARDED_NOTE, fr.NO_FILING_NOTE, fr.NO_CURRENT_NOTE,
                                                fr.NO_TWELVE_MONTHS_NOTE}


def test_a_stock_with_filings_but_no_current_revenue_is_named():
    """2026-12-11: on the first published switched run 12 stocks (XOM, DTE, XEL, FITB among them) had
    filings but no twelve-month or fiscal-year revenue in them as the reader reads them, so EV/sales,
    Beneish and 3-year growth were empty with no reason on the page. Named from the run's own figures."""
    filed = pd.DataFrame([
        {"Ticker": "OK", "totalRevenue": 100.0, "totalRevenue_annual": 95.0},
        {"Ticker": "TTM", "totalRevenue": 100.0, "totalRevenue_annual": np.nan},     # one is enough
        {"Ticker": "FY", "totalRevenue": np.nan, "totalRevenue_annual": 95.0},
        # FITB's shape: only a three-years-back figure, which no metric can use alone
        {"Ticker": "OLD", "totalRevenue": np.nan, "totalRevenue_annual": np.nan, "totalRevenue_3yr_ago": 5.0},
        {"Ticker": "GRD", "totalRevenue": np.nan, "totalRevenue_annual": np.nan},    # guarded: keeps its own
        {"Ticker": "NOF", "totalRevenue": np.nan, "totalRevenue_annual": np.nan},    # unfiled: keeps its own
    ])
    assert fr.without_current(filed) == ["GRD", "NOF", "OLD"]
    assert fr.without_current(None) == [] and fr.without_current(pd.DataFrame()) == []
    st = {"active": True, "source": "sec", "as_of": "2026-12-11", "guarded": {"GRD": ["x"]}, "no_filing": ["NOF"]}
    ps = fr.page_state(st, filed)
    # "FY" has a fiscal year and no twelve months: its own, narrower sentence (2026-12-30), never
    # the one above, which says it has neither.
    assert ps["left_out"] == {"GRD": fr.GUARDED_NOTE, "NOF": fr.NO_FILING_NOTE, "OLD": fr.NO_CURRENT_NOTE,
                              "FY": fr.NO_TWELVE_MONTHS_NOTE}
    assert fr.page_state(st) == {**ps, "left_out": {"GRD": fr.GUARDED_NOTE, "NOF": fr.NO_FILING_NOTE}}
    assert fr.page_state({"source": "yahoo"}, filed) == {"source": "yahoo"}
    assert gd._revenue_source({"factor_engine_stats": {"filed_revenue": st}}, filed) == ps


def test_a_stock_with_a_fiscal_year_but_no_twelve_months_is_named():
    """2026-12-30: CLX, FERG and SKYD had a filed fiscal-year revenue and none for their latest twelve
    months (a 10-K missing from the SEC's own record; two fiscal-year changes), so EV/sales - which
    divides by the twelve months - was empty, and the page gave no reason: the 2026-12-11 defect, for
    the stocks that sentence does not describe. Named from the run's own figures; the guard and
    no-filing sentences still win; and the two "no revenue" lists never share a stock."""
    filed = pd.DataFrame([
        {"Ticker": "OK", "totalRevenue": 100.0, "totalRevenue_annual": 95.0},
        {"Ticker": "FY", "totalRevenue": np.nan, "totalRevenue_annual": 95.0},
        {"Ticker": "TTM", "totalRevenue": 100.0, "totalRevenue_annual": np.nan},
        {"Ticker": "NONE", "totalRevenue": np.nan, "totalRevenue_annual": np.nan},
        {"Ticker": "GRDFY", "totalRevenue": np.nan, "totalRevenue_annual": 95.0},
    ])
    assert fr.without_twelve_months(filed) == ["FY", "GRDFY"]
    assert not set(fr.without_twelve_months(filed)) & set(fr.without_current(filed))
    assert fr.without_twelve_months(None) == [] and fr.without_twelve_months(pd.DataFrame()) == []
    assert fr.without_twelve_months(filed[["Ticker", "totalRevenue"]]) == []
    st = {"active": True, "source": "sec", "as_of": "2026-12-30", "guarded": {"GRDFY": ["x"]}}
    left = fr.page_state(st, filed)["left_out"]
    assert left == {"FY": fr.NO_TWELVE_MONTHS_NOTE, "NONE": fr.NO_CURRENT_NOTE, "GRDFY": fr.GUARDED_NOTE}


def test_the_twelve_month_sentence_names_every_scored_metric_that_reads_the_twelve_months():
    """The sentence says EV/sales and operating margin divide by the twelve months and nothing else
    needs it. Checked against the engine: with the twelve months removed from a record that has
    everything else, exactly those two of the revenue metrics go empty."""
    import factor_engine as fe
    base = {"Ticker": "T", "sector": "Industrials", "industry": "Tools", "enterpriseValue": 5.0e9,
            "marketCap": 4.0e9, "totalRevenue": 2.0e9, "totalRevenue_prior": 1.9e9,
            "totalRevenue_annual": 1.95e9, "totalRevenue_annual_prior": 1.85e9,
            "totalRevenue_3yr_ago": 1.6e9, "_rev_q0": 5.2e8, "_rev_q4": 4.9e8,
            "ebit": 3.0e8, "ebit_annual": 2.9e8, "ebit_prior": 2.6e8}
    mr = pd.Series(dtype=float)
    full = fe.compute_metrics([base], mr, cfg={}).iloc[0]
    cut = fe.compute_metrics([{**base, "totalRevenue": np.nan}], mr, cfg={}).iloc[0]
    emptied = {m for m in fr.REVENUE_METRICS
               if m in full and pd.notna(full[m]) and pd.isna(cut[m])}
    assert {"ev_sales", "operating_margin"} <= {m for m in fr.REVENUE_METRICS if pd.notna(full.get(m))}
    assert emptied == {"ev_sales", "operating_margin"}
    assert "EV/sales and operating margin" in fr.NO_TWELVE_MONTHS_NOTE


def test_the_generator_reads_the_runs_own_filed_figures(tmp_path):
    assert gd._run_filed_revenue(tmp_path) is None                      # switch off: no artifact
    pd.DataFrame([{"Ticker": "OLD", "totalRevenue": np.nan, "totalRevenue_annual": np.nan}]).to_parquet(
        tmp_path / f"{fr.ARTIFACT}.parquet", index=False)
    assert fr.without_current(gd._run_filed_revenue(tmp_path)) == ["OLD"]


# ---------------------------------------------------------------------------------- the page itself
FILES = _payload_files()


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    sync_api = pytest.importorskip("playwright.sync_api")
    for f in FILES:
        if not (ROOT / f).exists():
            pytest.skip(f"MISSING DATA: no published {f}")
    from tests import sheet_warm
    d = tmp_path_factory.mktemp("revsrc")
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
        pg.wait_for_function("typeof metricDetailHtml === 'function' && typeof D !== 'undefined' && window.SCREENER_CONTEXT",
                             timeout=60000)
        sheet_warm.settle(pg)
        sheet_warm.detail_loaded(pg)
        yield pg
        b.close()
        assert not errors, errors


# One stock the test states: every field a branch reads is set here.
STOCK = {"metric_count": 25, "metric_total": 28, "data_source": "quarterly", "sector": "Industrials",
         "asof": {}, "inp": {}, "flags": {}, "raw": {}, "pct": {}, "price": 90.0, "price_date": "2026-12-09",
         "cat_scores": {}}

READ = """([s, rs, t, metrics]) => {
    const text = h => { const d = document.createElement('div'); d.innerHTML = h; return d.textContent; };
    D.kpis.revenue_source = rs;
    WK_CURRENT = { ticker: t, s: s };
    PROV_TICKER = t;
    renderProvenance(s);
    const prov = document.getElementById('modal-provenance').textContent;
    return { prov: prov, rows: Object.fromEntries(metrics.map(m => [m, text(metricDetailHtml(m, s, null))])) };
}"""


def _read(page, rs, ticker="ZZZ"):
    metrics = page.evaluate("Object.keys(D.lineage)")
    got = page.evaluate(READ, [STOCK, rs, ticker, metrics])
    sq = lambda t: re.sub(r"\s+", " ", t)            # noqa: E731
    return {"prov": sq(got["prov"]), "rows": {m: sq(x) for m, x in got["rows"].items()}}


SEC = fr.page_state({"active": True, "source": "sec", "as_of": "2026-12-10",
                     "guarded": {"ZZG": ["latest fiscal year: below"]}, "no_filing": ["ZZN"]},
                    pd.DataFrame([{"Ticker": "ZZC", "totalRevenue": np.nan, "totalRevenue_annual": np.nan},
                                  {"Ticker": "ZZT", "totalRevenue": np.nan, "totalRevenue_annual": 9.0e8}]))


def test_every_revenue_row_and_no_other_names_the_filings(page):
    rows = _read(page, SEC)["rows"]
    said = {m for m, t in rows.items() if "Revenue from the filings." in t}
    assert said == set(fr.REVENUE_METRICS) & set(rows)
    assert {"revenue_growth", "revenue_cagr_3yr", "ev_sales", "beneish_m_score"} <= said
    for m in said:
        assert fr.SOURCE_NOTE in rows[m]
        assert fr.GUARDED_NOTE not in rows[m] and fr.NO_FILING_NOTE not in rows[m]
        assert fr.NO_CURRENT_NOTE not in rows[m] and fr.NO_TWELVE_MONTHS_NOTE not in rows[m]


def test_a_stock_left_out_says_why_on_its_rows_and_in_provenance(page):
    for t, why in (("ZZG", fr.GUARDED_NOTE), ("ZZN", fr.NO_FILING_NOTE), ("ZZC", fr.NO_CURRENT_NOTE),
                   ("ZZT", fr.NO_TWELVE_MONTHS_NOTE)):
        got = _read(page, SEC, ticker=t)
        assert why in got["rows"]["revenue_growth"] and why in got["prov"]
        assert fr.SOURCE_NOTE in got["prov"]


def test_an_empty_value_is_never_called_rebuilt(page):
    """2026-12-11: XOM's EV/sales row, revenue empty, printed its enterprise value and then "Rebuilt
    from the inputs above: the same — that was scored". A row with no scored value says no such thing;
    the same row with one still does (so this test can fail)."""
    m = "ev_sales"
    keys = page.evaluate("(m) => (D.lineage[m].in || []).map(x => x[1])", m)
    assert page.evaluate("(m) => !!D.lineage[m].eq", m), "ev_sales lost its exact equation"
    inp = {k: 1.0e9 for k in keys}
    rows = page.evaluate("""([s, m]) => { const d = document.createElement('div');
        d.innerHTML = metricDetailHtml(m, s, null); return d.textContent; }""",
                         [{**STOCK, "inp": inp, "raw": {}}, m])
    assert "Rebuilt from the inputs above" not in rows
    full = page.evaluate("""([s, m]) => { const d = document.createElement('div');
        d.innerHTML = metricDetailHtml(m, s, null); return d.textContent; }""",
                         [{**STOCK, "inp": inp, "raw": {m: 1.0}}, m])
    assert "Rebuilt from the inputs above" in full


def test_a_run_on_yahoos_revenue_says_nothing(page):
    for rs in ({"source": "yahoo"}, None):
        got = _read(page, rs)
        assert "Revenue from the filings" not in json.dumps(got)


def test_the_footer_names_the_filings_only_when_the_run_read_them(page):
    foot = page.evaluate("""(rs) => { D.kpis.revenue_source = rs; renderKPIs();
                                      return document.getElementById('foot-src').textContent; }""", SEC)
    assert foot == "prices and filings from Yahoo Finance, revenue from SEC filings"
    html = gd.generate_html(methodology_html="<p>m</p>", data_timestamp="t", data_version="v")
    assert '<span id="foot-src">prices and filings from Yahoo Finance</span>' in html
