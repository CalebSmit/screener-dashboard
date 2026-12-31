"""The registry of where every metric comes from must be true.

WHY THIS EXISTS - 2026-10-07 (``plan/calculation-transparency.md``, stages T1-T3).

The drilldown now shows, for each metric, its formula, the reported figures behind it,
and who it was ranked against. That is only worth anything if it is *right*. These tests
hold the registry (``metric_lineage``) to the real payload:

* every metric that carries weight has an entry, and every input it names is published;
* every equation the registry says can be rebuilt **is** rebuilt - for every stock - from
  the inputs published beside it, and the stocks where it is not are listed, not hidden;
* the two scores that are sums of parts (Piotroski, Beneish) add up from their components;
* a percentile reproduces from the raw values of the peers it was ranked against.

The last three are checks against facts the 2026-10-06 audit found by reading code: an
audit that has not been turned into a test is a belief.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import metric_lineage as ml  # noqa: E402
import run_context  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import check_run_health as _health  # noqa: E402
from factor_engine import CAT_METRICS, METRIC_DIR, SECTOR_MIN_PEERS  # noqa: E402

PAYLOAD = ROOT / "dashboard_data.js"


@pytest.fixture(scope="module")
def payload() -> dict:
    if not PAYLOAD.exists():
        pytest.skip("dashboard_data.js not present")
    text = PAYLOAD.read_text(encoding="utf-8", errors="replace")
    d = json.loads(text[text.find("{"):text.rfind("}") + 1])
    # `inp` ships in dashboard_detail.js since 2026-11-22: fold every shard back, exactly as the
    # publish gate does, or every equation check below would skip as "predates the inputs".
    d = _health.fold_shards(d, _health._dir_reader(ROOT))
    if not any(s.get("inp") for s in d["stock_detail"].values()):
        pytest.skip("payload predates the published inputs")
    return d


# ---------------------------------------------------------------------------
# the registry itself
# ---------------------------------------------------------------------------

def _weighted_metrics(payload) -> set:
    out = set()
    for profiles in payload["weights"]["profiles"].values():
        for table in profiles.values():
            out |= {m for m, w in table.items() if w > 0}
    return out


def test_every_weighted_metric_has_a_lineage_entry(payload):
    missing = sorted(_weighted_metrics(payload) - set(ml.LINEAGE))
    assert not missing, f"scored metrics with no entry in metric_lineage.LINEAGE: {missing}"


def test_lineage_only_names_metrics_the_scorer_knows():
    known = {m for ms in CAT_METRICS.values() for m in ms}
    assert set(ml.LINEAGE) <= known, sorted(set(ml.LINEAGE) - known)


# Every format code an input may carry. `date` was added 2026-10-08 for the two closes
# `max_drawdown_1y` is measured between; it renders through `fmtInput`'s documented
# `String(v)` fallback, which the test below pins so the fallback cannot be removed under it.
VALID_FORMATS = {ml.USD, ml.PRICE, ml.PCT, ml.RATIO, ml.NUM, ml.DATE}


def test_every_entry_has_a_formula_and_valid_formats():
    for m, e in ml.LINEAGE.items():
        assert e["formula"].strip(), m
        assert e["kind"] in {"ratio", "components", "series"}, m
        for label, key, fmt in e["inputs"]:
            assert label and key
            assert fmt in VALID_FORMATS, (m, key, fmt)


# `fmtInput` formats these by name; `num` and `date` are printed verbatim by its
# `return String(v)` fallback, which is the right rendering for both.
EXPLICITLY_FORMATTED = {ml.USD, ml.PRICE, ml.PCT, ml.RATIO}


def test_the_page_can_render_every_format_code_the_registry_uses():
    """A format code the registry hands the browser that `fmtInput` handles neither by name nor
    by its fallback would print `undefined` beside a number a reader is checking."""
    src = (ROOT / "generate_dashboard.py").read_text(encoding="utf-8")
    body = src[src.index("function fmtInput("):][:900]
    assert "return String(v)" in body, (
        "fmtInput lost its verbatim fallback; 'num' and 'date' inputs rely on it")
    used = {fmt for e in ml.LINEAGE.values() for _, _, fmt in e["inputs"]}
    for fmt in used:
        assert fmt in VALID_FORMATS, f"{fmt!r} is not a declared format code"
        if fmt in EXPLICITLY_FORMATTED:
            assert f"'{fmt}'" in body, f"fmtInput has no branch for {fmt!r}"


def test_every_recompute_function_has_a_lineage_entry():
    assert set(ml.RECOMPUTE) <= set(ml.LINEAGE)


# A series metric may claim an equation only when the equation's inputs are the specific
# points of the series the engine measured between, so the arithmetic on the row is the
# arithmetic the engine did. Default is deny: a new series metric fails this test until it
# is listed here with its reason, which is the whole point of the guard.
SERIES_METRICS_WITH_AN_EXACT_EQUATION = {
    # The drawdown is found by scanning ~13 months of closes, but the fall itself is one
    # division between two of them. `factor_engine` step 16d publishes the pair it chose
    # (`_mdd_peak` / `_mdd_trough`), so the row shows that division and nothing is
    # re-derived. Added 2026-10-08 with the price-path fix.
    "max_drawdown_1y",
    # Beta: the covariance and variance the slope is (`_beta_cov` / `_beta_var`), 2026-10-09; and
    # residual momentum: the residual sum and its standard deviation (`_rm_sum` / `_rm_sd`), from
    # the one computation (2026-11-24, in place of Jensen's alpha and its four CAPM terms).
    "beta", "residual_momentum",
    # Volatility: the daily standard deviation it is annualised from (`_vol_sd`). 2026-10-09.
    "volatility",
    # Sharpe and Sortino: the 12-month return, the run's risk-free rate, and the volatility or
    # downside deviation the engine divided by (`_sr_*`, `_so_dd`), 2026-12-31 - CLAUDE.md 0.10's
    # last two. Weight 0; shown for reference.
    "sharpe_ratio", "sortino_ratio",
}


# Metrics whose terms the engine began publishing after the payloads already on disk were scored
# (2026-12-31). A payload scored before that carries none of these keys for any stock, so its rows
# fall back to the SOURCES line and there is nothing to rebuild; a payload scored after carries them
# for every stock with a value, and every check below applies in full. Scoped to these metrics by
# name, so an older metric whose keys vanished still fails. The engine side is pinned on its own
# (`tests/test_sharpe_sortino_terms.py`), which no payload can skip.
TERMS_PUBLISHED_2026_12_31 = {"sharpe_ratio": ("sr_ret", "sr_rf", "sr_vol"),
                              "sortino_ratio": ("sr_ret", "sr_rf", "so_dd")}


def _predates_terms(payload, metric) -> bool:
    keys = TERMS_PUBLISHED_2026_12_31.get(metric)
    if not keys:
        return False
    return not any(k in (s.get("inp") or {}) for s in payload["stock_detail"].values() for k in keys)


def test_a_series_metric_never_claims_an_equation():
    """Volatility, beta and friends are summaries of a whole daily price history; showing a
    two-number equation for them would be a false formula.

    The exceptions are listed above, each with the engine-published inputs that make its
    equation the real arithmetic rather than a re-derivation."""
    for m, e in ml.LINEAGE.items():
        if e["kind"] == "series" and m not in SERIES_METRICS_WITH_AN_EXACT_EQUATION:
            assert m not in ml.RECOMPUTE, m


def test_a_listed_series_exception_really_publishes_the_points_it_divides():
    """An entry in the allow-list above has to earn it: its equation may only name inputs the
    engine computed and published, never a figure the page would have to work out itself."""
    for m in SERIES_METRICS_WITH_AN_EXACT_EQUATION:
        assert m in ml.LINEAGE and ml.LINEAGE[m]["kind"] == "series", m
        assert m in ml.RECOMPUTE and m in ml.EQUATIONS, m
        exact, templates = ml.EQUATIONS[m]
        assert exact, f"{m}: listed as an exception but its equation is not exact"
        slots = {k for t in templates for k, _ in ml.template_slots(t)}
        assert slots, m
        assert slots <= set(ml.ENGINE_KEYS), (
            f"{m}: equation names {sorted(slots - set(ml.ENGINE_KEYS))}, which the engine does "
            f"not publish as its own computed figures")


def test_clamps_in_the_registry_match_config():
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert tuple(cfg["metric_clamps"]["forward_eps_growth"]) == ml.FEG_CLAMP
    assert tuple(cfg["metric_clamps"]["price_target_upside"]) == ml.PTU_CLAMP


def test_every_clamp_the_scorer_applies_is_one_the_page_knows_about():
    """Both directions, so a third clamp cannot be added to the scorer in silence.

    The failure this closes: ``price_target_upside``'s row printed its arithmetic and then
    "= <scored value>" with nothing about the clamp, so for a stock on the +100% bound the
    page asserted an equality its own figures refute. A clamp the page does not know about
    is that defect waiting to happen again.
    """
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    scored = {k: tuple(v) for k, v in (cfg["metric_clamps"] or {}).items()}
    assert {k: tuple(v) for k, v in ml.CLIPS.items()} == scored, (
        "metric_lineage.CLIPS and config.yaml metric_clamps disagree: "
        f"CLIPS={sorted(ml.CLIPS)}, config={sorted(scored)}")


def test_a_clamped_metric_either_shows_the_cap_or_says_its_line_is_not_exact():
    """A clamped metric has exactly two honest presentations, and no third.

    Either its line is **exact**, in which case the build publishes the uncapped figure
    for the stocks on a bound (``stock_detail[t].xcap``) and the row prints the cap as a
    step; or its line is **prose**, in which case the words must say the value is clipped
    and the row joins with an arrow rather than an "=".
    """
    for m, bounds in ml.CLIPS.items():
        exact, templates = ml.EQUATIONS[m]
        if exact:
            assert ml.published_lineage()[m].get("clip") == [bounds[0], bounds[1]], (
                f"{m}: an exact clamped line must publish its bounds for the row to print")
        else:
            assert all("clip" in t for t in templates), (
                f"{m}: a prose line for a clamped metric must say the value is clipped: {templates}")


def test_the_clamp_is_what_makes_the_exact_line_reproduce():
    """equation_value applies the clamp; evaluate_template on its own does not.

    Guards the direction of the fix: if ``equation_value`` ever stopped clamping, the two
    would agree and this test would fail rather than the bar quietly drifting back under
    99% on the next morning with a few extreme analyst targets.
    """
    m = "price_target_upside"
    lo, hi = ml.CLIPS[m]
    # a target 2.5x the price: the arithmetic gives +150%, the scorer scores the +100% cap
    inp = {"targetMeanPrice": 250.0, "currentPrice": 100.0, "numberOfAnalystOpinions": 20}
    tpl = ml.choose_template(m, inp)
    assert tpl is not None
    assert ml.evaluate_template(tpl, inp) == pytest.approx(1.5)
    assert ml.equation_value(m, inp) == pytest.approx(hi)
    # and on the other bound
    inp_lo = {"targetMeanPrice": 10.0, "currentPrice": 100.0, "numberOfAnalystOpinions": 20}
    assert ml.evaluate_template(ml.choose_template(m, inp_lo), inp_lo) == pytest.approx(-0.9)
    assert ml.equation_value(m, inp_lo) == pytest.approx(lo)
    # inside the bounds the clamp changes nothing
    inp_in = {"targetMeanPrice": 115.0, "currentPrice": 100.0, "numberOfAnalystOpinions": 20}
    assert ml.equation_value(m, inp_in) == pytest.approx(0.15)
    assert ml.clip_value("roe", 9.9) == 9.9  # a metric with no clamp is returned untouched


def test_published_lineage_carries_no_callables():
    json.dumps(ml.published_lineage())  # raises if a function leaked through


# ---------------------------------------------------------------------------
# every published input is real, and the payload says so
# ---------------------------------------------------------------------------

def test_inputs_the_registry_names_are_published_for_most_stocks(payload):
    """An input named in the registry but absent for nearly every stock is a broken fetch
    mapping, not a missing figure."""
    stocks = list(payload["stock_detail"].values())
    for key in ml.INPUT_KEYS:
        have = sum(1 for s in stocks if (s.get("inp") or {}).get(key) is not None)
        if key in {"bookValue", "priceToBook", "returnOnEquity", "returnOnAssets", "dividendsPaid",
                   "payoutRatio", "totalEquity_prior", "commonEquity"}:
            continue  # legitimately sparse: bank-only or payer-only fields
        assert have / len(stocks) > 0.5, f"{key} is published for only {have} of {len(stocks)} stocks"


def test_inputs_are_display_only_and_never_enter_scored_fields(payload):
    s = next(iter(payload["stock_detail"].values()))
    for k in ("inp", "pio", "bn", "inp_bad"):
        assert k not in s["raw"] and k not in s["pct"]


# ---------------------------------------------------------------------------
# the equations reproduce - the point of the exercise
# ---------------------------------------------------------------------------

def _tol(calc):
    return 1e-4 * max(1.0, abs(calc)) + 1e-4


# Metrics whose equation is held to a near-perfect reproduction rate. Anything below the bar is
# either fixed or removed from RECOMPUTE - never displayed with a formula that does not hold.
EXACT = {
    "earnings_yield": 0.995, "size_log_mcap": 0.995, "price_target_upside": 0.99,
    "short_interest_ratio": 0.99, "forward_eps_growth": 0.99, "peg_ratio": 0.99,
    "revenue_growth": 0.99, "accruals": 0.99, "gross_profit_assets": 0.99,
    "asset_growth": 0.99, "equity_ratio": 0.99, "return_12_1": 0.99, "return_6m": 0.99,
    "ev_ebitda": 0.99, "fcf_yield": 0.99, "ev_sales": 0.99,
}


@pytest.mark.parametrize("metric", sorted(ml.RECOMPUTE))
def test_the_published_inputs_rebuild_the_published_value(payload, metric):
    if _predates_terms(payload, metric):
        pytest.skip(f"{metric}: payload scored before the engine published its terms (2026-12-31)")
    ok = total = 0
    worst = []
    for t, s in payload["stock_detail"].items():
        pub = s["raw"].get(metric)
        if pub is None:
            continue
        total += 1
        calc = ml.RECOMPUTE[metric](s["inp"])
        if calc is not None and abs(calc - pub) <= _tol(calc):
            ok += 1
        else:
            worst.append((t, pub, calc))
    assert total > 0, f"{metric}: no stock has a published value to test"
    rate = ok / total
    bar = EXACT.get(metric, 0.90)
    assert rate >= bar, (f"{metric}: only {ok}/{total} ({rate:.1%}) rebuild from their inputs; "
                         f"bar {bar:.0%}. First failures: {worst[:4]}")


def test_stocks_that_do_not_rebuild_are_flagged_not_hidden(payload):
    """The build lists, per stock, the metrics whose inputs do not reproduce the value, and the
    page says so for exactly those. No stock may fail silently."""
    predates = {m for m in TERMS_PUBLISHED_2026_12_31 if _predates_terms(payload, m)}
    flagged = 0
    for t, s in payload["stock_detail"].items():
        bad = set(s.get("inp_bad") or ())
        for m, fn in ml.RECOMPUTE.items():
            pub = s["raw"].get(m)
            if pub is None or m in predates:
                continue
            calc = fn(s["inp"])
            fails = calc is None or abs(calc - pub) > _tol(calc)
            assert fails == (m in bad), f"{t}/{m}: build says {m in bad}, recomputation says {fails}"
            flagged += fails
    assert flagged >= 0


def test_the_engines_inputs_rebuild_its_values_on_the_fixture_universe():
    """Claims-mutation audit, 2026-10-26 (rows 81-83). Both registered checks of
    ``drilldown.inputs_rebuild`` read the committed payload, whose values the *previous* run's
    engine computed - so a formula changed in ``compute_metrics`` (earnings yield over enterprise
    value, accruals with the sign turned, asset growth over this year's assets) passes gate 1
    and is first refused by the data loop's build the next morning. This runs the engine on the
    ten-stock fixture, publishes each stock's inputs the way the generator does (the fetched
    record under ``_in_`` plus the engine's own keys, ``_stock_inputs``) and requires the
    formula shown on the page to give the scored value wherever its inputs are there."""
    import factor_engine as fe
    import generate_dashboard as gd
    import pandas as pd
    fixtures = ROOT / "tests" / "fixtures"
    recs = json.loads((fixtures / "mock_ticker_data.json").read_text(encoding="utf-8"))
    mr = json.loads((fixtures / "mock_market_returns.json").read_text(encoding="utf-8"))
    df = fe.compute_metrics(recs, pd.Series(mr["returns"], index=pd.to_datetime(mr["dates"])))
    by_ticker = {r["Ticker"]: r for r in recs}
    checked, wrong = set(), []
    for _, row in df.iterrows():
        d = row.to_dict()
        d.update({"_in_" + k: v for k, v in by_ticker[d["Ticker"]].items() if k in ml.INPUT_KEYS})
        inp = gd._stock_inputs(d)
        for m, fn in ml.RECOMPUTE.items():
            v = d.get(m)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            calc = fn(inp)
            if calc is None:
                continue          # inputs not in this fixture (series-based metrics)
            checked.add(m)
            if abs(calc - v) > _tol(calc):
                wrong.append((d["Ticker"], m, v, calc))
    assert not wrong, f"the page's formula does not give the scored value: {wrong[:6]}"
    assert len(checked) >= 20, f"only {len(checked)} metrics exercised: {sorted(checked)}"
    for m in ("earnings_yield", "accruals", "asset_growth", "roic", "fcf_yield", "ev_ebitda"):
        assert m in checked, m


def test_lineage_check_summary_matches_the_stocks(payload):
    chk = payload["lineage_check"]
    for m in ml.RECOMPUTE:
        if m not in chk and _predates_terms(payload, m):
            continue    # built before the metric joined RECOMPUTE (2026-12-31)
        n_have = sum(1 for s in payload["stock_detail"].values() if s["raw"].get(m) is not None)
        assert chk[m][1] == n_have, m
        assert 0 <= chk[m][0] <= chk[m][1]


# ---------------------------------------------------------------------------
# scores that are sums of parts
# ---------------------------------------------------------------------------

def test_piotroski_signals_add_up_to_the_score(payload):
    n = 0
    for t, s in payload["stock_detail"].items():
        score = s["raw"].get("piotroski_f_score")
        sig = s.get("pio")
        if score is None:
            continue
        assert sig and len(sig) == 9, t
        assert sig.count("1") == round(score), f"{t}: signals {sig} vs score {score}"
        assert 9 - sig.count("-") >= 6, f"{t}: scored with fewer than 6 testable signals"
        n += 1
    assert n > 300


def test_beneish_indices_rebuild_the_m_score(payload):
    coef = (0.920, 0.528, 0.404, 0.892, 0.115, -0.172, -0.327, 4.679)
    n = 0
    for t, s in payload["stock_detail"].items():
        m = s["raw"].get("beneish_m_score")
        bn = s.get("bn")
        if m is None:
            continue
        vals, mask = bn.split("|")
        vals = [float(x) for x in vals.split(",")]
        assert len(vals) == 8 and len(mask) == 8, t
        assert sum(c == "1" for c in mask) >= 5, f"{t}: scored with fewer than 5 real indices"
        calc = -4.84 + sum(c * v for c, v in zip(coef, vals))
        assert abs(calc - m) < 2e-3, f"{t}: published {m}, indices give {calc:.4f}"
        n += 1
    assert n > 300


def _engine_row(**fields) -> dict:
    from tests.test_metrics import _compute_one, _make_rec
    return _compute_one(_make_rec(**fields))


def test_the_engines_beneish_indices_rebuild_its_m_score_with_the_published_weights():
    """Claims-mutation audit, 2026-10-26 (row 76). The two tests above read the committed
    payload, so a change to ``compute_metrics`` cannot fail them until the next data run: a
    mistyped coefficient (``0.892 * sgi`` -> ``0.982 * sgi``) passed every test in the suite.
    This runs the engine on one stock with every Beneish input present and rebuilds its M-score
    from the indices it publishes, with Beneish's (1999) weights written as literals."""
    r = _engine_row(
        _beneish_net_receivables=14e9, _beneish_net_receivables_p=10e9,
        _beneish_revenue=120e9, _beneish_revenue_p=100e9,
        _beneish_cogs=78e9, _beneish_cogs_p=60e9,
        _beneish_current_assets=30e9, _beneish_current_assets_p=28e9,
        _beneish_ppe=40e9, _beneish_ppe_p=38e9,
        _beneish_total_assets=100e9, _beneish_total_assets_p=90e9,
        _beneish_depreciation=4e9, _beneish_depreciation_p=4.5e9,
        _beneish_sga=15e9, _beneish_sga_p=11e9,
        _beneish_lt_debt=25e9, _beneish_lt_debt_p=20e9,
        _beneish_current_liab=18e9, _beneish_current_liab_p=16e9,
        _beneish_net_income=9e9, _beneish_ocf=6e9,
    )
    vals, mask = r["_beneish_idx"].split("|")
    vals = [float(x) for x in vals.split(",")]
    assert mask == "11111111", "every index should come from reported figures here"
    assert all(abs(v - 1.0) > 0.01 for v in vals[:7]) and abs(vals[7]) > 0.01, \
        "an index at its neutral value cannot show its weight moving"
    # DSRI, GMI, AQI, SGI, DEPI, SGAI, LVGI, TATA - BENEISH_INDEX_NAMES order
    coef = (0.920, 0.528, 0.404, 0.892, 0.115, -0.172, -0.327, 4.679)
    calc = -4.84 + sum(c * v for c, v in zip(coef, vals))
    assert r["beneish_m_score"] == pytest.approx(calc, abs=2e-3)


def test_the_engines_piotroski_signals_add_up_to_its_score():
    """Claims-mutation audit, 2026-10-26 (row 77). Scaling the score to nine
    (``round(f * 9 / n_testable)``, the normalisation the engine's own comment forbids) passed
    both registered checks, which read the committed payload. Here the engine scores a stock
    with two failed signals and one untestable one: the nine it lists, as a literal, and their
    passes are its score; with five testable signals it has none."""
    base = dict(
        netIncome=10e9, netIncome_prior=9e9, operatingCashFlow=14e9,
        totalAssets=80e9, totalAssets_prior=75e9,
        longTermDebt=20e9, longTermDebt_prior=16e9,          # leverage up: signal 5 fails
        currentAssets=np.nan, currentAssets_prior=np.nan,      # signal 6 untestable
        currentLiabilities=15e9, currentLiabilities_prior=14e9,
        sharesBS=1.05e9, sharesBS_prior=1.02e9,               # new shares: signal 7 fails
        grossProfit=25e9, grossProfit_prior=22e9, totalRevenue=50e9, totalRevenue_prior=45e9,
        _ni_a0=10e9, _ni_a1=9e9, _gp_a0=25e9, _gp_a1=22e9,
        totalRevenue_annual=50e9, totalRevenue_annual_prior=45e9, _ta_a1=75e9, _ta_a2=74e9,
    )
    r = _engine_row(**base)
    assert r["_pio_signals"] == "11110-011"
    assert r["piotroski_f_score"] == 6 == r["_pio_signals"].count("1")
    thin = dict(base, longTermDebt=np.nan, sharesBS=np.nan, _gp_a0=np.nan)   # 5 testable
    r = _engine_row(**thin)
    assert r["_pio_signals"].count("-") == 4 and np.isnan(r["piotroski_f_score"])


# ---------------------------------------------------------------------------
# percentiles reproduce from the peers they were ranked against
# ---------------------------------------------------------------------------

def _avg_rank_pct(values, mine):
    """The midpoint percentile (average rank - 0.5) / n for one value among a list - the engine's
    rule since 2026-10-09 (factor_engine._directed_pct)."""
    below = sum(1 for v in values if v < mine)
    equal = sum(1 for v in values if v == mine)
    return ((below + equal / 2.0) / len(values)) * 100.0


def test_percentiles_reproduce_from_the_published_peer_values(payload):
    """Sector rank (or universe rank where a sector has fewer than SECTOR_MIN_PEERS values),
    direction-flipped for lower-is-better metrics. The drilldown says exactly this; the
    check recomputes it from the raw values every stock publishes."""
    stocks = payload["stock_detail"]
    metrics = [m for m in payload["lineage"] if m in next(iter(stocks.values()))["pct"]]
    checked = bad = 0
    for m in metrics:
        universe = [(t, s["raw"][m], s["sector"]) for t, s in stocks.items() if s["raw"].get(m) is not None]
        uvals = [v for _, v, _ in universe]
        by_sector = {}
        for t, v, sec in universe:
            by_sector.setdefault(sec, []).append(v)
        flip = not METRIC_DIR.get(m, True)
        for t, v, sec in universe:
            peers = by_sector[sec] if len(by_sector[sec]) >= SECTOR_MIN_PEERS else uvals
            pct = _avg_rank_pct(peers, v)
            if flip:
                pct = 100.0 - pct
            pub = stocks[t]["pct"].get(m)
            checked += 1
            # values are published to 4dp, which can merge near-ties; allow a whisker
            if pub is None or abs(pct - pub) > 0.6:
                bad += 1
    assert checked > 10000
    assert bad / checked < 0.005, f"{bad} of {checked} percentiles do not reproduce from their peers"


def test_sector_stats_agree_with_the_raw_values(payload):
    import statistics
    stocks = payload["stock_detail"]
    stats = payload["sector_stats"]
    assert payload["sector_min_peers"] == SECTOR_MIN_PEERS
    for sector, per_metric in stats.items():
        for m, (n, q1, med, q3) in list(per_metric.items())[:8]:
            vals = [s["raw"][m] for s in stocks.values() if s["sector"] == sector and s["raw"].get(m) is not None]
            assert n == len(vals), (sector, m)
            assert math.isclose(med, statistics.median(vals), abs_tol=2e-4), (sector, m)
            assert q1 <= med <= q3


# ---------------------------------------------------------------------------
# the equation printed on every row (owner, 2026-10-07: "we don't see any numbers ...
# the numbers going into the scoring") - and the guarantee that it tracks the engine
# ---------------------------------------------------------------------------
# Each metric row in the workings prints a line like "$4.5B free cash flow ÷ $31.0B
# enterprise value = 14.4%", filled from metric_lineage.EQUATIONS with the stock's own
# published inputs. An *exact* template is real arithmetic: these tests evaluate it for
# every stock and compare it with the value the engine scored. **If a scoring formula in
# factor_engine changes and its template here is not updated in the same commit, this
# fails** - which is the point: the page must not describe a formula the engine no longer
# uses.

def test_every_weighted_metric_has_a_line_on_the_row(payload):
    missing = sorted(m for m in _weighted_metrics(payload)
                     if m not in ml.EQUATIONS and m not in ml.SOURCES)
    assert not missing, ("weighted metrics with no equation or source line in "
                         f"metric_lineage.EQUATIONS / SOURCES: {missing}")


def test_every_rebuildable_metric_has_an_equation_template():
    assert set(ml.RECOMPUTE) <= set(ml.EQUATIONS), sorted(set(ml.RECOMPUTE) - set(ml.EQUATIONS))


def test_template_slots_name_published_inputs():
    published = set(ml.INPUT_KEYS) | set(ml.ENGINE_KEYS)
    for m, (_, templates) in ml.EQUATIONS.items():
        assert templates, m
        for t in templates:
            slots = ml.template_slots(t)
            assert slots or not ml.EQUATIONS[m][0], (m, t)
            for key, label in slots:
                assert key in published, f"{m}: template names {key!r}, which the page never receives"
                assert label.strip(), (m, t)


def test_exact_templates_are_pure_arithmetic():
    """An exact template may contain only slots, numbers and operators - words would make
    it unevaluable, and so unchecked."""
    for m, (exact, templates) in ml.EQUATIONS.items():
        if not exact:
            continue
        for t in templates:
            ones = {k: 2.0 for k, _ in ml.template_slots(t)}
            ml.evaluate_template(t, ones)  # raises on leftover words


@pytest.mark.parametrize("metric", sorted(m for m, e in ml.EQUATIONS.items() if e[0]))
def test_the_equation_on_the_row_gives_the_value_that_was_scored(payload, metric):
    if _predates_terms(payload, metric):
        pytest.skip(f"{metric}: payload scored before the engine published its terms (2026-12-31)")
    ok = total = 0
    worst = []
    for t, s in payload["stock_detail"].items():
        pub = s["raw"].get(metric)
        if pub is None:
            continue
        tpl = ml.choose_template(metric, s.get("inp") or {})
        if tpl is None:
            continue
        total += 1
        # equation_value is the arithmetic *and* the scorer's clamp, which is what the row
        # prints: the figure the equation gives, then the bound it was held to. Reading the
        # unclamped arithmetic here is what discarded the 2026-11-06 data run, on a morning
        # when 11 of 496 analyst targets sat past the +100% cap.
        v = ml.equation_value(metric, s["inp"])
        if v is not None and abs(v - pub) <= _tol(v):
            ok += 1
        else:
            worst.append((t, pub, v, tpl))
    assert total > 0, f"{metric}: no stock shows this equation"
    assert ok / total >= 0.99, (f"{metric}: the equation printed on the row gives the scored value "
                               f"for only {ok}/{total} stocks - did the scoring formula change "
                               f"without metric_lineage.EQUATIONS? First: {worst[:3]}")


def _binding_clamps(inp: dict, raw: dict) -> dict:
    """The uncapped arithmetic for every clamp that binds, worked out here from the rule."""
    want = {}
    for m in ml.CLIPS:
        if raw.get(m) is None or not ml.EQUATIONS[m][0]:
            continue
        tpl = ml.choose_template(m, inp)
        if tpl is None:
            continue
        v = ml.evaluate_template(tpl, inp)
        if v is not None and ml.clip_value(m, v) != v:
            want[m] = v
    return want


def test_the_build_names_the_uncapped_figure_for_exactly_the_stocks_on_a_bound(payload):
    """The generator's own function, over every stock in the published payload.

    Read the generator rather than the committed file (CLAUDE.md rule 10): only a full run
    rewrites the payload, so a test that reads its ``xcap`` field says nothing about what the
    next run will publish - and passes on a hand-edit.

    Both directions: a stock on a bound must get the figure its row's arithmetic gives, and a
    stock inside the bounds must not get one (that would print "capped to" for a value the
    scorer never capped). The number of capped stocks is a handful a day and may legitimately
    be zero, so nothing here asserts a floor (CLAUDE.md row data->red).
    """
    import generate_dashboard as gd
    wrong = []
    binding = 0
    for t, s in payload["stock_detail"].items():
        inp, raw = s.get("inp") or {}, s["raw"]
        want = _binding_clamps(inp, raw)
        binding += len(want)
        got = gd._capped_equations(inp, raw)
        if set(got) != set(want) or any(got[m] != pytest.approx(want[m], abs=1e-5) for m in want):
            wrong.append((t, got, {m: round(v, 6) for m, v in want.items()}))
    assert not wrong, f"{len(wrong)} stocks: the build's capped figures are not the rule's: {wrong[:4]}"
    print(f"\n  clamps binding in the published payload: {binding}")


def test_a_regenerated_page_attaches_the_uncapped_figure_to_the_stock(payload):
    """The wiring, end to end: regenerate from the newest run and read the detail back.

    The arithmetic above can be right while nothing puts it in the payload, and the page
    then prints "= <capped value>" with no cap shown. This is the only check that the
    build attaches it, so it pays for one full regeneration.
    """
    run = run_context.latest_run_dir()
    if not run or not Path(run).exists():
        pytest.skip("MISSING DATA: no run under runs/ to regenerate from")
    sys.path.insert(0, str(ROOT / "scripts"))
    import rehearse_publish as rp
    try:
        files = rp.regenerate(Path(run))
    except SystemExit as exc:                      # the script's own "nothing to build from"
        pytest.skip(f"MISSING DATA: {exc}")
    body = files["dashboard_data.js"].decode("utf-8")
    fresh = json.loads(body[body.index("=") + 1:].rstrip().rstrip(";"))
    # the regenerated shards too (`inp` is in dashboard_detail.js since 2026-11-22)
    # (a published shard the generator no longer writes is in `files` as None - removed, 2026-12-24)
    fresh = _health.fold_shards(fresh, lambda name: files[name].decode("utf-8") if files.get(name) is not None else None)
    assert any(s.get("inp") for s in fresh["stock_detail"].values()), "the regenerated page carries no inputs"
    wrong = []
    for t, s in fresh["stock_detail"].items():
        want = _binding_clamps(s.get("inp") or {}, s["raw"])
        got = s.get("xcap") or {}
        if set(got) != set(want) or any(got[m] != pytest.approx(want[m], abs=1e-5) for m in want):
            wrong.append((t, got, {m: round(v, 6) for m, v in want.items()}))
    assert not wrong, (f"{len(wrong)} stocks in the regenerated payload carry the wrong capped "
                       f"figures: {wrong[:4]}")


def test_nearly_every_scored_value_gets_a_line(payload):
    predates = {m for m in TERMS_PUBLISHED_2026_12_31 if _predates_terms(payload, m)}
    shown = total = 0
    for s in payload["stock_detail"].values():
        for m in ml.EQUATIONS:
            if s["raw"].get(m) is None or m in predates:
                continue
            total += 1
            shown += ml.choose_template(m, s.get("inp") or {}) is not None
    assert shown / total > 0.99, f"only {shown}/{total} scored values have an equation line"


def test_the_payload_carries_the_templates(payload):
    lin = payload["lineage"]
    for m, (exact, templates) in ml.EQUATIONS.items():
        if m in lin and "x" not in lin[m] and _predates_terms(payload, m):
            continue    # built before the metric had an equation (2026-12-31)
        if m in lin:
            assert lin[m].get("x") == templates and lin[m].get("xe") == (1 if exact else 0), m
    for m, text in ml.SOURCES.items():
        if m in lin:
            assert lin[m].get("src") == text, m


def test_the_nightly_prompt_still_says_scoring_changes_carry_their_frontend():
    """The owner asked that sessions be told; a deleted instruction is how a rule decays."""
    prompt = (ROOT / "prompts" / "nightly.md").read_text(encoding="utf-8")
    assert "EQUATIONS" in prompt and "same commit" in prompt.lower()


# ---------------------------------------------------------------------------
# why a listed metric is not in the score (owner, 2026-10-07)
# ---------------------------------------------------------------------------

def _config():
    import yaml
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def test_a_specific_not_used_reason_is_only_given_for_a_metric_at_zero_weight():
    """'Removed from the score' must stay true: if a later session puts weight back on PEG or
    Sharpe, this fails until the reason is removed."""
    cfg = _config()
    for m in ml.NOT_USED_BECAUSE:
        for table in ("metric_weights", "bank_metric_weights"):
            for cat, weights in (cfg.get(table) or {}).items():
                if m in (weights or {}):
                    assert weights[m] == 0, f"{m} has weight {weights[m]} in {table}.{cat} but the page says it is not used"


def test_bank_only_metrics_really_are_bank_only():
    """The page calls a metric bank-only when the bank table weights it and the generic one
    does not - check config agrees for the metrics it says it about."""
    cfg = _config()
    gen, bank = cfg["metric_weights"], cfg["bank_metric_weights"]
    for cat, weights in bank.items():
        for m, w in (weights or {}).items():
            if w and w > 0 and (gen.get(cat) or {}).get(m, 0) == 0:
                assert m in {"pb_ratio", "roe", "roa", "equity_ratio"}, f"new bank-only metric {m}: check the BANK_ONLY wording still fits"


def test_not_used_reasons_carry_no_advice_language():
    import stock_summary
    texts = [ml.BANK_ONLY, ml.NOT_FOR_BANKS, ml.CANDIDATE, *ml.NOT_USED_BECAUSE.values()]
    for t in texts:
        assert stock_summary.advice_terms_in(t) == [], t


def test_the_payload_carries_the_reasons(payload):
    assert payload.get("not_used") == ml.published_not_used()


# ---------------------------------------------------------------------------
# the three surprise metrics rebuild from the four quarters published beside them
# (CLAUDE.md 0.10(d), 2026-10-09). The page lists the quarters and states each metric's
# arithmetic over them; this holds that statement to the scored values.
# ---------------------------------------------------------------------------

def _surprise_metrics(q):
    import statistics
    vs = [r[3] for r in q if r[3] is not None]
    med = statistics.median(vs) if len(vs) >= 2 else None
    # adjacent quarters only (2026-10-09)
    acc = q[-1][3] - q[-2][3] if len(q) >= 2 and q[-1][3] is not None and q[-2][3] is not None else None
    # position counted back from the newest (4, 3, 2, 1), share of the weight with data x 10
    pos = [(4 - (len(q) - 1 - i), r[3]) for i, r in enumerate(q) if r[3] is not None]
    beat = 10.0 * sum(w for w, v in pos if v > 0) / sum(w for w, _ in pos) if len(pos) >= 2 else None
    return {"analyst_surprise": med, "earnings_acceleration": acc, "consecutive_beat_streak": beat}


def test_the_published_quarters_rebuild_the_three_surprise_metrics(payload):
    with_q = [s for s in payload["stock_detail"].values() if s.get("eq4")]
    if not with_q:
        pytest.skip("payload predates the published quarters (eq4)")
    for m in ("analyst_surprise", "earnings_acceleration", "consecutive_beat_streak"):
        ok = total = 0
        bad = []
        for s in with_q:
            pub = s["raw"].get(m)
            if pub is None:
                continue
            total += 1
            v = _surprise_metrics(s["eq4"])[m]
            if v is not None and abs(v - pub) <= _tol(v):
                ok += 1
            else:
                bad.append((pub, v))
        assert total and ok / total >= 0.99, (m, ok, total, bad[:3])
