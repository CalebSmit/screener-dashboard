"""Sharpe and Sortino rows show the engine's own division (2026-12-31).

CLAUDE.md 0.10 (closed 2026-11-27) left two history-based metrics without an equation on their
row: Sharpe and Sortino, weight 0 and shown for reference. The pattern to copy is
``max_drawdown_1y``'s: the figures the metric is computed from are recorded where it is computed
(``factor_engine`` steps 16b and 16c: ``_sr_ret``, ``_sr_rf``, ``_sr_vol``, ``_so_dd``), published
through ``metric_lineage.ENGINE_KEYS``, and divided on the row - never worked out a second time.

``tests/test_metric_lineage.py`` holds the published payload to the equation; it passes over a
payload scored before these terms existed (``TERMS_PUBLISHED_2026_12_31``). This module is the half
no payload can skip: it runs the engine itself, so if step 16b or 16c stops recording a term, or the
row's arithmetic stops being the engine's, the suite fails today, not at 02:00.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import factor_engine as fe  # noqa: E402
import generate_dashboard as gd  # noqa: E402
import metric_lineage as ml  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
RF = 0.0371      # deliberately not the 4.5% default, so a term read from the wrong place shows


def _scored(with_daily: bool = True, rf: float = RF) -> pd.DataFrame:
    recs = json.loads((FIX / "mock_ticker_data.json").read_text(encoding="utf-8"))
    mr = json.loads((FIX / "mock_market_returns.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(31)
    if with_daily:
        for k, r in enumerate(recs):
            # log returns, as the fetch stores them, one per market date
            r["_daily_returns"] = {d: float(x) for d, x in
                                   zip(mr["dates"], rng.normal(0.0004, 0.01 + 0.002 * k, len(mr["dates"])))}
    market = pd.Series(mr["returns"], index=pd.to_datetime(mr["dates"]))
    return fe.compute_metrics(recs, market, risk_free_rate=rf), recs


def _inputs(row: pd.Series, recs: list) -> dict:
    d = row.to_dict()
    by_ticker = {r["Ticker"]: r for r in recs}
    d.update({"_in_" + k: v for k, v in by_ticker[d["Ticker"]].items() if k in ml.INPUT_KEYS})
    return gd._stock_inputs(d)


def test_the_engine_records_the_terms_it_divided():
    df, _ = _scored()
    n = 0
    for _, row in df.iterrows():
        if pd.notna(row["sharpe_ratio"]):
            assert row["_sr_rf"] == RF, "the risk-free rate published must be the run's own"
            assert row["_sr_ret"] == pytest.approx(row["return_12m"])
            assert row["_sr_vol"] == pytest.approx(row["volatility"])
            assert (row["_sr_ret"] - row["_sr_rf"]) / row["_sr_vol"] == pytest.approx(row["sharpe_ratio"])
            n += 1
        if pd.notna(row["sortino_ratio"]):
            assert row["_so_dd"] > 0
            assert (row["_sr_ret"] - row["_sr_rf"]) / row["_so_dd"] == pytest.approx(row["sortino_ratio"])
            n += 1
    assert n >= 10, f"only {n} Sharpe/Sortino values on the fixture - the test exercises nothing"


def test_the_downside_deviation_is_the_documented_one():
    """The row's words: the daily returns below the daily risk-free rate, each less that rate,
    their sample standard deviation x sqrt(252)."""
    df, recs = _scored()
    row = df.dropna(subset=["sortino_ratio"]).iloc[0]
    rec = next(r for r in recs if r["Ticker"] == row["Ticker"])
    daily = np.array([rec["_daily_returns"][k] for k in sorted(rec["_daily_returns"])])
    drf = (1 + RF) ** (1 / 252) - 1
    short = daily[daily < drf] - drf
    assert row["_so_dd"] == pytest.approx(np.std(short, ddof=1) * math.sqrt(252))


@pytest.mark.parametrize("metric", ["sharpe_ratio", "sortino_ratio"])
def test_the_row_equation_gives_the_scored_value_for_every_stock(metric):
    """Published the generator's way (`_stock_inputs`), put through the template the page prints."""
    df, recs = _scored()
    checked = 0
    for _, row in df.iterrows():
        v = row[metric]
        if pd.isna(v):
            continue
        inp = _inputs(row, recs)
        assert ml.choose_template(metric, inp), f"{row['Ticker']}: no line for {metric}"
        assert ml.equation_value(metric, inp) == pytest.approx(v, rel=1e-9)
        assert ml.RECOMPUTE[metric](inp) == pytest.approx(v, rel=1e-9)
        checked += 1
    assert checked >= 5


def test_a_stock_without_a_value_publishes_no_terms_for_it():
    """No daily history: no Sortino, and so no downside deviation for the page to print."""
    df, _ = _scored(with_daily=False)
    assert df["sortino_ratio"].isna().all()
    assert "_so_dd" not in df.columns or df["_so_dd"].isna().all()


def test_the_terms_are_published_engine_figures_and_the_page_falls_back_to_words():
    for k in ("sr_ret", "sr_rf", "sr_vol", "so_dd"):
        assert k in ml.ENGINE_KEYS, k
    # A stock (or a payload) without the terms still gets the plain line, never an empty row.
    for m in ("sharpe_ratio", "sortino_ratio"):
        assert ml.SOURCES.get(m), m
        assert ml.choose_template(m, {}) is None
