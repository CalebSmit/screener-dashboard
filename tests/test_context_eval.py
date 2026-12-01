"""The context signals' record (``context_eval.py``; plan/context-layer.md item 5).

Synthetic logs with a planted relationship: the harness must find it, count overlapping days
as one observation, and never let a scoring module import it.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import context_eval as ce  # noqa: E402


def _write_logs(tmp_path, dates, n=60, seed=0):
    """Logs where a stock's distance above its 200-day average predicts its next-month return.
    Returns the log directory and the panel of closes the logs were cut from."""
    panel = {}
    rng = np.random.default_rng(seed)
    tickers = [f"T{i:03d}" for i in range(n)]
    dist = rng.normal(0, 0.1, n)                     # fixed per stock
    px = np.full(n, 100.0)
    for d in dates:
        log = pd.DataFrame({
            "Ticker": tickers, "date": d,
            "_ctx_last_date": d, "_ctx_last_close": px, "_ctx_sma200": px / (1 + dist), "_ctx_sma50": px,
            "_ctx_ret_1m": rng.normal(0, 0.05, n), "_ctx_ret_5d": rng.normal(0, 0.02, n),
            "_ctx_ret_3m": rng.normal(0, 0.08, n), "_ctx_high_52w": px * 1.2, "_ctx_low_52w": px * 0.8,
            "_ctx_vol_ratio": rng.uniform(0.5, 2, n), "_ctx_opt_status": "stale-quotes",
            "_ctx_ins_buy_people": rng.integers(0, 3, n), "_ctx_ins_buy_value": rng.uniform(0, 1e6, n),
            "_ctx_rate_beta": rng.normal(0, 1, n),
        })
        log.to_parquet(tmp_path / f"{d}.parquet")
        panel[pd.Timestamp(d)] = px
        px = px * (1 + 0.5 * dist + rng.normal(0, 0.01, n))   # next period: dist pays off
    return tmp_path, pd.DataFrame(panel, index=tickers).T


def _evaluate(made, **kw):
    log_dir, panel = made
    return ce.evaluate(log_dir, write=False, panel=panel, **kw)


def _monthly(n):
    return [d.date().isoformat() for d in pd.date_range("2026-01-02", periods=n, freq="35D")]


def test_a_planted_signal_is_found(tmp_path):
    ev = _evaluate(_write_logs(tmp_path, _monthly(5)))
    s = ev["signals"]["distance_from_200d"]
    assert s["daily_observations"] == 4                 # the last log has no forward window
    assert s["effective_observations"] == 4
    assert s["mean_ic_independent"] > 0.8 and s["t_stat_independent"] > 3
    assert abs(ev["signals"]["return_5d"]["mean_ic_all_days"]) < 0.5


def test_overlapping_days_count_once(tmp_path):
    days = [d.date().isoformat() for d in pd.date_range("2026-01-02", periods=45, freq="D")]
    ev = _evaluate(_write_logs(tmp_path, days))
    s = ev["signals"]["distance_from_200d"]
    assert s["daily_observations"] >= 6               # days 1..15 each have a log 30-40 days on
    assert s["effective_observations"] == 1           # but they are one month of evidence
    assert "t_stat_independent" not in s              # too few for a t-statistic


def test_stale_option_readings_are_not_evaluated(tmp_path):
    ev = _evaluate(_write_logs(tmp_path, _monthly(4)))
    assert ev["signals"]["options_expected_move"]["daily_observations"] == 0


def test_no_record_yet_is_said_plainly(tmp_path):
    ev = _evaluate(_write_logs(tmp_path, ["2026-10-08", "2026-10-09"]))
    line = ce.summary_line(ev)
    assert "no signal has a record yet" in line and "2026-11-07" in line
    assert not any(v["meets_gate"] for v in ev["signals"].values())


# --- both ends of a return come from one download (2026-12-01) ------------------------------------
def _log(asof, close, tickers=("A", "B", "C")):
    return ce.signals_frame(pd.DataFrame({
        "Ticker": list(tickers), "_ctx_last_date": asof, "_ctx_last_close": close,
        **{c: 1.0 for c in ("_ctx_sma200", "_ctx_sma50", "_ctx_ret_1m", "_ctx_ret_5d", "_ctx_ret_3m",
                            "_ctx_high_52w", "_ctx_low_52w", "_ctx_vol_ratio")}}))


def _panel(rows):
    return pd.DataFrame(rows, index=["A", "B", "C"]).T.set_axis([pd.Timestamp(d) for d in rows])


def test_a_split_between_two_logs_is_not_a_loss():
    """The logs quote A at 800 and then, after an 8-for-1 split, 105: a 5% gain, not an 87% loss."""
    a = _log(["2026-11-02"] * 3, [800.0, 50.0, 20.0])
    b = _log(["2026-12-02"] * 3, [105.0, 55.0, 19.0])
    r = ce.forward_returns(a, b, _panel({"2026-11-02": [100.0, 50.0, 20.0], "2026-12-02": [105.0, 55.0, 19.0]}))
    assert r.to_dict() == pytest.approx({"A": 0.05, "B": 0.10, "C": -0.05})


def test_a_history_that_stopped_early_has_no_return():
    """C's later log carries an old close; the panel has none on the session, so C is not counted."""
    a = _log(["2026-11-02"] * 3, [100.0, 50.0, 20.0])
    b = _log(["2026-12-02", "2026-12-02", "2026-11-19"], [105.0, 55.0, 19.0])
    r = ce.forward_returns(a, b, _panel({"2026-11-02": [100.0, 50.0, 20.0], "2026-11-19": [101.0, 52.0, 19.0],
                                         "2026-12-02": [105.0, 55.0, np.nan]}))
    assert sorted(r.index) == ["A", "B"]


def test_every_stock_ends_on_the_later_logs_session():
    """2026-11-10: 69 closes in one log were dated the day before the rest. One end date for all."""
    a = _log(["2026-11-02"] * 3, [100.0, 50.0, 20.0])
    b = _log(["2026-12-02", "2026-12-02", "2026-12-01"], [105.0, 55.0, 10.0])
    r = ce.forward_returns(a, b, _panel({"2026-11-02": [100.0, 50.0, 20.0], "2026-12-01": [1.0, 1.0, 10.0],
                                         "2026-12-02": [105.0, 55.0, 22.0]}))
    assert r["C"] == pytest.approx(0.10)


def test_a_reading_dated_another_day_is_not_counted():
    a = _log(["2026-11-02", "2026-11-02", "2026-10-20"], [100.0, 50.0, 20.0])
    b = _log(["2026-12-02"] * 3, [105.0, 55.0, 22.0])
    r = ce.forward_returns(a, b, _panel({"2026-11-02": [100.0, 50.0, 20.0], "2026-12-02": [105.0, 55.0, 22.0]}))
    assert sorted(r.index) == ["A", "B"]


def test_the_logs_own_closes_do_not_reach_the_record(tmp_path):
    """Scramble every logged close: distances are stated separately, so no forward return may move."""
    made = _write_logs(tmp_path, _monthly(5))
    before = _evaluate(made)["signals"]["return_1m"]["mean_ic_all_days"]
    for i, f in enumerate(sorted(tmp_path.glob("*.parquet"))):
        d = pd.read_parquet(f)
        d["_ctx_last_close"] = np.random.default_rng(i).uniform(1, 900, len(d))
        d.to_parquet(f)
    assert before is not None and _evaluate(made)["signals"]["return_1m"]["mean_ic_all_days"] == before


def test_the_ic_is_the_rank_correlation_with_the_panels_return(tmp_path):
    log_dir, panel = _write_logs(tmp_path, _monthly(2))
    got = ce.daily_ics(ce.load_logs(log_dir), panel).set_index("signal")["ic"]
    first = pd.read_parquet(sorted(tmp_path.glob("*.parquet"))[0]).set_index("Ticker")
    ret = panel.iloc[1] / panel.iloc[0] - 1
    for signal, col in (("return_1m", "_ctx_ret_1m"), ("volume_ratio", "_ctx_vol_ratio")):
        assert got[signal] == pytest.approx(first[col].corr(ret, method="spearman"), abs=1e-12)


def test_a_panel_that_is_missing_or_behind_writes_nothing(tmp_path, monkeypatch):
    """A failed download must leave yesterday's record, not write one that has lost observations."""
    log_dir, panel = _write_logs(tmp_path, _monthly(4))
    import track_record
    cache, out = tmp_path / "px" / "prices.parquet", tmp_path / "out.json"
    cache.parent.mkdir()
    monkeypatch.setattr(track_record, "PRICE_CACHE", cache)
    monkeypatch.setattr(ce, "OUT_PATH", out)
    with pytest.raises(ce.PanelUnusable):
        ce.evaluate(log_dir)
    panel.iloc[:-1].to_parquet(cache)
    with pytest.raises(ce.PanelUnusable):
        ce.evaluate(log_dir)
    assert not out.exists()
    panel.to_parquet(cache)
    assert ce.evaluate(log_dir)["signals"]["distance_from_200d"]["daily_observations"] == 3 and out.exists()


def test_the_panel_is_rebuilt_before_the_record_reads_it():
    src = (ROOT / "run_screener.py").read_text(encoding="utf-8")
    assert 0 < src.index("track_record.build_from_disk(") < src.index("context_eval.evaluate(")


def test_nothing_that_scores_imports_it():
    for name in ("factor_engine.py", "calc_trace.py", "portfolio_constructor.py", "improvement_engine.py"):
        src = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(import|from)\s+context_eval\b", src, re.M), name
