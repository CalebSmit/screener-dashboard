"""The context layer: trend, options, insiders, rates, the market backdrop and the track record.

WHY THIS EXISTS - 2026-10-08 (owner; ``plan/context-layer.md``). The owner asked for technicals,
macro and options data beside the score, plus a track record and insider buying, with one rule
settled up front: **context only - shown beside the score, never in it, and recorded every run so
each signal builds its own out-of-sample record.**

These tests hold each calculation to an answer known by construction (no network), and hold the
layer to that rule: nothing here reaches a scored field, no copy reads as advice, and every number
the page states about how something is computed is true of the code.
"""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import context_signals as cs  # noqa: E402
import insider_activity as ia  # noqa: E402
import market_context as mc  # noqa: E402
import track_record as tr  # noqa: E402

PAYLOAD = ROOT / "dashboard_data.js"


# ---------------------------------------------------------------------------
# price context
# ---------------------------------------------------------------------------

def _closes(n=300, start=100.0, step=0.5, end="2026-10-07"):
    idx = pd.bdate_range(end=end, periods=n)
    return pd.Series(start + step * np.arange(n), index=idx)


def test_moving_averages_and_range_are_exact():
    c = _closes()
    out = cs.price_context(c, pd.Series(1000.0, index=c.index))
    assert out["_ctx_last_close"] == pytest.approx(c.iloc[-1])
    assert out["_ctx_sma50"] == pytest.approx(c.tail(50).mean())
    assert out["_ctx_sma200"] == pytest.approx(c.tail(200).mean())
    assert out["_ctx_sma200_prev"] == pytest.approx(c.iloc[-220:-20].mean())
    assert out["_ctx_high_52w"] == pytest.approx(c.tail(252).max())
    assert out["_ctx_low_52w"] == pytest.approx(c.tail(252).min())
    assert out["_ctx_vol_ratio"] == pytest.approx(1.0)


def test_recent_returns_use_calendar_lookbacks():
    c = _closes()
    out = cs.price_context(c)
    target = c.index[-1] - pd.Timedelta(days=30)
    prior = c.loc[c.index <= target].iloc[-1]
    assert out["_ctx_ret_1m"] == pytest.approx(c.iloc[-1] / prior - 1)


def test_weekly_series_samples_the_daily_averages():
    c = _closes()
    wk = json.loads(cs.price_context(c)["_ctx_weekly"])
    assert len(wk["d"]) == len(wk["c"]) == len(wk["s50"]) == len(wk["s200"]) <= cs.WEEKS
    # last weekly point is the last close and the last 50-day average
    # stored to 4 significant digits (payload size), so within half a unit in the 4th digit
    assert wk["c"][-1] == pytest.approx(c.iloc[-1], rel=5e-4)
    assert wk["s50"][-1] == pytest.approx(c.tail(50).mean(), rel=5e-4)


def test_short_history_omits_rather_than_estimates():
    out = cs.price_context(_closes(n=60))
    assert "_ctx_sma50" in out and "_ctx_sma200" not in out
    assert cs.price_context(_closes(n=10)) == {}


def test_trend_state_reads_both_averages():
    assert cs.trend_state({"_ctx_last_close": 110, "_ctx_sma50": 105, "_ctx_sma200": 100}) == "uptrend"
    assert cs.trend_state({"_ctx_last_close": 90, "_ctx_sma50": 95, "_ctx_sma200": 100}) == "downtrend"
    assert cs.trend_state({"_ctx_last_close": 105, "_ctx_sma50": 95, "_ctx_sma200": 100}) == "mixed"


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------

def test_expiry_spans_a_nearby_report():
    today = date(2026, 10, 8)
    exps = ["2026-10-16", "2026-10-23", "2026-11-06", "2026-11-20", "2026-12-18"]
    exp, spans = cs.choose_expiry(exps, today, date(2026, 11, 4))
    assert exp == "2026-11-06" and spans is True


def test_expiry_without_a_report_is_nearest_thirty_days():
    today = date(2026, 10, 8)
    exps = ["2026-10-09", "2026-10-23", "2026-11-06", "2026-11-20"]
    exp, spans = cs.choose_expiry(exps, today, None)
    assert exp == "2026-11-06" and spans is False      # 29 days out, nearest to 30
    assert cs.choose_expiry(["2026-10-09"], today, None) == (None, False)   # 1 day: too short


def test_expiry_rule_holds_at_its_stated_edges():
    """Claim ``context.expected_move``: 'the first expiry after a report due within 60
    days, else the expiry nearest 30 days'.

    The tests above put the report 27 days out and the nearest expiry at 29 against 15
    and 43, so a 45-day report window, or a 35- or 25-day target, passed them (mutation
    audit 2026-10-20, ``plan/claims-mutation-audit.md``). Here the report sits at exactly
    60 and 61 days, and the expiries at 22, 30 and 38 days, where any other target picks
    a different one."""
    today = date(2026, 10, 8)
    d = lambda n: (today + timedelta(days=n)).isoformat()
    exps = [d(22), d(30), d(38), d(64), d(71)]
    assert cs.choose_expiry(exps, today, today + timedelta(days=60)) == (d(64), True)
    assert cs.choose_expiry(exps, today, today + timedelta(days=61)) == (d(30), False)
    assert cs.choose_expiry(exps, today, None) == (d(30), False)


def _chain(spot=100.0, call_bid=3.0, call_ask=3.2, put_bid=2.8, put_ask=3.0, iv=0.30, skew_iv=0.38):
    strikes = [85, 90, 95, 100, 105, 110]
    calls = pd.DataFrame({"strike": strikes, "bid": [16, 11, 6.5, call_bid, 1.2, 0.5],
                          "ask": [16.4, 11.4, 6.9, call_ask, 1.4, 0.7],
                          "impliedVolatility": [0.33, 0.32, 0.31, iv, 0.29, 0.28],
                          "openInterest": [10, 50, 200, 500, 300, 100]})
    puts = pd.DataFrame({"strike": strikes, "bid": [0.4, 0.8, 1.5, put_bid, 6.0, 10.5],
                         "ask": [0.6, 1.0, 1.7, put_ask, 6.4, 10.9],
                         "impliedVolatility": [0.42, skew_iv, 0.34, iv, 0.29, 0.28],
                         "openInterest": [100, 400, 300, 600, 50, 10]})
    return calls, puts


def test_expected_move_is_the_atm_straddle_over_the_price():
    calls, puts = _chain()
    out = cs.options_context(calls, puts, 100.0, "2026-11-06", date(2026, 10, 8), True)
    assert out["_ctx_opt_status"] == "ok"
    assert out["_ctx_opt_move"] == pytest.approx((3.1 + 2.9) / 100.0)
    assert out["_ctx_opt_iv"] == pytest.approx(0.30)
    assert out["_ctx_opt_skew"] == pytest.approx(0.38 - 0.30)
    assert out["_ctx_opt_pc_oi"] == pytest.approx(1460 / 1160)
    assert out["_ctx_opt_days"] == 29 and out["_ctx_opt_spans_earnings"] is True


# --------------------------------------------------------------------------- XZZ put skew
#
# Xing, Zhang & Zhao (2010), JFQA 45(3) p. 644-645, read from the paper:
#   SKEW = IV(OTM put, moneyness in (0.80, 0.95), nearest 0.95)
#          - IV(ATM call, moneyness in [0.95, 1.05], nearest 1)
# with positive open interest and 10-60 days to expiry.
#
# The suite could not previously tell this apart from what the code actually computed (the put
# at 0.90 moneyness minus the *mean* of the ATM call and put), because ``_chain``'s ATM call and
# put carry the same IV, so mean(call, put) == call. These fixtures break that symmetry on
# purpose - that is the whole point of them.

def _asym_chain(spot=100.0, atm_call_iv=0.30, atm_put_iv=0.40, oi=None):
    """A chain whose ATM call and put IVs differ, so the benchmark leg is identifiable."""
    strikes = [78, 85, 90, 95, 100, 105, 108]
    #  moneyness: 0.78  0.85  0.90  0.95  1.00  1.05  1.08
    base_oi = [500] * 7 if oi is None else oi
    calls = pd.DataFrame({"strike": strikes,
                          "bid": [22, 16, 11, 6.5, 3.0, 1.2, 0.6],
                          "ask": [22.4, 16.4, 11.4, 6.9, 3.2, 1.4, 0.8],
                          "impliedVolatility": [0.60, 0.33, 0.32, 0.31, atm_call_iv, 0.29, 0.28],
                          "openInterest": base_oi})
    puts = pd.DataFrame({"strike": strikes,
                         "bid": [0.2, 0.4, 0.8, 1.5, 2.8, 6.0, 9.0],
                         "ask": [0.4, 0.6, 1.0, 1.7, 3.0, 6.4, 9.4],
                         "impliedVolatility": [0.99, 0.42, 0.38, 0.36, atm_put_iv, 0.29, 0.28],
                         "openInterest": base_oi})
    return calls, puts


def _skew(calls, puts, spot=100.0, days=29):
    return cs._xzz_skew(calls, puts, spot, days)


def test_skew_subtracts_the_atm_call_not_the_mean_of_call_and_put():
    """The defect this replaces: ours subtracted the mean, so it was XZZ's skew plus half of
    Cremers & Weinbaum's put-call IV spread - neither published quantity."""
    calls, puts = _asym_chain(atm_call_iv=0.30, atm_put_iv=0.40)
    out = _skew(calls, puts)
    # OTM put nearest 0.95 within (0.80, 0.95) is the 90 strike (0.95 itself is excluded).
    assert out["_ctx_opt_skew"] == pytest.approx(0.38 - 0.30)
    assert out["_ctx_opt_skew_call_iv"] == pytest.approx(0.30)
    assert out["_ctx_opt_skew_put_iv"] == pytest.approx(0.38)
    assert out["_ctx_opt_skew_strike"] == 90 and out["_ctx_opt_skew_call_strike"] == 100
    # The old construction would have given 0.38 - mean(0.30, 0.40) = 0.03.
    assert out["_ctx_opt_skew"] != pytest.approx(0.38 - 0.35)


def test_skew_takes_the_otm_put_nearest_095_and_excludes_095_itself():
    calls, puts = _asym_chain()
    out = _skew(calls, puts)
    assert out["_ctx_opt_skew_strike"] == 90, "0.95 is not OTM by the paper's definition"
    # Drop the 90 strike and the next-nearest inside the band must be taken, not the 0.95 one.
    puts2 = puts[puts["strike"] != 90]
    assert _skew(calls, puts2)["_ctx_opt_skew_strike"] == 85


def test_skew_ignores_puts_outside_the_moneyness_band():
    """0.78 is below the paper's 0.80 floor, so a deep put cannot become the OTM leg."""
    calls, puts = _asym_chain()
    puts = puts[puts["strike"].isin([78, 100])]        # only an out-of-band put and the ATM one
    assert _skew(calls, puts) == {}


def test_skew_ignores_calls_outside_the_atm_band():
    calls, puts = _asym_chain()
    calls = calls[calls["strike"].isin([78, 108])]     # 0.78 and 1.08, both out of [0.95, 1.05]
    assert _skew(calls, puts) == {}


def test_skew_call_band_is_095_to_105_inclusive_and_nearest_one():
    """Claims-mutation audit, 2026-10-26 (rows 74-75). The test above probes the call band at
    0.78 and 1.08, far from both edges, so ``XZZ_CALL_LO = 0.90`` and ``XZZ_CALL_TARGET = 1.02``
    passed every registered check - only a literal comparison of the constants, which the
    register did not name, saw them. The paper's call leg is moneyness in [0.95, 1.05], nearest
    1: probed here at each edge, a strike either side of it, and a pair where the nearest-to-1
    and the nearest-to-1.02 strikes differ."""
    calls, puts = _asym_chain()

    def call_strike(strikes):
        out = _skew(calls[calls["strike"].isin(strikes)], puts)
        return out.get("_ctx_opt_skew_call_strike")

    # extra strikes carry the ATM row's quote, so only their moneyness differs
    calls = pd.concat([calls, calls.iloc[[4, 4, 4, 4]].assign(strike=[94, 99, 102, 106])]
                      ).sort_values("strike").reset_index(drop=True)
    assert call_strike([94]) is None, "0.94 is below the paper's 0.95"
    assert call_strike([95]) == 95, "0.95 is inside the inclusive band"
    assert call_strike([105]) == 105, "1.05 is inside the inclusive band"
    assert call_strike([106]) is None, "1.06 is above the paper's 1.05"
    assert call_strike([99, 102]) == 99, "0.99 is nearer 1 than 1.02 is"


def test_skew_needs_both_legs_or_reports_nothing():
    calls, puts = _asym_chain()
    assert _skew(calls.iloc[0:0], puts) == {}
    assert _skew(calls, puts.iloc[0:0]) == {}
    assert _skew(calls, puts, spot=0) == {}


def test_skew_skips_contracts_the_source_reports_as_having_no_open_interest():
    """The paper requires positive open interest."""
    calls, puts = _asym_chain(oi=[500, 500, 0, 500, 500, 500, 500])   # the 90 put/call are dead
    out = _skew(calls, puts)
    assert out["_ctx_opt_skew_strike"] == 85, "a zero-open-interest contract is not eligible"


def test_skew_keeps_a_contract_whose_open_interest_the_source_omits():
    """Missing is not zero: treating it as zero would shrink coverage on a display-only
    number for a fact the field does not actually report."""
    calls, puts = _asym_chain()
    puts.loc[puts["strike"] == 90, "openInterest"] = np.nan
    assert _skew(calls, puts)["_ctx_opt_skew_strike"] == 90
    puts2 = puts.drop(columns=["openInterest"])
    assert _skew(calls, puts2)["_ctx_opt_skew_strike"] == 90


def test_skew_records_whether_the_expiry_is_inside_the_papers_window():
    """The expiry is chosen for the expected move, so it is not always 10-60 days out, and the
    page must not quote the paper's effect size as though it applied."""
    calls, puts = _asym_chain()
    assert _skew(calls, puts, days=29)["_ctx_opt_skew_in_window"] is True
    assert _skew(calls, puts, days=10)["_ctx_opt_skew_in_window"] is True
    assert _skew(calls, puts, days=60)["_ctx_opt_skew_in_window"] is True
    assert _skew(calls, puts, days=9)["_ctx_opt_skew_in_window"] is False
    assert _skew(calls, puts, days=69)["_ctx_opt_skew_in_window"] is False
    assert _skew(calls, puts, days=None)["_ctx_opt_skew_in_window"] is False


def test_skew_drops_implausible_implied_volatilities():
    calls, puts = _asym_chain()
    puts.loc[puts["strike"] == 90, "impliedVolatility"] = 9.0      # above IV_MAX
    assert _skew(calls, puts)["_ctx_opt_skew_strike"] == 85
    calls.loc[calls["strike"] == 100, "impliedVolatility"] = np.nan
    assert _skew(calls, puts)["_ctx_opt_skew_call_strike"] in (95, 105)


def test_skew_picks_the_nearest_eligible_strike_after_filtering():
    """``_xzz_leg`` filters, then takes the nearest moneyness by position. Filtering leaves a
    non-contiguous index, which is where a positional pick silently goes wrong - so this uses
    asymmetric distances on a real strike grid rather than a tie.

    Measured on the live MMM chain 2026-10-14 (spot $164.46): the grid holds 160 and 170 and no
    165, so the at-the-money call is 160 at 0.973 (distance 0.027), not 170 at 1.034 (0.034).
    """
    strikes = [120, 130, 140, 150, 160, 170, 180]
    spot = 164.46
    #  moneyness:  0.730 0.790 0.851 0.912 0.973 1.034 1.095
    calls = pd.DataFrame({"strike": strikes,
                          "impliedVolatility": [0.9, 0.8, 0.7, 0.6, 0.485, 0.468, 0.45],
                          "openInterest": [5, 5, 5, 5, 61, 34, 5]})
    puts = pd.DataFrame({"strike": strikes,
                         "impliedVolatility": [0.95, 0.85, 0.75, 0.65, 0.55, 0.5, 0.48],
                         "openInterest": [5, 5, 5, 5, 5, 5, 5]})
    out = _skew(calls, puts, spot=spot)
    assert out["_ctx_opt_skew_call_strike"] == 160, "0.973 is nearer to 1 than 1.034 is"
    # Eligible puts are 140 (0.851) and 150 (0.912); 160 is 0.973, above the 0.95 ceiling.
    assert out["_ctx_opt_skew_strike"] == 150
    assert out["_ctx_opt_skew"] == pytest.approx(0.65 - 0.485)


def test_skew_does_not_depend_on_the_atm_straddle_being_priceable():
    """It uses the ATM *call* IV, so a put quote too wide to price a straddle from does not
    remove the skew - the two readings fail independently."""
    calls, puts = _asym_chain()
    out = cs.options_context(calls, puts, 100.0, "2026-11-06", date(2026, 10, 8), False)
    assert out["_ctx_opt_skew"] == pytest.approx(0.38 - 0.30)
    wide_calls = calls.copy()
    wide_calls.loc[wide_calls["strike"] == 100, ["bid", "ask"]] = [1.0, 6.0]
    out2 = cs.options_context(wide_calls, puts, 100.0, "2026-11-06", date(2026, 10, 8), False)
    assert "_ctx_opt_move" not in out2
    assert out2["_ctx_opt_skew"] == pytest.approx(0.38 - 0.30)


def test_stale_or_wide_quotes_give_no_move():
    calls, puts = _chain(call_bid=0.0, call_ask=0.0)
    out = cs.options_context(calls, puts, 100.0, "2026-11-06", date(2026, 10, 8), False)
    assert "_ctx_opt_move" not in out and out["_ctx_opt_status"] in ("partial", "stale-quotes")
    calls, puts = _chain(call_bid=1.0, call_ask=6.0)        # spread far wider than the mid
    out = cs.options_context(calls, puts, 100.0, "2026-11-06", date(2026, 10, 8), False)
    assert "_ctx_opt_move" not in out


def test_implausible_iv_is_dropped():
    calls, puts = _chain(iv=9.0)
    out = cs.options_context(calls, puts, 100.0, "2026-11-06", date(2026, 10, 8), False)
    assert "_ctx_opt_iv" not in out


def test_only_the_next_report_field_picks_an_expiry():
    # `earningsTimestamp` is the LAST report for some tickers - it must never be read.
    assert cs.earnings_date_from_info({"earningsTimestamp": 1_800_000_000}) is None
    assert cs.earnings_date_from_info({"earningsTimestampStart": 1_800_000_000}) is not None


# ---------------------------------------------------------------------------
# rate sensitivity
# ---------------------------------------------------------------------------

def test_rate_beta_recovers_a_known_slope():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2025-09-01", periods=260)
    dy = pd.Series(rng.normal(0, 0.06, len(idx)), index=idx)
    r = -0.05 * dy + rng.normal(0, 0.001, len(idx))
    out = cs.rate_sensitivity({d.strftime("%Y-%m-%d"): v for d, v in r.items()}, dy)
    assert out["beta"] == pytest.approx(-0.05, abs=0.005)
    assert 0.5 < out["r2"] <= 1 and out["n"] == 260


def test_rate_beta_needs_enough_common_days():
    idx = pd.bdate_range("2026-01-01", periods=50)
    assert cs.rate_sensitivity({d.strftime("%Y-%m-%d"): 0.01 for d in idx}, pd.Series(0.01, index=idx)) == {}


# ---------------------------------------------------------------------------
# market backdrop
# ---------------------------------------------------------------------------

def test_read_series_and_summarise():
    idx = pd.date_range("2016-01-01", "2026-10-01", freq="B")
    s = pd.Series(np.linspace(1, 5, len(idx)), index=idx)
    text = "observation_date,DGS10\n" + "\n".join(f"{d.date()},{v:.4f}" for d, v in s.items())
    back = mc.read_series_csv(text)
    out = mc.summarise("DGS10", back)
    assert out["last"] == pytest.approx(5.0, abs=1e-3)
    assert out["pct_10y"] > 99           # the latest of a rising series is at the top of its range
    assert out["chg_1y"] > 0 and len(out["spark"]) == len(out["spark_d"])


def test_cpi_is_shown_year_over_year():
    idx = pd.date_range("2015-01-01", periods=140, freq="MS")
    cpi = pd.Series(100 * 1.03 ** (np.arange(140) / 12), index=idx)
    out = mc.summarise("CPIAUCSL", cpi)
    assert out["last"] == pytest.approx(3.0, abs=0.01)


def test_sahm_indicator_definition():
    u = pd.Series([4.0] * 13 + [4.0, 4.6, 5.2], index=pd.date_range("2024-01-01", periods=16, freq="MS"))
    expected = np.mean([4.0, 4.6, 5.2]) - 4.0
    assert mc.sahm_indicator(u) == pytest.approx(round(expected, 2))


def test_the_sahm_low_is_the_prior_twelve_months_and_not_this_one():
    """Claim ``context.sahm``: "its low over the prior 12 months". Row 103 of
    plan/claims-mutation-audit.md - dropping the ``shift(1)`` that makes the window *prior* passed
    the whole suite, because the fixture above is a rising series, where the oldest month is the
    low either way. On a falling series it is the difference between a negative reading and a flat
    zero: unemployment 5.0 down by 0.1 a month leaves the last 3-month average at 3.4 against a
    prior-12 low of 3.5, so the indicator reads -0.1; counting this month's own average as the low
    reads 0.00, and the indicator could then never print a negative number at all."""
    u = pd.Series([5.0 - 0.1 * i for i in range(18)],
                  index=pd.date_range("2024-01-01", periods=18, freq="MS"))
    assert mc.sahm_indicator(u) == pytest.approx(-0.1)


def test_the_sahm_trigger_is_half_a_point_and_half_a_point_triggers_it():
    """Claim ``context.sahm``: the plain-words line says "triggering at 0.50 percentage points".
    Row 102: nothing probed the bar itself - ``>=`` turned into ``>`` passed every registered check
    and the whole suite, because the only reading ever passed to ``readings`` is 0.6."""
    summ = {"T10Y3M": {"last": 0.4}, "VIXCLS": {"last": 15.0, "median_10y": 17.0},
            "BAA10Y": {"last": 1.8, "pct_10y": 40}, "CPIAUCSL": {"last": 2.1, "date": "2026-08-01"},
            "UNRATE": {"last": 4.4}}
    jobs = lambda v: {r["k"]: r for r in mc.readings(summ, v)}["jobs"]            # noqa: E731
    assert jobs(0.50)["state"] == "triggered"             # at the bar, not past it
    assert jobs(0.49)["state"] == "not triggered"
    assert jobs(0.51)["state"] == "triggered"
    assert "+0.50pp" in jobs(0.50)["text"]                # and the bar the sentence names is that one
    assert "reads +0.50pp" in jobs(0.50)["text"]


def test_readings_name_their_rule():
    summ = {"T10Y3M": {"last": -0.4}, "VIXCLS": {"last": 30.0, "median_10y": 17.0},
            "BAA10Y": {"last": 2.5, "pct_10y": 80}, "CPIAUCSL": {"last": 3.1, "date": "2026-08-01"},
            "UNRATE": {"last": 4.4}}
    rs = {r["k"]: r for r in mc.readings(summ, 0.6)}
    assert rs["curve"]["state"] == "inverted" and "Estrella" in rs["curve"]["text"]
    assert rs["vol"]["state"] == "elevated"
    assert rs["credit"]["state"] == "wide"
    assert rs["jobs"]["state"] == "triggered" and "Sahm" in rs["jobs"]["text"]


# ---------------------------------------------------------------------------
# insiders
# ---------------------------------------------------------------------------

def _yahoo_rows(today):
    d = lambda k: pd.Timestamp(today - timedelta(days=k))  # noqa: E731
    return pd.DataFrame([
        {"Shares": 1000, "Value": 50000.0, "Text": "Purchase at price 50.00 per share.", "Insider": "ALPHA ANN", "Position": "Chief Executive Officer", "Start Date": d(5)},
        {"Shares": 500, "Value": 25000.0, "Text": "Purchase at price 50.00 per share.", "Insider": "BETA BOB", "Position": "Director", "Start Date": d(20)},
        {"Shares": 400, "Value": 20000.0, "Text": "Purchase at price 50.00 per share.", "Insider": "GAMMA GIL", "Position": "Director", "Start Date": d(40)},
        {"Shares": 900, "Value": 90000.0, "Text": "Sale at price 100.00 per share.", "Insider": "DELTA DEE", "Position": "Officer", "Start Date": d(10)},
        {"Shares": 3000, "Value": 150000.0, "Text": "Stock Award(Grant) at price 50.00 per share.", "Insider": "ALPHA ANN", "Position": "Chief Executive Officer", "Start Date": d(3)},
        {"Shares": 200, "Value": float("nan"), "Text": "", "Insider": "EPS EVE", "Position": "Officer", "Start Date": d(2)},
        {"Shares": 999, "Value": 99900.0, "Text": "Purchase at price 100.00 per share.", "Insider": "OLD OLLY", "Position": "Director", "Start Date": d(150)},
    ])


def test_grants_and_exercises_are_not_purchases():
    today = date(2026, 10, 8)
    rows = ia.rows_from_yahoo(_yahoo_rows(today), today)
    codes = sorted(r["code"] for r in rows)
    assert codes == ["P", "P", "P", "P", "S"]          # the award and the blank row are gone


def test_ninety_day_summary_and_cluster():
    today = date(2026, 10, 8)
    s = ia.summarise_rows(ia.rows_from_yahoo(_yahoo_rows(today), today), today)
    assert s["buy_n"] == 3 and s["buy_people"] == 3 and s["buy_value"] == 95000.0   # OLLY is 150 days old
    assert s["cluster"] is True and s["officer_buy"] is True
    assert s["sell_n"] == 1 and s["sell_value"] == 90000.0
    assert s["recent"][0]["date"] >= s["recent"][-1]["date"]


def test_the_window_is_the_last_ninety_days_and_no_more():
    """Claim ``context.insider_trades``: 'over the last 90 days'.

    The test above has trades a few weeks old and one 150 days old, so widening the
    window to 120 days passed it (mutation audit 2026-10-20,
    ``plan/claims-mutation-audit.md``). The page's caller relies on the default
    (``generate_dashboard`` passes no ``window_days``), so the default is the claim:
    a purchase 90 days back is in, one 91 days back is out."""
    today = date(2026, 10, 8)
    row = lambda n, name: {"date": (today - timedelta(days=n)).isoformat(), "code": "P",
                           "name": name, "role": "Director", "value": 1000.0 * n}
    s = ia.summarise_rows([row(1, "A"), row(90, "B"), row(91, "C"), row(100, "D")], today)
    assert s["window"] == 90
    assert s["buy_n"] == 2 and s["buy_value"] == 91000.0


def _sec_entry(today):
    d = lambda n: (today - timedelta(days=n)).isoformat()
    return {"cik": 123, "checked": today.isoformat(), "filings": {
        "0001-26-000001": {"filed": d(5), "plan": True, "issuer": 123, "owners": [{"name": "COOK TIMOTHY D", "role": "CEO"}],
                           "trades": [{"date": d(6), "code": "M", "shares": 10, "value": None},
                                      {"date": d(6), "code": "F", "shares": 4, "value": 40.0},
                                      {"date": d(6), "code": "S", "shares": 6, "value": 600.0}]},
        "0001-26-000002": {"filed": d(10), "plan": False, "issuer": 123, "owners": [{"name": "Doe Jane", "role": "Director"}],
                           "trades": [{"date": d(11), "code": "P", "shares": 100, "value": 10000.0},
                                      {"date": d(11), "code": "S", "shares": 2, "value": 200.0}]},
        "0001-26-000003": {"filed": d(10), "plan": False, "issuer": 123, "owners": [{"name": "Roe Rick", "role": "Director"}],
                           "trades": [{"date": d(11), "code": "A", "shares": 50, "value": 0.0}]},
        "0001-25-000004": {"filed": d(200), "plan": False, "issuer": 123, "owners": [{"name": "Old Ann", "role": "CFO"}],
                           "trades": [{"date": d(201), "code": "P", "shares": 1, "value": 1.0}]},
        "0001-26-000005": {"filed": d(3), "error": "ParseError"},
    }}


def test_sec_rows_keep_open_market_trades_with_plan_flag_and_filing_link():
    today = date(2026, 10, 8)
    rows = ia.rows_from_sec(_sec_entry(today), today)
    assert sorted(r["code"] for r in rows) == ["P", "S", "S"]       # M, F, A, the 200-day-old buy and the bad filing are gone
    ceo = next(r for r in rows if r["role"] == "CEO")
    assert ceo["plan"] is True and ceo["name"] == "Cook Timothy D"   # surname-first order kept, capitals not
    assert ceo["url"] == "https://www.sec.gov/Archives/edgar/data/123/000126000001/0001-26-000001-index.htm"
    assert next(r for r in rows if r["code"] == "P")["plan"] is False


def test_ten_percent_holders_are_shown_apart():
    """A fund that owns 10%+ is listed but kept out of the officer-and-director counts; a
    director who also owns 10%+ is still an insider."""
    today = date(2026, 10, 8)
    d = (today - timedelta(days=5)).isoformat()
    rows = [{"date": d, "code": "P", "name": "Cascade Investment, L.L.C.", "role": "10% owner", "value": 1e9},
            {"date": d, "code": "P", "name": "Big Holder", "role": "Beneficial Owner of more than 10% of a Class of Security", "value": 5.0},
            {"date": d, "code": "P", "name": "Doe Jane", "role": "Director and Beneficial Owner of more than 10% of a Class of Security", "value": 100.0},
            {"date": d, "code": "S", "name": "Fund", "role": "10% owner", "value": 7.0}]
    s = ia.summarise_rows(rows, today)
    assert s["buy_n"] == 1 and s["buy_value"] == 100.0 and s["buy_people"] == 1
    assert s["holder_buy_n"] == 2 and s["holder_buy_value"] == 1e9 + 5.0
    assert s["sell_n"] == 0 and s["holder_sell_value"] == 7.0
    assert len(s["recent"]) == 4                        # still listed


def test_a_company_buying_another_company_is_not_its_own_insider():
    """Berkshire's list of filings holds its Form 4s for Lennar; only filings whose issuer is the
    company itself count as its insiders' trades."""
    today = date(2026, 10, 8)
    e = _sec_entry(today)
    e["cik"] = 1067983
    for f in e["filings"].values():
        f["issuer"] = 1067983
    e["filings"]["0001-26-000001"]["issuer"] = 920760          # a filing about another issuer
    rows = ia.rows_from_sec(e, today)
    assert all(r["role"] != "CEO" for r in rows)
    del e["filings"]["0001-26-000002"]["issuer"]               # parsed before the check existed
    assert ia.sec_rows_for({"X": e}, "X", today) is None        # -> Yahoo until re-read


def test_one_filing_one_day_one_direction_is_one_trade():
    """Four price tiers of one sale in one Form 4 are one row, with the values summed."""
    today = date(2026, 10, 8)
    d = (today - timedelta(days=6)).isoformat()
    e = {"cik": 320193, "checked": today.isoformat(), "filings": {"0001-26-000009": {
        "filed": d, "plan": True, "issuer": 320193, "owners": [{"name": "COOK TIMOTHY D", "role": "Executive Chair"}],
        "trades": [{"date": d, "code": "S", "shares": s, "value": v} for s, v in
                   ((10, 1000.0), (20, 2010.0), (5, 505.5))] + [{"date": d, "code": "M", "shares": 35, "value": None}]}}}
    rows = ia.rows_from_sec(e, today)
    assert len(rows) == 1 and rows[0]["shares"] == 35 and rows[0]["value"] == 3515.5
    assert ia.summarise_rows(rows, today)["sell_n"] == 1


def test_planned_sales_are_summarised_and_unknown_stays_unknown():
    today = date(2026, 10, 8)
    s = ia.summarise_rows(ia.rows_from_sec(_sec_entry(today), today), today)
    assert s["sell_n"] == 2 and s["sell_value"] == 800.0
    assert s["sell_planned_n"] == 1 and s["sell_planned_value"] == 600.0
    y = ia.summarise_rows(ia.rows_from_yahoo(_yahoo_rows(today), today), today)
    assert y["sell_planned_n"] is None and y["sell_planned_value"] is None   # Yahoo has no plan flag: not "0%"


def test_a_stale_sec_record_yields_to_yahoo():
    today = date(2026, 10, 8)
    e = _sec_entry(today)
    assert ia.sec_rows_for({"X": e}, "X", today) is not None
    e["checked"] = (today - timedelta(days=ia.SEC_FRESH_DAYS + 1)).isoformat()
    assert ia.sec_rows_for({"X": e}, "X", today) is None
    assert ia.sec_rows_for({}, "X", today) is None


def test_sec_identity_needs_an_email_and_never_lives_in_the_repo(monkeypatch, tmp_path):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(ia, "USER_AGENT_FILE", tmp_path / "missing.txt")
    assert ia.user_agent() is None                               # no identity -> Yahoo, never a refused request
    (tmp_path / "ua.txt").write_text("someone research")
    monkeypatch.setattr(ia, "USER_AGENT_FILE", tmp_path / "ua.txt")
    assert ia.user_agent() is None                               # no email in it -> still None
    monkeypatch.setenv("SEC_USER_AGENT", "Name research name@example.org")
    assert ia.user_agent() == "Name research name@example.org"
    assert "@" not in ia.USER_AGENT
    # The nightly data path reads the owner's contact address from outside the repo, never from
    # its own source. (Two older files - a 2026-10-05 measurement script and the owner's setup
    # script - already carry it in history; this guards the code that runs every night.)
    real = ROOT / "data" / "sec" / "user_agent.txt"
    if real.exists():
        secret = real.read_text(encoding="utf-8").strip().split()[-1]
        path = ["insider_activity.py", "context_fetch.py", "context_signals.py", "run_screener.py",
                "generate_dashboard.py", "config.yaml", "scripts/data-run.ps1"]
        assert [f for f in path if secret in (ROOT / f).read_text(encoding="utf-8", errors="ignore")] == []


def test_form4_xml_parsing():
    xml = """<?xml version="1.0"?><ownershipDocument><aff10b5One>1</aff10b5One>
      <reportingOwner><reportingOwnerId><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId>
      <reportingOwnerRelationship><isOfficer>1</isOfficer><officerTitle>CFO</officerTitle></reportingOwnerRelationship></reportingOwner>
      <nonDerivativeTable><nonDerivativeTransaction><transactionDate><value>2026-09-30</value></transactionDate>
      <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>100</value></transactionShares><transactionPricePerShare><value>12.5</value></transactionPricePerShare>
      <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode></transactionAmounts></nonDerivativeTransaction></nonDerivativeTable></ownershipDocument>"""
    f = ia.parse_form4(xml)
    assert f["plan"] is True and f["owners"][0] == {"name": "Doe Jane", "role": "CFO"}
    assert f["trades"][0] == {"date": "2026-09-30", "code": "S", "shares": 100.0, "price": 12.5, "ad": "D", "value": 1250.0}


# ---------------------------------------------------------------------------
# track record
# ---------------------------------------------------------------------------

class _Snap:
    def __init__(self, d, ranks):
        self.date, self.ranks = d, ranks


def _prices():
    idx = pd.bdate_range("2026-01-02", "2026-03-31")
    n = len(idx)
    data = {f"T{i}": 100 * (1 + 0.001 * i) ** np.arange(n) for i in range(10)}
    data["RSP"] = 100 * 1.0005 ** np.arange(n)
    data["SPY"] = 100 * 1.0007 ** np.arange(n)
    return pd.DataFrame(data, index=idx)


def test_rebalances_on_the_first_run_of_each_month():
    assert tr.rebalance_dates(["2026-01-05", "2026-01-20", "2026-02-02", "2026-02-15", "2026-04-01"]) == \
        ["2026-01-05", "2026-02-02", "2026-04-01"]


def test_basket_return_matches_hand_arithmetic(monkeypatch):
    monkeypatch.setattr(tr, "TOP_N", 2)
    prices = _prices()
    ranks = {f"T{i}": 10 - i for i in range(10)}      # T9 ranks 1st, T8 2nd
    out = tr.build([_Snap("2026-01-05", ranks)], prices, date(2026, 3, 31), changelog=[])
    entry = prices.loc[prices.index >= "2026-01-05"].iloc[0]
    last = prices.iloc[-1]
    expected = 0.5 * (last["T9"] / entry["T9"]) + 0.5 * (last["T8"] / entry["T8"]) - 1
    assert out["total"]["top"] == pytest.approx(expected, abs=1e-5)
    assert out["total"]["RSP"] == pytest.approx(last["RSP"] / entry["RSP"] - 1, abs=1e-5)
    assert out["spread"] > 0                               # the top fifth rose faster by construction


def test_entry_is_never_before_the_run():
    prices = _prices()
    out = tr.build([_Snap("2026-01-10", {f"T{i}": i + 1 for i in range(10)})], prices, date(2026, 3, 31), changelog=[])
    assert out["periods"][0]["entry"] >= "2026-01-10"      # a Saturday run enters on Monday's close


def test_a_name_whose_prices_stop_is_held_as_cash():
    prices = _prices()
    prices.loc[prices.index > "2026-02-01", "T9"] = np.nan
    v, info = tr.run_basket(prices, ["T9", "T8"], pd.Timestamp("2026-01-05"), None, 100.0)
    assert "T9" in info["stale"] and v.notna().all()


def test_no_current_holdings_list_is_published():
    """The Model Portfolio panel was removed (2026-08-26) because a buy list reads as advice."""
    prices = _prices()
    out = tr.build([_Snap("2026-01-05", {f"T{i}": i + 1 for i in range(10)})], prices, date(2026, 3, 31), changelog=[])
    assert "holdings" not in json.dumps(out)
    for p in out["periods"]:       # periods carry returns, never the list of names held
        assert all(not isinstance(v, list) or k == "stale" for k, v in p.items()), p


# ---------------------------------------------------------------------------
# the record of every signal
# ---------------------------------------------------------------------------

def test_context_log_writes_one_file_per_date(tmp_path, monkeypatch):
    raw = pd.DataFrame({"Ticker": ["A", "B"], "_ctx_ret_1m": [0.1, -0.2], "_ctx_weekly": ["{}", "{}"],
                        "_ctx_insider": [json.dumps([]), json.dumps([])], "marketCap": [1, 2]})
    run = tmp_path / "run"
    run.mkdir()
    raw.to_parquet(run / "00_raw_fetch.parquet")
    monkeypatch.setattr(cs, "CONTEXT_LOG_DIR", tmp_path / "log")
    assert cs.write_context_log(run, "2026-10-08") == 2
    assert cs.write_context_log(run, "2026-10-08") == 2
    files = list((tmp_path / "log").glob("*.parquet"))
    assert [f.name for f in files] == ["2026-10-08.parquet"]
    df = pd.read_parquet(files[0])
    assert "marketCap" not in df.columns and "_ctx_weekly" not in df.columns and "_ctx_ins_buy_n" in df.columns


def test_context_log_takes_the_gics_sector_from_the_scored_table(tmp_path, monkeypatch):
    """The fetch carries only the provider's lowercase ``sector``; the log must carry the GICS
    ``Sector`` the evaluation groups by, or every sector-relative signal is NaN (review, 2026-10-09)."""
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"Ticker": ["A", "B"], "sector": ["Technology", "Healthcare"],
                  "_ctx_ret_1m": [0.1, -0.2]}).to_parquet(run / "00_raw_fetch.parquet")
    pd.DataFrame({"Ticker": ["B", "A"], "Sector": ["Health Care", "Information Technology"],
                  "Composite": [1, 2]}).to_parquet(run / "05_final_scored.parquet")
    monkeypatch.setattr(cs, "CONTEXT_LOG_DIR", tmp_path / "log")
    cs.write_context_log(run, "2026-10-09")
    df = pd.read_parquet(tmp_path / "log" / "2026-10-09.parquet").set_index("Ticker")
    assert df.loc["A", "Sector"] == "Information Technology" and df.loc["B", "Sector"] == "Health Care"
    assert "Composite" not in df.columns


# ---------------------------------------------------------------------------
# the rule: context never reaches a score, and never reads as advice
# ---------------------------------------------------------------------------

def test_no_scoring_module_reads_a_context_field():
    for name in ("factor_engine.py", "calc_trace.py", "portfolio_constructor.py", "improvement_engine.py"):
        src = (ROOT / name).read_text(encoding="utf-8")
        # factor_engine *writes* _ctx_ fields at fetch; nothing may read one back into a metric.
        reads = re.findall(r"""(?:row|df|rec|r)\[["'](_ctx_[a-z0-9_]+)["']\](?!\s*=)""", src)
        assert not reads, f"{name} reads context fields {reads}"


CONTEXT = ROOT / "dashboard_context.js"


def _load(path):
    t = path.read_text(encoding="utf-8", errors="replace")
    return json.loads(t[t.find("{"):t.rfind("}") + 1])


@pytest.fixture(scope="module")
def payload():
    """The main payload with the context file merged back in, as the page does."""
    if not PAYLOAD.exists() or not CONTEXT.exists():
        pytest.skip("dashboard_data.js / dashboard_context.js not present")
    d = _load(PAYLOAD)
    # the sheet-only shard too (`pct` is there since 2026-11-26), as the page has it once loaded
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_run_health as health
    d = health.fold_shards(d, health._dir_reader(ROOT))
    c = _load(CONTEXT)
    for tk, ctx in (c.get("ctx") or {}).items():
        if tk in d["stock_detail"]:
            d["stock_detail"][tk]["ctx"] = ctx
    for k in ("market", "track", "ctx_weeks"):
        if k in c:
            d[k] = c[k]
    if not any(s.get("ctx") for s in d["stock_detail"].values()):
        pytest.skip("payload predates the context layer")
    return d


def test_the_main_payload_carries_no_context():
    """Context ships in its own file so the scored payload stays the size it was (1.27 MB gz
    before the layer; 1.68 MB with context inline; 1.29 MB after the split, 2026-10-08)."""
    if not PAYLOAD.exists():
        pytest.skip("dashboard_data.js not present")
    d = _load(PAYLOAD)
    assert not any("ctx" in s for s in d["stock_detail"].values())
    assert not any(k in d for k in ("market", "track", "ctx_weeks"))


def test_split_context_moves_every_context_key():
    import generate_dashboard as gd
    data = {"stock_detail": {"A": {"raw": {}, "ctx": {"px": 1}}, "B": {"raw": {}}},
            "market": {"x": 1}, "track": {"y": 2}, "ctx_weeks": ["2026-10-02"], "kpis": {}}
    out = gd.split_context(data)
    assert out == {"ctx": {"A": {"px": 1}}, "market": {"x": 1}, "track": {"y": 2}, "ctx_weeks": ["2026-10-02"]}
    assert data == {"stock_detail": {"A": {"raw": {}}, "B": {"raw": {}}}, "kpis": {}}


def test_context_is_display_only_in_the_payload(payload):
    for s in payload["stock_detail"].values():
        assert "ctx" not in s["raw"] and "ctx" not in s["pct"]
        assert not any(k.startswith("_ctx") for k in s["raw"]) and not any(k.startswith("_ctx") for k in s["pct"])


def test_context_covers_most_of_the_universe(payload):
    sd = payload["stock_detail"]
    have = sum(1 for s in sd.values() if (s.get("ctx") or {}).get("s200"))
    assert have / len(sd) > 0.9, f"trend context for only {have} of {len(sd)}"


def test_new_copy_carries_no_advice_language():
    import generate_dashboard as gd
    import stock_summary
    texts = [gd._js_context()]
    texts += [n["text"] for n in mc.FACTOR_NOTES]
    texts += [r["text"] for r in mc.readings({"T10Y3M": {"last": 1.0}, "VIXCLS": {"last": 15, "median_10y": 17},
                                              "BAA10Y": {"last": 1.5, "pct_10y": 10}, "CPIAUCSL": {"last": 3.0, "date": "2026-08-01"},
                                              "UNRATE": {"last": 4.2}}, 0.1)]
    strings = []
    for t in texts:
        strings += re.findall(r"'([^'\n]{12,})'", t) if "function" in t else [t]
    hits = [x for x in strings if stock_summary.advice_terms_in(x)]
    # the one permitted pattern is the sentence that *refuses* advice ("none of it says when to buy or sell")
    hits = [x for x in hits if "none of it" not in x.lower() and "not a portfolio" not in x.lower()
            and "none of them" not in x.lower()]
    assert not hits, hits


def test_the_data_loop_commits_the_context_outputs():
    ps = (ROOT / "scripts" / "data-run.ps1").read_text(encoding="utf-8")
    # Anchor on the assignment, not the bare token: comments elsewhere in the
    # script legitimately mention $DataArtifacts, and on 2026-10-16 one did,
    # which sent this test reading a comment instead of the array.
    block = ps[ps.index("$DataArtifacts = @("):]
    block = block[:block.index(")")]
    for a in ("data/market_context.json", "data/track_record.json", "data/context_log", "dashboard_context.js"):
        assert a in block, a
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for c in ("data/market/", "data/track/", "data/insider/"):
        assert c in gi, c


# ---------------------------------------------------------------------------
# the context pass never costs the core fetch
# ---------------------------------------------------------------------------

def test_options_and_insider_calls_are_not_in_the_core_fetch():
    """Inside the core fetch they tripped the rate limiter (2026-10-08) and slowed scored data."""
    src = (ROOT / "factor_engine.py").read_text(encoding="utf-8")
    body = src[src.index("def _fetch_single_ticker_inner"):]
    body = body[:body.index("\ndef ", 10)]
    assert "option_chain" not in body and "insider_transactions" not in body


def test_context_pass_skips_failed_core_fetches_and_respects_the_budget(monkeypatch):
    import context_fetch as cf
    calls = []
    # options_live is given explicitly so no quote probe reaches the network from a unit test;
    # the probe itself is covered in tests/test_option_quote_hours.py (2026-10-09).
    monkeypatch.setattr(cf, "_context_for",
                        lambda t, p, e, d, with_options=True: calls.append(t) or {"_ctx_opt_status": "ok"})
    monkeypatch.setattr(cf, "PACE_SECONDS", 0)
    raw = [{"Ticker": "A", "price_latest": 10}, {"Ticker": "B", "_error": "x"}, {"Ticker": "C", "price_latest": 5}]
    st = cf.enrich(raw, budget_seconds=60, log=lambda *a: None, options_live=True)
    assert sorted(calls) == ["A", "C"] and st["done"] == 2 and "_ctx_opt_status" not in raw[1]
    st = cf.enrich([{"Ticker": "Z"}], budget_seconds=-1, log=lambda *a: None, options_live=True)
    assert st["stopped"] == "time budget" and st["done"] == 0


def test_context_pass_stops_when_rate_limited(monkeypatch):
    import context_fetch as cf

    def limited(*a):
        raise RuntimeError("Too Many Requests. Rate limited.")
    monkeypatch.setattr(cf, "_context_for", limited)
    monkeypatch.setattr(cf, "PACE_SECONDS", 0)
    monkeypatch.setattr(cf.time, "sleep", lambda s: None)
    raw = [{"Ticker": f"T{i}", "price_latest": 1} for i in range(40)]
    st = cf.enrich(raw, budget_seconds=60, log=lambda *a: None, options_live=True)
    assert st["stopped"] == "rate limited" and st["done"] == 0


def test_every_price_is_downloaded_whole_and_the_cache_is_never_spliced_on(tmp_path, monkeypatch):
    """A thin cached column (2026-10-09, PSKY) and a cached column on an old price basis
    (2026-12-01, SNDK) have one answer: the whole window is asked for, for every ticker."""
    monkeypatch.setattr(tr, "PRICE_CACHE", tmp_path / "prices.parquet")
    idx = pd.bdate_range("2026-02-02", "2026-04-30")
    cached = pd.DataFrame({"AAA": 1.0, "BBB": np.nan}, index=idx)
    cached.loc[idx[-5:], "BBB"] = 2.0                         # 5 of ~64 days
    cached.to_parquet(tr.PRICE_CACHE)
    calls = []

    def fake(tks, s, e):
        calls.append((tuple(tks), s))
        return pd.DataFrame({t: 3.0 for t in tks}, index=pd.bdate_range(s, e))

    out = tr.load_prices(["AAA", "BBB"], date(2026, 2, 2), date(2026, 4, 30), download=fake)
    assert calls == [(("AAA", "BBB"), date(2026, 2, 2))]
    assert (out[["AAA", "BBB"]] == 3.0).all().all()


def test_a_split_between_two_runs_is_not_a_loss(tmp_path, monkeypatch):
    """The Sandisk case. Run 1 caches pre-split closes; an 8-for-1 split follows; the source then
    serves the whole series restated. No day in the record's series may fall by 8."""
    monkeypatch.setattr(tr, "PRICE_CACHE", tmp_path / "prices.parquet")
    idx = pd.bdate_range("2026-02-02", "2026-04-30")
    pd.DataFrame({"AAA": 800.0}, index=idx[:40]).to_parquet(tr.PRICE_CACHE)
    out = tr.load_prices(["AAA"], date(2026, 2, 2), date(2026, 4, 30),
                         download=lambda tks, s, e: pd.DataFrame({"AAA": 100.0}, index=idx[idx >= pd.Timestamp(s)]))
    assert len(out) == len(idx) and out["AAA"].pct_change().abs().max() == 0


def test_a_hole_in_the_download_is_filled_only_from_a_cache_on_the_same_basis(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "PRICE_CACHE", tmp_path / "prices.parquet")
    idx = pd.bdate_range("2026-02-02", "2026-02-27")
    pd.DataFrame({"SAME": 50.0, "OLD": 400.0, "GONE": 7.0}, index=idx).to_parquet(tr.PRICE_CACHE)

    def fake(tks, s, e):
        df = pd.DataFrame({t: 50.0 for t in tks if t != "GONE"}, index=idx)
        if "SAME" in df:
            df.loc[idx[10:], ["SAME", "OLD"]] = np.nan
        return df

    out = tr.load_prices(["SAME", "OLD", "GONE"], date(2026, 2, 2), date(2026, 2, 27), download=fake)
    assert (out["SAME"] == 50.0).all()                        # one basis: the cached closes complete it
    assert out["OLD"].iloc[10:].isna().all()                  # two bases: left missing, never mixed
    assert (out["OLD"].iloc[:10] == 50.0).all()
    assert (out["GONE"] == 7.0).all()                         # not served at all: the cached column, whole


def test_a_failed_download_keeps_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "PRICE_CACHE", tmp_path / "prices.parquet")
    idx = pd.bdate_range("2026-02-02", "2026-02-27")
    pd.DataFrame({"AAA": 5.0}, index=idx).to_parquet(tr.PRICE_CACHE)
    out = tr.load_prices(["AAA"], date(2026, 2, 2), date(2026, 2, 27), download=lambda *a: pd.DataFrame())
    assert (out["AAA"] == 5.0).all() and len(out) == len(idx)


def test_sahm_prefers_the_real_time_series_and_says_which(monkeypatch, tmp_path):
    monkeypatch.setattr(mc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mc, "OUT_PATH", tmp_path / "market_context.json", raising=False)
    idx = pd.date_range("2024-01-01", periods=30, freq="MS")

    def fake(sid, session=None, today=None):
        if sid == "SAHMREALTIME":
            return pd.Series([0.1] * 29 + [0.42], index=idx)
        if sid == "UNRATE":
            return pd.Series([4.0] * 30, index=idx)
        return pd.Series([1.0] * 30, index=idx)

    monkeypatch.setattr(mc, "fetch_series", fake)
    out = mc.build(today=date(2026, 10, 9), write=False)
    assert out["sahm"] == 0.42 and out["sahm_basis"] == "real-time"
    jobs = next(r for r in out["readings"] if r["k"] == "jobs")
    assert "first published" in jobs["text"]

    def fail_rt(sid, session=None, today=None):
        if sid == "SAHMREALTIME":
            raise RuntimeError("down")
        return fake(sid)

    monkeypatch.setattr(mc, "fetch_series", fail_rt)
    out = mc.build(today=date(2026, 10, 9), write=False)
    assert out["sahm_basis"] == "revised" and out["sahm"] == 0.0
    assert "revised" in next(r for r in out["readings"] if r["k"] == "jobs")["text"]

    # The real-time series alone, UNRATE down: no "Unemployment is nan%" (review, 2026-10-09).
    def no_unrate(sid, session=None, today=None):
        if sid == "UNRATE":
            raise RuntimeError("down")
        return fake(sid)

    monkeypatch.setattr(mc, "fetch_series", no_unrate)
    out = mc.build(today=date(2026, 10, 9), write=False)
    jobs = next(r for r in out["readings"] if r["k"] == "jobs")
    assert out["sahm"] == 0.42 and "nan" not in jobs["text"].lower() and jobs["text"].startswith("The Sahm indicator")


# ---- picks the price source lost (2026-10-15, plan/context-layer.md item 6) ------------------
def test_a_renamed_pick_is_priced_under_its_new_symbol(tmp_path):
    cik = tmp_path / "ciks.json"
    cik.write_text(json.dumps({"ciks": {"OLD": 7, "NEW": 7, "GONE": 9, "T1": 1}}), encoding="utf-8")
    renames = tr.renamed_symbols(["OLD", "GONE", "T1"], {"NEW", "T1"}, cik_path=cik)
    assert renames == {"OLD": "NEW"}
    prices = _prices().rename(columns={"T0": "NEW"})
    filled_prices, filled = tr.fill_unpriced(prices, ["OLD", "T1"], date(2026, 1, 5), renames, pd.DataFrame())
    assert filled["renamed"] == {"OLD": "NEW"} and filled["from_records"] == []
    assert filled_prices["OLD"].equals(prices["NEW"])


def test_a_pick_that_stopped_trading_is_priced_from_the_record_until_it_stopped(tmp_path):
    for day, px in (("2026-01-06", 50.0), ("2026-02-03", 55.0), ("2026-02-17", 60.0)):
        pd.DataFrame({"Ticker": ["GONE", "T1"], "price_at_scoring": [px, 1.0]}).to_parquet(tmp_path / f"{day}_x.parquet")
    rec = tr.recorded_closes(["GONE"], snap_dir=tmp_path)
    assert list(rec.index) == [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-02-02"), pd.Timestamp("2026-02-16")]
    assert list(rec.columns) == ["GONE"]                   # the previous trading day's close, only what was asked
    prices = _prices()
    out, filled = tr.fill_unpriced(prices, ["GONE"], date(2026, 1, 5), {}, rec)
    assert filled["from_records"] == ["GONE"]
    assert out.loc["2026-01-20", "GONE"] == 50.0 and out.loc["2026-02-10", "GONE"] == 55.0
    assert out.loc["2026-02-16", "GONE"] == 60.0 and out.loc["2026-02-20":, "GONE"].isna().all()
    v, info = tr.run_basket(out, ["GONE", "T1"], pd.Timestamp("2026-01-05"), None, 100.0)
    assert info["held"] == 2 and "GONE" in info["stale"]   # held to its last record, then as cash


# ---- which construction an implied volatility came from (2026-11-04, review of the QuantLib
#      proposal: research/2026-11-03-open-source-quant-stack.md section 1d) -------------------
#
# The ATM IV and the put skew are both implied volatilities, and the two available constructions
# are a median 2.0-3.2 points apart at the money. So a reading records *how* its IVs were built,
# and the record counts one construction at a time - the 2026-10-14 splice, one level down.

def _iv_log(**cols):
    n = len(next(iter(cols.values())))
    # Every column signals_frame reads positionally, so the fixture states its own premise rather
    # than borrowing a committed log's schema (CLAUDE.md row data->red).
    base = {"Ticker": ["A", "B", "C", "D"][:n], "Sector": ["Industrials"] * n,
            "_ctx_opt_status": ["ok"] * n,
            "_ctx_last_close": [100.0] * n, "_ctx_sma200": [95.0] * n, "_ctx_sma50": [98.0] * n,
            "_ctx_sma21": [99.0] * n, "_ctx_ret_1m": [0.01] * n, "_ctx_ret_5d": [0.002] * n,
            "_ctx_ret_3m": [0.03] * n, "_ctx_high_52w": [120.0] * n, "_ctx_low_52w": [80.0] * n,
            "_ctx_vol_ratio": [1.1] * n,
            "_ctx_opt_spot": [100.0] * n, "_ctx_opt_spot_src": ["chain"] * n,
            "_ctx_opt_iv": [0.30] * n, "_ctx_opt_skew": [0.08] * n, "_ctx_opt_move": [0.06] * n,
            "_ctx_opt_skew_put_iv": [0.38] * n, "_ctx_opt_skew_call_iv": [0.30] * n}
    base.update(cols)
    return pd.DataFrame(base)


def test_a_reading_records_which_construction_its_implied_volatilities_came_from():
    calls, puts = _chain()
    out = cs.options_context(calls, puts, 100.0, "2026-11-06", date(2026, 10, 8), True)
    assert out["_ctx_opt_iv_src"] == "source"              # the quote response's own field
    assert out["_ctx_opt_iv_src"] in cs.IV_CONSTRUCTIONS
    assert cs.PUBLISHED_IV_CONSTRUCTION in cs.IV_CONSTRUCTIONS


def test_a_reading_with_no_implied_volatility_at_all_claims_no_construction():
    """Stamped where there is something to describe - not on a chain that produced no IV."""
    calls, puts = _chain()
    for frame in (calls, puts):
        frame["impliedVolatility"] = np.nan
    out = cs.options_context(calls, puts, 100.0, "2026-11-06", date(2026, 10, 8), True)
    assert "_ctx_opt_iv" not in out and "_ctx_opt_skew" not in out
    assert "_ctx_opt_iv_src" not in out


def test_an_unstamped_reading_counts_as_the_source_field(monkeypatch):
    """Every logged day carries no stamp and is the source's own field, because nothing in this
    project has ever inverted an option price. Those readings must keep counting while the panel
    publishes that construction, rather than being spliced into a series of a different quantity.
    (``own_mid`` is published since 2026-11-26; the rule under ``source`` is what is tested here.)"""
    import context_eval as ce
    monkeypatch.setattr(cs, "PUBLISHED_IV_CONSTRUCTION", "source")
    log = _iv_log(Ticker=["A", "B"])                        # no _ctx_opt_iv_src column at all
    assert ce.iv_is_the_published_construction(log).tolist() == [True, True]
    sf = ce.signals_frame(log)
    assert sf["options_atm_iv"].notna().all() and sf["options_put_skew"].notna().all()


def test_the_record_does_not_pool_two_constructions(monkeypatch):
    import context_eval as ce
    monkeypatch.setattr(cs, "PUBLISHED_IV_CONSTRUCTION", "source")   # the rule before 2026-11-26
    log = _iv_log(_ctx_opt_iv_src=["source", "own_mid", None])
    assert ce.iv_is_the_published_construction(log).tolist() == [True, False, True]
    sf = ce.signals_frame(log)
    # the own_mid row is withheld from both IV-derived signals while `source` is published
    assert sf["options_atm_iv"].notna().tolist() == [True, False, True]
    assert sf["options_put_skew"].notna().tolist() == [True, False, True]
    # ...and the day the panel publishes the inversion, the source readings stop counting instead
    monkeypatch.setattr(cs, "PUBLISHED_IV_CONSTRUCTION", "own_mid")
    assert ce.iv_is_the_published_construction(log).tolist() == [False, True, False]
    sf2 = ce.signals_frame(log)
    assert sf2["options_atm_iv"].notna().tolist() == [False, True, False]
    # an unstamped log is entirely excluded once the published construction is not `source`
    assert not ce.iv_is_the_published_construction(_iv_log(Ticker=["A", "B"])).any()


def test_the_expected_move_does_not_depend_on_an_inversion(monkeypatch):
    """The move is bid/ask mids over the spot - no implied volatility in it - so a construction
    change must not withhold it. Keeping that straight is why the mask names two keys, not three."""
    import context_eval as ce
    monkeypatch.setattr(cs, "PUBLISHED_IV_CONSTRUCTION", "own_mid")
    sf = ce.signals_frame(_iv_log(_ctx_opt_iv_src=["source", "source"]))
    assert sf["options_expected_move"].notna().all()
    assert sf["options_atm_iv"].isna().all() and sf["options_put_skew"].isna().all()
