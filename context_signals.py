"""Context signals: what the market, the options market and the price trend say about a stock.

WHY THIS EXISTS - 2026-10-08 (owner, ``plan/context-layer.md``).

The owner asked for technicals, macro and options data "to look at when deciding what to buy",
with the goal still long-term. The screener's credibility rests on a score built from published
research, and short-horizon timing signals do not have that backing for a long-term investor - so
**nothing in this module enters a score.** These are context: shown beside the score, labelled as
context, and recorded every run so that each one builds an out-of-sample track record. A signal
that earns its way in later does so through research and ``METHODOLOGY_CHANGELOG.md``, like any
other metric.

Pure functions only - no network here. ``factor_engine`` calls ``price_context`` with the price
history it already fetched (no extra API call) and ``options_context`` with the yfinance Ticker it
already holds; ``market_context``, ``insider_activity`` and ``track_record`` own their own fetches.
Every field this module returns starts ``_ctx_`` and is display-only (a test asserts none reaches
``raw`` or ``pct``).
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

# Trading-day windows. 252 ~ one year, 21 ~ one month.
SMA_SHORT, SMA_LONG = 50, 200
SLOPE_LAG = 20          # sma200 now vs 20 trading days ago -> rising or falling
VOL_SHORT, VOL_LONG = 20, 63
WEEKS = 53

# Options quality bars. A 2 AM fetch reads the previous session's quotes; a chain that fails
# these is reported as unusable rather than turned into a confident-looking number.
OPT_MIN_DAYS, OPT_TARGET_DAYS, OPT_MAX_DAYS = 7, 30, 75
OPT_EARNINGS_WINDOW_DAYS = 60
IV_MIN, IV_MAX = 0.03, 3.0
MAX_REL_SPREAD = 0.60   # (ask - bid) / mid above this and the quote is not used

# Xing, Zhang & Zhao (2010), JFQA 45(3), p. 644-645, read from the paper: SKEW is the implied
# volatility of an out-of-the-money put minus that of an at-the-money *call*. A put is OTM when
# strike/price is below 0.95 but above 0.80, and among those they take the one nearest 0.95; a
# call is ATM when strike/price is in [0.95, 1.05], and among those the one nearest 1. They
# require positive open interest and options of 10-60 days to expiry.
#
# These are the paper's numbers, not ours to tune: the page cites the paper's effect size, so
# the measure under it has to be the paper's measure. Changed 2026-10-14 - before that this
# screener took the put nearest 0.90 moneyness and subtracted the *mean* of the ATM call and
# put, which is XZZ's skew plus half of Cremers & Weinbaum's (2010) put-call IV spread, i.e.
# neither quantity. See research/2026-10-14-volatility-skew-construction.md.
XZZ_PUT_LO, XZZ_PUT_HI = 0.80, 0.95     # OTM put moneyness band (exclusive)
XZZ_PUT_TARGET = 0.95                   # pick the OTM put nearest this
XZZ_CALL_LO, XZZ_CALL_HI = 0.95, 1.05   # ATM call moneyness band (inclusive)
XZZ_CALL_TARGET = 1.0                   # pick the ATM call nearest this
XZZ_DAYS_LO, XZZ_DAYS_HI = 10, 60       # the paper's time-to-expiration window


def _sig(x: float, digits: int = 5):
    """Round to significant digits, for compact payload series."""
    if x is None or not np.isfinite(x) or x == 0:
        return None if x is None or not np.isfinite(x) else 0.0
    return float(f"{x:.{digits}g}")


# --------------------------------------------------------------------------- price
def price_context(closes: pd.Series, volume: pd.Series | None = None) -> dict:
    """Trend, range, recent move and volume context from a daily close series.

    ``closes`` must be split- and dividend-adjusted and date-indexed (the fetch's
    ``history(auto_adjust=True)``). Returns ``_ctx_*`` fields; a field is absent when the
    history is too short for it rather than estimated from less.
    """
    out: dict = {}
    c = pd.to_numeric(closes, errors="coerce").dropna()
    c = c[c > 0].sort_index()
    if getattr(c.index, "tz", None) is not None:
        c.index = c.index.tz_localize(None)   # exchange-local dates; drops a pandas warning
    if len(c) < 30:
        return out
    last = float(c.iloc[-1])
    out["_ctx_last_close"] = last
    out["_ctx_last_date"] = c.index[-1].strftime("%Y-%m-%d")

    if len(c) >= SMA_SHORT:
        out["_ctx_sma50"] = float(c.tail(SMA_SHORT).mean())
        # 21-day average: with the 200-day it is the "moving average distance" Avramov,
        # Kaplanski & Subrahmanyam (2021) find predicts returns across stocks. Recorded so
        # context_eval.py can keep its record here; not scored.
        out["_ctx_sma21"] = float(c.tail(21).mean())
    if len(c) >= SMA_LONG:
        sma200 = c.rolling(SMA_LONG).mean()
        out["_ctx_sma200"] = float(sma200.iloc[-1])
        if len(c) >= SMA_LONG + SLOPE_LAG:
            out["_ctx_sma200_prev"] = float(sma200.iloc[-1 - SLOPE_LAG])

    year = c.tail(252)
    out["_ctx_high_52w"] = float(year.max())
    out["_ctx_low_52w"] = float(year.min())
    out["_ctx_high_52w_date"] = year.idxmax().strftime("%Y-%m-%d")

    def _ret(days: int):
        target = c.index[-1] - pd.Timedelta(days=days)
        prior = c.loc[c.index <= target]
        return float(last / prior.iloc[-1] - 1) if len(prior) else None

    for label, days in (("5d", 7), ("1m", 30), ("3m", 91)):
        r = _ret(days)
        if r is not None:
            out[f"_ctx_ret_{label}"] = r

    if volume is not None:
        v = pd.to_numeric(volume, errors="coerce")
        if getattr(v.index, "tz", None) is not None:
            v.index = v.index.tz_localize(None)
        v = v.reindex(c.index).dropna()
        v = v[v > 0]
        if len(v) >= VOL_LONG:
            out["_ctx_vol_ratio"] = float(v.tail(VOL_SHORT).mean() / v.tail(VOL_LONG).mean())

    # Weekly series for the chart: the close and both averages, sampled at each week's last
    # trading day. The averages are the daily ones, sampled - not recomputed from weekly data.
    sma50_d = c.rolling(SMA_SHORT).mean()
    sma200_d = c.rolling(SMA_LONG).mean()
    wk = c.groupby(c.index.to_period("W-FRI")).tail(1).tail(WEEKS)
    # Stored as a JSON string so the raw-fetch parquet keeps a flat schema.
    out["_ctx_weekly"] = json.dumps({
        "d": [d.strftime("%Y-%m-%d") for d in wk.index],
        "c": [_sig(float(x), 4) for x in wk.values],
        "s50": [_sig(float(sma50_d.get(d)), 4) if pd.notna(sma50_d.get(d)) else None for d in wk.index],
        "s200": [_sig(float(sma200_d.get(d)), 4) if pd.notna(sma200_d.get(d)) else None for d in wk.index],
    }, separators=(",", ":"))
    return out


# --------------------------------------------------------------------------- options
def _mid(row) -> tuple[float | None, str]:
    bid, ask = row.get("bid"), row.get("ask")
    if bid is not None and ask is not None and np.isfinite(bid) and np.isfinite(ask) and bid > 0 and ask > 0:
        mid = (bid + ask) / 2
        if (ask - bid) / mid <= MAX_REL_SPREAD:
            return float(mid), "mid"
    return None, "no-quote"


def choose_expiry(expiries, today: date, earnings_date: date | None):
    """The expiry that answers the question a buyer asks.

    If a report falls within ``OPT_EARNINGS_WINDOW_DAYS``, the first expiry on or after it (so
    the straddle prices the report); otherwise the expiry closest to ``OPT_TARGET_DAYS`` out.
    Returns ``(expiry_str, spans_earnings)`` or ``(None, False)``.
    """
    parsed = []
    for e in expiries or ():
        try:
            d = datetime.strptime(e, "%Y-%m-%d").date()
        except (TypeError, ValueError):
            continue
        days = (d - today).days
        if OPT_MIN_DAYS <= days <= OPT_MAX_DAYS:
            parsed.append((d, e))
    if not parsed:
        return None, False
    if earnings_date is not None and 0 <= (earnings_date - today).days <= OPT_EARNINGS_WINDOW_DAYS:
        after = [p for p in parsed if p[0] >= earnings_date]
        if after:
            return after[0][1], True
    best = min(parsed, key=lambda p: abs((p[0] - today).days - OPT_TARGET_DAYS))
    return best[1], False


def _xzz_leg(frame: pd.DataFrame, spot: float, lo: float, hi: float, target: float,
             inclusive: bool) -> tuple[float, float] | None:
    """One leg of Xing, Zhang & Zhao's SKEW: (strike, IV) nearest ``target`` moneyness.

    Candidates are restricted to the paper's moneyness band and, where the source reports it,
    to contracts with positive open interest (the paper requires it). A missing or non-finite
    open interest is **not** treated as zero - the quote is kept and the fact is not knowable
    from the field - because dropping every contract whose OI the source omits would silently
    shrink coverage on a display-only number.
    """
    if frame is None or frame.empty or not spot or spot <= 0:
        return None
    f = frame[["strike", "impliedVolatility"] + (["openInterest"] if "openInterest" in frame else [])].copy()
    f["strike"] = pd.to_numeric(f["strike"], errors="coerce")
    f["impliedVolatility"] = pd.to_numeric(f["impliedVolatility"], errors="coerce")
    f["m"] = f["strike"] / spot
    band = (f["m"] >= lo) & (f["m"] <= hi) if inclusive else (f["m"] > lo) & (f["m"] < hi)
    ok = band & f["impliedVolatility"].between(IV_MIN, IV_MAX)
    if "openInterest" in f:
        oi = pd.to_numeric(f["openInterest"], errors="coerce")
        ok &= ~(oi.notna() & (oi <= 0))
    f = f[ok]
    if f.empty:
        return None
    row = f.iloc[(f["m"] - target).abs().argsort().iloc[0]]
    return float(row["strike"]), float(row["impliedVolatility"])


def _xzz_leg_own(frame: pd.DataFrame, spot: float, lo: float, hi: float, target: float,
                 inclusive: bool, kind: str, invert) -> tuple[float, float] | None:
    """The same leg as :func:`_xzz_leg`, priced by our own inversion of each contract's mid.

    The same band, target and open-interest rule; the candidates are the contracts with a bid and
    ask that stand up (:func:`_mid`), tried nearest the target first until one inverts to a
    volatility inside the panel's bounds. Only those few are inverted, not the whole band.
    """
    if frame is None or frame.empty or not spot or spot <= 0 or invert is None:
        return None
    f = frame.copy()
    f["strike"] = pd.to_numeric(f["strike"], errors="coerce")
    f["m"] = f["strike"] / spot
    band = (f["m"] >= lo) & (f["m"] <= hi) if inclusive else (f["m"] > lo) & (f["m"] < hi)
    if "openInterest" in f:
        oi = pd.to_numeric(f["openInterest"], errors="coerce")
        band &= ~(oi.notna() & (oi <= 0))
    f = f[band]
    for _, row in f.iloc[(f["m"] - target).abs().argsort()].iterrows():
        mid, _ = _mid(row.to_dict())
        if mid is None:
            continue
        iv = invert(kind, float(spot), float(row["strike"]), mid)
        if iv is not None and IV_MIN <= iv <= IV_MAX:
            return float(row["strike"]), float(iv)
    return None


def _xzz_skew(calls: pd.DataFrame, puts: pd.DataFrame, spot: float, days, invert=None) -> dict:
    """Xing, Zhang & Zhao (2010) SKEW = IV(OTM put) - IV(ATM call), with both legs published.

    Returns an empty dict when either leg is unavailable: a skew with one leg guessed is not
    the paper's measure, and the panel prints nothing rather than a number it cannot source.
    With ``invert`` both legs are our own inversions of their mids; without it, the source field.
    """
    if invert is not None:
        put = _xzz_leg_own(puts, spot, XZZ_PUT_LO, XZZ_PUT_HI, XZZ_PUT_TARGET, False, "put", invert)
        call = _xzz_leg_own(calls, spot, XZZ_CALL_LO, XZZ_CALL_HI, XZZ_CALL_TARGET, True, "call", invert)
    else:
        put = _xzz_leg(puts, spot, XZZ_PUT_LO, XZZ_PUT_HI, XZZ_PUT_TARGET, inclusive=False)
        call = _xzz_leg(calls, spot, XZZ_CALL_LO, XZZ_CALL_HI, XZZ_CALL_TARGET, inclusive=True)
    if put is None or call is None:
        return {}
    (pk, piv), (ck, civ) = put, call
    return {
        "_ctx_opt_skew": float(piv - civ),
        "_ctx_opt_skew_strike": pk,
        "_ctx_opt_skew_put_iv": piv,
        "_ctx_opt_skew_call_strike": ck,
        "_ctx_opt_skew_call_iv": civ,
        # Whether this expiry is inside the paper's 10-60 day window. The expiry is chosen for
        # the expected move (it may span a report), so a minority of stocks fall outside it and
        # the page says so rather than quoting the paper's effect size as if it applied.
        "_ctx_opt_skew_in_window": bool(days is not None and XZZ_DAYS_LO <= days <= XZZ_DAYS_HI),
    }


# Where an expected move's divisor may come from for the page to show the move and for
# ``context_eval`` to count it: the quote response itself (``chain``), or the live last price
# when that response carried none (``last``, options_cache._fetch_one). A move divided by a
# handed-in run close (``run``), or recorded before 2026-11-03 with no divisor at all, is a
# different construction - withheld on the page, excluded from the record, never spliced.
SPOT_SOURCES = ("chain", "last")


def chain_spot(underlying, fallback) -> tuple[float | None, str]:
    """The stock price an option chain was quoted against, and where it came from.

    Yahoo's chain response carries the underlying's own quote (``option_chain(...).underlying``),
    so its ``regularMarketPrice`` is the stock's price in the same response as the option quotes:
    at the 20:00 refresh, the close of the session those quotes are the close of. It is preferred
    to ``fallback``, the price the caller was handed, which for the refresh is the newest run's
    close - one session *before* the quotes. Measured on the 2026-10-30 payload, that older close
    differed from the quoted session's by more than 1% for 273 of 359 stocks and put NOW's
    "at-the-money" strike 37% from its price (research/measurements/2026-11-02-expected-move-divisor.py).
    Returns ``(price, "chain")``, ``(fallback, "run")`` when the response has no usable price, or
    ``(None, "none")``.
    """
    u = underlying if isinstance(underlying, dict) else {}
    p = u.get("regularMarketPrice")
    try:
        p = float(p)
    except (TypeError, ValueError):
        p = None
    if p is not None and np.isfinite(p) and p > 0:
        return p, "chain"
    try:
        f = float(fallback)
    except (TypeError, ValueError):
        return None, "none"
    return (f, "run") if np.isfinite(f) and f > 0 else (None, "none")


# How an implied volatility on the options panel was arrived at, recorded per reading so two
# constructions can never be pooled into one evidence series (the skew's own 2026-10-14 precedent:
# excluded, never spliced).
#
#   ``source``    the quote response's own ``impliedVolatility`` field. What every reading to
#                 2026-11-04 is: nothing in this project has ever inverted an option price itself,
#                 so an **unstamped** reading is a ``source`` reading, not an unknown one.
#   ``own_mid``   this project's own inversion of its own bid/ask mid - American exercise, discrete
#                 dividends, a Treasury curve interpolated to the expiry.
#
# ``PUBLISHED_IV_CONSTRUCTION`` is the one the panel shows, and the only one the record counts.
# Flipping it is what adopting the inversion means: ``context_eval`` then excludes the ``source``
# readings from the skew's and the ATM IV's series instead of splicing them, and the generator must
# gain the matching guard in the same commit (the ``SPOT_SOURCES`` rule, one page/record predicate).
# Decided 2026-11-04 (13:00) on research/2026-11-03-open-source-quant-stack.md section 1d.
IV_CONSTRUCTIONS = ("source", "own_mid")
# Flipped to ``own_mid`` 2026-11-26 (06:00), after the whole-universe count the decision asked for
# (research/measurements/2026-11-26-own-iv-coverage-universe.py, the 2026-11-25 20:00 refresh):
# ours for 418 of the 486 ATM IVs the source gave and 327 of its 483 skews; every ATM IV ours lacks
# is a reading with no usable at-the-money mid (no expected move either), and 128 of the 156 skews
# it lacks are missing the out-of-the-money put's mid. Reported, not tuned away (CLAUDE.md 0.11).
PUBLISHED_IV_CONSTRUCTION = "own_mid"

# Built 2026-11-24: every reading now carries **both** constructions where it can, so the paired
# record the decision asked for accrues from the first refresh - ``_ctx_opt_own_*`` (ours) and
# ``_ctx_opt_src_*`` (the source field) - while the main ``_ctx_opt_iv`` / ``_ctx_opt_skew`` columns
# hold the published construction, falling back to the other one (stamped) where it is missing.
# The constant is not flipped in the same commit, because the decision (section 1d, "the one cost
# still unsized is coverage") asks for coverage to be measured on the whole universe from one 20:00
# refresh first; the refresh after the 02:00 run that first fetches the ex-dividend fields is that one.
OWN_KEYS = ("_ctx_opt_own_iv", "_ctx_opt_own_call_iv", "_ctx_opt_own_put_iv", "_ctx_opt_own_skew",
            "_ctx_opt_own_skew_put_iv", "_ctx_opt_own_skew_strike", "_ctx_opt_own_skew_call_iv",
            "_ctx_opt_own_skew_call_strike")
SRC_KEYS = ("_ctx_opt_src_iv", "_ctx_opt_src_skew")
_SKEW_KEYS = ("_ctx_opt_skew", "_ctx_opt_skew_strike", "_ctx_opt_skew_put_iv",
              "_ctx_opt_skew_call_strike", "_ctx_opt_skew_call_iv")


def _status(reading: dict) -> str:
    """``options_context``'s status rule: a move and an IV is ``ok``, either one ``partial``."""
    if "_ctx_opt_move" in reading and "_ctx_opt_iv" in reading:
        return "ok"
    return "partial" if ("_ctx_opt_move" in reading or "_ctx_opt_iv" in reading) else "stale-quotes"


def in_published_construction(reading: dict) -> dict:
    """A stored reading with its main IV columns re-selected for ``PUBLISHED_IV_CONSTRUCTION``.

    A reading in the 20:00 cache was assembled under whichever construction was published the
    evening it was taken, and is served for up to ``options_cache.MAX_AGE_DAYS`` sessions. When the
    constant changes in between, its main columns name the other construction and the page would
    withhold them for every stock until the next refresh - the 2026-11-26 flip landed on
    Thanksgiving, when no refresh can run. The paired columns already hold ours
    (``_ctx_opt_own_*``) and the source's ATM figure (``_ctx_opt_src_iv``), so the selection
    ``options_context`` makes is made again here, from them, and stamped. Nothing is recomputed.

    The source's skew is kept only as its difference (``_ctx_opt_src_skew``), without the two legs
    the page needs beside it, so re-selecting ``source`` restores the ATM figure and no skew. A
    reading with none of the published construction's figures is returned as it was: stamped the
    other way, which the page withholds and the record does not count.
    """
    if not isinstance(reading, dict):
        return reading
    stamp = reading.get("_ctx_opt_iv_src")
    stamp = stamp if isinstance(stamp, str) and stamp else "source"
    if stamp == PUBLISHED_IV_CONSTRUCTION:
        return reading
    if PUBLISHED_IV_CONSTRUCTION == "own_mid":
        chosen = {"_ctx_opt_" + k[len("_ctx_opt_own_"):]: v for k, v in reading.items()
                  if k in ("_ctx_opt_own_iv",) + tuple("_ctx_opt_own_" + s[len("_ctx_opt_"):] for s in _SKEW_KEYS)
                  and v is not None}
    else:
        chosen = {"_ctx_opt_iv": reading["_ctx_opt_src_iv"]} if reading.get("_ctx_opt_src_iv") is not None else {}
    if "_ctx_opt_iv" not in chosen and "_ctx_opt_skew" not in chosen:
        return reading
    out = {k: v for k, v in reading.items()
           if k not in ("_ctx_opt_iv", "_ctx_opt_skew_in_window") + _SKEW_KEYS}
    out.update(chosen)
    out["_ctx_opt_iv_src"] = PUBLISHED_IV_CONSTRUCTION
    if "_ctx_opt_skew" in out:
        days = out.get("_ctx_opt_days")
        out["_ctx_opt_skew_in_window"] = bool(days is not None and XZZ_DAYS_LO <= days <= XZZ_DAYS_HI)
    if out.get("_ctx_opt_status") in ("ok", "partial"):
        out["_ctx_opt_status"] = _status(out)
    return out


def _own_ivs(c_row: dict, p_row: dict, calls, puts, spot: float, atm: float, days, invert) -> dict:
    """Our own construction's figures for one reading, under their ``_ctx_opt_own_*`` names."""
    out: dict = {}
    legs = {}
    for kind, row in (("call", c_row), ("put", p_row)):
        mid, _ = _mid(row)
        iv = invert(kind, float(spot), float(atm), mid) if mid is not None else None
        if iv is not None and IV_MIN <= iv <= IV_MAX:
            legs[kind] = iv
            out[f"_ctx_opt_own_{kind}_iv"] = float(iv)
    if len(legs) == 2:
        out["_ctx_opt_own_iv"] = float((legs["call"] + legs["put"]) / 2)
    sk = _xzz_skew(calls, puts, spot, days, invert=invert)
    for k in _SKEW_KEYS:
        if k in sk:
            out["_ctx_opt_own_" + k[len("_ctx_opt_"):]] = sk[k]
    return out


def options_context(calls: pd.DataFrame, puts: pd.DataFrame, spot: float, expiry: str,
                    today: date, spans_earnings: bool, invert=None) -> dict:
    """What one expiry's chain says: the move it prices, implied vol, put skew, positioning.

    - **Expected move** = (ATM call mid + ATM put mid) / spot. An at-the-money straddle costs
      roughly the expected absolute move to expiry (for a normal return, E|move| = sigma*sqrt(T)
      *sqrt(2/pi), and the straddle is ~0.8*sigma*sqrt(T)*S - the same quantity), so this is the
      average move the options market is paying for, not a forecast of direction.
    - **ATM implied volatility** = mean of the ATM call and put IVs (annualised).
    - **Put skew** = Xing, Zhang & Zhao's (2010) SKEW: the IV of the OTM put nearest 0.95
      moneyness minus the IV of the ATM call nearest 1 (see the ``XZZ_*`` constants for the
      bands, which are the paper's). Steeper skew preceded weaker returns there - recorded
      here, never scored.
    - **Put/call open interest** = total put OI / total call OI on that expiry. Recorded for
      the context log only; it is not shown on the page (2026-10-14 - a bare *level*, where
      what little published evidence exists is about flow and is spent within a week).

    ``invert`` (``implied_vol.inverter``) adds our own construction beside the source field; the
    main IV and skew columns hold ``PUBLISHED_IV_CONSTRUCTION``'s figures, or the other
    construction's where the published one has none, and ``_ctx_opt_iv_src`` says which.
    """
    out: dict = {"_ctx_opt_expiry": expiry, "_ctx_opt_spans_earnings": bool(spans_earnings)}
    try:
        exp_d = datetime.strptime(expiry, "%Y-%m-%d").date()
        out["_ctx_opt_days"] = (exp_d - today).days
    except (TypeError, ValueError):
        return {}
    if calls is None or puts is None or calls.empty or puts.empty or not spot or spot <= 0:
        out["_ctx_opt_status"] = "no-chain"
        return out
    common = sorted(set(calls["strike"]).intersection(set(puts["strike"])))
    if not common:
        out["_ctx_opt_status"] = "no-chain"
        return out
    atm = min(common, key=lambda k: abs(k - spot))
    if abs(atm - spot) / spot > 0.05:
        out["_ctx_opt_status"] = "no-atm"
        return out
    c_row = calls.loc[calls["strike"] == atm].iloc[0].to_dict()
    p_row = puts.loc[puts["strike"] == atm].iloc[0].to_dict()
    c_mid, _ = _mid(c_row)
    p_mid, _ = _mid(p_row)
    out["_ctx_opt_atm_strike"] = float(atm)
    # The price the strike was chosen against and the straddle divided by, published so the page
    # names the divisor the move was actually computed with (2026-11-03: it named this run's close
    # while the move had been divided by the close before the quoted session).
    out["_ctx_opt_spot"] = float(spot)
    if c_mid is not None and p_mid is not None:
        out["_ctx_opt_move"] = float((c_mid + p_mid) / spot)
        out["_ctx_opt_straddle"] = float(c_mid + p_mid)
    # The source construction: the quote response's own field.
    src: dict = {}
    ivs = [r.get("impliedVolatility") for r in (c_row, p_row)]
    ivs = [float(v) for v in ivs if v is not None and np.isfinite(v) and IV_MIN <= v <= IV_MAX]
    if len(ivs) == 2:
        src["_ctx_opt_iv"] = float(sum(ivs) / 2)
    src.update(_xzz_skew(calls, puts, spot, out.get("_ctx_opt_days")))
    # Ours, where the inputs allow (implied_vol.inverter returns None otherwise).
    own: dict = {}
    if invert is not None:
        own = _own_ivs(c_row, p_row, calls, puts, spot, atm, out.get("_ctx_opt_days"), invert)
    for k in ("_ctx_opt_iv", "_ctx_opt_skew"):
        if k in src:
            out["_ctx_opt_src_" + k[len("_ctx_opt_"):]] = src[k]
    out.update(own)
    own_main = {k[:len("_ctx_opt_")] + k[len("_ctx_opt_own_"):]: v for k, v in own.items()
                if k[len("_ctx_opt_own_"):] in ("iv",) + tuple(s[len("_ctx_opt_"):] for s in _SKEW_KEYS)}
    sets = {"source": src, "own_mid": own_main}
    order = [PUBLISHED_IV_CONSTRUCTION] + [c for c in IV_CONSTRUCTIONS if c != PUBLISHED_IV_CONSTRUCTION]
    # Which construction every implied volatility in the main columns came from: one per reading,
    # never a skew from one and an IV from the other. Stamped where there is one to describe, so a
    # reading with no IV at all does not claim a construction.
    for name in order:
        chosen = sets[name]
        if "_ctx_opt_iv" in chosen or "_ctx_opt_skew" in chosen:
            out.update(chosen)
            out["_ctx_opt_iv_src"] = name
            break
    if "_ctx_opt_skew" in out:
        out["_ctx_opt_skew_in_window"] = bool(out.get("_ctx_opt_days") is not None
                                              and XZZ_DAYS_LO <= out["_ctx_opt_days"] <= XZZ_DAYS_HI)
    coi, poi = calls.get("openInterest"), puts.get("openInterest")
    if coi is not None and poi is not None:
        c_sum, p_sum = float(np.nansum(coi.values)), float(np.nansum(poi.values))
        if c_sum >= 100:
            out["_ctx_opt_pc_oi"] = p_sum / c_sum
    out["_ctx_opt_status"] = _status(out)
    return out


def earnings_date_from_info(info: dict) -> date | None:
    # Only the *Start* field: plain `earningsTimestamp` is the last report for some tickers and
    # the next for others (see generate_dashboard._earnings_block), so it cannot pick an expiry.
    ts = (info or {}).get("earningsTimestampStart")
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).date() if ts else None
    except (TypeError, ValueError, OSError, OverflowError):
        return None


# --------------------------------------------------------------------------- rate sensitivity
def rate_sensitivity(daily_returns: dict, yield_changes: pd.Series, min_obs: int = 120) -> dict:
    """Slope of a stock's daily log return on the daily change in the 10-year yield.

    ``daily_returns`` is the fetch's ``{date: log return}``; ``yield_changes`` is the daily change
    in DGS10 in percentage points, date-indexed. Returns ``{beta, r2, n}`` where beta is the
    return per +1.00pp move in the 10-year yield (so -0.05 = -5% per point), or ``{}`` when there
    are too few common days. A description of the past ~13 months, not a forecast; r2 says how
    much of the stock's daily movement it explains (usually little).
    """
    if not daily_returns or yield_changes is None or yield_changes.empty:
        return {}
    r = pd.Series(daily_returns, dtype=float)
    r.index = pd.to_datetime(r.index)
    y = yield_changes.copy()
    y.index = pd.to_datetime(y.index)
    df = pd.concat([r.rename("r"), y.rename("y")], axis=1, join="inner").dropna()
    if len(df) < min_obs or df["y"].var() == 0:
        return {}
    cov = float(np.cov(df["r"], df["y"], ddof=1)[0, 1])
    var = float(df["y"].var(ddof=1))
    beta = cov / var
    corr = float(df["r"].corr(df["y"]))
    return {"beta": beta, "r2": corr * corr, "n": int(len(df))}


# --------------------------------------------------------------------------- reading the numbers
def trend_state(ctx: dict) -> str | None:
    """A plain description of where the price sits against its averages - never advice."""
    last, s50, s200 = ctx.get("_ctx_last_close"), ctx.get("_ctx_sma50"), ctx.get("_ctx_sma200")
    if not last or not s200:
        return None
    above200 = last >= s200
    if s50:
        if above200 and s50 >= s200:
            return "uptrend"        # above the 200-day, 50-day above 200-day
        if not above200 and s50 < s200:
            return "downtrend"
    return "mixed"


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


# --------------------------------------------------------------------------- the record
CONTEXT_LOG_DIR = None  # set lazily so tests can point it elsewhere


def context_log_dir():
    from pathlib import Path
    return CONTEXT_LOG_DIR or (Path(__file__).resolve().parent / "data" / "context_log")


def mid_session_reason(run_dir, raw: pd.DataFrame, now: datetime | None = None) -> str | None:
    """Why this run's prices are not closes, or ``None`` if they are.

    A run's last price is a close unless the run fetched while the market was open: then the
    source returns the day's unfinished bar, dated today. Both conditions are required - prices
    dated the run's own Eastern date **and** a start (``meta.json``) or finish (``now``) inside
    the regular session - so an evening run, whose bar for today is complete, still records.
    """
    import options_cache
    from pathlib import Path
    if "_ctx_last_date" not in raw.columns or raw["_ctx_last_date"].dropna().empty:
        return None
    last = raw["_ctx_last_date"].dropna().astype(str).mode().iloc[0]
    instants = []
    try:
        meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
        st = datetime.fromisoformat(str(meta.get("start_time")))
        instants.append(st if st.tzinfo else st.astimezone())   # naive = this machine's local time
    except (OSError, ValueError, TypeError):
        pass
    instants.append(now or datetime.now(timezone.utc))
    for t in instants:
        stamp = options_cache.live_quote_stamp(t)
        if stamp["_ctx_opt_quote_intraday"] and stamp["_ctx_opt_quote_date"] == last:
            return (f"the run fetched at {stamp['_ctx_opt_quote_time']} ET on {last}, while the market "
                    f"was open, so its last prices are the day's unfinished bar rather than closes")
    return None


def _tie_record(run_dir, raw: pd.DataFrame) -> pd.DataFrame | None:
    """Each stock's commodity and industry ties as the page measures them
    (``industry_view.record``), from this run's own files: the weekly closes in the fetch, the
    scored table's ranked tickers, and the commodity series ``market_context.build`` stored just
    before this step - the file the generator reads next. ``None`` when any of it is missing; a
    failure here costs the tie columns, never the rest of the log (``plan/industry-view.md`` item 2)."""
    from pathlib import Path
    try:
        import industry_view
        import market_context
        scored = pd.read_parquet(Path(run_dir) / "05_final_scored.parquet", columns=["Ticker", "Rank"])
        if "_ctx_weekly" not in raw.columns:
            return None
        by = raw.drop_duplicates("Ticker").set_index("Ticker")
        detail, table = {}, []
        for t, rank in zip(scored["Ticker"], scored["Rank"]):
            if t not in by.index:
                continue
            wk, ind = by.at[t, "_ctx_weekly"], by.at[t, "industry"] if "industry" in by.columns else None
            try:
                ctx = {"wk": json.loads(wk)} if isinstance(wk, str) and wk else {}
            except ValueError:
                ctx = {}
            detail[t] = {"ctx": ctx, "industry": ind.strip() if isinstance(ind, str) else ""}
            table.append({"Ticker": t, "Rank": None if pd.isna(rank) else rank})
        return industry_view.record(detail, table, market_context.load())
    except Exception as e:  # noqa: BLE001 - the rest of the log still matters
        print(f"  Context log: commodity ties not recorded ({type(e).__name__}: {e})")
        return None


def write_context_log(run_dir, run_day: str) -> int:
    """Write one file per run date with every scalar context signal per stock.

    This is how a context signal earns (or fails to earn) a place in the score later: joined to
    the forward returns the improvement engine already computes, each column becomes an
    out-of-sample test. One file per date - a second run the same day replaces it, the rule
    every other observation file follows since 2026-10-08 - **unless that run fetched while the
    market was open** (:func:`mid_session_reason`, 2026-10-20): its prices are not closes, so the
    earlier log for the date stands. Returns the number of rows written.
    """
    from pathlib import Path
    raw_path = Path(run_dir) / "00_raw_fetch.parquet"
    if not raw_path.exists():
        return 0                      # a run that did not fetch has nothing new to record
    raw = pd.read_parquet(raw_path)
    why = mid_session_reason(run_dir, raw)
    if why:
        # A record of closes only (2026-10-20). The log is what context_eval measures forward
        # returns from - "each stock's last close on that date" - and a run made while the market
        # is open fetches today's *unfinished* bar as its last price, plus mid-session option
        # quotes. Measured that day: the 13:00 session's live run (13:21 CT) replaced the 02:00
        # data loop's log for 2026-10-20 with 502 prices dated 2026-10-20, every other log's
        # prices being the previous session's close. The earlier same-day log is kept instead.
        print(f"  Context log: not written for {run_day} - {why}; the earlier log for the date is kept")
        return 0
    # Sector rides along so the evaluation can form sector-relative signals (2026-10-09). The
    # fetch holds only the provider's lowercase ``sector``; the GICS ``Sector`` the rest of the
    # screener groups by is added by scoring, so it is read from the scored table (review,
    # 2026-10-09: the first version looked for ``Sector`` in the fetch and never found it).
    if "Sector" not in raw.columns:
        for name in ("05_final_scored.parquet", "01_raw_metrics.parquet"):
            p = Path(run_dir) / name
            if p.exists():
                try:
                    sec = pd.read_parquet(p, columns=["Ticker", "Sector"]).drop_duplicates("Ticker")
                except (KeyError, ValueError):
                    continue
                raw = raw.merge(sec, on="Ticker", how="left")
                break
    keep = ["Ticker"] + (["Sector"] if "Sector" in raw.columns else []) + [c for c in raw.columns if c.startswith("_ctx_")
                         and c not in ("_ctx_weekly", "_ctx_insider", "_ctx_valhist")]
    log = raw[keep].copy()
    if "_ctx_insider" in raw.columns:
        from insider_activity import summarise_rows
        today = datetime.strptime(run_day, "%Y-%m-%d").date()
        summ = []
        for v in raw["_ctx_insider"]:
            try:
                s = summarise_rows(json.loads(v) if isinstance(v, str) else [], today)
            except (TypeError, ValueError):
                s = {}
            summ.append({"_ctx_ins_buy_n": s.get("buy_n"), "_ctx_ins_buy_people": s.get("buy_people"),
                         "_ctx_ins_buy_value": s.get("buy_value"), "_ctx_ins_sell_value": s.get("sell_value"),
                         "_ctx_ins_sell_planned_value": s.get("sell_planned_value"),
                         "_ctx_ins_cluster": s.get("cluster")})
        log = pd.concat([log.reset_index(drop=True), pd.DataFrame(summ)], axis=1)
    ties = _tie_record(run_dir, raw)
    if ties is not None and not ties.empty:
        log = log.merge(ties, on="Ticker", how="left")
    out = context_log_dir()
    out.mkdir(parents=True, exist_ok=True)
    log.insert(1, "date", run_day)
    log.to_parquet(out / f"{run_day}.parquet", index=False)
    return len(log)
