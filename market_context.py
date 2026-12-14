"""The market backdrop: rates, credit, volatility, inflation and jobs, from FRED.

WHY THIS EXISTS - 2026-10-08 (owner, ``plan/context-layer.md``): "maybe ... macro data?" The
screener ranks stocks against each other; nothing on the page said what kind of market they were
being ranked in. This module fetches a handful of public series from FRED (Federal Reserve Bank
of St. Louis - free, no key), caches them under ``data/market/``, and turns each into a number,
a change, where it sits in its own 10-year history, and one plain sentence.

**Context only.** Nothing here enters a score. The one place the screener already reacts to the
market - momentum's weight moving with the volatility regime - is computed in ``factor_engine``
from the universe itself, not from these series, and this module does not touch it.

The readings describe; they do not forecast and never say what to do. Each threshold is either a
published rule (Sahm 2019; the 10-year minus 3-month spread the New York Fed publishes a
recession probability from, Estrella & Trubin 2006) or stated as this series' own 10-year
percentile.

**What each sentence may claim is bounded by what its source claims, and three of them were
corrected on 2026-10-17** after being measured against the sources' own records -
``research/2026-10-17-macro-backdrop.md``, claims ``context.macro_curve``,
``context.macro_credit`` and ``context.sahm``. The rule that produced those three defects is
worth keeping in view: all three sentences had attached a real citation to a *stronger or
different* statement than the source makes. The Sahm rule's own author says it triggers within
three months *of the start* of a recession and that unemployment lags the cycle; the page said
it "marked the start". Estrella & Mishkin (1998) gives neither a lag range nor a false-alarm
count; the page credited it with both. Gilchrist & Zakrajsek (2012) find the predictive content
of a credit spread is in the premium *above* expected defaults; the page explained the spread by
default risk alone.

**No reading here is a candidate for the score, and that is settled rather than pending**
(``research/2026-10-17-macro-backdrop.md`` section 7): a macro series is one observation a month
for the whole universe, so it carries no cross-sectional variation for a cross-sectional ranking
to use, and ``context_eval.py`` - which measures each signal's IC across stocks - structurally
cannot evaluate it. Using it to move *weights* instead is factor timing, which needs different
evidence; the one place this screener does that (``factor_engine.market_panic_state``) reads the
universe's own return and volatility, not these series.
"""

from __future__ import annotations

import io
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "market"
OUT_PATH = ROOT / "data" / "market_context.json"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"
HISTORY_YEARS = 15
MAX_AGE_HOURS = 20

# id -> (label, unit, how to show it, frequency)
SERIES = {
    "DGS10":    ("10-year Treasury yield", "%", "level", "daily"),
    "DGS2":     ("2-year Treasury yield", "%", "level", "daily"),
    "T10Y3M":   ("10-year minus 3-month yield", "pp", "level", "daily"),
    "T10Y2Y":   ("10-year minus 2-year yield", "pp", "level", "daily"),
    "BAA10Y":   ("Corporate credit spread (Baa over 10-year)", "pp", "level", "daily"),
    "VIXCLS":   ("VIX (expected S&P 500 volatility)", "", "level", "daily"),
    "DFF":      ("Federal funds rate", "%", "level", "daily"),
    "UNRATE":   ("Unemployment rate", "%", "level", "monthly"),
    "CPIAUCSL": ("Inflation (CPI, year over year)", "%", "yoy", "monthly"),
    "ICSA":     ("Initial jobless claims", "k", "thousands", "weekly"),
}


# --------------------------------------------------------------------------- fetch
def _month_name(iso: str) -> str:
    """``2026-09-01`` -> ``September 2026``; the page printed ``2026-09`` (2026-10-16)."""
    try:
        return datetime.strptime(str(iso)[:7], "%Y-%m").strftime("%B %Y")
    except ValueError:
        return str(iso)[:7]


def _cache_path(sid: str) -> Path:
    return DATA_DIR / f"{sid}.csv"


def fetch_series(sid: str, session=None, today: date | None = None) -> pd.Series:
    """One FRED series as a float Series indexed by date. Uses the cache when it is fresh;
    falls back to a stale cache rather than failing when FRED cannot be reached."""
    today = today or date.today()
    path = _cache_path(sid)
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < MAX_AGE_HOURS * 3600
    if not fresh:
        try:
            import requests
            start = (today - timedelta(days=365 * HISTORY_YEARS)).isoformat()
            r = (session or requests).get(FRED_CSV.format(sid=sid, start=start), timeout=60)
            r.raise_for_status()
            if not r.text.startswith("observation_date"):
                raise ValueError("unexpected FRED response")
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(r.text, encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - a stale cache is better than no backdrop
            if not path.exists():
                raise RuntimeError(f"FRED {sid} unavailable and no cache: {e}") from e
    return read_series_csv(path.read_text(encoding="utf-8"))


def fetch_futures(symbol: str, today: date | None = None, download=None) -> pd.Series:
    """Daily closes of one Yahoo Finance futures symbol (front month, unadjusted), cached like a
    FRED series: reused while fresh, and a stale cache is served rather than failing. Used for the
    commodities FRED has no free daily series for (gold, copper; ``industry_view.COMMODITIES``)."""
    today = today or date.today()
    path = _cache_path(symbol.replace("=", "_"))
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < MAX_AGE_HOURS * 3600
    if not fresh:
        try:
            if download is None:
                import yfinance as yf

                def download(sym):
                    return yf.Ticker(sym).history(period="2y", auto_adjust=False)["Close"]
            closes = download(symbol).dropna()
            if len(closes) < 60:
                raise ValueError(f"only {len(closes)} closes")
            idx = pd.to_datetime(closes.index)
            idx = idx.tz_localize(None) if idx.tz is not None else idx
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text("observation_date,close\n" + "".join(
                f"{d.strftime('%Y-%m-%d')},{float(v)!r}\n" for d, v in zip(idx, closes.to_numpy())), encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - a stale cache is better than no price
            if not path.exists():
                raise RuntimeError(f"Yahoo {symbol} unavailable and no cache: {e}") from e
    return read_series_csv(path.read_text(encoding="utf-8"))


def read_series_csv(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.dropna()


# --------------------------------------------------------------------------- summarise
def _value_on_or_before(s: pd.Series, when: pd.Timestamp):
    prior = s.loc[s.index <= when]
    return float(prior.iloc[-1]) if len(prior) else None


def summarise(sid: str, raw: pd.Series) -> dict:
    """Latest value, changes, 10-year percentile and a weekly spark line for one series."""
    label, unit, how, freq = SERIES[sid]
    s = raw.copy()
    if how == "yoy":
        s = (s / s.shift(12) - 1) * 100       # monthly index -> % change on a year earlier
        s = s.dropna()
    elif how == "thousands":
        s = s / 1000.0
    if s.empty:
        return {}
    last_d = s.index[-1]
    last = float(s.iloc[-1])
    out = {"id": sid, "label": label, "unit": unit, "freq": freq,
           "last": round(last, 3), "date": last_d.strftime("%Y-%m-%d")}
    for tag, days in (("chg_1m", 30), ("chg_1y", 365)):
        prev = _value_on_or_before(s, last_d - pd.Timedelta(days=days))
        if prev is not None:
            out[tag] = round(last - prev, 3)
    ten = s.loc[s.index >= last_d - pd.Timedelta(days=3653)]
    if len(ten) >= 24:
        out["pct_10y"] = round(float((ten < last).mean() * 100 + (ten == last).mean() * 50), 1)
        out["min_10y"], out["max_10y"] = round(float(ten.min()), 3), round(float(ten.max()), 3)
        out["median_10y"] = round(float(ten.median()), 3)
    three = s.loc[s.index >= last_d - pd.Timedelta(days=3 * 365)]
    wk = three.groupby(three.index.to_period("W-FRI")).tail(1) if freq == "daily" else three
    out["spark"] = [round(float(v), 3) for v in wk.values]
    out["spark_d"] = [d.strftime("%Y-%m-%d") for d in wk.index]
    return out


def sahm_indicator(unrate: pd.Series) -> float | None:
    """Sahm (2019): 3-month average unemployment minus its low over the prior 12 months.
    A reading of 0.50pp or more has come around the start of every US recession since 1970 -
    usually in its first months, not before it - with two false alarms (1976, 2024); claim
    ``context.sahm``. (This docstring said "marked the start" until 2026-10-20, three days after
    the page sentence it echoed was corrected.)"""
    u = unrate.dropna()
    if len(u) < 15:
        return None
    avg3 = u.rolling(3).mean()
    low12 = avg3.shift(1).rolling(12).min()
    v = avg3.iloc[-1] - low12.iloc[-1]
    return round(float(v), 2) if np.isfinite(v) else None


# The word each reading carries, and the zones the Market panel draws behind it, come from this
# one table (2026-11-05): the gauge on the page is drawn from the same cuts that chose the word, so
# the two cannot disagree. ``read`` names what the cut is applied to - a series' latest value, its
# ten-year percentile, or the Sahm indicator. Each cut is ``[threshold, inclusive]``: a reading
# moves into the next zone when it is above the threshold, or when it equals it and the cut is
# inclusive. ``marks`` are reference lines the sentence already names (the Fed's 2% goal).
READING_BANDS: dict[str, dict] = {
    "curve": {"series": "T10Y3M", "read": "last", "cuts": [[0.0, True], [0.5, True]],
              "states": ["inverted", "flat", "positive"]},
    "credit": {"series": "BAA10Y", "read": "pct_10y", "cuts": [[33, True], [67, False]],
               "states": ["tight", "normal", "wide"]},
    "vol": {"series": "VIXCLS", "read": "last", "cuts": [[15, True], [25, False]],
            "states": ["calm", "normal", "elevated"]},
    "inflation": {"series": "CPIAUCSL", "read": "last", "cuts": [[1.5, True], [2.5, False]],
                  "states": ["below target", "near target", "above target"],
                  "marks": [[2.0, "2% goal"]]},
    "jobs": {"series": None, "read": "sahm", "cuts": [[0.5, True]],
             "states": ["not triggered", "triggered"]},
}


def band_state(k: str, x: float) -> str:
    """The word for reading ``k`` at value ``x``, from ``READING_BANDS``."""
    b, i = READING_BANDS[k], 0
    for t, inclusive in b["cuts"]:
        if x > t or (inclusive and x == t):
            i += 1
        else:
            break
    return b["states"][i]


# The state each reading's research is about. At that state the page shows the research open
# beside the figure; at any other it sits behind "What the research says" (2026-12-09).
OPEN_WHEN = {"curve": "inverted", "credit": "wide", "vol": "elevated", "jobs": "triggered"}


def _reading(k: str, state: str, title: str, now: str, why: str = "") -> dict:
    """One reading: ``now`` is today's figure, ``why`` the rule or source behind the word.

    ``text`` is the two joined, word for word what the page printed as one paragraph until
    2026-12-09 (owner: "way too many words everywhere"). The research was not shortened - every
    clause in it corrects something once printed wrong and has a test - it was moved behind a
    heading. The page prints ``now`` and folds ``why``; ``text`` is what the claims are read from.
    """
    d = {"k": k, "state": state, "title": title, "now": now, "why": why,
         "text": f"{now} {why}".strip()}
    if why and OPEN_WHEN.get(k) == state:
        d["open"] = True
    return d


def readings(summ: dict, sahm: float | None, sahm_basis: str | None = "revised") -> list[dict]:
    """One descriptive sentence per theme, with the rule or source behind the word it uses."""
    out = []
    c = summ.get("T10Y3M")
    if c:
        state = band_state("curve", c["last"])
        out.append(_reading(
            "curve", state, "Yield curve",
            f"The 10-year yield is {abs(c['last']):.2f}pp {'below' if c['last'] < 0 else 'above'} the 3-month.",
            "An inverted curve (10-year below 3-month) has preceded all eight US recessions since 1968, "
            "by 6 to 17 months, and the New York Fed reports no false signals on monthly averages over that "
            "period (Estrella & Trubin 2006; the one clear false alarm, 1966-67, is just before it). "
            "The 2022-24 inversion - the longest on record - is the open case: no recession has been dated "
            "since it ended. It describes the cycle rather than timing it."))
    b = summ.get("BAA10Y")
    if b and "pct_10y" in b:
        p = b["pct_10y"]
        state = band_state("credit", p)
        out.append(_reading(
            "credit", state, "Credit spreads",
            f"Lower-grade corporate bonds yield {b['last']:.2f}pp over Treasuries, higher than {p:.0f}% of the last ten years.",
            "A wider spread is partly compensation for expected defaults and partly the premium lenders charge "
            "above that; Gilchrist & Zakrajsek (2012) find it is the second part that has predicted economic "
            "activity. Wide spreads have coincided with stress for indebted companies."))
    v = summ.get("VIXCLS")
    if v:
        state = band_state("vol", v["last"])
        out.append(_reading(
            "vol", state, "Volatility",
            f"The VIX is {v['last']:.1f}, against a ten-year median of {v.get('median_10y', float('nan')):.1f}. "
            "It is the S&P 500 options market's price for the next 30 days' swings.",
            "Momentum strategies have historically suffered their sharpest losses in rebounds after high-volatility "
            "declines (Daniel & Moskowitz 2016). This screener cuts momentum's weight in their panic state, when the "
            "index is down over two years and volatile, and never raises it."))
    i = summ.get("CPIAUCSL")
    if i:
        state = band_state("inflation", i["last"])
        out.append(_reading(
            "inflation", state, "Inflation",
            f"Consumer prices are {i['last']:.1f}% higher than a year earlier, against the Federal Reserve's 2% goal "
            f"(measured there on a different index, PCE). Latest reading: {_month_name(i['date'])}."))
    if sahm is not None:
        state = band_state("jobs", sahm)
        u = summ.get("UNRATE") or {}
        # The real-time Sahm series can arrive while the UNRATE fetch failed (review, 2026-10-09).
        lead = f"Unemployment is {u['last']:.1f}%. " if u.get("last") is not None else ""
        out.append(_reading(
            "jobs", state, "Labor market",
            lead + f"The Sahm indicator (the 3-month average against "
            f"its 12-month low) reads {sahm:+.2f}pp.",
            "It has reached +0.50pp around the start of every US "
            "recession since 1970 - usually in the first months of one rather than before it, since "
            "unemployment lags the cycle - and twice, in 1976 and 2024, without a recession following "
            "(Sahm 2019, who proposed it as a trigger for automatic stimulus, not as a forecast). "
            + ("Computed on unemployment as first published (FRED's real-time series), as the rule is defined."
               if sahm_basis == "real-time" else
               "Computed here on today's revised unemployment history; the rule is defined on the figures as first published.")))
    return out


FACTOR_NOTES = [
    {"title": "Quality in downturns",
     "text": "Profitable, conservatively financed companies have tended to hold up better when markets fall: the "
             "'flight to quality' Asness, Frazzini & Pedersen (2019) document across decades and countries. "
             "Quality is one of this screener's two heaviest categories; the column tooltips show this run's weights."},
    {"title": "Momentum and rebounds",
     "text": "Momentum's worst months cluster in sharp rebounds after a high-volatility decline (Daniel & Moskowitz 2016). "
             "For this reason the screener cuts momentum's weight in that state; when the cut is in force, the "
             "stat strip at the top of the page says so."},
    {"title": "Rates and long-duration stocks",
     "text": "Companies whose value rests on profits far in the future behave more like a long bond, which Dechow, "
             "Sloan & Soliman (2004) call equity duration, and such long-duration stocks have historically earned lower "
             "average returns than short-duration ones, about 1.1% a month in 1963-2013 (Weber 2018). Each stock's "
             "drilldown shows how its price has actually moved with the 10-year yield."},
]


def build(today: date | None = None, session=None, write: bool = True) -> dict:
    """Fetch (or reuse) every series, summarise, and write ``data/market_context.json``."""
    today = today or date.today()
    raw, errors = {}, {}
    for sid in SERIES:
        try:
            raw[sid] = fetch_series(sid, session=session, today=today)
        except Exception as e:  # noqa: BLE001 - one series failing must not lose the rest
            errors[sid] = str(e)[:200]
    summ = {sid: summarise(sid, s) for sid, s in raw.items()}
    summ = {k: v for k, v in summ.items() if v}
    # Sahm's rule is defined on unemployment as first published; FRED serves the latest
    # revised history, so computing it from UNRATE reads a number nobody saw at the time.
    # FRED publishes the real-time version (SAHMREALTIME); use it, and fall back to the
    # computed figure only when it cannot be fetched (plan/context-layer.md item 7).
    sahm, sahm_basis = None, None
    try:
        rt = fetch_series("SAHMREALTIME", session=session, today=today).dropna()
        if len(rt):
            sahm, sahm_basis = round(float(rt.iloc[-1]), 2), "real-time"
    except Exception as e:  # noqa: BLE001
        errors["SAHMREALTIME"] = str(e)[:200]
    if sahm is None and "UNRATE" in raw:
        sahm, sahm_basis = sahm_indicator(raw["UNRATE"]), "revised"
    # Commodity prices, for each stock's ties and the industry view (industry_view.py, 2026-12-13).
    # Their own key, not rows of SERIES: each is a price, read as a percentage change, and its
    # daily history is what the generator measures the ties from. Each may fail alone.
    commodities = {}
    import industry_view
    for spec in industry_view.COMMODITIES:
        sid = spec.get("fred") or spec["yahoo"]
        try:
            series = (fetch_series(sid, session=session, today=today) if spec.get("fred")
                      else fetch_futures(sid, today=today))
            block = industry_view.commodity_block(spec, series, today=today)
            if block:
                commodities[spec["k"]] = block
        except Exception as e:  # noqa: BLE001
            errors[sid] = str(e)[:200]
    out = {
        "as_of": today.isoformat(),
        "source": "FRED, Federal Reserve Bank of St. Louis (fred.stlouisfed.org)",
        "series": summ,
        "sahm": sahm,
        "sahm_basis": sahm_basis,
        "readings": readings(summ, sahm, sahm_basis),
        "factor_notes": FACTOR_NOTES,
        "errors": errors,
    }
    if commodities:
        out["commodities"] = commodities
    if write:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def yield_changes(today: date | None = None, session=None) -> pd.Series:
    """Daily change in the 10-year yield (pp), for each stock's rate sensitivity."""
    s = fetch_series("DGS10", session=session, today=today)
    return s.diff().dropna()


def load() -> dict | None:
    try:
        return json.loads(OUT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


if __name__ == "__main__":
    res = build()
    print(json.dumps({k: (v if k != "series" else list(v)) for k, v in res.items() if k != "factor_notes"}, indent=1)[:3000])
