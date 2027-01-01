"""Entry closes and forward returns (EVALUATION-SPEC.md section 1)."""

from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

import pandas as pd

NEW_YORK = ZoneInfo("America/New_York")
CLOSE = time(16, 0)
MIN_PRICED = 400


def trading_days(prices: pd.DataFrame) -> list:
    """SPY's priced dates; without SPY, the dates on which at least 400 columns are priced."""
    if "SPY" in prices.columns:
        idx = prices.index[prices["SPY"].notna()]
    else:
        idx = prices.index[prices.notna().sum(axis=1) >= MIN_PRICED]
    return sorted(pd.Timestamp(d).date() for d in idx)


def _aware(moment) -> datetime:
    if isinstance(moment, str):
        s = moment.strip().replace("Z", "+00:00")
        moment = datetime.fromisoformat(s)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(NEW_YORK)


def entry_day(moment, days: list):
    """The first regular-session close at or after ``moment``: that trading day if before 16:00
    New York time, else the next trading day. ``None`` when the calendar ends first."""
    local = _aware(moment)
    d = local.date()
    for day in days:
        if day > d or (day == d and local.time() < CLOSE):
            return day
    return None


def forward_return(prices: pd.DataFrame, ticker: str, entry, h: int) -> dict:
    """Total return from the entry close to the close ``h`` trading days later.

    A name with no close that far out uses its last close after entry, and says so (``delisted``).
    """
    if ticker not in prices.columns or entry is None:
        return {"ret": None, "delisted": False}
    days = trading_days(prices)
    if entry not in days:
        return {"ret": None, "delisted": False}
    i = days.index(entry)
    col = prices[ticker].copy()
    col.index = [pd.Timestamp(d).date() for d in col.index]
    p0 = col.get(entry)
    if p0 is None or p0 != p0:
        return {"ret": None, "delisted": False}
    if i + h >= len(days):
        return {"ret": None, "delisted": False}                 # the horizon has not been reached
    p1 = col.get(days[i + h])
    if p1 is not None and p1 == p1:
        return {"ret": float(p1 / p0 - 1), "delisted": False}
    later = col[[d for d in days[i + 1:i + h + 1] if d in col.index]].dropna()
    if later.empty:
        return {"ret": None, "delisted": True}
    return {"ret": float(later.iloc[-1] / p0 - 1), "delisted": True}
