"""The filtered insider line (plan/second-opinion/BUILD-SPEC.md 10.3). Reads the existing cache only."""

import json
from dataclasses import dataclass
from datetime import date, timedelta

from . import paths, settings

NOT_CACHED = "code: insider filings for this company are not in the cache"


@dataclass
class InsiderLine:
    text: str = ""
    purchases: int = 0
    sales: int = 0
    purchase_value: float = 0.0
    sale_value: float = 0.0
    dropped_plan: int = 0
    dropped_small: int = 0          # the size, fractional-share and 10%-holder rules together
    data_gap: str | None = None


def load_cache(root=None) -> dict:
    try:
        return json.loads(((root or paths.SHARED_ROOT) / "data" / "insider" / "filings.json")
                          .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _side(noun: str, n: int, value: float) -> str:
    return f"{noun}: {n}" + (f", total {value / 1e6:,.2f} million USD" if n else "")


def line(ticker: str, today: date, cache: dict | None = None) -> InsiderLine:
    """Open-market trades by officers and directors in the last 90 days, plan trades removed."""
    import insider_activity
    cache = load_cache() if cache is None else cache
    entry = cache.get(ticker)
    if not entry or "filings" not in entry:
        return InsiderLine(data_gap=NOT_CACHED)
    since = (today - timedelta(days=settings.INSIDER_WINDOW_DAYS)).isoformat()
    out = InsiderLine()
    for r in insider_activity.rows_from_sec(entry, today):
        if r.get("code") not in ("P", "S") or not r.get("date") or not (since <= r["date"] <= today.isoformat()):
            continue
        if r.get("plan"):
            out.dropped_plan += 1
            continue
        shares, value = r.get("shares"), r.get("value")
        if (shares is None or shares < 1 or float(shares) != int(shares) or value is None
                or value < settings.INSIDER_MIN_VALUE_USD or insider_activity.holder_only(r.get("role"))):
            out.dropped_small += 1
            continue
        if r["code"] == "P":
            out.purchases += 1
            out.purchase_value += value
        else:
            out.sales += 1
            out.sale_value += value
    out.text = (f"{_side('Open-market purchases by officers and directors, ' + str(settings.INSIDER_WINDOW_DAYS) + ' days to ' + today.isoformat(), out.purchases, out.purchase_value)}. "
                f"{_side('Open-market sales', out.sales, out.sale_value)} "
                f"(filtered: pre-arranged plan trades, trades under {settings.INSIDER_MIN_VALUE_USD:,} USD, "
                "fractional-share trades and 10% holders removed).")
    return out
