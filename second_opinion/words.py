"""One advice-word list for the second opinion (plan/second-opinion/BUILD-SPEC.md 8.3).

``BASE`` is the screener's own ``stock_summary.BANNED_TERMS``, imported and never edited here.
``ADDITIONS`` are the extra words a filings-based read must not use. ``PHRASE_EXCEPTIONS`` relax
ADDITIONS only: "selling price" excuses "selling", but a BASE hit is never excused.
"""

import re

from stock_summary import BANNED_TERMS as BASE           # never edited by this feature
from stock_summary import advice_terms_in, without_data_names

ADDITIONS = ["buying", "selling", "sells", "sold off", "rating", "ratings", "analyst", "analysts",
             "price target", "price targets", "target price", "upside", "downside", "valuation",
             "earnings multiple", "p/e", "stock price", "share price", "shares rose", "shares fell",
             "opportunities", "recommended", "recommends", "strong buy", "upgrade", "downgrade",
             "overweight", "underweight", "top pick", "portfolio"]
PHRASE_EXCEPTIONS = ["average selling price", "average selling prices", "selling price", "selling prices",
                     "selling, general and administrative", "credit rating", "credit ratings",
                     "rating agency", "rating agencies", "valuation allowance", "valuation allowances",
                     "loan portfolio", "investment portfolio", "product portfolio", "held for sale",
                     # the share COUNT, which the computed facts state and the capital-allocation part is
                     # about; "shares fell" alone still means the price (milestone 4: nine of nine judge
                     # calls on the first live read wrote "diluted shares fell 2.2%" and were retried)
                     "diluted shares rose", "diluted shares fell", "average shares rose", "average shares fell",
                     "outstanding shares rose", "outstanding shares fell"]


def _alternation(terms) -> "re.Pattern[str]":
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in ordered) + r")\b", re.IGNORECASE)


_ADDITIONS_RE = _alternation(ADDITIONS)
_EXCEPTIONS_RE = _alternation(PHRASE_EXCEPTIONS)


def find_banned(text, data_names=()) -> list[str]:
    """Lower-cased advice words in ``text``, BASE hits first, then ADDITIONS hits, in order found.

    ``data_names`` are the tickers and company names of the run, blanked first so that
    "Best Buy Co., Inc." is a name and not advice.
    """
    s = without_data_names(text or "", data_names)
    hits = [h.lower() for h in advice_terms_in(s)]           # BASE first; never excused
    relaxed = _EXCEPTIONS_RE.sub(" ", s)
    hits += [m.group(0).lower() for m in _ADDITIONS_RE.finditer(relaxed)]
    return hits


_BUY = '"acquire" or "purchase" (for deals) or "repurchase" (for shares)'
_SELL = '"divest" or "dispose of" (for deals); keep "selling price" only for prices'
_STATE = "state the fact instead"
_REMOVE_PRICE = "remove; the review does not cover the share price or valuation"
RETRY_HINTS = {
    # BASE (stock_summary.BANNED_TERMS)
    "buy": _BUY, "sell": _SELL, "hold onto": _STATE, "undervalued": _REMOVE_PRICE,
    "overvalued": _REMOVE_PRICE, "cheap": _STATE, "expensive": _STATE, "attractive": _STATE,
    "unattractive": _STATE, "bargain": _STATE, "recommend": '"proposed" or "advised"',
    "recommendation": '"proposal"', "outperform": _STATE, "underperform": _STATE,
    "should own": _STATE, "worth owning": _STATE, "avoid": '"prevent" or "reduce"',
    "opportunity": '"prospect" or "potential"', "poised": _STATE,
    "we think": "state what the filing says", "we like": "state what the filing says",
    "compelling": _STATE, "must-own": _STATE, "screaming": _STATE, "no-brainer": _STATE,
    # ADDITIONS
    "buying": _BUY, "selling": _SELL, "sells": _SELL, "sold off": '"declined" or "divested"',
    "rating": 'write "credit rating" if it is a debt rating; otherwise remove',
    "ratings": 'write "credit ratings" if they are debt ratings; otherwise remove',
    "analyst": "remove; the filing excerpts contain no analyst views",
    "analysts": "remove; the filing excerpts contain no analyst views",
    "price target": _REMOVE_PRICE, "price targets": _REMOVE_PRICE, "target price": _REMOVE_PRICE,
    "upside": '"improvement"', "downside": '"deterioration"',
    "valuation": "remove; the review does not cover valuation",
    "earnings multiple": _REMOVE_PRICE, "p/e": _REMOVE_PRICE, "stock price": _REMOVE_PRICE,
    "share price": _REMOVE_PRICE, "shares rose": _REMOVE_PRICE, "shares fell": _REMOVE_PRICE,
    "opportunities": '"prospects"', "recommended": '"proposed" or "advised"',
    "recommends": '"proposed" or "advised"', "strong buy": _REMOVE_PRICE,
    "upgrade": "remove; the review does not cover analyst actions",
    "downgrade": "remove; the review does not cover analyst actions",
    "overweight": _REMOVE_PRICE, "underweight": _REMOVE_PRICE, "top pick": _REMOVE_PRICE,
    "portfolio": 'name the business ("product range", "loan book") or remove',
}


def hint_for(word: str) -> str:
    """The retry hint for a word ``find_banned`` returned. A missing key is a bug a test catches."""
    return RETRY_HINTS[word.lower()]
