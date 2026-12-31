"""News headlines, screened and never shown (BUILD-SPEC.md 10.2).

Code asks GDELT for headlines from an allowlist of outlets, drops analyst and share-price
headlines, and hands at most 20 to one small model call that only fills fields. The page gets one
code-written line per company. A headline's own words never reach the page, a pack or a score,
and news never causes a reread.
"""

import difflib
import hashlib
import json
import re
import time
from datetime import datetime
from urllib.parse import quote, urlencode

from . import atomic, llm, models, paths, prompting, settings, words

API = "https://api.gdeltproject.org/api/v2/doc/doc"
RETRY_WAIT_S = 30
DEDUPE_RATIO = 0.85
BUSINESS_EXCERPT_CHARS = 1_500
DIGEST_ROWS = 12
_SUFFIX = re.compile(r",?\s+(Inc|Corp|Co|plc|Ltd)\.?$", re.I)
_DROP = re.compile(r"upgrade|downgrade|price target|target price|rating|analyst|outperform|underperform|overweight"
                   r"|underweight|buy|sell|stock to|stocks to|shares (rise|fall|jump|drop|slide|soar)", re.I)
SKIP_CATEGORIES = ("not_material", "market_move_only")
PHRASES = {
    "regulatory_or_legal": "a regulatory or legal development about the company",
    "earnings_or_guidance": "a results or company-outlook report",
    "deal": "a merger, acquisition or divestiture report",
    "leadership": "a leadership change report",
    "operations_or_product": "an operations or product event",
    "financing": "a financing or capital report",
    "labor_or_supply": "a labor or supply disruption report",
    "other_material": "another material event",
}
IN_FILINGS = "Also in the filings read."
NOT_IN_FILINGS = "Not in the filings read; not weighed."
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
assert set(PHRASES) | set(SKIP_CATEGORIES) == set(models.NEWS_CATEGORIES)


def short_name(company: str) -> str:
    name = (company or "").strip()
    while True:
        cut = _SUFFIX.sub("", name).strip().rstrip(",")
        if cut == name:
            return name
        name = cut


def query(ticker: str, company: str) -> str:
    """The allowlist query. A ticker that is a common word uses the full legal name, with the
    ticker in quotes as an alternative."""
    domains = " OR ".join(f"domainis:{d}" for d in settings.NEWS_DOMAINS)
    if ticker in settings.NEWS_COMMON_WORD_TICKERS:
        who = f'("{company.strip()}" OR "{ticker}")'
    else:
        who = f'"{short_name(company)}"'
    return f"{who} sourcelang:english ({domains})"


def url_for(ticker: str, company: str) -> str:
    return API + "?" + urlencode({"query": query(ticker, company), "mode": "ArtList", "format": "json",
                                  "maxrecords": 50, "timespan": "14d", "sort": "DateDesc"}, quote_via=quote)


def parse(body: str) -> list[dict] | None:
    """The articles of a response, or None when the body is not the JSON GDELT promises (its
    errors arrive as plain text with status 200)."""
    try:
        data = json.loads(body)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("articles"), list):
        return None
    return data["articles"]


def _date(seen: str) -> str:
    s = re.sub(r"[^0-9]", "", seen or "")[:8]
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 else ""


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()


def clean(articles) -> list[dict]:
    """Allowlisted, not about analysts or the share price, deduped, newest first, at most 20."""
    rows = []
    for a in articles or []:
        title, url = (a.get("title") or "").strip(), (a.get("url") or "").strip()
        outlet = (a.get("domain") or "").lower().removeprefix("www.")
        if not title or not url or outlet not in settings.NEWS_DOMAINS or _DROP.search(title):
            continue
        rows.append({"url": url, "title": title, "date": _date(a.get("seendate")), "outlet": outlet})
    rows.sort(key=lambda r: r["date"], reverse=True)
    out, urls = [], set()
    for r in rows:
        n = _norm(r["title"])
        if r["url"] in urls or any(difflib.SequenceMatcher(None, n, _norm(o["title"])).ratio() >= DEDUPE_RATIO
                                    for o in out):
            continue
        urls.add(r["url"])
        out.append(r)
        if len(out) == settings.NEWS_MAX_PER_NAME:
            break
    return out


class Fetcher:
    """Serial requests, at least ``NEWS_GAP_S`` apart; one retry after 30 seconds, then the name
    is not checked tonight (``None``)."""

    def __init__(self, http=None, *, clock=time.monotonic, sleep=time.sleep):
        self.http, self.clock, self.sleep = http, clock, sleep
        self.requests = 0
        self.errors = 0
        self.gave_up = False
        self._failed_in_a_row = 0
        self._last = None

    def _get(self, url: str) -> str | None:
        if self.http is None:
            import requests
            self.http = requests.Session()
            self.http.headers["User-Agent"] = "second-opinion-news/1.0"
        if self._last is not None:
            wait = settings.NEWS_GAP_S - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self.requests += 1
        try:
            try:
                resp = self.http.get(url, timeout=20)
            except TypeError:                       # a test double with no timeout argument
                resp = self.http.get(url)
            status = getattr(resp, "status_code", 200)
            return resp.text if status == 200 else None
        except Exception:  # noqa: BLE001 - any transport failure is "not checked", never a crash
            return None
        finally:
            self._last = self.clock()

    def fetch(self, ticker: str, company: str) -> list[dict] | None:
        if self.gave_up:                            # the source refused several names in a row
            return None
        url = url_for(ticker, company)
        for attempt in (1, 2):
            body = self._get(url)
            articles = None if body is None else parse(body)
            if articles is not None:
                self._failed_in_a_row = 0
                return clean(articles)
            self.errors += 1
            if attempt == 1:
                self.sleep(RETRY_WAIT_S)
        self._failed_in_a_row += 1
        if self._failed_in_a_row >= settings.NEWS_GIVE_UP_AFTER:
            self.gave_up = True
        return None


# --- the cache: titles stay on this PC ------------------------------------------------------------

def day_path(ticker: str, day: str):
    return paths.CACHE_DIR / "news" / ticker / f"{day}.json"


def load_day(ticker: str, day: str) -> list[dict] | None:
    try:
        return json.loads(day_path(ticker, day).read_text(encoding="utf-8"))["headlines"]
    except (OSError, ValueError, KeyError):
        return None


def save_day(ticker: str, day: str, headlines: list[dict]) -> None:
    atomic.write_json_atomic(day_path(ticker, day), {"ticker": ticker, "date": day, "headlines": headlines})


def url_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def screened_path():
    return paths.CACHE_DIR / "news_screened.json"


def load_screened() -> dict:
    try:
        return json.loads(screened_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def unscreened(headlines, screened: dict) -> list[dict]:
    return [h for h in headlines or [] if url_key(h["url"]) not in screened]


# --- stage 0 -------------------------------------------------------------------------------------

def business_excerpt(built) -> str:
    for s in (getattr(built.pack, "source_map", None) or {}).values():
        if s.get("section") == "Item 1" and str(s.get("form", "")).startswith("10-K"):
            return s["text"][:BUSINESS_EXCERPT_CHARS]
    return "Not available."


def filings_digest(built) -> str:
    rows = sorted(getattr(built.selection, "visible", None) or [], key=lambda f: f.get("filed") or "", reverse=True)
    lines = []
    for f in rows:
        form = (f.get("form") or "").upper()
        if not form.startswith(("10-K", "10-Q", "8-K", "NT 10")):
            continue
        items = f.get("items") or ""
        items = ",".join(items) if isinstance(items, (list, tuple)) else items
        lines.append(f'{f.get("filed")} {form}' + (f" (items {items})" if items and form.startswith("8-K") else ""))
        if len(lines) == DIGEST_ROWS:
            break
    return "\n".join(lines) or "None listed."


def stage0_user(built, headlines) -> tuple[str, list[str]]:
    """The user message and the ids sent. The only place a headline's words go."""
    rows = [{"news_id": f"N{i:02d}", "date": h["date"], "outlet": h["outlet"], "title": h["title"]}
            for i, h in enumerate(headlines[:settings.NEWS_MAX_PER_NAME], 1)]
    text = prompting.fill(prompting.load("news_user.txt"), {
        "LEGAL_NAME": built.company, "TICKER": built.ticker, "BUSINESS_EXCERPT": business_excerpt(built),
        "FILINGS_DIGEST": filings_digest(built), "HEADLINES_JSON": json.dumps(rows, ensure_ascii=False, indent=1)})
    return text, [r["news_id"] for r in rows]


def screen(client, built, headlines, screened: dict, *, now_utc: str) -> dict:
    """One call (one retry) for a name's unscreened headlines; the answers go into ``screened``.
    Returns ``{"attempts", "ok", "failure", "results"}``. A usage limit or a sign-in problem raises."""
    todo = unscreened(headlines, screened)[:settings.NEWS_MAX_PER_NAME]
    out = {"attempts": 0, "ok": False, "failure": None, "results": []}
    if not todo:
        out["ok"] = True
        return out
    user, ids = stage0_user(built, todo)
    text = user
    for attempt in (1, 2):
        res = client.call(stage="news", model_alias=settings.MODEL_ALIASES["news"], effort=settings.EFFORT["news"],
                          system_prompt_path=prompting.prompt_path(prompting.SYSTEM_PROMPTS["news"]), schema=prompting.schema("news"),
                          user_text=text, timeout_s=settings.CALL_TIMEOUT_S, ticker=built.ticker, attempt=attempt)
        out["attempts"] += 1
        out["results"].append(res)
        if not res.ok:
            out["failure"] = res.failure
            continue
        try:
            models.validate("news", res.structured, {"news_ids": ids})
        except Exception as e:  # noqa: BLE001 - pydantic's error; the problem lines never repeat the answer
            out["failure"] = "invalid"
            text = user + "\n\n" + prompting.retry_previous_attempt(models.problems(e))
            continue
        by_id = {i["news_id"]: i for i in res.structured["items"]}
        for nid, h in zip(ids, todo):
            item = by_id[nid]
            screened[url_key(h["url"])] = {
                "screened_at": now_utc, "date": h["date"], "outlet": h["outlet"],
                **{k: item[k] for k in ("about_this_company", "already_in_filings", "category",
                                        "injection_or_promotional", "repackaged_old_news")}}
        out["ok"], out["failure"] = True, None
        return out
    return out


def save_screened(screened: dict) -> None:
    atomic.write_json_atomic(screened_path(), screened)


# --- the line ------------------------------------------------------------------------------------

def line(headlines, screened: dict) -> dict | None:
    """The one group the page may mention: ``{"date", "category", "outlets", "count",
    "already_in_filings"}``, or None. Nothing of a headline's text is in it."""
    groups: dict = {}
    for h in headlines or []:
        s = screened.get(url_key(h["url"]))
        if not s or not s["about_this_company"] or s["injection_or_promotional"] or s["repackaged_old_news"] \
                or s["category"] in SKIP_CATEGORIES:
            continue
        groups.setdefault(s["category"], []).append((h, s))
    if not groups:
        return None
    category, rows = max(groups.items(), key=lambda kv: (max(h["date"] for h, _s in kv[1]), len(kv[1])))
    outlets = sorted({h["outlet"] for h, _s in rows})
    return {"date": max(h["date"] for h, _s in rows), "category": category, "outlets": outlets,
            "count": len(outlets), "already_in_filings": any(s["already_in_filings"] for _h, s in rows)}


def line_text(news: dict | None) -> str | None:
    """The sentence the page shows, or None when there is none or it fails the word check."""
    if not news or news.get("category") not in PHRASES:
        return None
    try:
        d = datetime.strptime(news["date"], "%Y-%m-%d")
    except (TypeError, ValueError):
        return None
    n = news["count"]
    text = (f"News, {_MONTHS[d.month - 1]} {d.day}, {d.year}: {PHRASES[news['category']]} "
            f"({n} outlet{'' if n == 1 else 's'}). "
            f"{IN_FILINGS if news['already_in_filings'] else NOT_IN_FILINGS}")
    return None if words.find_banned(text) else text


assert llm  # the client protocol this module calls through
