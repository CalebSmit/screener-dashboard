"""SEC access for the second opinion (plan/second-opinion/BUILD-SPEC.md 4.1-4.2).

A thin wrapper over the repo's own ``insider_activity.Edgar`` client. It adds pacing for the
Archive host, one pause on a refusal and then a stop, and a cache by accession. Raw documents are
kept gzip-compressed: a 10-K is several megabytes of HTML and the cache is kept forever.
"""

import gzip
import html as _html
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import atomic, paths, settings

ARCHIVE_HOST = "www.sec.gov"
SUBMISSIONS_FRESH_HOURS = 12          # "once per night per CIK": a second run the same night reuses it
MIN_BUDGET_FOR_PAUSE_S = 20 * 60
ORIGINAL_10K = ("10-K", "10-KT")
NT_FORMS = ("NT 10-K", "NT 10-Q", "NT 10-K/A", "NT 10-Q/A")
MONTH_DAYS = 365.25 / 12
COMPARISON_TOLERANCE_DAYS = 20
PREPARED_MIN_CHARS = 1_000
_PREPARED = re.compile(settings.PREPARED_REMARKS_PATTERN, re.IGNORECASE)
_QA_HEADING = re.compile(r"(?im)^\s*(question[- ]and[- ]answer|q\s*&\s*a)\b")
NO_READABLE_EXHIBIT = "code: an earnings exhibit had no readable text (images only)"
NO_COMPARISON = "code: no comparison filing a year earlier"


class SecRefused(Exception):
    """SEC traffic has stopped for the night; the caller works from the cache."""


def user_agent() -> str | None:
    """The SEC contact identity, or None. Never printed, logged or written anywhere."""
    import insider_activity
    ua = insider_activity.user_agent()
    if ua:
        return ua
    try:
        ua = (paths.SHARED_ROOT / "data" / "sec" / "user_agent.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return ua if "@" in ua else None


def _body(response) -> str:
    """The response as text. EDGAR sends no charset for most filings, and the HTTP library then
    guesses Latin-1, which turns a curly apostrophe into a control character; filings are UTF-8
    or Windows-1252."""
    raw = getattr(response, "content", None)
    if not isinstance(raw, (bytes, bytearray)):
        return response.text
    try:
        return bytes(raw).decode("utf-8")
    except UnicodeDecodeError:
        return bytes(raw).decode("cp1252", errors="replace")


def _status_of(exc) -> int | None:
    return getattr(getattr(exc, "response", None), "status_code", None)


def nodash(accession: str) -> str:
    return accession.replace("-", "")


def document_url(cik, accession: str, filename: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{nodash(accession)}/{filename}"


def headers_url(cik, accession: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{nodash(accession)}/{accession}-index-headers.html"


def index_url(cik, accession: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{nodash(accession)}/{accession}-index.htm"


class Client:
    """One night's SEC session: paced, refusal-aware, cache first.

    ``http`` is anything with ``get(url)`` returning an object with ``.text`` and raising an error
    whose ``.response.status_code`` is the HTTP status (``insider_activity.Edgar`` does). With no
    identity and no ``http`` handed in, no request is ever made.
    """

    def __init__(self, http=None, *, cache_dir=None, clock=time.monotonic, sleep=time.sleep,
                 now=lambda: datetime.now(timezone.utc), time_left=None, log=None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else paths.CACHE_DIR
        self.identity_missing = False
        if http is None:
            ua = user_agent()
            if ua is None:
                self.identity_missing = True
            else:
                import insider_activity
                http = insider_activity.Edgar(ua)
        self.http = http
        self._clock, self._sleep, self._now = clock, sleep, now
        self._time_left = time_left          # seconds left in the night's budget, or None = plenty
        self._log = log or (lambda msg: None)
        self._last_archive = None
        self.requests = 0
        self.archive_requests = 0
        self.refused = False                 # a 403 (or a surviving 429) was seen
        self.stopped = False                 # a second refusal: no more SEC traffic tonight
        self._paused_once = False
        self.not_found: list[str] = []
        self.failed: list[str] = []
        self._subs: dict = {}

    @property
    def stopped_early(self) -> str | None:
        if self.identity_missing:
            return "sec_identity_missing"
        return "sec_refused" if self.stopped else None

    # ------------------------------------------------------------------ the one request path
    def _request(self, url: str):
        if self.http is None or self.stopped:
            raise SecRefused(self.stopped_early or "sec_refused")
        if f"//{ARCHIVE_HOST}/" in url:
            if self._last_archive is not None:
                wait = settings.SEC_ARCHIVE_MIN_INTERVAL_S - (self._clock() - self._last_archive)
                if wait > 0:
                    self._sleep(wait)
            self._last_archive = self._clock()
            self.archive_requests += 1
        self.requests += 1
        return self.http.get(url)

    def get_text(self, url: str) -> str | None:
        """The body, or None for a 404 or a failed fetch. Raises ``SecRefused`` once traffic stops."""
        try:
            return _body(self._request(url))
        except SecRefused:
            raise
        except Exception as exc:  # noqa: BLE001 - every HTTP library raises its own
            status = _status_of(exc)
            if status in (403, 429):
                return self._refused(url)
            if status == 404:
                self.not_found.append(url)
                self._log(f"404 {url}")
                return None
            self.failed.append(url)
            self._log(f"failed {type(exc).__name__} {url}")
            return None

    def _refused(self, url: str) -> str | None:
        self.refused = True
        left = self._time_left() if self._time_left else None
        if self._paused_once or (left is not None and left < MIN_BUDGET_FOR_PAUSE_S):
            self.stopped = True
            raise SecRefused("sec_refused")
        self._paused_once = True
        self._log(f"SEC refused a request; pausing {settings.SEC_REFUSAL_PAUSE_S} s once")
        self._sleep(settings.SEC_REFUSAL_PAUSE_S)
        try:
            return _body(self._request(url))
        except Exception as exc:  # noqa: BLE001
            if _status_of(exc) in (403, 429):
                self.stopped = True
                raise SecRefused("sec_refused") from None
            self.failed.append(url)
            return None

    # ------------------------------------------------------------------ cache
    def _cached(self, path: Path, url: str, *, gz: bool = False) -> str | None:
        if path.exists():
            raw = path.read_bytes()
            return gzip.decompress(raw).decode("utf-8") if gz else raw.decode("utf-8")
        try:
            text = self.get_text(url)
        except SecRefused:
            return None
        if text is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_bytes(gzip.compress(text.encode("utf-8"), 6) if gz else text.encode("utf-8"))
        os.replace(tmp, path)
        return text

    def headers(self, cik, accession: str) -> str | None:
        return self._cached(self.cache_dir / "headers" / f"{nodash(accession)}.txt", headers_url(cik, accession))

    def document(self, cik, accession: str, filename: str) -> str | None:
        """A primary document or exhibit, raw, cached forever by accession (gzip on disk)."""
        if not filename:
            return None
        path = self.cache_dir / "docs" / str(int(cik)) / nodash(accession) / (filename + ".gz")
        return self._cached(path, document_url(cik, accession, filename), gz=True)

    def submissions(self, cik) -> dict | None:
        cik = int(cik)
        if cik in self._subs:
            return self._subs[cik]
        path = self.cache_dir / "submissions" / f"CIK{cik:010d}.json"
        cached = None
        if path.exists():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                cached = None
        data = None
        fresh = False
        if cached:
            try:
                age = self._now() - datetime.fromisoformat(cached["fetched_at_utc"])
                fresh = age < timedelta(hours=SUBMISSIONS_FRESH_HOURS)
            except (KeyError, ValueError, TypeError):
                fresh = False
        if not fresh:
            try:
                text = self.get_text(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
            except SecRefused:
                text = None
            if text:
                try:
                    data = json.loads(text)
                    atomic.write_json_atomic(path, {"fetched_at_utc": self._now().isoformat(), "data": data},
                                             indent=None)
                except ValueError:
                    data = None
        if data is None and cached:
            data = cached.get("data")
        self._subs[cik] = data
        return data


# ---------------------------------------------------------------------- CIK
def normalise(ticker: str) -> str:
    return ticker.upper().replace(".", "-")


def cik_for(ticker: str, client: Client | None = None, *, root=None) -> int | None:
    t = normalise(ticker)
    root = Path(root) if root is not None else paths.SHARED_ROOT
    try:
        ciks = json.loads((root / "data" / "universe_history" / "ticker_ciks.json").read_text(encoding="utf-8"))["ciks"]
        got = ciks.get(t) or ciks.get(ticker)
        if got:
            return int(got)
    except (OSError, ValueError, KeyError):
        pass
    try:
        import insider_activity
        return insider_activity.ticker_map(None).get(t)      # the cached map only; this job never refreshes it
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------- submissions -> filings
def filings(sub: dict | None) -> list[dict]:
    """``filings.recent``'s parallel arrays as one dict per filing, newest first as SEC lists them."""
    recent = ((sub or {}).get("filings") or {}).get("recent") or {}
    n = len(recent.get("accessionNumber") or [])

    def col(name):
        v = recent.get(name) or []
        return v if len(v) == n else [""] * n
    out = []
    for i in range(n):
        items = [x.strip() for x in str(col("items")[i] or "").split(",") if x.strip()]
        out.append({"accession": recent["accessionNumber"][i], "form": str(col("form")[i] or "").strip(),
                    "filed": str(col("filingDate")[i] or "")[:10], "report": str(col("reportDate")[i] or "")[:10],
                    "accepted": str(col("acceptanceDateTime")[i] or ""), "primary": col("primaryDocument")[i] or "",
                    "items": items})
    return out


def _as_date(v) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v)[:10])


def _on_or_before(f: dict, as_of) -> bool:
    if isinstance(as_of, datetime) and f.get("accepted"):
        try:
            acc = datetime.fromisoformat(f["accepted"].replace("Z", "+00:00"))
            ref = as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
            return acc <= ref
        except ValueError:
            pass
    return bool(f.get("filed")) and _as_date(f["filed"]) <= _as_date(as_of)


def _within(f: dict, as_of, months: float) -> bool:
    return (_as_date(as_of) - _as_date(f["filed"])).days <= months * MONTH_DAYS


@dataclass
class Selection:
    tenk: dict | None = None
    prior_tenk: dict | None = None
    tenk_amended: str | None = None       # the newest 10-K/A's filing date, as information only
    tenq: dict | None = None
    comparison_tenq: dict | None = None
    release: dict | None = None           # the latest 8-K with Item 2.02
    eightks: list = field(default_factory=list)     # every 8-K in the last 24 months
    nts: list = field(default_factory=list)         # NT 10-K / NT 10-Q (and /A), 24 months
    uploads: list = field(default_factory=list)     # UPLOAD, 12 months
    corresp: list = field(default_factory=list)     # CORRESP, 12 months (never fetched)
    data_gaps: list = field(default_factory=list)
    visible: list = field(default_factory=list)     # every filing on or before as_of


def comparison_for(scored: dict, visible: list) -> dict | None:
    """4.2 rule 5: the original filing of the same form whose report date is a year earlier, +-20 days."""
    if not scored or not scored.get("report"):
        return None
    target = _as_date(scored["report"]) - timedelta(days=365)
    forms = ORIGINAL_10K if scored["form"] in ORIGINAL_10K else (scored["form"],)
    best = None
    for f in visible:
        if f["form"] not in forms or not f.get("report") or f["accession"] == scored["accession"]:
            continue
        off = abs((_as_date(f["report"]) - target).days)
        if off <= COMPARISON_TOLERANCE_DAYS and (best is None or off < best[0]):
            best = (off, f)
    return best[1] if best else None


def select(all_filings: list, as_of) -> Selection:
    """Which documents a read uses (4.2). ``as_of`` is a date, or a datetime for an acceptance cut."""
    vis = sorted((f for f in all_filings if f.get("filed") and _on_or_before(f, as_of)),
                 key=lambda f: (f["filed"], f.get("accepted", ""), f["accession"]), reverse=True)
    s = Selection(visible=vis)
    tenks = [f for f in vis if f["form"] in ORIGINAL_10K]
    if tenks:
        s.tenk = tenks[0]
        s.prior_tenk = comparison_for(s.tenk, vis) or (tenks[1] if len(tenks) > 1 else None)
        amended = [f["filed"] for f in vis if f["form"] in ("10-K/A", "10-KT/A") and f["filed"] >= s.tenk["filed"]]
        s.tenk_amended = max(amended) if amended else None
    tenqs = [f for f in vis if f["form"] == "10-Q" and (s.tenk is None or f["filed"] > s.tenk["filed"])]
    if tenqs:
        s.tenq = tenqs[0]
        s.comparison_tenq = comparison_for(s.tenq, vis)
    scored = s.tenq or s.tenk
    if scored is not None and (s.comparison_tenq if s.tenq else s.prior_tenk) is None:
        s.data_gaps.append(NO_COMPARISON)
    s.release = next((f for f in vis if f["form"] == "8-K" and "2.02" in f["items"]), None)
    s.eightks = [f for f in vis if f["form"] == "8-K" and _within(f, as_of, 24)]
    s.nts = [f for f in vis if f["form"] in NT_FORMS and _within(f, as_of, 24)]
    s.uploads = [f for f in vis if f["form"] == "UPLOAD" and _within(f, as_of, 12)]
    s.corresp = [f for f in vis if f["form"] == "CORRESP" and _within(f, as_of, 12)]
    return s


# ---------------------------------------------------------------------- the headers page
_DOC = re.compile(r"<DOCUMENT>(.*?)(?=<DOCUMENT>|</SEC-DOCUMENT>|\Z)", re.S)


def _tag(block: str, name: str) -> str:
    m = re.search(rf"<{name}>([^\n<]*)", block)
    return m.group(1).strip() if m else ""


def parse_headers(text: str | None) -> dict:
    """Registrants (CIKs and names, in the order filed) and the document list of one filing."""
    import sec_fundamentals
    if not text:
        return {"ciks": [], "names": [], "documents": []}
    plain = _html.unescape(text)
    names = []
    for block in re.split(r"<FILER>", plain)[1:]:
        m = re.search(r"(?:COMPANY CONFORMED NAME:|<CONFORMED-NAME>)\s*([^\n<]+)", block)
        if m:
            names.append(m.group(1).strip())
    docs = [{"type": _tag(b, "TYPE").upper(), "filename": _tag(b, "FILENAME"), "description": _tag(b, "DESCRIPTION")}
            for b in _DOC.findall(plain)]
    return {"ciks": sec_fundamentals.filing_registrants(text), "names": names,
            "documents": [d for d in docs if d["filename"]]}


def release_exhibit(documents: list) -> dict | None:
    """The earnings release of an Item 2.02 8-K: EX-99.1, or a lone EX-99."""
    for want in ("EX-99.1", "EX-99"):
        for d in documents:
            if d["type"] == want:
                return d
    return None


def _exhibit_number(doc_type: str) -> str:
    return doc_type[3:] if doc_type.startswith("EX-") else doc_type


def cut_qa(text: str) -> tuple[str, int | None]:
    """Drop everything from a question-and-answer heading on: analysts' words are not the company's."""
    m = _QA_HEADING.search(text)
    if not m:
        return text, None
    return text[:m.start()].rstrip(), m.start(1)


def prepared_remarks(documents: list, read_text) -> tuple[dict | None, list[str]]:
    """4.2 rule 6: the first exhibit after EX-99.1 that reads as management's prepared remarks.

    ``read_text(filename) -> str | None`` returns the exhibit's cleaned text. Returns the record
    ``{exhibit, filename, description, matched_on, chars, qa_cut_at, text}`` (or None) and data gaps.
    An exhibit is fetched only when its description matches or it is an HTML exhibit worth a look.
    """
    gaps: list[str] = []
    after = False
    for d in documents:
        if d["type"] in ("EX-99.1", "EX-99"):
            after = True
            continue
        if not after or not re.fullmatch(r"EX-99\.\d+", d["type"]):
            continue
        by_description = bool(_PREPARED.search(d["description"] or ""))
        if not d["filename"].lower().endswith((".htm", ".html", ".txt")):
            if by_description and NO_READABLE_EXHIBIT not in gaps:
                gaps.append(NO_READABLE_EXHIBIT)
            continue
        text = read_text(d["filename"]) or ""
        matched = "description" if by_description else ("text" if _PREPARED.search(text[:2000]) else None)
        if matched is None:
            continue
        if len(text) < PREPARED_MIN_CHARS:
            if NO_READABLE_EXHIBIT not in gaps:
                gaps.append(NO_READABLE_EXHIBIT)
            continue
        body, cut_at = cut_qa(text)
        return ({"exhibit": _exhibit_number(d["type"]), "filename": d["filename"], "description": d["description"],
                 "matched_on": matched, "chars": len(body), "qa_cut_at": cut_at, "text": body}, gaps)
    return None, gaps
