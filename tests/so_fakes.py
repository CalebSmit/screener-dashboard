"""Fakes for the second opinion's SEC layer: a filing list, an HTTP stand-in and a clock.

Not a test module. Nothing here touches the network, the real clock or the real cache.
"""

from pathlib import Path

FIX = Path(__file__).parent / "fixtures" / "second_opinion"
CIK = 111111
AS_OF = "2026-12-29"

# accession, form, filed, report, items, primary document
ROWS = [
    ("0000111111-26-000060", "4", "2026-12-01", "", "", "form4.xml"),
    ("0000111111-26-000055", "8-K", "2026-12-10", "2026-12-10", "7.01,9.01", "k701.htm"),
    ("0000111111-26-000052", "8-K", "2026-11-20", "2026-11-18", "5.02", "k502.htm"),
    ("0000111111-26-000050", "NT 10-Q", "2026-11-12", "2026-09-30", "", "nt.htm"),
    ("0000111111-26-000048", "10-Q", "2026-11-05", "2026-09-30", "", "q3.htm"),
    ("0000111111-26-000047", "8-K", "2026-11-04", "2026-11-04", "2.02,9.01", "k202.htm"),
    ("0000111111-26-000040", "UPLOAD", "2026-09-15", "", "", "letter.htm"),
    ("0000111111-26-000039", "CORRESP", "2026-08-20", "", "", "reply.htm"),
    ("0000111111-26-000035", "8-K", "2026-08-10", "2026-08-10", "8.01", "k801.htm"),
    ("0000111111-26-000030", "10-Q", "2026-08-06", "2026-06-30", "", "q2.htm"),
    ("0000111111-26-000012", "10-K/A", "2026-03-20", "2025-12-31", "", "ka.htm"),
    ("0000111111-26-000007", "10-K", "2026-02-19", "2025-12-31", "", "primary.htm"),
    ("0000111111-25-000070", "8-K", "2025-12-15", "2025-12-15", "4.02", "k402.htm"),
    ("0000111111-25-000048", "10-Q", "2025-11-06", "2025-09-30", "", "q3_2025.htm"),
    ("0000111111-25-000007", "10-K", "2025-02-20", "2024-12-31", "", "tenk_2024.htm"),
    ("0000111111-24-000090", "8-K", "2024-11-01", "2024-11-01", "4.02", "k402_old.htm"),
]


def submissions(rows=ROWS, name="Northfield Power Holdings, Inc.") -> dict:
    """SEC's shape: ``filings.recent`` as parallel arrays."""
    recent = {"accessionNumber": [r[0] for r in rows], "form": [r[1] for r in rows],
              "filingDate": [r[2] for r in rows], "reportDate": [r[3] for r in rows],
              "acceptanceDateTime": [r[2] + "T16:15:03.000Z" for r in rows],
              "items": [r[4] for r in rows], "primaryDocument": [r[5] for r in rows]}
    return {"cik": str(CIK), "name": name, "filings": {"recent": recent, "files": [{"name": "never-paged.json"}]}}


class HttpError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.response = type("R", (), {"status_code": status})()


class FakeHttp:
    """``pages`` maps a URL to its text, or to an int status to raise, or to a list consumed in order."""

    def __init__(self, pages=None):
        self.pages = dict(pages or {})
        self.calls: list[str] = []

    def get(self, url):
        self.calls.append(url)
        v = self.pages.get(url, 404)
        if isinstance(v, list):
            v = v.pop(0) if len(v) > 1 else v[0]
        if isinstance(v, int):
            raise HttpError(v)
        return type("Resp", (), {"text": v, "content": v.encode("utf-8")})()


class Clock:
    """A clock that only moves when something sleeps."""

    def __init__(self):
        self.t = 1000.0
        self.sleeps: list[float] = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def headers_page(documents, registrants=(("Northfield Power Holdings, Inc.", CIK),)) -> str:
    """An ``-index-headers.html`` page in EDGAR's escaped SGML."""
    out = ["<html><body><pre>", "&lt;SEC-HEADER&gt;"]
    for name, cik in registrants:
        out += ["&lt;FILER&gt;", "&lt;COMPANY-DATA&gt;", f"&lt;CONFORMED-NAME&gt;{name}", f"&lt;CIK&gt;{cik:010d}",
                "&lt;/COMPANY-DATA&gt;", "&lt;/FILER&gt;"]
    out.append("&lt;/SEC-HEADER&gt;")
    for n, (typ, filename, description) in enumerate(documents, 1):
        out += ["&lt;DOCUMENT&gt;", f"&lt;TYPE&gt;{typ}", f"&lt;SEQUENCE&gt;{n}", f"&lt;FILENAME&gt;{filename}",
                f"&lt;DESCRIPTION&gt;{description}", "&lt;/DOCUMENT&gt;"]
    out.append("</pre></body></html>")
    return "\n".join(out)


def fixture(name: str) -> str:
    return (FIX / name / "primary.htm").read_text(encoding="utf-8")


def para(words: int, seed: str) -> str:
    return " ".join(f"{seed}{i}" for i in range(words))


def page(*blocks: str) -> str:
    return "<html><body>" + "".join(f"<p>{b}</p>" for b in blocks) + "</body></html>"


# ---------------------------------------------------------------------- one fixture night
TICKER = "NFP"
ARCHIVE = f"https://www.sec.gov/Archives/edgar/data/{CIK}/"
REMARKS = ("Prepared remarks of the Chief Financial Officer\n\n" + para(260, "remark")
           + "\n\nQuestion-and-Answer Session\n\nAnalyst: and next year? " + para(40, "answer"))
LINKS = {
    "researched": "2026-12-14", "about": "fixture", "industries": {},
    "stocks": {TICKER: {"links": [
        {"driver": "natural gas", "key": "natgas", "role": "tied",
         "why": "It recovers the cost of the gas it buys for customers and earns no margin on it.",
         "source": "https://www.sec.gov/x", "source_name": "Northfield Power 10-K (fiscal 2025)",
         "evidence": "gas costs are recovered from customers", "second_reader": "agrees", "seen": "2026-12-14"},
        {"driver": "purchased power", "key": "power", "role": "buys",
         "why": "Electricity bought for customers is about 30% of operating cost.",
         "source": "https://www.sec.gov/x", "source_name": "Northfield Power 10-K (fiscal 2025)",
         "evidence": "purchased power was 30% of operating expenses", "second_reader": "agrees",
         "seen": "2026-12-14"}]}},
    "checked": {"NOLINK": "its filing names no commodity"}, "dropped": {}, "second_reader": {},
}
PUBLISHED = {"kpis": {"run_timestamp": "2026-12-29T01:04:07", "revenue_source": {"left_out": {}}},
             "table_data": [{"Ticker": TICKER, "Company": "Northfield Power Holdings", "Sector": "Utilities",
                             "Composite": 71.2, "Rank": 3}],
             "stock_detail": {TICKER: {}}}


def _dir(acc):
    return ARCHIVE + acc.replace("-", "") + "/"


def night_pages() -> dict:
    """Every URL a build of the fixture company asks for, mapped to its text."""
    import json
    two = (("Northfield Power Holdings, Inc.", CIK), ("Northfield Power Company of New York, Inc.", 222222))
    pages = {f"https://data.sec.gov/submissions/CIK{CIK:010d}.json": json.dumps(submissions())}
    docs = {"0000111111-26-000007": ("primary.htm", fixture("tenk")),
            "0000111111-25-000007": ("tenk_2024.htm", fixture("prior_tenk")),
            "0000111111-26-000048": ("q3.htm", fixture("tenq")),
            "0000111111-25-000048": ("q3_2025.htm", fixture("tenq").replace("storm", "weather")),
            "0000111111-26-000047": ("k202.htm", page("Item 2.02 Results of Operations. See Exhibit 99.1.")),
            "0000111111-26-000055": ("k701.htm", page("Item 7.01. The company received a warning letter from the agency.")),
            "0000111111-26-000052": ("k502.htm", page("The Chief Financial Officer resigned effective immediately.")),
            "0000111111-26-000050": ("nt.htm", page("More time is needed to complete the audit.")),
            "0000111111-26-000040": ("letter.htm", page("Please tell us how you applied ASC 606.")),
            "0000111111-26-000035": ("k801.htm", page("Item 8.01. A dividend was declared."))}
    for acc, (name, text) in docs.items():
        pages[_dir(acc) + name] = text
    pages[_dir("0000111111-26-000047") + "ex991.htm"] = fixture("release")
    pages[_dir("0000111111-26-000047") + "ex992.htm"] = page(*REMARKS.split("\n\n"))
    pages[_dir("0000111111-26-000047") + "slides.htm"] = page("Slide 1")
    pages[_dir("0000111111-26-000055") + "ex991.htm"] = page("Investor day slides.")

    def hdr(acc, documents, registrants=two[:1]):
        pages[f"{_dir(acc)}{acc}-index-headers.html"] = headers_page(documents, registrants)
    hdr("0000111111-26-000048", [("10-Q", "q3.htm", "10-Q")], two)
    hdr("0000111111-26-000047", [("8-K", "k202.htm", "8-K"), ("EX-99.1", "ex991.htm", "PRESS RELEASE"),
                                 ("EX-99.2", "ex992.htm", "CFO Commentary"), ("EX-99.3", "slides.htm", "Slides")])
    hdr("0000111111-26-000055", [("8-K", "k701.htm", "8-K"), ("EX-99.1", "ex991.htm", "Slides")])
    return pages


def night(tmp_path, pages=None):
    """``(client, http, kwargs)`` for ``pack.build_full(TICKER, AS_OF, mode, client=client, **kwargs)``."""
    import json
    from datetime import datetime, timezone

    import pandas as pd

    from second_opinion import edgar
    http, clock = FakeHttp(night_pages() if pages is None else pages), Clock()
    client = edgar.Client(http, cache_dir=tmp_path / "cache", clock=clock.now, sleep=clock.sleep,
                          now=lambda: datetime(2026, 12, 29, 20, 0, tzinfo=timezone.utc))
    root = tmp_path / "shared"
    (root / "data" / "universe_history").mkdir(parents=True, exist_ok=True)
    (root / "data" / "universe_history" / "ticker_ciks.json").write_text(
        json.dumps({"ciks": {TICKER: CIK}}), encoding="utf-8")
    (root / "industry_links.json").write_text(json.dumps(LINKS, indent=1), encoding="utf-8")
    rows = [{"ticker": TICKER, "concept": "NetIncomeLoss", "start": "2026-07-01", "end": "2026-09-30",
             "filed": "2026-11-05", "form": "10-Q", "fp": "Q3", "val": 150e6},
            {"ticker": TICKER, "concept": "NetIncomeLoss", "start": "2025-07-01", "end": "2025-09-30",
             "filed": "2025-11-06", "form": "10-Q", "fp": "Q3", "val": 120e6}]
    df = pd.DataFrame(rows)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    insider = {TICKER: {"cik": CIK, "checked": "2026-12-29", "filings": {}}}
    return client, http, {"published": PUBLISHED, "facts_df": df, "insider_cache": insider, "links": LINKS,
                          "root": root}
