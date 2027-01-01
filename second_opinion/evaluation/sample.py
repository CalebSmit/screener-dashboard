"""Which filings are scored, and by which setup (EVALUATION-SPEC.md 4.1, 5). All from sha256."""

import hashlib

DEBATE_N = 300
PLAIN_X3_N = 150
DEBATE_FRACTION = 0.2
WINDOW_START = "2026-07-01"
WINDOW_END = "2026-11-30"


def hash_key(accession: str) -> str:
    return hashlib.sha256(str(accession).encode("utf-8")).hexdigest()


def debate_sample(accessions, n: int = DEBATE_N) -> list[str]:
    """The ``n`` accessions with the smallest hash, in hash order."""
    return sorted(set(accessions), key=hash_key)[:n]


def plain_x3_sample(accessions, n: int = PLAIN_X3_N) -> list[str]:
    """The first ``n`` of the debate sample in hash order."""
    return debate_sample(accessions)[:n]


def in_debate_arm(accession: str, fraction: float = DEBATE_FRACTION) -> bool:
    """Test 2's random fifth."""
    return int(hash_key(accession)[:8], 16) / 2 ** 32 < fraction


def eligible(filings_by_ticker: dict, members_on, start: str = WINDOW_START, end: str = WINDOW_END) -> list[dict]:
    """Original 10-Qs accepted in the window by a company that was a member on the acceptance date.

    ``filings_by_ticker``: ``{ticker: [edgar.filings rows]}``. ``members_on(iso_date) -> set``.
    """
    out = []
    for ticker in sorted(filings_by_ticker):
        for f in filings_by_ticker[ticker]:
            day = str(f.get("accepted") or "")[:10]
            if f.get("form") != "10-Q" or not (start <= day <= end):
                continue
            if ticker in members_on(day):
                out.append(dict(f, ticker=ticker))
    return out


def work_order(filings: list[dict]) -> list[dict]:
    """The debate sample first, then the rest; oldest acceptance first within each group."""
    debate = set(debate_sample(f["accession"] for f in filings))
    key = lambda f: (f["accession"] not in debate, str(f.get("accepted") or ""), f["accession"])   # noqa: E731
    return sorted(filings, key=key)
