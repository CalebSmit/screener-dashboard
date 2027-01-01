"""Helpers for the night runner's tests. Not a test module: no network, no real clock, no CLI."""

import dataclasses
import json
from datetime import datetime, timedelta, timezone

from second_opinion import llm, nightly, paths
from tests import so_read
from tests.so_fakes import TICKER

NOW = datetime(2026, 12, 30, 3, 15, tzinfo=timezone.utc)


def dirs(tmp_path, monkeypatch):
    """Point every path the night writes at ``tmp_path``."""
    data = tmp_path / "so"
    for name, value in (("DATA_DIR", data), ("LATEST", data / "latest.json"), ("STATUS_DIR", data / "status"),
                        ("EVENTS_DIR", data / "events"), ("EVAL_DIR", data / "eval"),
                        ("CACHE_DIR", data / "cache"), ("VINTAGES_DIR", data / "vintages"),
                        ("RUNS_DIR", data / "runs"), ("USAGE_MARKER", tmp_path / "logs" / ".usage-limited"),
                        ("LOCK", tmp_path / "logs" / ".second-opinion.lock")):
        monkeypatch.setattr(paths, name, value)
    (data / "status").mkdir(parents=True)
    return data


def top(tickers, start=1) -> dict:
    rows = [{"Ticker": t, "Company": f"{t} Holdings, Inc.", "Sector": "Utilities", "Composite": 80.0 - i, "Rank": start + i}
            for i, t in enumerate(tickers)]
    return nightly.top_list({"kpis": {"run_id": "run-abc", "run_timestamp": "2026-12-30T02:00:03"},
                             "table_data": rows, "stock_detail": {}})


def as_ticker(b, ticker, **over):
    return dataclasses.replace(b, ticker=ticker, **over)


def answers(b, tickers, over=None) -> dict:
    """An eleven-call read's answers for each ticker; ``over`` is ``{(label, ticker, attempt): answer}``."""
    out = {}
    for (label, _t, attempt), answer in so_read.responses(b).items():
        for t in tickers:
            out[(label, t, attempt)] = answer
    out.update(over or {})
    return out


class Night:
    """One fake night: ``run()`` returns the exit code; the files are under ``data``."""

    def __init__(self, tmp_path, monkeypatch, b, tickers, *, over=None, headlines=None, now=NOW):
        self.data = dirs(tmp_path, monkeypatch) if paths.DATA_DIR.name != "so" else paths.DATA_DIR
        self.b, self.tickers, self.now = b, list(tickers), now
        self.builds = {t: as_ticker(b, t) for t in self.tickers}
        self.client = llm.FakeClient(answers(b, self.tickers, over))
        self.headlines = headlines or {}
        self.news_asked = []
        self.events_asked, self.records = [], {}
        self.out = []

    def build(self, ticker, as_of, previous_metrics=None):
        got = self.builds[ticker]
        if isinstance(got, Exception):
            raise got
        return got

    def events(self, tickers, **kw):
        """Stage A2 with nothing found; a test that wants records sets ``self.records``."""
        self.events_asked.append((list(tickers), kw))
        return {"by_ticker": {t: dict(self.records.get(t) or {"records": [], "records_checked": {}}) for t in tickers},
                "log": {"requests": 0, "refusals": 0, "new": 0, "merged": 0, "shown": 0, "not_checked": []}}

    def fetch(self, ticker, company):
        self.news_asked.append(ticker)
        return self.headlines.get(ticker, [])

    def run(self, **kw):
        args = dict(client=self.client, build=self.build, news_fetch=self.fetch, facts_for=lambda t: None,
                    events=self.events,
                    top=top(self.tickers), now=lambda: self.now, out=self.out.append, local={}, sleep=lambda s: None)
        args.update(kw)
        return nightly.run(**args)

    def later(self, **delta):
        self.now = self.now + timedelta(**delta)
        self.client.calls.clear()
        return self

    def latest(self):
        return json.loads(paths.LATEST.read_text(encoding="utf-8"))

    def status(self):
        return json.loads((paths.STATUS_DIR / "last_run.json").read_text(encoding="utf-8"))

    def run_json(self):
        return json.loads((paths.RUNS_DIR / self.status()["run_id"] / "run.json").read_text(encoding="utf-8"))

    def reasons(self):
        return {s["ticker"]: s["reason"] for s in self.run_json()["selection"]}


def headline(n=1, title=None, outlet="reuters.com", date="2026-12-28"):
    return {"url": f"https://www.{outlet}/story-{n}", "title": title or f"Regulator opens a review of the utility, part {n}",
            "date": date, "outlet": outlet}


def news_answer(n=1, **over):
    item = {"about_this_company": True, "already_in_filings": False, "category": "regulatory_or_legal",
            "injection_or_promotional": False, "repackaged_old_news": False}
    item.update(over)
    return {"items": [dict(item, news_id=f"N{i:02d}") for i in range(1, n + 1)]}


assert TICKER
