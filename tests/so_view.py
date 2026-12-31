"""A fixture for the payload tests: a real fake night's ``latest.json`` and a 25-name ranking around it."""

import json
from datetime import datetime, timedelta

from second_opinion import paths

from tests import so_night, so_read

READ = ("AAA", "BBB", "CCC")
TICKERS = READ + tuple(f"F{i:02d}" for i in range(4, 28))          # 27 names; 25 are shown
DIMS = ("business_quality", "financial_strength", "risk_red_flags", "fundamental_momentum", "capital_allocation")


class Fixture:
    def __init__(self, tmp_path, monkeypatch, read=READ, tickers=TICKERS):
        self.b = so_read.build(tmp_path, monkeypatch)
        self.night = so_night.Night(tmp_path, monkeypatch, self.b, read)
        assert self.night.run() == 0
        self.latest_path = paths.LATEST
        # The shared fixture filing carries a hard flag; these tests start from a name with none.
        self.edit(lambda d: [e.update(flags=[]) for e in d["names"].values()])
        done = datetime.fromisoformat(self.latest()["finished_at_local"])
        self.run_ts = (done + timedelta(hours=3)).isoformat()
        self.run_day = self.run_ts[:10]
        self.table = [{"Ticker": t, "Company": f"{t} Holdings, Inc.", "Sector": "Utilities", "Composite": 90.0 - i,
                       "Rank": i + 1, "Value_Trap_Flag": False, "Growth_Trap_Flag": False} for i, t in enumerate(tickers)]
        self.detail = {t: {"price": 10.0 + i, "cat_scores": {"quality": 80.0, "growth": 50.0, "revisions": 40.0,
                                                               "investment": 20.0},
                           "earn": {"d": "2027-02-10", "est": False}} for i, t in enumerate(tickers)}

    def latest(self) -> dict:
        return json.loads(self.latest_path.read_text(encoding="utf-8"))

    def edit(self, fn) -> None:
        d = self.latest()
        fn(d)
        self.latest_path.write_text(json.dumps(d), encoding="utf-8")

    def runs(self, ticker, **scores) -> None:
        """``business_quality=("+2", "+2")`` and so on; a third value is a third run."""
        def fn(d):
            for dim, vals in scores.items():
                v = d["names"][ticker]["dimensions"][dim]
                v["run1"], v["run2"] = vals[0], vals[1]
                v["run3"] = vals[2] if len(vals) > 2 else None
        self.edit(fn)

    def all_runs(self, ticker, a, b=None) -> None:
        self.runs(ticker, **{d: (a, b or a) for d in DIMS})

    def payload(self, **kw):
        from second_opinion import view
        args = dict(history=(), enabled=True, links={})
        args.update(kw)
        return view.build_payload(self.latest_path, self.table, self.detail, self.run_ts, **args)
