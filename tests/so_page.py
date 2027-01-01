"""A built page with the second opinion's view on, for the browser tests.

The committed page has the view off, so these tests build their own: the root payloads as published,
and a second-opinion payload made from a fake night's reads laid over the published top names. Which
stock carries which case is decided here from the rows' own ranks; no test names a stock.
"""

import copy
import json
from pathlib import Path

from second_opinion import preview, view

from tests import so_view

ROOT = Path(__file__).resolve().parent.parent
DIMS = so_view.DIMS
SEC = "https://www.sec.gov/Archives/edgar/data/1/000000000026000001/x-index.htm"


def _runs(entry, **scores):
    for dim, vals in scores.items():
        v = entry["dimensions"][dim]
        v["run1"], v["run2"], v["run3"] = vals[0], vals[1], (vals[2] if len(vals) > 2 else None)


def _all(entry, a):
    _runs(entry, **{d: (a, a) for d in DIMS})


def build(tmp_path, monkeypatch, out: Path) -> dict:
    """Build the page into ``out``; returns what the tests need to know about it."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_run_health as health
    fx = so_view.Fixture(tmp_path, monkeypatch)
    data = health._parse_payload_file(ROOT / "dashboard_data.js")
    top = [r["Ticker"] for r in view.top_rows(data["table_data"])]
    assert len(top) == 25, f"the published page ranks {len(top)} names in its first 25"
    links = json.loads((ROOT / "industry_links.json").read_text(encoding="utf-8"))
    linked = next((t for t in top if ((links.get("stocks") or {}).get(t) or {}).get("links")), None)
    free = [t for t in top if t != linked]
    base = fx.latest()["names"]["AAA"]
    role = {"contested": free[0], "flag": free[1], "lower": free[2], "stale": free[3], "records": free[4],
            "due": free[5], "failed": free[6], "higher": free[-1]}          # the last of the 25 has room to rise
    if linked:
        role["linked"] = linked
    names = {}
    for key, t in role.items():
        e = copy.deepcopy(base)
        e.update(ticker=t, flags=[], previous=None)
        names[t] = e
    e = names[role["contested"]]
    _runs(e, business_quality=("+2", "-1"), fundamental_momentum=("+1", "0"), risk_red_flags=("+1", "cannot_assess"))
    e["bull"][0]["support"] = "partly"
    e["news"] = ("News, Dec 3, 2026: a regulatory or legal development about the company (2 outlets). "
                 "Not in the filings read; not weighed.")
    names[role["flag"]]["flags"] = [{"code": "late_filing", "level": "hard", "form": "NT 10-Q", "filed": "2026-11-15",
                                     "text": "Late-filing notice (NT 10-Q)", "url": SEC}]
    _all(names[role["flag"]], "+2")
    _all(names[role["lower"]], "-2")
    _all(names[role["higher"]], "+2")
    names[role["stale"]]["newer_filing_since_read"] = {"form": "10-Q", "filed": "2026-12-29"}
    names[role["records"]].update(
        records=[{"text": "FDA device recall posted, Dec 30, 2026 (Class II, 1 product record). Not weighed.", "source": "openfda",
                  "url": "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfRES/res.cfm?id=1", "first_seen": "2026-12-30"}],
        records_checked={"openfda": "checked"})
    names[role["failed"]] = {"ticker": role["failed"], "state": "failed", "reason": "usage limit reached during the read"}
    latest = fx.latest()
    latest["names"] = names
    fx.latest_path.write_text(json.dumps(latest), encoding="utf-8")
    page = preview.build(root=ROOT, out=out, latest_path=fx.latest_path, as_of=fx.run_ts, links=links,
                         detail_patch={role["due"]: {"earn": {"d": fx.run_day, "est": False}}})
    return {"page": page, "role": role, "linked": linked, "top": top, "out": out,
            "beyond": next(r["Ticker"] for r in data["table_data"] if isinstance(r.get("Rank"), (int, float)) and r["Rank"] > 25)}
