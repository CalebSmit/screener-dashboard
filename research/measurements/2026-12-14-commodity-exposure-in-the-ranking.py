"""What commodity exposure the published ranking carries, and where it comes from.

research/2026-12-14-commodity-exposure-in-a-sector-relative-score.md, section 5.

Reads the published page's own files (dashboard_data.js, dashboard_context.js) - the payload the
02:00 run wrote - and reports, for the stocks a researched link ties to a commodity
(industry_links.json, via ctx.tie / the industries block):

  1. how many of the top 25 / top 50 / top 100 carry a link, against their share of the universe;
  2. per category, the median score of linked stocks against unlinked stocks in the same sector
     (a sector-relative score is 50 at the sector median by construction, so a gap here is the
     commodity's industries scoring differently from their sector neighbours);
  3. inside the Energy and Materials sectors, the Spearman correlation of each category score with
     the measured crude-oil share (ctx.tie), i.e. whether ranking within a sector leaves an oil
     tilt in a category.

Descriptive only: no returns, no IC (CLAUDE.md rule 4). Run: python research/measurements/2026-12-14-commodity-exposure-in-the-ranking.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]


def _js(name: str, var: str) -> dict:
    txt = (ROOT / name).read_text(encoding="utf-8")
    m = re.search(r"window\." + var + r"\s*=\s*", txt)
    return json.loads(txt[m.end():].rstrip().rstrip(";"))


def spearman(x, y):
    import pandas as pd
    s = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(s) < 5:
        return float("nan"), len(s)
    return float(s["x"].rank().corr(s["y"].rank())), len(s)


def main() -> None:
    data = _js("dashboard_data.js", "SCREENER_DATA")
    ctx = _js("dashboard_context.js", "SCREENER_CONTEXT")
    rows = data["table_data"]
    cats = [k for k in rows[0] if k.endswith("_score")]
    print("run:", data["kpis"].get("run_timestamp"), "| rows:", len(rows))

    per = ctx["ctx"]
    ind = ctx["industries"]
    # A stock's researched links: its industry row's `lk`, unless the company is pinned apart
    # (`industries.stocks`, which may be an empty list - "nothing stated"), as industry_view does.
    by_ticker = {}
    for row in ind["list"]:
        for t in row["t"]:
            by_ticker[t] = row.get("lk") or []
    by_ticker.update(ind.get("stocks") or {})

    def links(t):
        return by_ticker.get(t) or []

    def oil_share(t):
        for item in (per.get(t) or {}).get("tie") or []:
            if item and item[0] == "oil":
                return item[1]
        return None

    linked = {r["Ticker"] for r in rows if links(r["Ticker"])}
    sells = {r["Ticker"] for r in rows if any(l.get("r") == "sells" for l in links(r["Ticker"]))}
    n = len(rows)
    print(f"\n1. stocks with a researched commodity link: {len(linked)} of {n} ({len(linked) / n:.1%});"
          f" revenue-side ('sells') {len(sells)} ({len(sells) / n:.1%})")
    ranked = sorted((r for r in rows if r.get("Rank") is not None), key=lambda r: (r["Rank"], r["Ticker"]))
    for k in (10, 25, 50, 100):
        top = ranked[:k]
        hit = [r["Ticker"] for r in top if r["Ticker"] in linked]
        hs = [r["Ticker"] for r in top if r["Ticker"] in sells]
        print(f"   top {k:>3}: {len(hit):>2} linked ({len(hit) / k:.0%}), {len(hs):>2} revenue-side"
              f" ({len(hs) / k:.0%})" + (f"  {hit} / sells {hs}" if k <= 25 else ""))

    print("\n2. median category score, linked vs unlinked, same sector (sectors with >=3 of each)")
    sectors = sorted({r["Sector"] for r in rows})
    for sec in sectors:
        a = [r for r in rows if r["Sector"] == sec and r["Ticker"] in linked]
        b = [r for r in rows if r["Sector"] == sec and r["Ticker"] not in linked]
        if len(a) < 3 or len(b) < 3:
            continue
        parts = []
        for c in cats + ["Composite"]:
            va = [r[c] for r in a if isinstance(r.get(c), (int, float))]
            vb = [r[c] for r in b if isinstance(r.get(c), (int, float))]
            if va and vb:
                parts.append(f"{c.replace('_score', '')} {median(va) - median(vb):+.1f}")
        ra = median([r["Rank"] for r in a if r.get("Rank")])
        rb = median([r["Rank"] for r in b if r.get("Rank")])
        print(f"   {sec} ({len(a)} linked / {len(b)} not; median rank {ra:.0f} vs {rb:.0f}): " + ", ".join(parts))

    print("\n3. inside a sector: Spearman of each category score with the measured crude-oil share")
    for sec in ("Energy", "Materials", "Industrials"):
        sub = [r for r in rows if r["Sector"] == sec]
        o = [oil_share(r["Ticker"]) for r in sub]
        have = sum(v is not None for v in o)
        parts = []
        for c in cats + ["Composite"]:
            rho, m = spearman(o, [r.get(c) for r in sub])
            if m >= 5:
                parts.append(f"{c.replace('_score', '')} {rho:+.2f}")
        print(f"   {sec}: {have} of {len(sub)} carry a crude-oil share; n={have}: " + ", ".join(parts))

    print("\n5. industry sizes in this run (the source's industry field, 113 values - not GICS)")
    sizes = sorted((len(row["t"]) for row in ind["list"]), reverse=True)
    for floor in (5, 8, 10, 15):
        big = [s for s in sizes if s >= floor]
        print(f"   industries with >= {floor:>2} members: {len(big):>3}, holding {sum(big)} of {sum(sizes)} stocks"
              f" ({sum(big) / sum(sizes):.0%})")
    secs = {}
    for r in rows:
        secs[r["Sector"]] = secs.get(r["Sector"], 0) + 1
    print("   sectors:", len(secs), "smallest", min(secs.values()), "largest", max(secs.values()))

    print("\n4. the Energy sector, by rank: industry, crude-oil share, and three category scores")
    ind_of = {t: row["n"] for row in ind["list"] for t in row["t"]}
    energy = sorted((r for r in rows if r["Sector"] == "Energy"), key=lambda r: (r["Rank"] or 9999, r["Ticker"]))
    for r in energy:
        o = oil_share(r["Ticker"])
        print(f"   {r['Rank']:>4} {r['Ticker']:<5} {ind_of.get(r['Ticker'], '?'):<32} oil {'' if o is None else f'{o:+.2f}':>6}"
              f"  val {r['valuation_score']:5.1f}  mom {r['momentum_score']:5.1f}  rev {r['revisions_score']:5.1f}"
              f"  comp {r['Composite']:5.1f}")


if __name__ == "__main__":
    main()
