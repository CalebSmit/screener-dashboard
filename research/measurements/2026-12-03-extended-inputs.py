"""The inputs of the extended-universe build, assembled to the registered rule (2026-12-03).

`research/experiments/registry.yaml`, `universe_tests: only-size-extended` - registered, committed
and pushed (6440b75, amended 21d12f5) **before this script existed**. It fixes which departed
member-months of 2012-2019 may enter backtest v2 beside the members it already scores, and from
which files. This script does that and nothing else: it computes no score, no return and no
information coefficient, so nothing it prints is an outcome of the registered test.

It is step 2 of `research/2026-10-20-free-survivorship-sources.md` section 8.

What it writes (all gitignored, like every other v2 input):

* ``cache/v2_daily_extended.parquet`` - daily close, adjusted close and volume for the admitted
  symbols, in ``cache/v2_daily.parquet``'s own five columns, keyed by the **departed** symbol.
  Copied from the Yahoo series cached on 2026-10-20 (``data/survivorship/yahoo_daily.parquet``,
  ``yahoo_alt.parquet``). **Never downloaded again**: Yahoo drops a delisted symbol's history, so
  a second download can only return less.
* ``cache/splits_extended.parquet`` - the splits Yahoo recorded for each series' own symbol, in
  ``cache/splits.parquet``'s three columns.
* ``data/sec/pit/facts_extended.parquet`` - SEC ``companyfacts`` for each admitted symbol's
  registrant, through ``sec_fundamentals._fact_rows`` so the rows are exactly what
  ``facts.parquet`` holds for a current member.
* ``data/survivorship/static_extended.json`` - **the admission list**: for each admitted symbol
  its registrant and, for each admitted month, the sector that month's own Wikipedia revision
  gave it, renamed to the engine's label by the registered table.

And, committed beside this script, a summary JSON: how many member-months each clause of the
rule removed, what was admitted, and the SHA-256 of each file written.

    python research/measurements/2026-12-03-extended-inputs.py            # everything
    python research/measurements/2026-12-03-extended-inputs.py --offline  # no SEC or Wikipedia request
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import universe_history as uh  # noqa: E402

SURV = ROOT / "data" / "survivorship"
NOTE_JSON = Path(__file__).with_name("2026-10-20-survivorship-free-sources.json")
CENSUS = ROOT / "cache" / "v2_census_presample.json"
OUT_DAILY = ROOT / "cache" / "v2_daily_extended.parquet"
OUT_SPLITS = ROOT / "cache" / "splits_extended.parquet"
OUT_FACTS = ROOT / "data" / "sec" / "pit" / "facts_extended.parquet"
OUT_STATIC = SURV / "static_extended.json"
REVISIONS = SURV / "wiki_revisions"
SUMMARY = Path(__file__).with_suffix(".json")

WINDOW = ("2012-01-31", "2019-12-31")
#: Clause (5) of the registered rule, by name and with its reasons there.
REFUSED_BY_NAME = ("PCS", "SAIC", "CMCSK")
#: The registered table: a revision's GICS Sector -> the label backtest v2 groups by (Yahoo's).
SECTOR_LABEL = {
    "Information Technology": "Technology", "Financials": "Financial Services",
    "Health Care": "Healthcare", "Consumer Discretionary": "Consumer Cyclical",
    "Consumer Staples": "Consumer Defensive", "Materials": "Basic Materials",
    "Telecommunication Services": "Communication Services",
    "Telecommunications Services": "Communication Services",
    "Communication Services": "Communication Services",
    "Industrials": "Industrials", "Energy": "Energy", "Utilities": "Utilities",
    "Real Estate": "Real Estate",
}
CLOSE_WITHIN_DAYS = 7          # "a close in the seven days to the month-end"
MIN_ROWS_13_MONTHS = 240       # the 2026-10-20 measurement's own history test


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- clause (1)
def accepted_symbols() -> dict[str, dict]:
    """The symbols whose cached series the 2026-10-20 measurement accepted as the same company."""
    pt = json.loads(NOTE_JSON.read_text(encoding="utf-8"))["route_a_yahoo"]["per_ticker"]
    return {t: v for t, v in pt.items()
            if isinstance(v, dict) and (v.get("identity") or {}).get("verdict") == "same company"}


# --------------------------------------------------------------------------- clause (2)
def census_months() -> list[dict]:
    rows = json.loads(CENSUS.read_text(encoding="utf-8"))
    return [r for r in rows if WINDOW[0] <= r["month"] <= WINDOW[1] and "not_scoreable" in r]


# --------------------------------------------------------------------------- clause (4)
def cached_series() -> dict[str, pd.DataFrame]:
    """The Yahoo series as cached on 2026-10-20, per departed symbol (dots as dashes)."""
    yd = pd.read_parquet(SURV / "yahoo_daily.parquet")
    alt = pd.read_parquet(SURV / "yahoo_alt.parquet")
    alt = alt[~alt["ticker"].isin(["AAPL", "MSFT"])]            # the measurement's two controls
    both = pd.concat([yd.assign(via_symbol=yd["ticker"]), alt], ignore_index=True)
    both["date"] = pd.to_datetime(both["date"]).dt.tz_localize(None)
    both = both.dropna(subset=["Close"])
    return {t: g.sort_values("date").reset_index(drop=True) for t, g in both.groupby("ticker")}


def history_ok(g: pd.DataFrame, month: str) -> tuple[bool, str]:
    d = pd.Timestamp(month)
    dates = g["date"]
    if not ((dates <= d) & (dates > d - pd.Timedelta(days=CLOSE_WITHIN_DAYS))).any():
        return False, "no close in the seven days to the month-end"
    n = int(((dates <= d) & (dates > d - pd.DateOffset(months=13))).sum())
    if n < MIN_ROWS_13_MONTHS:
        return False, "fewer than 240 daily rows in the 13 months to the month-end"
    return True, ""


# --------------------------------------------------------------------------- the sector
def revision_table(html: str) -> dict[str, dict]:
    """{symbol: {gics_sector, gics_sub, name}} from one rendered revision of the constituents list."""
    out: dict[str, dict] = {}
    for frame in pd.read_html(io.StringIO(html)):
        if isinstance(frame.columns, pd.MultiIndex):
            continue
        sym = uh._symbol_column(frame)
        if sym is None:
            continue
        cols = {str(c).strip().lower(): c for c in frame.columns}
        sec = next((c for k, c in cols.items() if k == "gics sector"), None)
        sub = next((c for k, c in cols.items() if k.startswith("gics sub")), None)
        name = next((c for k, c in cols.items() if k in ("security", "company")), None)
        if sec is None:
            continue
        for _, r in frame.iterrows():
            t = uh.normalize_ticker(r[sym])
            if not t or t == "NAN":
                continue
            clean = lambda v: None if pd.isna(v) else str(v).replace("\xa0", " ").strip()  # noqa: E731
            out[t] = {"gics_sector": clean(r[sec]), "gics_sub": clean(r[sub]) if sub is not None else None,
                      "name": clean(r[name]) if name is not None else None}
        if out:
            return out
    return out


def revision_html(revid: str, offline: bool, session=None) -> str | None:
    p = REVISIONS / f"{revid}.html"
    if p.is_file():
        return p.read_text(encoding="utf-8")
    if offline:
        return None
    html = uh.fetch_revision_html(int(revid), session)
    REVISIONS.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
    time.sleep(0.5)                                              # polite: ~100 requests in all
    return html


def sectors_by_month(months: list[str], offline: bool, log=print) -> dict[str, dict]:
    snaps = uh.load_cache()                       # {as_of: UniverseSnapshot} - the build's own membership
    session = None if offline else uh._session()
    parsed: dict[str, dict] = {}
    out = {}
    for m in months:
        revid = str(snaps[m].revid)
        if revid not in parsed:
            html = revision_html(revid, offline, session)
            parsed[revid] = revision_table(html) if html else {}
            log(f"  revision {revid} ({m}): {len(parsed[revid])} rows with a sector")
        out[m] = parsed[revid]
    return out


# --------------------------------------------------------------------------- the filings
def fetch_facts(ciks: dict[str, int], log=print) -> tuple[pd.DataFrame, dict]:
    import insider_activity as ia
    import sec_fundamentals as sf
    ua = ia.user_agent()
    if not ua:
        raise SystemExit("SEC identity needed (data/sec/user_agent.txt)")
    e = ia.Edgar(ua)
    rows, got = [], {}
    for sym, cik in sorted(ciks.items()):
        try:
            j = e.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json").json()
        except Exception as ex:                                             # noqa: BLE001
            log(f"  {sym} CIK {cik}: {type(ex).__name__}")
            got[sym] = "fetch failed"
            continue
        r = sf._fact_rows(j, sym)
        rows += r
        got[sym] = len(r)
        log(f"  {sym:6s} CIK {int(cik):<9d} {len(r):6d} facts  ({j.get('entityName', '?')})")
    df = pd.DataFrame(rows, columns=["ticker", "concept", "start", "end", "filed", "form", "fp", "val"])
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df, got


# --------------------------------------------------------------------------- everything
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="no SEC or Wikipedia request; use what is cached")
    args = ap.parse_args(argv)

    accepted = accepted_symbols()
    classified = json.loads((SURV / "classified.json").read_text(encoding="utf-8"))
    yahoo_splits = json.loads((SURV / "yahoo_splits.json").read_text(encoding="utf-8"))
    series = cached_series()
    census = census_months()
    runs = sorted((ROOT / "runs").glob("*/00_raw_fetch.parquet"), key=lambda p: p.stat().st_mtime)
    base = set(pd.read_parquet(runs[-1], columns=["Ticker"])["Ticker"])
    v2_daily = set(pd.read_parquet(ROOT / "cache" / "v2_daily.parquet", columns=["ticker"])["ticker"]
                   .map(lambda s: s if s.startswith("^") else uh.normalize_ticker(s)))
    months = [r["month"] for r in census]
    print(f"{len(accepted)} accepted symbols; {len(months)} months in the window", flush=True)
    sectors = sectors_by_month(months, args.offline)

    removed: Counter = Counter()
    admitted: dict[str, dict] = {}
    departed_total = 0
    for r in census:
        m = r["month"]
        ns = r["not_scoreable"]
        departed_total += sum(len(ns.get(k, [])) for k in ("no_current_record", "no_price", "symbol_reused"))
        for t in ns.get("no_current_record", []):
            if t not in accepted:
                removed["(1) series not accepted as the same company, or none"] += 1
                continue
            if t in REFUSED_BY_NAME:
                removed["(5) refused by name"] += 1
                continue
            if t in base or t in v2_daily:
                removed["(3) a ticker of today's universe or of v2_daily"] += 1
                continue
            g = series.get(t.replace(".", "-"))
            ok, why = history_ok(g, m) if g is not None else (False, "no cached series")
            if not ok:
                removed[f"(4) {why}"] += 1
                continue
            row = sectors[m].get(t) or {}
            label = SECTOR_LABEL.get(row.get("gics_sector") or "")
            if label is None:
                removed["no sector for the symbol in that month's revision"] += 1
                continue
            a = admitted.setdefault(t, {"cik": int(classified[t]["cik"]),
                                        "via_symbol": accepted[t].get("via_symbol"), "months": {}})
            a["months"][m] = {"sector": label, "_gics_sector": row["gics_sector"],
                              "_gics_sub": row.get("gics_sub"), "longName": row.get("name")}
    n_admitted = sum(len(a["months"]) for a in admitted.values())
    print(f"admitted {n_admitted} member-months of {len(admitted)} symbols "
          f"(of {departed_total} departed or reused member-months)", flush=True)

    # ---- prices and splits, copied from the cache
    daily = pd.concat([series[t.replace(".", "-")].assign(ticker=t) for t in admitted], ignore_index=True)
    daily = daily.rename(columns={"Close": "close", "Adj Close": "adj_close", "Volume": "volume"})
    daily = daily[["date", "close", "adj_close", "volume", "ticker"]]
    OUT_DAILY.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(OUT_DAILY)
    sp_rows = [(t, pd.Timestamp(d), float(ratio))
               for t, a in admitted.items()
               for d, ratio in (yahoo_splits.get(a["via_symbol"]) or {}).items()]
    splits = pd.DataFrame(sp_rows, columns=["ticker", "date", "ratio"])
    splits.to_parquet(OUT_SPLITS)
    no_split_record = sorted(t for t, a in admitted.items() if a["via_symbol"] not in yahoo_splits)

    # ---- filings
    if args.offline and OUT_FACTS.is_file():
        facts, got = pd.read_parquet(OUT_FACTS), {"offline": "kept the existing file"}
    else:
        facts, got = fetch_facts({t: a["cik"] for t, a in admitted.items()})
        OUT_FACTS.parent.mkdir(parents=True, exist_ok=True)
        facts.to_parquet(OUT_FACTS)
    # a cheap look-ahead-free proxy for "pit_record can build a record": some filed net income or
    # total assets by the month-end. The build's own census gives the exact count (no_filings).
    core = facts[facts["concept"].isin(["NetIncomeLoss", "ProfitLoss", "Assets"])]
    first_filed = core.groupby("ticker")["filed"].min().to_dict()
    with_filings = sum(1 for t, a in admitted.items() for m in a["months"]
                       if t in first_filed and first_filed[t] <= pd.Timestamp(m))
    no_facts = sorted(t for t in admitted if t not in first_filed)

    OUT_STATIC.write_text(json.dumps(
        {"generated": time.strftime("%Y-%m-%d %H:%M"), "window": list(WINDOW),
         "rule": "research/experiments/registry.yaml universe_tests: only-size-extended",
         "symbols": {t: admitted[t] for t in sorted(admitted)}}, indent=1), encoding="utf-8")

    by_year: Counter = Counter()
    members_by_year: Counter = Counter()
    scored_by_year: Counter = Counter()
    for r in census:
        y = r["month"][:4]
        members_by_year[y] += r["members"]
        scored_by_year[y] += r["built"]
    for a in admitted.values():
        for m in a["months"]:
            by_year[m[:4]] += 1
    sector_counts = Counter(v["sector"] for a in admitted.values() for v in a["months"].values())
    summary = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "registered": "research/experiments/registry.yaml universe_tests: only-size-extended "
                      "(6440b75, amended 21d12f5 - both before this file existed)",
        "window": list(WINDOW),
        "accepted_symbols": len(accepted),
        "departed_or_reused_member_months": departed_total,
        "no_current_record_member_months": sum(len(r["not_scoreable"].get("no_current_record", []))
                                               for r in census),
        "removed_by_clause": dict(sorted(removed.items())),
        "admitted_member_months": n_admitted,
        "admitted_symbols": len(admitted),
        "admitted_with_filed_income_or_assets_by_month_end": with_filings,
        "admitted_symbols_with_no_such_fact_at_all": no_facts,
        "admitted_symbols_with_no_split_record": no_split_record,
        "by_year": {y: {"members": members_by_year[y], "built_today": scored_by_year[y],
                        "admitted": by_year[y],
                        "built_share_today": round(scored_by_year[y] / members_by_year[y], 4),
                        "built_share_extended_at_most": round((scored_by_year[y] + by_year[y])
                                                              / members_by_year[y], 4)}
                    for y in sorted(members_by_year)},
        "admitted_by_sector_label": dict(sector_counts.most_common()),
        "months_per_symbol": {t: len(admitted[t]["months"]) for t in sorted(admitted)},
        "facts_rows": {"total": int(len(facts)), "symbols": int(facts["ticker"].nunique()),
                       "fetch": got if "offline" in got else
                       {"failed": sorted(k for k, v in got.items() if v == "fetch failed"),
                        "empty": sorted(k for k, v in got.items() if v == 0)}},
        "files": {str(p.relative_to(ROOT)).replace("\\", "/"): _sha(p)
                  for p in (OUT_DAILY, OUT_SPLITS, OUT_FACTS, OUT_STATIC)},
        "note": "No score, return or information coefficient is computed here.",
    }
    SUMMARY.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("removed_by_clause", "admitted_member_months",
                                               "admitted_symbols",
                                               "admitted_with_filed_income_or_assets_by_month_end",
                                               "admitted_symbols_with_no_such_fact_at_all",
                                               "admitted_symbols_with_no_split_record")}, indent=1))
    return summary


if __name__ == "__main__":
    main()
