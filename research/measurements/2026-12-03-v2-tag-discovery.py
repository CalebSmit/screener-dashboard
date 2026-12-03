"""Which XBRL concepts do the companies behind v2's coverage gaps actually file?

Follows ``2026-12-03-v2-statement-coverage.py``, which found the tickers the live run scores on a
statement metric that backtest v2's filings-built record cannot, and the raw fields v2 lacks for
them. ``data/sec/pit/facts.parquet`` keeps only ``sec_fundamentals.FACT_CONCEPTS`` (76 concepts),
so whether another tag would fill a gap cannot be read from it. This downloads each gap company's
``companyfacts`` once and records, per company, every us-gaap concept with USD facts in a 10-K or
10-Q: how many such facts, the newest period end and the newest filing date. Nothing else is kept.

It answers a design question only - *which concepts would a wider tag list find, for how many of
the gap companies* - and decides nothing: whether a candidate means what the engine's input means
(a utility's purchased power is not a cost of revenue in the sense gross profit needs) is a
definitional judgement for the build's note, made before any record is rebuilt.

Resumable: one small JSON per company under ``data/sec/pit/concept_census/`` (gitignored).
SEC identity from ``insider_activity.user_agent()``; the client paces itself under SEC's limit.

    python research/measurements/2026-12-03-v2-tag-discovery.py [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

COVERAGE = Path(__file__).with_name("2026-12-03-v2-statement-coverage.json")
CENSUS_DIR = ROOT / "data" / "sec" / "pit" / "concept_census"
OUT = Path(__file__).with_suffix(".json")
FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A")

# The raw fields the coverage measurement found missing most often, and a pattern for concept
# names worth listing as candidates for each. The patterns only *list*; they choose nothing.
FIELDS = {
    "grossProfit": r"GrossProfit|CostOf|Cost.*Revenue|CostOfGoods|CostOfServices",
    "capex": r"PaymentsToAcquire|PaymentsForCapitalImprovements|CapitalExpenditure",
    "dividendsPaid": r"PaymentsOfDividends|Dividends.*Paid|PaymentsOfOrdinaryDividends|DistributionsMade",
    "interestExpense": r"Interest.*Expense|InterestPaid|InterestCosts",
    "ebitda": r"OperatingIncomeLoss|Depreciation|Amortization",
    "longTermDebt": r"LongTermDebt|SeniorNotes|NotesPayable|DebtInstrumentCarryingAmount|Borrowings|DebtNoncurrent",
}


def census_one(edgar, cik: int) -> dict:
    j = edgar.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json").json()
    out = {}
    for c, body in ((j.get("facts") or {}).get("us-gaap") or {}).items():
        facts = [f for f in (body.get("units") or {}).get("USD", []) if f.get("form") in FORMS]
        if facts:
            out[c] = {"n": len(facts), "last_end": max(f.get("end", "") for f in facts),
                      "last_filed": max(f.get("filed", "") for f in facts)}
    return out


def main(limit: int | None = None) -> dict:
    from insider_activity import Edgar, ticker_map, user_agent
    cov = json.loads(COVERAGE.read_text(encoding="utf-8"))
    gaps = {t: v for t, v in cov["by_ticker"].items() if isinstance(v, list)}
    want = {t: [f for f in FIELDS if f in v] for t, v in gaps.items()}
    want = {t: fs for t, fs in want.items() if fs}
    CENSUS_DIR.mkdir(parents=True, exist_ok=True)
    ua = user_agent()
    if not ua:
        raise SystemExit("no SEC identity configured (data/sec/user_agent.txt)")
    edgar = Edgar(ua)
    cmap = ticker_map(edgar)
    done = 0
    for t in sorted(want):
        path = CENSUS_DIR / f"{t}.json"
        if path.exists():
            continue
        if limit is not None and done >= limit:
            break
        cik = cmap.get(t.upper()) or cmap.get(t.upper().replace(".", "-"))
        if cik is None:
            path.write_text(json.dumps({"_error": "no CIK"}), encoding="utf-8")
            continue
        try:
            path.write_text(json.dumps(census_one(edgar, int(cik))), encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - one company failing must not lose the rest
            print(f"  {t}: {type(e).__name__}: {e}")
            continue
        done += 1

    # Per field: among the gap companies missing it, how many file each candidate concept with a
    # period ending in or after 2025 (a concept they stopped using long ago would not fill today's
    # gap; the build's note must look at history separately).
    result = {"gap_companies": len(want), "fetched": 0, "fields": {}}
    have = {}
    for t in want:
        p = CENSUS_DIR / f"{t}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            if "_error" not in d:
                have[t] = d
    result["fetched"] = len(have)
    for field, pat in FIELDS.items():
        rx = re.compile(pat)
        missing = [t for t in have if field in want[t]]
        cnt, cnt_recent = collections.Counter(), collections.Counter()
        none_found = []
        for t in missing:
            cands = [c for c in have[t] if rx.search(c)]
            cnt.update(cands)
            recent = [c for c in cands if have[t][c]["last_end"] >= "2025-01-01"]
            cnt_recent.update(recent)
            if not recent:
                none_found.append(t)
        result["fields"][field] = {
            "companies_missing_it": len(missing),
            "candidate_concepts_recent": dict(cnt_recent.most_common(25)),
            "candidate_concepts_any_year": dict(cnt.most_common(25)),
            "no_recent_candidate": sorted(none_found),
        }
    # Of the gap companies, how many already file one of the concepts the record *reads* for that
    # field (``pit_record``'s tag tuple) for a period since 2025 - and in 10-Qs, or only in 10-Ks?
    # A gap there is not a missing tag but how the record forms the figure (a balance-sheet item
    # disclosed only at the year end has no value at the latest quarter's date; a cash-flow line
    # with a missing comparative cannot make a trailing twelve months).
    import pandas as pd
    import pit_record as pr
    facts = pd.read_parquet(ROOT / "data" / "sec" / "pit" / "facts.parquet")
    facts = facts[facts["end"] >= "2025-01-01"]
    record_tags = {"grossProfit": pr.C["gross_profit"] + pr.C["cogs"], "capex": pr.C["capex"],
                   "dividendsPaid": pr.C["dividends"], "interestExpense": pr.C["interest"],
                   "ebitda": pr.C["operating_income"] + pr.C["d_and_a"], "longTermDebt": pr.C["lt_debt"]}
    for field, tags in record_tags.items():
        missing = [t for t in have if field in want[t]]
        sub = facts[facts["ticker"].isin(missing) & facts["concept"].isin(tags)]
        forms = sub.groupby("ticker")["form"].agg(lambda s: set(x[:4] for x in s))
        result["fields"][field]["record_tags"] = list(tags)
        result["fields"][field]["already_file_a_record_tag"] = int(len(forms))
        result["fields"][field]["of_which_10k_only"] = sorted(t for t, f in forms.items() if f == {"10-K"})
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    r = main(a.limit)
    print(f"gap companies {r['gap_companies']}, censused {r['fetched']}")
    for field, v in r["fields"].items():
        print(f"\n{field}: {v['companies_missing_it']} companies missing it; "
              f"{len(v['no_recent_candidate'])} file no candidate concept for a period since 2025; "
              f"{v['already_file_a_record_tag']} already file a tag the record reads "
              f"({len(v['of_which_10k_only'])} only in 10-Ks)")
        for c, n in list(v["candidate_concepts_recent"].items())[:12]:
            print(f"   {n:4d}  {c}")
    print("\nDONE")
