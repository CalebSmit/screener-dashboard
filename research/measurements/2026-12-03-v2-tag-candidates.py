"""Criterion a of research/2026-12-03-v2-free-points-and-tag-gaps.md section 4, measured before any
build: does each candidate XBRL concept, filling a gap in backtest v2's filings record, agree with
the live fetch's figure for the same company?

Written by the 2026-12-03 13:00 session, the proposal's second reader. The criteria are the note's
and are not changed here; the reader's one addition (fixed in the note's section 6 before this
ran) is **a2**: an interest-expense candidate is there to form EBIT where operating income is not
tagged, so the EBITDA it forms must meet the same bar against the live EBITDA.

Method. The gap companies and fields come from ``2026-12-03-v2-statement-coverage.json`` (v2's
newest built month against the newest live run). For each, one ``companyfacts`` download keeps
the candidate concepts' USD facts from 10-K/10-Q filings, in ``facts.parquet``'s schema
(``data/sec/pit/candidate_facts.parquet``, gitignored; resumable). Then, one candidate at a time,
the record is rebuilt at the month's own date with ``backtest_v2.record_at`` exactly as v2 builds
it, the candidate tried **after** every concept the record reads today and after their combined
family (the order the build would use, so nothing that has a value can change), and the field is
compared with the live run's raw figure: within 10% counts as agreement.

The bar (note, criterion a): agreement for at least 80% of the companies the candidate fills where
the live run also has the field, and at least 3 such companies. Diagnostic only; not decision-grade
under CLAUDE.md rule 5 - it measures what the backtest can compute, never what anything returns.

    python research/measurements/2026-12-03-v2-tag-candidates.py [--offline]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2  # noqa: E402
import pit_record as pr  # noqa: E402
import run_context  # noqa: E402

COVERAGE = Path(__file__).with_name("2026-12-03-v2-statement-coverage.json")
CACHE = ROOT / "data" / "sec" / "pit" / "candidate_facts.parquet"
OUT = Path(__file__).with_suffix(".json")
FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A")

# The note's section 3.1 candidates, verbatim: (record key, raw field, concept).
CANDIDATES = [
    ("interest", "interestExpense", "InterestAndDebtExpense"),
    ("interest", "interestExpense", "InterestExpenseOperating"),
    ("dividends", "dividendsPaid", "PaymentsOfOrdinaryDividends"),
    ("capex", "capex", "PaymentsForCapitalImprovements"),
    ("capex", "capex", "PaymentsToAcquireOtherProductiveAssets"),
    ("capex", "capex", "PaymentsToAcquireRealEstate"),
    ("cogs", "grossProfit", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"),
]
TOL, BAR, MIN_N = 0.10, 0.80, 3


def fetch(tickers: list[str]) -> pd.DataFrame:
    from insider_activity import Edgar, ticker_map, user_agent
    have = pd.read_parquet(CACHE) if CACHE.exists() else None
    done = set(have["_asked"].unique()) if have is not None and "_asked" in have else set()
    todo = [t for t in tickers if t not in done]
    if todo:
        ua = user_agent()
        if not ua:
            raise SystemExit("no SEC identity configured (data/sec/user_agent.txt)")
        edgar = Edgar(ua)
        cmap = ticker_map(edgar)
        concepts = sorted({c for _, _, c in CANDIDATES})
        rows = []
        for i, t in enumerate(todo):
            cik = (cmap.get(t.upper()) or cmap.get(t.upper().replace(".", "-"))
                   or cmap.get(t.upper().replace("-", ".")))
            if cik is None:
                rows.append((t, t, None, None, None, None, None, None, np.nan))
                continue
            try:
                j = edgar.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json").json()
            except Exception as e:  # noqa: BLE001 - one company failing must not lose the rest
                print(f"  {t}: {type(e).__name__}: {e}")
                continue
            gaap = (j.get("facts") or {}).get("us-gaap") or {}
            n0 = len(rows)
            for c in concepts:
                for f in ((gaap.get(c) or {}).get("units") or {}).get("USD", []):
                    if f.get("form") in FORMS:
                        rows.append((t, t, c, f.get("start"), f.get("end"), f.get("filed"),
                                     f.get("form"), f.get("fp"), f.get("val")))
            if len(rows) == n0:          # asked, nothing filed: remember that it was asked
                rows.append((t, t, None, None, None, None, None, None, np.nan))
            if (i + 1) % 50 == 0:
                print(f"  fetched {i + 1}/{len(todo)}", flush=True)
        new = pd.DataFrame(rows, columns=["_asked", "ticker", "concept", "start", "end", "filed",
                                          "form", "fp", "val"])
        for c in ("start", "end", "filed"):
            new[c] = pd.to_datetime(new[c])
        have = new if have is None else pd.concat([have, new], ignore_index=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        have.to_parquet(CACHE, index=False)
    return have


def install_extra(key: str, concept: str):
    """Try ``concept`` for ``key`` after the record's own concepts and their family - the order a
    build would use. Returns an undo function."""
    orig = pr.Filed._pick

    def _pick(self, k, fn, *args, largest=False):
        v = orig(self, k, fn, *args, largest=largest)
        if k == key and not (v is not None and np.isfinite(v)):
            w = fn(concept, *args)
            if w is not None and np.isfinite(w):
                return w
        return v

    pr.Filed._pick = _pick
    return lambda: setattr(pr.Filed, "_pick", orig)


def main(offline: bool = False) -> dict:
    cov = json.loads(COVERAGE.read_text(encoding="utf-8"))
    month = pd.Timestamp(cov["v2_month"])
    gaps = {t: v for t, v in cov["by_ticker"].items() if isinstance(v, list)}
    fields = {f for _, f, _ in CANDIDATES} | {"ebitda"}
    tickers = sorted(t for t, v in gaps.items() if fields & set(v))
    cand = pd.read_parquet(CACHE) if offline else fetch(tickers)
    cand = cand[cand["concept"].notna()].drop(columns=["_asked"])

    live = pd.read_parquet(Path(run_context.latest_run_dir()) / "00_raw_fetch.parquet").set_index("Ticker")
    inputs = backtest_v2.Inputs.load()

    def agree(a, b):
        return bool(np.isfinite(a) and np.isfinite(b) and b != 0 and abs(abs(a) - abs(b)) <= TOL * abs(b))

    out = []
    for key, field, concept in CANDIDATES:
        targets = [t for t in tickers if field in gaps[t]]
        if field == "grossProfit":
            targets = [t for t in tickers if "grossProfit" in gaps[t]]
        rows_c = cand[cand["concept"] == concept]
        undo = install_extra(key, concept)
        saved = {}
        try:
            per = []
            for t in targets:
                extra = rows_c[rows_c["ticker"] == t]
                if extra.empty:
                    continue
                saved[t] = inputs.facts.get(t)
                base = saved[t] if saved[t] is not None else inputs.empty_facts
                inputs.facts[t] = pd.concat([base, extra[list(base.columns)]], ignore_index=True)
                rec, why = backtest_v2.record_at(t, inputs, month)
                if rec is None:
                    continue
                v = rec.get(field, np.nan)
                if not np.isfinite(v):
                    continue
                lv = float(live[field].get(t, np.nan)) if t in live.index else np.nan
                row = {"ticker": t, "v2": v, "live": lv, "agree": agree(v, lv)}
                if key == "interest":
                    row.update(ebitda_v2=rec.get("ebitda", np.nan),
                               ebitda_live=float(live["ebitda"].get(t, np.nan)) if t in live.index else np.nan)
                    row["ebitda_agree"] = agree(row["ebitda_v2"], row["ebitda_live"])
                per.append(row)
        finally:
            undo()
            for t, g in saved.items():
                if g is None:
                    inputs.facts.pop(t, None)
                else:
                    inputs.facts[t] = g
        comparable = [r for r in per if np.isfinite(r["live"]) and r["live"] != 0]
        n = len(comparable)
        rate = sum(r["agree"] for r in comparable) / n if n else None
        res = {"key": key, "field": field, "concept": concept, "gap_companies_asked": len(targets),
               "filled": len(per), "comparable": n, "agreement": None if rate is None else round(rate, 3),
               "passes_a": bool(n >= MIN_N and rate is not None and rate >= BAR), "companies": per}
        if key == "interest":
            e = [r for r in per if np.isfinite(r.get("ebitda_v2", np.nan)) and np.isfinite(r.get("ebitda_live", np.nan))]
            er = sum(r["ebitda_agree"] for r in e) / len(e) if e else None
            res.update(ebitda_comparable=len(e), ebitda_agreement=None if er is None else round(er, 3),
                       passes_a2=bool(len(e) >= MIN_N and er is not None and er >= BAR))
        out.append(res)

    result = {"v2_month": cov["v2_month"], "live_run": Path(run_context.latest_run_dir()).name,
              "tolerance": TOL, "bar": BAR, "min_companies": MIN_N, "candidates": out}
    OUT.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    r = main(ap.parse_args().offline)
    for c in r["candidates"]:
        extra = (f"; EBITDA {c['ebitda_agreement']} of {c['ebitda_comparable']} (a2 "
                 f"{'pass' if c['passes_a2'] else 'FAIL'})") if c["key"] == "interest" else ""
        print(f"{c['concept']:70s} filled {c['filled']:3d}, comparable {c['comparable']:3d}, "
              f"agreement {c['agreement']} -> {'PASS' if c['passes_a'] else 'FAIL'}{extra}")
    print("DONE")
