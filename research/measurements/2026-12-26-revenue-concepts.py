"""Which stocks an admitted revenue concept would change, and whether it changes them correctly.

Read-only measurement for ``research/2026-12-26-which-concepts-are-revenue.md``. The concepts it
tests (``ADMITTED``) and the criteria it reports against were written in that note, from documented
practice, and committed **before** this script was first run - so the list was not chosen by
looking at which stocks it rescues (the 2026-12-11 refusal).

Takes the published run of 2026-12-25 (``RUN``), its records as scored (``00_raw_fetch`` with the
run's own ``00_filed_revenue`` laid over, ``filed_revenue.overlay``), and changes one thing: the
filed-revenue reader's concept family, ``filed_revenue.REVENUE`` plus ``ADMITTED``. Same day, same
prices, same config, same momentum regime.

Steps:
  1. Controls (the 2026-12-22 rescoring's K1/K2, plus K3): K1 compute_metrics on the run's records
     reproduces its 01_raw_metrics on every revenue-reading metric; K2 rank_month reproduces its
     05_final_scored; K3 the reader on today's facts cache reproduces the run's own 00_filed_revenue
     current figures (stocks the fragment guard empties excepted). The comparison is not run if any fails.
  2. Inventory: SEC ``frames`` for each admitted concept (annual CY2023-CY2025, and the third quarter
     of 2025) - every company that filed it, in four requests a concept - mapped to the run's tickers.
  3. For those tickers only, ``companyfacts`` (one request each, a second apart), the admitted
     concepts' 10-K / 10-Q rows taken by ``sec_fundamentals._fact_rows``' own rule.
     A ticker that does not file an admitted concept cannot be changed by admitting it.
  4. The reader before and after on every ticker; the fragment guard; each changed stock's latest
     fiscal year against Yahoo's last served figure (run ``YAHOO_RUN``, 2026-12-07, the last
     published run before the outage); then the ranking re-scored.

Writes the result beside itself (.json). Cache for the SEC responses: ``data/sec/revenue_concepts/``
(gitignored). Imports the research engine's record layer, which production may not - a measurement.

    python -X utf8 research/measurements/2026-12-26-revenue-concepts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2 as b2          # noqa: E402
import factor_engine as fe        # noqa: E402
import filed_revenue as fr        # noqa: E402
import sec_fundamentals as sf     # noqa: E402

RUN = ROOT / "runs" / "74f54b93ca8d"
YAHOO_RUN = ROOT / "runs" / "d6b47dd892a7"
AS_OF = pd.Timestamp("2026-12-25")
CACHE = ROOT / "data" / "sec" / "revenue_concepts"
CATS = ("valuation", "quality", "growth", "momentum", "risk", "revisions", "size", "investment")
FRAMES = ("CY2023", "CY2024", "CY2025", "CY2025Q3")

# Written in the note's section 3 before this script first ran. Do not edit after the run.
ADMITTED: tuple[str, ...] = ("RegulatedAndUnregulatedOperatingRevenue",)


def records(raw: pd.DataFrame) -> list[dict]:
    return [{k: (None if isinstance(v, float) and np.isnan(v) and k.endswith("_date") else v)
             for k, v in rec.items()} for rec in raw.to_dict("records")]


def metrics(recs, cfg):
    closes = json.loads((RUN / "market_closes.json").read_text())
    s = pd.Series(closes) if isinstance(closes, dict) else pd.Series(dtype=float)
    try:
        s.index = pd.to_datetime(s.index)
        mr = s.sort_index().pct_change().dropna()
    except Exception:  # noqa: BLE001 - no revenue-reading metric reads the market leg
        mr = pd.Series(dtype=float)
    return b2.metrics_month(recs, cfg, mr, 0.045).set_index("Ticker", drop=False)


def differs(a, b):
    a, b = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    both = a.notna() & b.notna()
    return (a.notna() != b.notna()) | (both & ((a - b).abs() / b.abs().clip(lower=1e-12) > 1e-9))


def score_cols(df):
    return {c: next((k for k in df.columns if k.lower() == f"{c}_score"), None) for c in CATS}


def exposures(r):
    cols = score_cols(r)
    return {c: round(float(r["Composite"].corr(r[k], method="spearman")), 4) for c, k in cols.items() if k}


def num(v):
    v = pd.to_numeric(v, errors="coerce")
    return None if pd.isna(v) else float(v)


def edgar_client():
    from insider_activity import Edgar, user_agent
    ua = user_agent()
    if not ua:
        raise SystemExit("no SEC identity configured")
    return Edgar(ua)


def cached_json(edgar, url: str, name: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / name
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    try:
        j = edgar.get(url).json()
    except Exception as e:  # noqa: BLE001 - a 404 means nobody filed it in that frame
        if "404" in str(e):
            j = {"data": []}
        else:
            raise
    p.write_text(json.dumps(j), encoding="utf-8")
    return j


def main() -> int:
    cfg = fe.load_config(RUN / "config.yaml")
    state = json.loads((RUN / "effective_weights.json").read_text()).get("momentum_regime") or {}
    raw = fr.overlay(pd.read_parquet(RUN / "00_raw_fetch.parquet"), RUN)
    recs = records(raw)
    tickers = [r["Ticker"] for r in recs]
    run_metrics = pd.read_parquet(RUN / "01_raw_metrics.parquet").set_index("Ticker", drop=False)
    final = pd.read_parquet(RUN / "05_final_scored.parquet")

    # ---- 1. controls
    m_own = metrics(recs, cfg)
    empty = [{**r, **{k: (None if k.endswith("_date") else np.nan) for k in fr.FIELDS + tuple(fr.BENEISH)}} for r in recs]
    m_none = metrics(empty, cfg)
    numeric = [c for c in m_own.columns if c in run_metrics.columns and c in fe.METRIC_COLS]
    reads_revenue = [c for c in numeric if differs(m_none[c], m_own[c].reindex(m_none.index)).any()]
    common = m_own.index.intersection(run_metrics.index)
    k1 = {c: int(differs(m_own.loc[common, c], run_metrics.loc[common, c]).sum()) for c in reads_revenue}
    secondary = list(json.loads((RUN / "share_classes.json").read_text())["secondary"])
    rm = run_metrics[~run_metrics["Ticker"].isin(secondary)]
    base = b2.rank_month(rm.reset_index(drop=True), cfg, state)
    f, bb = final.set_index("Ticker"), base.set_index("Ticker")
    both = bb.index.intersection(f.index)
    k2 = {"ranked_by_run": int(len(f)), "ranked_here": int(len(bb)),
          "max_composite_diff": float((bb.loc[both, "Composite"] - f.loc[both, "Composite"]).abs().max()),
          "ranks_differing": int((bb.loc[both, "Rank"] != f.loc[both, "Rank"]).sum())}
    facts = fr.load_facts()
    before = fr.revenue_for(tickers, AS_OF, facts)
    run_filed = pd.read_parquet(RUN / "00_filed_revenue.parquet").set_index("Ticker")
    k3 = 0
    by_rec0 = {r["Ticker"]: r for r in recs}
    for t in run_filed.index:
        if t in by_rec0 and fr.fragment_guard(by_rec0[t], before.get(t) or {}):
            continue                    # the run left a guarded stock's fields empty, by design
        for k in ("totalRevenue", "totalRevenue_annual"):
            if k in run_filed.columns and differs(pd.Series([run_filed.loc[t, k]]),
                                                  pd.Series([(before.get(t) or {}).get(k)])).iloc[0]:
                k3 += 1
    ok = (bool(reads_revenue) and not any(k1.values()) and k2["ranked_by_run"] == k2["ranked_here"]
          and k2["max_composite_diff"] <= 0.005 and k2["ranks_differing"] == 0 and k3 == 0)
    print(json.dumps({"reads_revenue": reads_revenue, "K1": k1, "K2": k2, "K3_fields_differing": k3,
                      "controls_pass": ok}, indent=1))
    if not ok:
        print("A control failed: the comparison is not run.")
        return 1
    if not ADMITTED:
        print("Controls only: ADMITTED is empty until the note's rule is written.")
        return 2

    # ---- 2. inventory
    edgar = edgar_client()
    from insider_activity import ticker_map
    cik_of = ticker_map(None)
    by_cik = {}
    for t in tickers:
        if t in cik_of:
            by_cik.setdefault(cik_of[t], []).append(t)
    filers: dict[str, set] = {}
    for c in ADMITTED:
        for per in FRAMES:
            j = cached_json(edgar, f"https://data.sec.gov/api/xbrl/frames/us-gaap/{c}/USD/{per}.json",
                            f"frame_{c}_{per}.json")
            for row in j.get("data", []):
                for t in by_cik.get(int(row.get("cik", -1)), []):
                    filers.setdefault(t, set()).add(c)
    inventory = {c: sorted(t for t, cs in filers.items() if c in cs) for c in ADMITTED}

    # ---- 3. the admitted concepts' rows, for the filers only
    # Production's refresh (``sec_fundamentals.refresh_companyfacts``) also follows a filing gap to
    # the co-registrant's record (2026-11-18): a utility's 2026 10-Qs can sit under its subsidiary's
    # CIK. The first run of this script read the listed company's own record only, so SRE paired a
    # 2025 total with a 2026 component - a defect of the measurement, corrected here (note section 4).
    rows, co_rows = [], {}
    saved = sf.FACT_CONCEPTS
    co_records: dict = {}
    try:
        for t in sorted(filers):
            j = cached_json(edgar, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_of[t]:010d}.json",
                            f"companyfacts_{t}.json")
            sf.FACT_CONCEPTS = tuple(saved) + tuple(ADMITTED)
            own = sf._fact_rows(j, t)
            rows += [r for r in own if r[1] in ADMITTED]
            since = sf.filing_gap([r[4] for r in own], AS_OF.date())
            if since is None:
                continue
            sf.FACT_CONCEPTS = tuple(ADMITTED)
            extra, _n = sf._facts_filed_under_a_co_registrant(edgar, t, int(cik_of[t]), since,
                                                              sf._accessions(j), co_records)
            extra = [r for r in extra if r[1] in ADMITTED and str(r[4]) <= str(AS_OF.date())]
            co_rows[t] = len(extra)
            rows += extra
    finally:
        sf.FACT_CONCEPTS = saved
    new = pd.DataFrame(rows, columns=["ticker", "concept", "start", "end", "filed", "form", "fp", "val"])
    ext = pd.concat([facts, new[[c for c in facts.columns if c in new.columns]]], ignore_index=True)

    # ---- 4. the reader with the admitted concepts
    saved_rev, saved_fam = fr.REVENUE, fr.CONCEPTS["revenue"]
    try:
        fr.REVENUE = tuple(saved_rev) + tuple(ADMITTED)
        fr.CONCEPTS["revenue"] = fr.REVENUE
        after_f = fr.revenue_for(tickers, AS_OF, ext)
    finally:
        fr.REVENUE, fr.CONCEPTS["revenue"] = saved_rev, saved_fam

    yahoo = pd.read_parquet(YAHOO_RUN / "00_raw_fetch.parquet").set_index("Ticker")
    by_rec = {r["Ticker"]: r for r in recs}
    changed, swapped = {}, []
    keys = [k for k in fr.FIELDS + tuple(fr.BENEISH) if not k.endswith("_date")]
    for r in recs:
        t = r["Ticker"]
        b, a = before.get(t) or {}, after_f.get(t) or {}
        moved = [k for k in keys if differs(pd.Series([a.get(k)]), pd.Series([b.get(k)])).iloc[0]]
        guard = fr.fragment_guard(r, a)
        nrec = dict(r)
        if moved:
            if not guard:
                for k in fr.FIELDS + tuple(fr.BENEISH):
                    v = a.get(k)
                    nrec[k] = v if v is not None else (None if k.endswith("_date") else np.nan)
            ya = num(yahoo.loc[t, "totalRevenue_annual"]) if t in yahoo.index else None
            fa = num(a.get("totalRevenue_annual"))
            changed[t] = {
                "concepts_filed": sorted(filers.get(t, ())),
                "fields_moved": moved,
                "was_filled": num(b.get("totalRevenue_annual")) is not None or num(b.get("totalRevenue")) is not None,
                "fy_before": num(b.get("totalRevenue_annual")), "fy_after": fa,
                "ttm_before": num(b.get("totalRevenue")), "ttm_after": num(a.get("totalRevenue")),
                "yahoo_fy_2026_12_07": ya,
                "after_over_yahoo": (round(fa / ya, 4) if fa and ya else None),
                "before_over_yahoo": (round(num(b.get("totalRevenue_annual")) / ya, 4)
                                      if ya and num(b.get("totalRevenue_annual")) else None),
                "guard_fails": guard,
            }
        swapped.append(nrec)

    m_new = metrics(swapped, cfg)
    x = rm.copy()
    for c in reads_revenue:
        x[c] = m_new[c].reindex(x.index)
    after = b2.rank_month(x.reset_index(drop=True), cfg, state)
    a = after.set_index("Ticker")
    cols = score_cols(bb)
    d = (a.loc[both, "Rank"] - bb.loc[both, "Rank"]).abs()
    top_b, top_a = set(bb.index[bb["Rank"] <= 25]), set(a.index[a["Rank"] <= 25])
    per_stock = {t: {"rank": [int(bb.loc[t, "Rank"]), int(a.loc[t, "Rank"])],
                     "composite": [round(float(bb.loc[t, "Composite"]), 2), round(float(a.loc[t, "Composite"]), 2)],
                     **{c: [round(float(bb.loc[t, k]), 1), round(float(a.loc[t, k]), 1)]
                        for c, k in cols.items() if k and c in ("valuation", "quality", "growth")},
                     "metrics": {c: [None if pd.isna(v) else round(float(v), 4)
                                     for v in (rm.loc[t, c], x.loc[t, c])] for c in reads_revenue}}
                 for t in changed if t in bb.index and t in a.index}
    coverage = {c: [int(rm[c].notna().sum()), int(x[c].notna().sum())] for c in reads_revenue}
    out = {
        "run": RUN.name, "as_of": str(AS_OF.date()), "admitted": list(ADMITTED),
        "inventory": inventory, "rows_added": int(len(new)), "co_registrant_rows": co_rows,
        "changed": changed, "per_stock": per_stock, "coverage_before_after": coverage,
        "spearman_composites": round(float(bb.loc[both, "Composite"].corr(a.loc[both, "Composite"], method="spearman")), 5),
        "new_top25": sorted(top_a - top_b), "top25_now_below_40": sorted(t for t in top_b if a.loc[t, "Rank"] > 40),
        "median_rank_move": float(d.median()), "p90_rank_move": float(d.quantile(0.9)), "max_rank_move": int(d.max()),
        "stocks_whose_rank_moved": int((d > 0).sum()),
        "exposure_before": exposures(base), "exposure_after": exposures(after),
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
