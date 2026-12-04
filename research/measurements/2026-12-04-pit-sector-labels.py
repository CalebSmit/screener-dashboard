"""Today's sector labels against the point-in-time GICS sector, on backtest v2's months (2026-12-04).

`plan/research-engine.md` item 8(e): "v2 assigns each historical member today's sector (the engine
ranks within sector, so this sets every peer group). Measure ... how many members change sector
and how far their within-sector percentiles move. Change nothing until that number is in a note."
The note is `research/2026-12-04-pit-sector-labels.md`.

What it measures, and nothing else - it computes **no return and no information coefficient**, so
nothing it prints is an outcome of any experiment, and nothing in the engine changes:

* For every stock-month in ``cache/v2_metrics`` (176 months, 2012-01 to 2026-08), the sector the
  engine ranked it in (``Sector`` - Yahoo's label, borrowed from one live run, i.e. *today's*),
  the GICS sector that month's own revision of Wikipedia's constituents list gave it ("GICS then"),
  and the GICS sector the newest revision gives it ("GICS now"), both renamed to the engine's
  labels by the table registered for the survivorship test on 2026-12-03 (``SECTOR_LABEL``).
* Three rankings of every month under the published weighting, by the engine's own
  ``backtest_v2.rank_month``: A as built (Yahoo today), B with GICS now, C with GICS then. Where
  a stock has no GICS label the engine's own label is kept, and the count is printed.
  **A vs B is the taxonomy** (Yahoo's sectors are not GICS); **B vs C is time** (reclassifications
  - Real Estate out of Financials in 2016, Communication Services in 2018, payments into
  Financials in 2023 - and companies that changed business). C vs A is both, which is what
  substituting point-in-time GICS for today's label would do.

A stock-month is matched to a revision row by its symbol, else by SEC registrant number (the
engine scores a renamed member under today's symbol: ABC in 2015 is COR in the months).

    python research/measurements/2026-12-04-pit-sector-labels.py            # fetches missing revisions
    python research/measurements/2026-12-04-pit-sector-labels.py --offline  # cached revisions only
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2 as v2  # noqa: E402
import universe_history as uh  # noqa: E402
import v2_experiments as vx  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "extended_inputs", Path(__file__).with_name("2026-12-03-extended-inputs.py"))
xi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xi)

OUT = Path(__file__).with_suffix(".json")
NOW_AS_OF = "2026-12-04"
PRESAMPLE_END = "2019-12-31"


def label(gics: str | None) -> str | None:
    return xi.SECTOR_LABEL.get(gics or "")


def match(ticker: str, table: dict, month_ciks: dict, ciks: dict) -> dict | None:
    """The revision row for an engine ticker: by symbol, else by SEC registrant number."""
    if ticker in table:
        return table[ticker]
    cik = ciks.get(ticker)
    if cik is None:
        return None
    hits = [s for s in table if (month_ciks.get(s) or ciks.get(s)) == cik]
    return table[hits[0]] if len(hits) == 1 else None


def rerank(months: dict, cfg: dict, sectors: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Every month ranked under ``cfg`` with ``Sector`` replaced where ``sectors`` names one."""
    frames = []
    for m, (metrics, state) in months.items():
        df = metrics.copy()
        sub = sectors.get(m, {})
        df["Sector"] = [sub.get(t, s) for t, s in zip(df["Ticker"], df["Sector"])]
        r = v2.rank_month(df, cfg, state)
        frames.append(r[["Ticker", "Composite", "Rank"]].assign(month=m))
    return pd.concat(frames, ignore_index=True)


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """How far ranking ``b`` is from ranking ``a``, month by month and pooled."""
    j = a.merge(b, on=["month", "Ticker"], suffixes=("_a", "_b"))
    rows = []
    for m, g in j.groupby("month"):
        n = len(g)
        pa = g["Composite_a"].rank(pct=True)
        pb = g["Composite_b"].rank(pct=True)
        top_a = set(g.loc[pa > 0.9, "Ticker"])
        top_b = set(g.loc[pb > 0.9, "Ticker"])
        rows.append({
            "month": m, "n": n,
            "spearman": float(g["Composite_a"].rank().corr(g["Composite_b"].rank())),
            "median_abs_pctile_move": float((pa - pb).abs().median() * 100),
            "share_moved_10pct_plus": float(((pa - pb).abs() >= 0.10).mean()),
            "top_tenth_kept": len(top_a & top_b) / len(top_a) if top_a else np.nan,
        })
    pm = pd.DataFrame(rows)

    def summ(x: pd.DataFrame) -> dict:
        return {"months": int(len(x)),
                "spearman_median": round(float(x["spearman"].median()), 4),
                "spearman_min": round(float(x["spearman"].min()), 4),
                "spearman_min_month": x.loc[x["spearman"].idxmin(), "month"] if len(x) else None,
                "median_abs_pctile_move_pts": round(float(x["median_abs_pctile_move"].median()), 2),
                "share_moved_10pct_plus": round(float(x["share_moved_10pct_plus"].mean()), 4),
                "top_tenth_kept_mean": round(float(x["top_tenth_kept"].mean()), 4),
                "top_tenth_kept_min": round(float(x["top_tenth_kept"].min()), 4)}
    pre = pm[pm["month"] <= PRESAMPLE_END]
    post = pm[pm["month"] > PRESAMPLE_END]
    return {"all": summ(pm), "2012-2019": summ(pre), "2020-2026": summ(post)}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)

    months = vx.load_months(pit_sectors=False)   # "A" is the months as cached (load_months substitutes since 13:00)
    names = sorted(months)
    print(f"{len(names)} months, {names[0]} .. {names[-1]}")
    ciks = v2._load_ciks(ROOT)
    month_ciks = v2._load_month_ciks(ROOT)

    then = xi.sectors_by_month(names, args.offline)
    session = None if args.offline else uh._session()
    now_rev = uh.find_revision(NOW_AS_OF, session) if not args.offline else None
    now_revid = str(now_rev["revid"]) if now_rev else str(uh.load_cache()[names[-1]].revid)
    now_table = xi.revision_table(xi.revision_html(now_revid, args.offline, session) or "")
    print(f"GICS now: revision {now_revid} ({len(now_table)} rows)")

    rows = []
    for m in names:
        metrics = months[m][0]
        mc = month_ciks.get(m, {})
        for t, s in zip(metrics["Ticker"], metrics["Sector"]):
            r_then = match(t, then[m], mc, ciks)
            r_now = match(t, now_table, {}, ciks)
            rows.append({"month": m, "Ticker": t, "engine": s,
                         "then": label((r_then or {}).get("gics_sector")),
                         "then_raw": (r_then or {}).get("gics_sector"),
                         "now": label((r_now or {}).get("gics_sector"))})
    lab = pd.DataFrame(rows)
    n = len(lab)
    has_then = lab["then"].notna()
    has_now = lab["now"].notna()
    both = has_then & has_now
    unmapped_raw = Counter(lab.loc[lab["then_raw"].notna() & lab["then"].isna(), "then_raw"])

    def share(mask_diff, mask_base) -> dict:
        k = int((mask_diff & mask_base).sum())
        d = int(mask_base.sum())
        return {"differ": k, "of": d, "share": round(k / d, 4) if d else None}

    pre = lab["month"] <= PRESAMPLE_END
    counts = {
        "stock_months": n,
        "with_gics_then": int(has_then.sum()),
        "with_gics_now": int(has_now.sum()),
        "unmapped_gics_labels": dict(unmapped_raw),
        "engine_vs_then": {"all": share(lab["engine"] != lab["then"], has_then),
                           "2012-2019": share(lab["engine"] != lab["then"], has_then & pre),
                           "2020-2026": share(lab["engine"] != lab["then"], has_then & ~pre)},
        "engine_vs_now (taxonomy)": {"all": share(lab["engine"] != lab["now"], has_now),
                                     "2012-2019": share(lab["engine"] != lab["now"], has_now & pre),
                                     "2020-2026": share(lab["engine"] != lab["now"], has_now & ~pre)},
        "now_vs_then (time)": {"all": share(lab["now"] != lab["then"], both),
                               "2012-2019": share(lab["now"] != lab["then"], both & pre),
                               "2020-2026": share(lab["now"] != lab["then"], both & ~pre)},
    }
    trans = lambda a, b, mask: [  # noqa: E731
        {"from": f, "to": t, "stock_months": int(c)}
        for (f, t), c in Counter(zip(lab.loc[mask, a], lab.loc[mask, b])).most_common(12)]
    counts["top_taxonomy_pairs (engine, gics now)"] = trans("engine", "now", has_now & (lab["engine"] != lab["now"]))
    counts["top_time_pairs (gics then, gics now)"] = trans("then", "now", both & (lab["now"] != lab["then"]))
    # distinct companies whose engine label differs from their GICS-then label in at least one month
    counts["companies_engine_vs_then_any_month"] = int(lab.loc[has_then & (lab["engine"] != lab["then"]), "Ticker"].nunique())
    counts["companies_total"] = int(lab["Ticker"].nunique())

    # sanity: the 2018-09-28 Communication Services reclassification should show between Aug and Oct 2018
    checks = {}
    for t in ("GOOGL", "META", "DIS", "NFLX", "CMCSA", "AMZN", "V", "MA", "SPG", "AMT"):
        sub = lab[(lab["Ticker"] == t) & lab["month"].isin(["2015-12-31", "2016-12-31", "2018-08-31",
                                                             "2018-10-31", "2023-02-28", "2023-04-30"])]
        checks[t] = {r["month"]: [r["engine"], r["then"]] for _, r in sub.iterrows()}
    print(json.dumps(counts, indent=1))
    print(json.dumps(checks, indent=1))

    def sectors_from(col: str) -> dict:
        out: dict = {}
        for (m, t, s) in lab.loc[lab[col].notna(), ["month", "Ticker", col]].itertuples(index=False):
            out.setdefault(m, {})[t] = s
        return out

    cfg = vx.base_config()
    print("ranking A (as built) ...", flush=True)
    a = rerank(months, cfg, {})
    print("ranking B (GICS now) ...", flush=True)
    b = rerank(months, cfg, sectors_from("now"))
    print("ranking C (GICS then) ...", flush=True)
    c = rerank(months, cfg, sectors_from("then"))
    rankings = {"A_vs_B (taxonomy)": compare(a, b),
                "B_vs_C (time)": compare(b, c),
                "A_vs_C (both: substituting point-in-time GICS)": compare(a, c)}
    print(json.dumps(rankings, indent=1))

    summary = {"generated_by": Path(__file__).name, "now_revision": now_revid,
               "label_table": "research/measurements/2026-12-03-extended-inputs.py SECTOR_LABEL",
               "labels": counts, "sanity_checks": checks, "rankings": rankings}
    OUT.write_text(json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return summary


if __name__ == "__main__":
    main()
