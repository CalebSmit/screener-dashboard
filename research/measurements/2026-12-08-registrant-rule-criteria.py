"""The registrant rule's five pre-written criteria, checked on the build (2026-12-08, 13:00 session).

research/2026-12-08-registrant-before-the-cik-column.md section 5 wrote five criteria before the rule
existed; section 8 accepted it. This script checks them against what was built:

1. CB and JCI absent from each of the 28 months 2012-01-31..2014-04-30, counted ``symbol_reused``.
2. IR present in those months and scored from Trane Technologies' record (``renamed: IR -> TT``).
3. No other row added, removed or changed in any month, ``_stmt_age_days`` apart - on the cached
   **metrics** (each stock's own figures). The ranks in the scores files are reported too: inside a
   gap month a peer group that loses CB or JCI re-ranks, which is the rule's own effect.
4. The section 4 validation re-run against the **built** code path: ``backtest_v2.carry_first_ciks_back``
   carries, and ``backtest_v2.build_month`` itself decides (record building stubbed, its decision
   branch untouched), on base run ee8d481c489c (section 8, amendment 1). 0 invented decisions.
5. After the extended rebuild, no gap month holds both ACE and CB, or both TYC and JCI.

"Before" is the copy of the cached months taken before the rebuild (``logs/registrant-before/``,
gitignored). Computes no return and no IC. Writes the JSON beside this file.

    python research/measurements/2026-12-08-registrant-rule-criteria.py [--only 4]
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2 as B  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
BEFORE = ROOT / "logs" / "registrant-before"
BASE_RUN = "ee8d481c489c"
GAP = 28
IGNORED = {"_stmt_age_days"}


def gap_months() -> list[str]:
    raw = json.loads((ROOT / "data/universe_history/ciks_by_month.json").read_text(encoding="utf-8"))
    first = min(m for m, d in raw.items() if d.get("ciks"))
    out = sorted(m for m in raw if m < first)
    assert len(out) == GAP, (len(out), first)
    return out


def _frame_diff(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    cols = sorted((set(a.columns) | set(b.columns)) - IGNORED)
    a, b = a.set_index("Ticker"), b.set_index("Ticker")
    removed, added = sorted(set(a.index) - set(b.index)), sorted(set(b.index) - set(a.index))
    changed = []
    for tk in sorted(set(a.index) & set(b.index)):
        for c in cols:
            if c == "Ticker":
                continue
            x = a.at[tk, c] if c in a.columns else None
            y = b.at[tk, c] if c in b.columns else None
            scalar = not isinstance(x, (list, dict, tuple)) and not isinstance(y, (list, dict, tuple))
            if scalar and pd.isna(x) and pd.isna(y):
                continue
            try:
                same = (x == y) or (isinstance(x, float) and isinstance(y, float) and abs(x - y) <= 1e-12)
            except (TypeError, ValueError):
                same = str(x) == str(y)
            if not bool(same):
                changed.append(tk)
                break
    return {"removed": removed, "added": added, "changed": changed}


def criteria_1_2_3(gap: list[str]) -> dict:
    census = json.loads((ROOT / "cache/v2_census_presample.json").read_text(encoding="utf-8"))
    by_month = {c["month"]: c for c in (census if isinstance(census, list) else census.get("months", census))} \
        if not isinstance(census, dict) or "months" in census else census
    c1, c2 = [], []
    after_scores = pd.read_parquet(ROOT / "cache/v2_scores_presample.parquet")
    for m in gap:
        c = by_month[m]
        tick = set(after_scores.loc[after_scores["month"] == m, "Ticker"])
        reused = set(c["not_scoreable"].get("symbol_reused", []))
        c1.append(m if ({"CB", "JCI"} & tick or not {"CB", "JCI"} <= reused) else None)
        # a renamed member's row carries the symbol it trades under today (WLP -> ELV, and so on)
        c2.append(m if (c["renamed"].get("IR") != "TT" or "TT" not in tick) else None)
    metric_diffs, other_metric_changes = {}, {}
    for p in sorted((BEFORE / "v2_metrics").glob("*.parquet")):
        d = _frame_diff(pd.read_parquet(p), pd.read_parquet(ROOT / "cache/v2_metrics" / p.name))
        m = p.stem
        if any(d.values()):
            metric_diffs[m] = d
        # IR was not scored before at all (``no_price``: today's IR is Gardner Denver, listed 2017);
        # under the rule it is scored on Trane's record, as the row TT
        expected = {"removed": ["CB", "JCI"], "added": ["TT"], "changed": []} if m in gap else \
            {"removed": [], "added": [], "changed": []}
        extra = {k: sorted(set(d[k]) - set(expected[k])) for k in d}
        if any(extra.values()):
            other_metric_changes[m] = extra
    # The scores file kept from before was merged 2026-12-03, a day before the build began ranking
    # within each month's own GICS sector (8018a25), so it differs everywhere for that reason. The
    # control: the kept months' metrics ranked by today's code, against the rebuilt scores file.
    import yaml
    cfg = B.v2_config(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
    ranks = {}
    for p in sorted((BEFORE / "v2_metrics").glob("*.parquet")):
        m = p.stem
        df = pd.read_parquet(p)
        state = {"state": df["_month_state"].iloc[0] if "_month_state" in df and len(df) else None}
        r = B.rank_month(B.with_pit_sectors(df.drop(columns=["_month_state"], errors="ignore"), m), cfg, state)
        cats = [c for c in cfg["factor_weights"] if f"{c}_score" in r]
        a = r[["Ticker", "Composite", "Rank"] + [f"{c}_score" for c in cats]].reset_index(drop=True)
        b = after_scores[after_scores["month"] == m].drop(columns="month").reset_index(drop=True)
        d = _frame_diff(a, b)
        if any(d.values()):
            ranks[m] = {k: len(v) for k, v in d.items()}
    return {
        "1_cb_jci_absent_and_counted_reused": {"months_failing": [m for m in c1 if m], "pass": not any(c1)},
        "2_ir_present_and_renamed_to_tt": {"months_failing": [m for m in c2 if m], "pass": not any(c2)},
        "3_metrics": {"months_with_any_difference": len(metric_diffs),
                      "differences_other_than_cb_jci_removed_and_tt_added": other_metric_changes,
                      "pass": not other_metric_changes},
        "3_scores_report": {"months_whose_scores_differ": sorted(ranks),
                            "outside_the_gap": sorted(set(ranks) - set(gap)),
                            "rows_by_month": ranks},
    }


def criterion_4() -> dict:
    """The section 4 validation, with the built carry and the built decision."""
    inputs = B.Inputs.load(base_run=BASE_RUN)
    raw = json.loads((ROOT / "data/universe_history/ciks_by_month.json").read_text(encoding="utf-8"))
    real = {m: {k: int(v) for k, v in d["ciks"].items()} for m, d in raw.items() if d.get("ciks")}
    months = sorted(raw)
    with_cik = sorted(real)
    members_on = functools.lru_cache(maxsize=None)(B.uh.members_on)
    members = {m: set(members_on(m, allow_network=False).tickers) for m in months}

    # stubs around the decision: every member gets a record, nothing is ranked or cached
    B.uh.members_on = members_on
    B.record_at = lambda sym, inp, t, f=None: ({"Ticker": sym}, None)
    B.market_inputs = lambda inp, t, reg=None: (0.0, 0.0, {"state": None})
    B.market_closes_to = lambda inp, t: None
    B.metrics_month = lambda recs, cfg, mr, rf, mc=None: pd.DataFrame({"Ticker": [r["Ticker"] for r in recs]})
    B.save_metrics = lambda *a, **k: None
    B.with_pit_sectors = lambda m, as_of: m
    B.rank_month = lambda m, cfg, st: m.assign(Composite=50.0, Rank=1)
    cfg = {"factor_weights": {}}

    def decide(m: str, then: dict) -> dict:
        inputs.month_ciks = {m: then} if then else {}
        _, census = B.build_month(m, inputs, cfg)
        out = {tk: "own" for tk in members[m]}
        for tk in census["not_scoreable"].get("symbol_reused", []):
            out[tk] = "symbol_reused"
        for tk, cur in census["renamed"].items():
            out[tk] = f"renamed:{cur}"
        return out

    n = agree = 0
    invented, missed = Counter(), Counter()
    windows = 0
    for i, start in enumerate(with_cik):
        if i < GAP:
            continue
        windows += 1
        gap = with_cik[i - GAP:i]
        pretend = {m: real[m] for m in with_cik if m >= start}
        carried = B.carry_first_ciks_back(pretend, months, members)
        for m in gap:
            truth, got = decide(m, real[m]), decide(m, carried.get(m, {}))
            for tk in truth:
                n += 1
                if truth[tk] == got[tk]:
                    agree += 1
                else:
                    (invented if truth[tk] == "own" else missed)[f"{truth[tk]} -> {got[tk]}"] += 1
    return {"windows": windows, "decisions": n, "decision_agrees": agree,
            "invented_by_the_rule": dict(invented.most_common()),
            "missed_by_the_rule": dict(missed.most_common()),
            "base_run": inputs.base_run, "pass": not invented}


def criterion_5(gap: list[str]) -> dict:
    s = pd.read_parquet(ROOT / "cache/v2_scores_presample_extended.parquet")
    both = []
    for m in gap:
        tick = set(s.loc[s["month"] == m, "Ticker"])
        for pair in (("ACE", "CB"), ("TYC", "JCI")):
            if set(pair) <= tick:
                both.append([m, *pair])
    before = pd.read_parquet(BEFORE / "v2_scores_presample_extended.parquet")
    was = sum(1 for m in gap for pair in (("ACE", "CB"), ("TYC", "JCI"))
              if set(pair) <= set(before.loc[before["month"] == m, "Ticker"]))
    return {"pairs_both_present_after": both, "pairs_both_present_before": was, "pass": not both}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["123", "4", "5"])
    a = ap.parse_args()
    gap = gap_months()
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}
    out["as_of"] = "2026-12-08"
    if a.only in (None, "123"):
        out.update(criteria_1_2_3(gap))
    if a.only in (None, "4"):
        out["4_validation_on_the_built_code"] = criterion_4()
    if a.only in (None, "5"):
        out["5_no_gap_month_holds_both"] = criterion_5(gap)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
