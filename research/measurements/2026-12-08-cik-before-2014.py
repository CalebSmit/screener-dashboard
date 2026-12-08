"""Whose symbol was it before the membership history carried a registrant number? (2026-12-08)

`backtest_v2.build_month` tells a reused symbol from a renamed one by comparing the CIK the month's
own Wikipedia revision gives a symbol with the CIK it has today. The revisions carry a CIK column
only from 2014-05-31, so in the 28 months before it the comparison cannot run and today's record
stands for the symbol. The second read of the survivorship build (2026-12-04,
research/2026-10-20-free-survivorship-sources.md section 11) found what that costs: for
2012-01..2014-04 the rows labelled CB and JCI are ACE's and Tyco's - the registrants that hold
those symbols today - while the members of those months were Chubb Corp and Johnson Controls Inc.

The candidate rule measured here ("carry the first known CIK back"):

    in a month before the first revision with a CIK column, a symbol's registrant is the one that
    first revision gives it, **if the symbol was a member in every month from that month to the
    first revision**; otherwise it has none, as today.

Two measurements, neither of which builds a month or touches the engine:

1. EFFECT - the engine's own three-way decision (rename / symbol reused / today's symbol stands),
   replicated line for line from `build_month`, for each of the 28 months, with today's empty map
   and with the carried-back map. Which member-months change, and to what.
2. VALIDATION where the truth is known - pretend the CIK column began 28 months later than some
   month it really existed in, carry that month's CIKs back by the same rule, and compare with the
   CIKs the revisions really gave: per symbol-month, and per engine decision. Done for every
   start month that leaves 28 real months behind it.

Reads the gitignored caches (runs/, cache/, data/universe_history, data/sec/pit). Writes the JSON
beside this file.

    python research/measurements/2026-12-08-cik-before-2014.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import backtest_v2 as B  # noqa: E402
import universe_history as uh  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
GAP = 28                                   # months the real gap is long: 2012-01-31 .. 2014-04-30


def decisions(inputs, tickers: list, then: dict) -> dict:
    """`build_month`'s symbol decision for every member, with ``then`` as the month's symbol -> CIK
    map. A copy of that function's branch, kept in its order because a rename claims a symbol."""
    members, renamed, out = set(tickers), {}, {}
    then_symbol = {c: s for s, c in then.items()}
    for tk in tickers:
        cik_then, cik_now = then.get(tk), inputs.ciks.get(tk)
        if tk in inputs.base and cik_then is not None and cik_now is not None and cik_then != cik_now:
            cur = inputs.current_symbol(tk, members, set(renamed.values()), cik=cik_then)
            if cur is not None:
                renamed[tk] = cur
                out[tk] = f"renamed:{cur}"
            elif then_symbol.get(cik_now) not in (None, tk):
                out[tk] = "symbol_reused"
            else:
                out[tk] = "own"
        elif tk not in inputs.base:
            cur = inputs.current_symbol(tk, members, set(renamed.values()), cik=cik_then)
            if cur is not None:
                renamed[tk] = cur
                out[tk] = f"renamed:{cur}"
            else:
                out[tk] = "absent"
        else:
            out[tk] = "own"
    return out


def carried_back(month: str, first: str, months: list, members: dict, ciks_first: dict) -> dict:
    """The rule: the first revision's CIK for each symbol that was a member in every month from
    ``month`` through ``first``."""
    span = [m for m in months if month <= m <= first]
    kept = set.intersection(*(members[m] for m in span))
    return {s: ciks_first[s] for s in kept if s in ciks_first}


def main() -> int:
    inputs = B.Inputs.load()
    months = sorted(json.loads((ROOT / "data/universe_history/ciks_by_month.json").read_text(encoding="utf-8")))
    real = inputs.month_ciks
    with_cik = sorted(real)
    first = with_cik[0]
    order = {m: list(uh.members_on(m, allow_network=False).tickers) for m in months}
    members = {m: set(v) for m, v in order.items()}
    before = [m for m in months if m < first]
    assert len(before) == GAP, (len(before), first)

    # ---- 1. effect on the 28 months
    changed = defaultdict(lambda: {"months": [], "from": Counter(), "to": Counter()})
    covered = []
    for m in before:
        then = carried_back(m, first, months, members, real[first])
        covered.append(round(len(then) / len(members[m]), 4))
        now, new = decisions(inputs, order[m], {}), decisions(inputs, order[m], then)
        for tk in order[m]:
            if now[tk] != new[tk]:
                c = changed[tk]
                c["months"].append(m)
                c["from"][now[tk]] += 1
                c["to"][new[tk]] += 1
    effect = {tk: {"member_months": len(c["months"]), "first": c["months"][0], "last": c["months"][-1],
                   "from": dict(c["from"]), "to": dict(c["to"]),
                   "cik_first_revision": real[first].get(tk), "cik_today": inputs.ciks.get(tk)}
              for tk, c in sorted(changed.items())}

    # ---- 2. validation: a pretend gap of the same length, wherever 28 real months precede a start
    windows = []
    for i, start in enumerate(with_cik):
        if i < GAP:
            continue
        gap = with_cik[i - GAP:i]
        n = agree = d_n = d_agree = 0
        wrong_cik, wrong_decision = Counter(), []
        for m in gap:
            then = carried_back(m, start, months, members, real[start])
            for s, c in then.items():
                if s in real[m]:
                    n += 1
                    agree += int(real[m][s] == c)
                    if real[m][s] != c:
                        wrong_cik[s] += 1
            truth, got = decisions(inputs, order[m], real[m]), decisions(inputs, order[m], then)
            for tk in order[m]:
                d_n += 1
                d_agree += int(truth[tk] == got[tk])
                if truth[tk] != got[tk]:
                    wrong_decision.append((m, tk, truth[tk], got[tk]))
        kinds = Counter(f"{t} -> {g}" for _, _, t, g in wrong_decision)
        windows.append({"pretend_first": start, "gap": [gap[0], gap[-1]],
                        "symbol_months_compared": n, "cik_agrees": agree,
                        "cik_disagrees_by_symbol": dict(wrong_cik.most_common()),
                        "decisions": d_n, "decision_agrees": d_agree,
                        "decision_differs_by_kind": dict(kinds.most_common()),
                        "decision_differs_symbols": sorted({tk for _, tk, _, _ in wrong_decision})})

    tot_n = sum(w["symbol_months_compared"] for w in windows)
    tot_a = sum(w["cik_agrees"] for w in windows)
    tot_d = sum(w["decisions"] for w in windows)
    tot_da = sum(w["decision_agrees"] for w in windows)
    # the error that matters: the rule *inventing* a reuse or a rename the real CIKs do not show
    invented = Counter()
    missed = Counter()
    for w in windows:
        for k, v in w["decision_differs_by_kind"].items():
            truth, got = k.split(" -> ")
            (invented if truth in ("own", "absent") else missed)[k] += v
    worst = min(windows, key=lambda w: w["decision_agrees"] / w["decisions"])
    out = {
        "as_of": "2026-12-08",
        "rule": "carry the first revision's CIK back to every earlier month the symbol was continuously a member",
        "first_revision_with_ciks": first,
        "gap_months": [before[0], before[-1]],
        "base_run": inputs.base_run,
        "effect": {
            "share_of_members_given_a_cik": {"min": min(covered), "max": max(covered)},
            "symbols_whose_decision_changes": len(effect),
            "member_months_changed": sum(e["member_months"] for e in effect.values()),
            "by_symbol": effect,
        },
        "validation": {
            "windows": len(windows),
            "first_pretend_start": windows[0]["pretend_first"], "last_pretend_start": windows[-1]["pretend_first"],
            "symbol_months_compared": tot_n, "cik_agrees": tot_a,
            "cik_agreement": round(tot_a / tot_n, 5),
            "decisions": tot_d, "decision_agrees": tot_da,
            "decision_agreement": round(tot_da / tot_d, 5),
            "invented_by_the_rule": dict(invented.most_common()),
            "missed_by_the_rule": dict(missed.most_common()),
            "worst_window": {k: worst[k] for k in ("pretend_first", "gap", "decisions", "decision_agrees",
                                                   "decision_differs_by_kind", "decision_differs_symbols")},
            "note": ("The windows overlap (each start month is one window), so the totals count a "
                     "symbol-month once per window it falls in. They are a rate, not a count of "
                     "independent tests."),
        },
        "every_window": windows,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    slim = {k: v for k, v in out.items() if k != "every_window"}
    print(json.dumps(slim, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
