"""The milestone-4 measures (BUILD-SPEC.md 9.6): quote and support rates, case-order and
rubric-order bias, the third run, the two judge designs side by side. Pure arithmetic over the
results ``stages.full_read`` returns; nothing here decides a read.
"""

from collections import Counter

from . import combine, llm
from .models import DIMENSIONS

POSITION_ALERT = 0.3


def _num(stated):
    return None if stated == "cannot_assess" else int(stated)


def _rate(n, d):
    return None if not d else round(n / d, 4)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return None if not xs else round(sum(xs) / len(xs), 4)


def _diff_rate(pairs):
    """Share of (a, b) score pairs that differ, counting pairs where both scored."""
    both = [(a, b) for a, b in pairs if a is not None and b is not None]
    return {"pairs": len(both), "differ": sum(1 for a, b in both if a != b),
            "rate": _rate(sum(1 for a, b in both if a != b), len(both))}


def _cost(stage_log, wanted):
    out: dict = {}
    for s in stage_log:
        if wanted(s["label"]):
            for k, v in s["cost_usd_by_model"].items():
                out[k] = round(out.get(k, 0.0) + v, 6)
    return out


def _status_shares(dim_sets):
    """Shares over every (name, dimension): settled (agreed, one apart or settled by a third run),
    split, and cannot assess."""
    c = Counter(status for dims in dim_sets for status, _c, _w in dims.values())
    n = sum(c.values())
    settled = c["agreed"] + c["one_apart"] + c["settled_by_third"]
    return {"dimensions": n, "agreed": c["agreed"], "one_apart": c["one_apart"],
            "settled_by_third": c["settled_by_third"], "split": c["split"], "cannot_assess": c["cannot_assess"],
            "share_settled": _rate(settled, n), "share_split": _rate(c["split"], n)}


def position_effect(runs) -> dict:
    """Each run's stated scores against the place each dimension was shown in. A score is centred
    on the mean of the same name and dimension over that name's runs, so a dimension that scores
    low everywhere does not pass for a position effect."""
    by_key: dict = {}
    for name, run in runs:
        for d in DIMENSIONS:
            s = _num(run["stated"][d])
            if s is not None:
                by_key.setdefault((name, d), []).append((run["order"]["dims"].index(d) + 1, run["order"]["anchors"], s))
    by_pos = {p: [] for p in range(1, 6)}
    by_anchor = {"up": [], "down": []}
    by_dim = {d: {"first": [], "last": []} for d in DIMENSIONS}
    raw = {p: [] for p in range(1, 6)}
    for (name, d), rows in by_key.items():
        centre = sum(s for _p, _a, s in rows) / len(rows)
        for pos, anchors, s in rows:
            by_pos[pos].append(s - centre)
            by_anchor[anchors].append(s - centre)
            raw[pos].append(s)
            if pos == 1:
                by_dim[d]["first"].append(s - centre)
            if pos == 5:
                by_dim[d]["last"].append(s - centre)
    first, last = _mean(by_pos[1]), _mean(by_pos[5])
    per_dim = {}
    for d, v in by_dim.items():
        a, b = _mean(v["first"]), _mean(v["last"])
        per_dim[d] = {"first": a, "last": b, "n_first": len(v["first"]), "n_last": len(v["last"]),
                      "first_minus_last": None if a is None or b is None else round(a - b, 4)}
    effects = [abs(v["first_minus_last"]) for v in per_dim.values() if v["first_minus_last"] is not None]
    overall = None if first is None or last is None else round(first - last, 4)
    up, down = _mean(by_anchor["up"]), _mean(by_anchor["down"])
    return {"runs": len(runs), "scores": sum(len(v) for v in by_pos.values()),
            "mean_centred_score_by_position": {str(p): _mean(v) for p, v in by_pos.items()},
            "mean_stated_score_by_position": {str(p): _mean(v) for p, v in raw.items()},
            "n_by_position": {str(p): len(v) for p, v in by_pos.items()},
            "first_minus_last": overall, "by_dimension": per_dim,
            "anchors": {"up": up, "down": down, "n_up": len(by_anchor["up"]), "n_down": len(by_anchor["down"]),
                        "up_minus_down": None if up is None or down is None else round(up - down, 4)},
            "largest_dimension_effect": max(effects) if effects else None,
            "above_alert": bool((overall is not None and abs(overall) > POSITION_ALERT)
                                or any(e > POSITION_ALERT for e in effects))}


def per_name(ticker: str, result: dict) -> dict:
    entry = result["entry"]
    log = result.get("stage_log") or []
    out = {"state": entry["state"], "reason": entry.get("reason"),
           "calls": sum(s["attempts"] for s in log),
           "retries": sum(s["attempts"] - 1 for s in log),
           "seconds": round(sum(s["seconds"] for s in log), 1),
           "tokens": dict(sum((Counter(s["tokens"]) for s in log), Counter())),
           "cost_usd_by_model": _cost(log, lambda _l: True),
           "calls_by_stage": dict(Counter(llm.base_stage(s["label"]) for s in log for _ in range(s["attempts"])))}
    out["cost_usd_estimate"] = round(sum(out["cost_usd_by_model"].values()), 4)
    if entry["state"] != "read":
        return out
    out.update({"q": entry["q"], "a": entry["a"], "places": entry["places"], "usable_dims": entry["usable_dims"],
                "q_prior": (entry.get("prior") or {}).get("q"), "q_plain": (entry.get("plain") or {}).get("q"),
                "third_run": entry["monitors"]["third_run"], "third_dims": entry["monitors"]["third_dims"],
                "dimensions": {d: {"runs": [v["run1"], v["run2"], v["run3"]], "status": v["status"],
                                   "combined": v["combined"]} for d, v in entry["dimensions"].items()},
                "points": {"bull": len(entry["bull"]), "bear": len(entry["bear"])}})
    return out


def summarise(results: dict) -> dict:
    """``results``: ``{ticker: full_read result}``. The numbers of BUILD-ORDER.md milestone 4."""
    read = {t: r for t, r in results.items() if r["entry"]["state"] == "read"}
    logs = [s for r in results.values() for s in r.get("stage_log") or []]

    # quote match per stage
    quote = {}
    for stage in ("lens", "advocate"):
        counts = [c for r in results.values() for label, c in ((r.get("measures") or {}).get("gates") or {}).items()
                  if llm.base_stage(label) == stage]
        checked = sum(c["quote_checked"] for c in counts)
        strict = sum(c["quote_strict"] for c in counts)
        dropped = Counter()
        for c in counts:
            dropped.update(c["dropped"])
        quote[stage] = {"items": sum(c["total"] for c in counts), "kept": sum(c["kept"] for c in counts),
                        "quote_checked": checked, "strict": strict, "strict_rate": _rate(strict, checked),
                        "loose_only": sum(c["quote_loose_only"] for c in counts),
                        "not_found": sum(c["quote_not_found"] for c in counts),
                        "other_refusals": sum(c["quote_other"] for c in counts), "dropped_by_reason": dict(dropped)}

    # support
    support = {}
    for kind in ("points", "findings"):
        c = Counter()
        for r in read.values():
            c.update(r["measures"]["support"].get(kind) or {})
        n = c["total"]
        support[kind] = {"checked": n, "yes": c["yes"], "partly": c["partly"], "no": c["no"],
                         "yes_rate": _rate(c["yes"], n), "partly_rate": _rate(c["partly"], n), "no_rate": _rate(c["no"], n)}
    rc = Counter()
    for r in read.values():
        rc.update(r["measures"]["support"].get("recheck") or {})
    support["recheck"] = {"sent": rc["sent"], "dropped": rc["dropped"]}

    # wording and retries
    wording = {"stages": len(logs), "retries": sum(s["attempts"] - 1 for s in logs),
               "stages_with_word_hits": sum(1 for s in logs if s["words_hits"] and s["words_hits"][0]),
               "word_hits_first_attempt": sum(len(s["words_hits"][0]) for s in logs if s["words_hits"]),
               "words": dict(Counter(w for s in logs if s["words_hits"] for _p, w in s["words_hits"][0])),
               "stages_with_number_retry": sum(1 for s in logs if s["number_fields"] and s["number_fields"][0]),
               "retries_after_failure": dict(Counter(f for s in logs for f in s["failures"])),
               "word_hits_after_retry": sum(len(s["words_hits"][1]) for s in logs if len(s["words_hits"]) > 1)}

    # case order: swapped runs against same-order repeats
    swap_pairs, same_pairs, swap_stated, same_stated = [], [], [], []
    better_a = Counter()
    all_runs, opus_runs, sonnet_runs = [], [], []
    for t, r in read.items():
        runs = r["measures"]["runs"]
        bias = (r.get("extras") or {}).get("bias") or []
        four = (r.get("extras") or {}).get("four_runs") or []
        for run in runs + bias:
            opus_runs.append((t, run))
        for run in four:
            sonnet_runs.append((t, run))
        if len(runs) >= 2:
            for d in DIMENSIONS:
                swap_pairs.append((runs[0]["scores"][d], runs[1]["scores"][d]))
                swap_stated.append((_num(runs[0]["stated"][d]), _num(runs[1]["stated"][d])))
            same = [runs[0]] + bias
            for i in range(len(same)):
                for j in range(i + 1, len(same)):
                    for d in DIMENSIONS:
                        same_pairs.append((same[i]["scores"][d], same[j]["scores"][d]))
                        same_stated.append((_num(same[i]["stated"][d]), _num(same[j]["stated"][d])))
    all_runs = opus_runs + sonnet_runs
    for group, rows in (("judge", opus_runs), ("four_runs", sonnet_runs)):
        c = Counter(run["better_case"] for _t, run in rows)
        better_a[group] = {"runs": len(rows), "A": c["A"], "B": c["B"], "even": c["even"],
                           "cannot_assess": c["cannot_assess"], "share_A": _rate(c["A"], len(rows)),
                           "bull": sum(1 for _t, run in rows if run["better_supported"] == "bull"),
                           "bear": sum(1 for _t, run in rows if run["better_supported"] == "bear")}
    case_order = {"swap": _diff_rate(swap_pairs), "same_order": _diff_rate(same_pairs),
                  "swap_stated": _diff_rate(swap_stated), "same_order_stated": _diff_rate(same_stated),
                  "better_supported_case": dict(better_a)}

    # the third run
    third = {"reads": len(read), "ran": 0, "changed_places": 0, "names": []}
    for t, r in read.items():
        runs = r["measures"]["runs"]
        if len(runs) < 3:
            continue
        two = {d: combine.combine_dim(runs[0]["scores"][d], runs[1]["scores"][d]) for d in DIMENSIONS}
        before = combine.places(*combine.q_and_a(two)[:2])
        after = r["entry"]["places"]
        third["ran"] += 1
        third["changed_places"] += int(before != after)
        third["names"].append({"ticker": t, "dims": r["entry"]["monitors"]["third_dims"],
                               "places_before": before, "places_after": after})
    third["rate"] = _rate(third["ran"], len(read))
    # what the same-order repeats say a third run would have done (each repeat standing in for run 3)
    would = {"repeats": 0, "would_change_places": 0}
    for t, r in read.items():
        runs = r["measures"]["runs"]
        if len(runs) < 2:
            continue
        for rep in (r.get("extras") or {}).get("bias") or []:
            scores = {1: runs[0]["scores"], 2: runs[1]["scores"]}
            dims, need = combine.combine_two_plus_third(scores)
            if not need:
                continue
            before = combine.places(*combine.q_and_a(dims)[:2])
            scores[3] = rep["scores"]
            after = combine.places(*combine.q_and_a(combine.combine_two_plus_third(scores)[0])[:2])
            would["repeats"] += 1
            would["would_change_places"] += int(before != after)
    third["same_order_repeats_as_third"] = would

    # the two designs
    b_dims, a_dims, b_cost, a_cost = [], [], [], []
    per_name_design = {}
    for t, r in read.items():
        entry = r["entry"]
        if not r["measures"]["runs"]:
            continue
        dims_b = {d: (v["status"], v["combined"], v["weight"]) for d, v in entry["dimensions"].items()}
        b_dims.append(dims_b)
        cost_b = _cost(r["stage_log"], lambda l: l in ("judge.1", "judge.2", "judge.3"))
        b_cost.append(sum(cost_b.values()))
        row = {"two_plus_adaptive_third": {"split": sum(1 for s, _c, _w in dims_b.values() if s == "split"),
                                           "q": entry["q"], "places": entry["places"], "cost_usd_by_model": cost_b}}
        four = (r.get("extras") or {}).get("four_runs") or []
        if len(four) == 4:
            dims_a = {d: combine.combine_four([run["scores"][d] for run in four]) for d in DIMENSIONS}
            a_dims.append(dims_a)
            cost_a = _cost(r["stage_log"], lambda l: l.startswith("judge_sonnet."))
            a_cost.append(sum(cost_a.values()))
            qa = combine.q_and_a(dims_a)
            row["four_runs"] = {"split": sum(1 for s, _c, _w in dims_a.values() if s == "split"),
                                "q": qa[0], "places": combine.places(*qa[:2]), "cost_usd_by_model": cost_a}
        per_name_design[t] = row
    design = {"two_plus_adaptive_third": dict(_status_shares(b_dims), cost_usd_per_read=_mean(b_cost)),
              "four_runs": dict(_status_shares(a_dims), cost_usd_per_read=_mean(a_cost)) if a_dims else None,
              "by_name": per_name_design}
    chosen, why = "two_plus_adaptive_third", "the default; the four-run design was not measured"
    if a_dims and len(a_dims) == len(b_dims):
        sb, sa = design["two_plus_adaptive_third"]["split"], design["four_runs"]["split"]
        cb, ca = design["two_plus_adaptive_third"]["cost_usd_per_read"], design["four_runs"]["cost_usd_per_read"]
        if sa < sb and ca is not None and cb is not None and ca <= cb:
            chosen = "four_runs"
            why = f"four runs end in fewer split dimensions ({sa} against {sb}) and cost no more per read ({ca} against {cb})"
        elif sa < sb:
            why = f"four runs end in fewer split dimensions ({sa} against {sb}) but cost more per read ({ca} against {cb})"
        elif sa == sb:
            why = f"a tie in split dimensions ({sa} each) keeps the default"
        else:
            why = f"the default ends in fewer split dimensions ({sb} against {sa})"
    design["chosen"], design["why"] = chosen, why

    # falsifiers
    fc, reasons = Counter(), Counter()
    for r in read.values():
        for side in ("bull", "bear"):
            for p in r["entry"][side]:
                f = p["falsifier"]
                if f is None:
                    fc["removed"] += 1
                elif f["checkable"]:
                    fc["checkable"] += 1
                else:
                    fc["not_checkable"] += 1
                    reasons[f["reason"]] += 1
    n = sum(fc.values())
    fals = {"points": n, "checkable": fc["checkable"], "not_checkable": fc["not_checkable"], "removed": fc["removed"],
            "not_checkable_share": _rate(fc["not_checkable"], n), "reasons": dict(reasons)}

    models = {}
    for s in logs:
        models.setdefault(llm.base_stage(s["label"]), Counter()).update(s["models"])
    names = {t: per_name(t, r) for t, r in results.items()}
    return {"names_asked": len(results), "names_read": len(read),
            "states": dict(Counter(r["entry"]["state"] for r in results.values())),
            "quote_match": quote, "support": support, "wording": wording, "case_order": case_order,
            "position_effect": {"judge": position_effect(opus_runs), "four_runs": position_effect(sonnet_runs),
                                "all_judge_runs": position_effect(all_runs)},
            "third_run": third, "judge_design": design, "falsifiers": fals,
            "q_against_prior": {t: {"q": v.get("q"), "q_prior": v.get("q_prior"), "q_plain": v.get("q_plain"),
                                    "places": v.get("places")} for t, v in names.items()},
            "models_observed": {k: dict(v) for k, v in models.items()},
            "totals": {"calls": sum(v["calls"] for v in names.values()),
                       "seconds": round(sum(v["seconds"] for v in names.values()), 1),
                       "cost_usd_estimate": round(sum(v["cost_usd_estimate"] for v in names.values()), 4),
                       "cost_usd_by_model": _cost(logs, lambda _l: True)},
            "names": names}
