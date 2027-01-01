"""The published payload (BUILD-SPEC.md 3.7, 12.1): ``latest.json`` and tonight's ranking in, one dict out.

Pure: no clock, no network. Everything the page says about a read is worked out here by code and
copied by the browser, never worked out again there. Display only: nothing in this module is read
by anything that scores, ranks or trades.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from urllib.parse import quote as _pct

from . import combine, settings, words
from .cards import DIM_NAMES as _CARD_NAMES

# The page's names for the five parts (13.3); the plain-text cards keep their own.
DIM_NAMES = dict(_CARD_NAMES, capital_allocation="Capital allocation")

DIMS = ("business_quality", "financial_strength", "risk_red_flags", "fundamental_momentum", "capital_allocation")
SEC_PREFIX = "https://www.sec.gov/Archives/edgar/data/"
NEWS_CREDIT = {"news": "GDELT Project", "news_url": "https://www.gdeltproject.org/"}
RECORD_CREDITS = {"cms_coverage": ("Medicare Coverage Database (CMS)", "https://www.cms.gov/medicare-coverage-database/"),
                  "fedreg": ("Federal Register", "https://www.federalregister.gov/"),
                  "openfda": ("openFDA", "https://open.fda.gov/"),
                  "cpsc": ("U.S. Consumer Product Safety Commission", "https://www.cpsc.gov/Recalls"),
                  "catastrophe": ("OpenFEMA", "https://www.fema.gov/about/openfema")}
MESSAGES = {"missing": "No second opinion tonight.", "stale": "No second opinion tonight.",
            "incomplete": "No second opinion tonight.", "error": "No second opinion tonight.",
            "disabled": "The second opinion is not switched on yet."}
MOVE_NOTE = ("Moves are counted in the second-opinion order and capped at 5 places. "
             "A name can shift when names around it move.")
NOT_SET_UP = "Official records: not set up for this company yet."
LEDGER_AFTER = 10                                   # published nights before "Past reads" shows (13.3 item 8)

# Agreement with the quant (13.3): the related category of three parts, and the two with none.
AGREE = {"business_quality": ("Quality", ("quality",)),
         "fundamental_momentum": ("Growth and Revisions", ("growth", "revisions")),
         "capital_allocation": ("Investment", ("investment",))}
Q_HIGH, Q_LOW, R_LEAN = 67.0, 33.0, 0.5

PAYLOAD_FIELDS = {
    "so_meta": ("state", "message", "reason", "last_read_local", "tracked_since", "early", "reorder_hidden", "cap",
                "order", "coverage", "credits", "dist", "since", "last_filing", "record", "move_note", "head", "lines"),
    "so": ("pub", "pos", "move", "places", "chip", "state", "early", "read_date", "summary", "bull", "bear",
           "bull_n", "bear_n", "dims", "contested_count", "filings", "stale", "gaps", "pre_mortem", "news", "due",
           "insider", "flags", "records", "records_line", "shift", "agree", "dates", "watch", "firm", "changed",
           "ind", "why", "sub", "note", "company", "marks"),
}


# --- small pieces ----------------------------------------------------------------------------------

def nice(iso) -> str | None:
    """``2026-12-03`` as ``Dec 3, 2026``."""
    try:
        d = date.fromisoformat(str(iso)[:10])
    except (TypeError, ValueError):
        return None
    return f"{d.strftime('%b')} {d.day}, {d.year}"


def _day(iso) -> date | None:
    try:
        return date.fromisoformat(str(iso)[:10])
    except (TypeError, ValueError):
        return None


def _places_words(n: int) -> str:
    return f"{abs(n)} place{'' if abs(n) == 1 else 's'} {'higher' if n > 0 else 'lower'}"


def credits(sources=()) -> dict:
    out = dict(NEWS_CREDIT)
    out["records"] = [{"name": RECORD_CREDITS[s][0], "url": RECORD_CREDITS[s][1]} for s in RECORD_CREDITS if s in set(sources)]
    return out


def placeholder(reason: str) -> dict:
    if reason not in MESSAGES:
        raise ValueError(f"unknown placeholder reason {reason!r}")
    return {"so_meta": {"state": "none", "message": MESSAGES[reason], "reason": reason, "last_read_local": None,
                        "tracked_since": None, "early": False, "reorder_hidden": False, "cap": settings.PLACES_CAP,
                        "order": [], "coverage": None, "credits": credits(RECORD_CREDITS), "dist": None,
                        "since": None, "last_filing": None, "record": None, "move_note": MOVE_NOTE,
                        "head": head_text(None, False, False), "lines": None},
            "so": {}}


# --- the view's fixed sentences (13.3), written here so the page copies them and a test can read them ---

HEAD_OPEN = "Written by an AI model from SEC filings; it can be wrong. Not investment advice."
HEAD_HOW = ("It read each company's latest 10-K, 10-Q and earnings release, argued both sides and saw no prices "
            "or quant scores.")
HEAD_PAUSED = "Reordering paused after a pre-registered check; cards and flags still show."
HEAD_EARLY = "Early read: prompts not final."
HOW_MADE = (
    "Code fetched each company's filings from SEC EDGAR and cut them into sections.",
    "One AI pass argued the bull case and another the bear case, each only from quoted filing text.",
    "Code checked that every quote appears word for word in the filing; points that failed were dropped.",
    "A judge pass scored five parts twice, with the cases in swapped order; where the two passes differ, "
    "a third may settle it, and the page says so.",
    "The shift is worked out by code from those scores and capped at 5 places. Nothing here changes the published rank.",
)
AGREE_NOTE = ("Quality, Direction and Investment compare the read's part with the related quant category; "
              "they measure different things (see a card).")
AGREE_LEGEND = "The quant categories are only loosely related to the parts beside them."
NO_COUNTERPART = {"financial_strength": "No quant counterpart.",
                  "risk_red_flags": "Not the quant's Risk score, which measures price swings."}
QUOTE_LINE = "A quote shows the text is in the filing. It doesn't prove the point."
NO_FLAGS = "No restatement, late-filing, going-concern or material-weakness flag found in the filings checked."
NOT_READ = "Not read yet. It is read on a coming night."
NOT_TONIGHT = "No second opinion for this name tonight."
FIRM_WORDS = {"thin": "Thin: too little was scored to lean on.",
              "mixed": "Mixed: parts of this read disagree or are missing.",
              "firm": "Firm: the two reads matched or nearly matched on every part. It can still be wrong."}
MATCH_WORDS = {"same": "Same", "opposite": "Opposite", "mixed": "Mixed", "none": "No read"}
MATCH_LEAN = {"same": "Same lean", "opposite": "Opposite lean", "mixed": "Mixed lean", "none": "No read on this part"}
HOW_COUNTS = {1.0: "full", 0.5: "half"}


def clock(ts) -> str | None:
    """``2026-12-17T23:40:05`` as ``Dec 17, 2026, 11:40 PM CT`` (the PC's own time zone)."""
    t = _parse(ts)
    if t is None:
        return None
    return f"{t.strftime('%b')} {t.day}, {t.year}, {t.hour % 12 or 12}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'} CT"


def head_text(last_read_local, early: bool, reorder_hidden: bool) -> str:
    """The header block, at most 50 words in every state (tests/test_second_opinion_view.py)."""
    parts = [HEAD_OPEN, HEAD_PAUSED if reorder_hidden else HEAD_HOW]
    when = clock(last_read_local)
    if when:
        parts.append(f"Last read: {when}.")
    if early:
        parts.append(HEAD_EARLY)
    return " ".join(parts)


def _n(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def count_line(dist: dict) -> str:
    """How the names' chips divide; its numbers are the chips' own counts (claim distribution_line)."""
    parts = [f"{dist[k]} {w}" for k, w in (("higher", "higher"), ("lower", "lower"), ("same", "about the same place"),
                                           ("not_read", "not read yet"), ("flagged", "flagged")) if dist.get(k)]
    return f"Of {dist['of']}: " + ", ".join(parts) + "."


def coverage_line(cov: dict) -> str:
    """What was checked tonight; a part that is zero is left out (claim coverage_line)."""
    parts = [f"Checked {cov['read']} of {cov['of']}"]
    parts += [f"{cov[k]} {w}" for k, w in (("flagged", "flagged"), ("not_read_yet", "not read yet"),
                                           ("failed", "not read tonight"), ("flags_not_checked", "not checked for filing flags"),
                                           ("records_not_checked", "not checked for official records")) if cov.get(k)]
    return "; ".join(parts) + "."


def since_line(s: dict | None) -> str | None:
    if not s or not nice(s.get("prev_date")):
        return None
    again, moved, waiting = s.get("read_again") or [], s.get("changed_place") or [], s.get("newer_filing_waiting") or []
    d = nice(s["prev_date"]).rsplit(",", 1)[0]
    out = (f"Since the read of {d}: {_n(len(again), 'name', 'names')} read again"
           + (f" ({', '.join(again)})" if again else "") + f"; {_n(len(moved), 'name', 'names')} changed place")
    if waiting:
        out += f"; {_n(len(waiting), 'newer filing', 'newer filings')} waiting"
    return out + "."


def dim_note(status: str, runs: list[str]) -> str | None:
    """What the two (or three) reads did on a part, where they did not simply agree (13.3)."""
    scored = [r for r in runs if r != "?"]
    if status == "one_apart":
        return "The two reads differed by one."
    if status == "settled_by_third" and len(runs) == 3:
        return f"The first two reads differed ({runs[0]} and {runs[1]}); a third read gave {runs[2]}."
    if status == "cannot_assess":
        return "Could not assess from the filings read."
    if status == "split":
        if len(runs) == 3 and len(scored) == 3:
            return f"Contested: the three reads gave {runs[0]}, {runs[1]} and {runs[2]}."
        if len(scored) >= 2:
            return f"Contested: the two reads gave {scored[0]} and {scored[1]}."
        if scored:
            return f"Contested: one read gave {scored[0]}, the other could not assess."
    return None


def how_counts(status: str, w_used) -> str:
    if status not in combine.USABLE:
        return "left out"
    return HOW_COUNTS.get(round(float(w_used), 3), "two-thirds")


def receipt_sum(shift: dict) -> str | None:
    """The last line of "Why it sits here": combine's own figures, never worked out again."""
    if shift.get("q") is None or shift.get("a") is None:
        return None
    raw = combine.places(shift["q"], shift["a"])
    product = shift["scale"] * shift["q"] * shift["a"]
    result = "no shift" if raw == 0 else _places_words(raw)
    return (f"Net lean {shift['q']:+.2f} (of -2 to +2) x agreement {shift['a']:.2f} x {shift['scale']:g} = "
            f"{product:+.2f} -> {result} (cap {shift['cap']})")


def firm_lines(f: dict) -> list[str]:
    return [FIRM_WORDS[f["level"]],
            (f"The two reads agreed on {f['agreed']} of 5 parts; {f['one_apart']} differed by one; "
             f"{f['split']} contested; {f['cannot']} could not be assessed."),
            f"{f['kept']} of {f['total']} points passed the quote and support checks."]


def changed_lines(c: dict | None) -> list[str]:
    if not c:
        return ["First read of this name."]
    prev, trig = nice(c.get("prev_date")), nice(c.get("trigger_date"))
    if c.get("same_filings"):
        return [f"Same filings as the read of {nice(c.get('read_date'))}; nothing changed. "
                f"This read has stood since {nice(c.get('first_date'))} ({_n(c['nights'], 'night', 'nights')})."]
    after = f"Read again after {c.get('trigger_form') or 'a filing'} filed {trig}" if trig else "Read again"
    moved = c.get("chip_from") != c.get("chip_to")
    if not c.get("parts") and not c.get("added") and not c.get("removed") and not moved:
        return [f"{after}; every part held."]
    out = [f"{after}." + (f" Previous read {prev}." if prev else "")]
    out += [f"{p['name']}: {p['from']} to {p['to']}" for p in c["parts"]]
    if c.get("added") or c.get("removed"):
        out.append(f"{_n(c.get('added') or 0, 'new point', 'new points')}; "
                   f"{_n(c.get('removed') or 0, 'point', 'points')} no longer shown.")
    if moved:
        out.append(f"Shift: {c['chip_from']} to {c['chip_to']}.")
    return out


FAIL_PHRASES = (("limit", "the night's limit was reached"), ("cap", "the night's limit was reached"),
                ("no_filing_text", "no usable 10-K or 10-Q text"), ("fetch", "a filing could not be fetched"),
                ("sec", "a filing could not be fetched"))


def fail_phrase(reason) -> str:
    r = str(reason or "").lower()
    return next((words_ for key, words_ in FAIL_PHRASES if key in r), "a step failed twice")


def state_note(entry: dict, state: str) -> str | None:
    """The line a card shows when the name was not read tonight (research/view-design.md Part 6)."""
    earlier = nice(str(entry.get("read_at_utc") or "")[:10]) if entry.get("dimensions") else None
    tail = f"The read from {earlier} is shown." if earlier else "No earlier read."
    if entry.get("read_failed_tonight"):
        return f"Not read tonight: {fail_phrase(entry['read_failed_tonight'])}. {tail}"
    if state == "failed":
        return f"Not read tonight: {fail_phrase(entry.get('reason'))}. {tail}"
    if entry.get("state") == "no_filing_text":
        return "Not read: no usable 10-K or 10-Q text."
    if entry.get("state") == "no_cik":
        return "Not read: the company was not found at the SEC."
    return None if state == "read" else NOT_READ


def ind_line(ind: dict | None) -> str | None:
    if not ind:
        return None
    if ind.get("none_found") or not ind.get("drivers"):
        return "What moves this stock: no commodity link was found in its own filing."
    return f"What moves this stock: {', '.join(ind['drivers'])} (a researched link from its own 10-K)."


def text_fragment(quote: str) -> str:
    """``#:~:text=`` for a verified quote: its first five words and its last three (13.3)."""
    ws = str(quote or "").split()
    if not ws:
        return ""

    def enc(part):
        return _pct(" ".join(part), safe="").replace("-", "%2D")

    if len(ws) <= 8:
        return "#:~:text=" + enc(ws)
    return "#:~:text=" + enc(ws[:5]) + "," + enc(ws[-3:])


def sec_url(url, quote: str | None = None) -> str | None:
    """A sec.gov Archives link, with a text fragment for a quote; anything else is dropped."""
    if not isinstance(url, str) or not url.startswith(SEC_PREFIX) or "#" in url:
        return None
    return url + (text_fragment(quote) if quote else "")


def record_url(url) -> str | None:
    if isinstance(url, str) and url.startswith(tuple(settings.RECORD_URL_PREFIXES) + (SEC_PREFIX,)):
        return url
    return None


def results_due_line(earn, run_date) -> str | None:
    """Shown only when the earnings date is 0 to 3 days after the run date (10.4)."""
    d, run = _day((earn or {}).get("d")), _day(run_date)
    if d is None or run is None or not 0 <= (d - run).days <= 3:
        return None
    return (f"Results due {nice(d.isoformat())}; this read is from filings before them."
            + (" (estimated date)" if (earn or {}).get("est") else ""))


def insider_line(block) -> str | None:
    if not isinstance(block, dict):
        return None

    def side(n, value, one, many):
        word = one if n == 1 else many
        return f"{n} {word}" + (f" ({_usd(value)})" if n and value else "")

    return (f"Open-market trades by officers and directors, last {block.get('window_days', settings.INSIDER_WINDOW_DAYS)} days: "
            f"{side(int(block.get('open_market_buys') or 0), block.get('buy_value_usd'), 'purchase', 'purchases')}; "
            f"{side(int(block.get('open_market_sales') or 0), block.get('sale_value_usd'), 'sale', 'sales')}.")


def _usd(v) -> str:
    v = float(v or 0)
    if v >= 1e9:
        return f"${v / 1e9:.1f} billion"
    if v >= 1e6:
        return f"${v / 1e6:.1f} million"
    if v >= 1e3:
        return f"${v / 1e3:.0f} thousand"
    return f"${v:.0f}"


# --- the scores, recomputed ------------------------------------------------------------------------

def _score(text):
    if text in (None, "", "cannot_assess", "?"):
        return None
    try:
        return int(str(text).replace("+", ""))
    except ValueError:
        return None


def _run_text(text) -> str:
    s = _score(text)
    return "?" if s is None else (f"+{s}" if s > 0 else str(s))


def recompute(dimensions: dict | None) -> tuple[dict, float | None, float | None, int, int]:
    """``(dims, Q, a, usable, places)`` from the stored runs. A stored ``places`` is never trusted."""
    dims = {}
    for d in DIMS:
        v = (dimensions or {}).get(d) or {}
        s1, s2 = _score(v.get("run1")), _score(v.get("run2"))
        if v.get("run3") is not None:
            dims[d] = combine.combine_three(s1, s2, _score(v.get("run3")))
        else:
            dims[d] = combine.combine_dim(s1, s2)
    q, a, usable = combine.q_and_a(dims)
    return dims, q, a, usable, combine.places(q, a)


def hard_flag(entry: dict) -> bool:
    return any((f or {}).get("level") == "hard" for f in entry.get("flags") or [])


def is_stale(entry: dict) -> bool:
    return bool(entry.get("newer_filing_since_read"))


def top_rows(table_data, n: int | None = None) -> list[dict]:
    """Tonight's published top names: rank from the row, never a list position."""
    n = n or settings.TOP_N_SHOWN
    rows = [r for r in table_data or [] if isinstance(r.get("Rank"), (int, float)) and 1 <= r["Rank"] <= n and r.get("Ticker")]
    return sorted(rows, key=lambda r: (r["Rank"], str(r["Ticker"])))[:n]


def second_order(top: list[dict], names: dict, *, hidden: bool | None = None) -> list[dict]:
    """One row per published name, in second-opinion order. The generator and the daily log both call this.

    ``pub`` is the published rank; ``own`` the places the read gave by itself (0 when the name is not
    read, flagged, stale or the reordering is paused); ``move`` is published place minus position.
    """
    hidden = settings.REORDER_HIDDEN if hidden is None else hidden
    info, rows = {}, []
    for i, r in enumerate(top, 1):
        t = r["Ticker"]
        e = names.get(t) or {}
        state = e.get("state") if e.get("state") in ("read", "failed") else "not_read_yet"
        dims, q, a, usable, raw = recompute(e.get("dimensions")) if state == "read" else ({}, None, None, 0, 0)
        hard, stale = hard_flag(e), is_stale(e)
        forced = None
        if state == "read":
            forced = ("paused" if hidden else "flag" if hard else "stale" if stale
                      else "few_parts" if q is None else None)
        own = 0 if (state != "read" or forced) else raw
        info[t] = {"ticker": t, "company": r.get("Company"), "pub": int(r["Rank"]), "ord": i, "state": state, "dims": dims, "q": q, "a": a,
                   "usable": usable, "raw": raw, "own": own, "forced": forced, "hard": hard, "stale": stale}
        rows.append((t, i, own))
    out = []
    for pos, (t, i, own) in enumerate(combine.second_order(rows), 1):
        x = info[t]
        x.update(pos=pos, move=i - pos)
        x["chip"] = combine.move_words(x["state"], x["hard"], own, x["move"])
        out.append(x)
    by = {x["ticker"]: x for x in out}
    for x in out:                                   # the names whose crossing explains a gap between own and shown
        gap = x["move"] - x["own"]
        x["because"] = [] if not gap else [
            u["ticker"] for u in out if u is not x and (
                (gap < 0 and u["ord"] > x["ord"] and u["pos"] < x["pos"]) or
                (gap > 0 and u["ord"] < x["ord"] and u["pos"] > x["pos"]))]
    assert len(by) == len(out)
    return out


def distribution(order: list[dict]) -> dict:
    read = [x for x in order if x["state"] == "read" and not x["hard"]]
    return {"higher": sum(1 for x in read if x["own"] != 0 and x["move"] > 0),
            "lower": sum(1 for x in read if x["own"] != 0 and x["move"] < 0),
            "same": sum(1 for x in read if x["own"] == 0 or x["move"] == 0),
            "not_read": sum(1 for x in order if x["state"] != "read"),
            "flagged": sum(1 for x in order if x["state"] == "read" and x["hard"]),
            "of": len(order)}


# --- per-name blocks -------------------------------------------------------------------------------

def agreement(dims: dict, cat_scores: dict | None) -> list[dict]:
    """Each part against its related quant category; the thresholds are the ones the page states."""
    out = []
    for d, (cat, keys) in AGREE.items():
        vals = [(cat_scores or {}).get(k) for k in keys]
        if any(not isinstance(v, (int, float)) for v in vals):
            continue
        qv = sum(vals) / len(vals)
        q_lean = "high" if qv >= Q_HIGH else "low" if qv <= Q_LOW else "middle"
        status, value, _ = dims.get(d) or combine.CANNOT
        r_lean = None if status not in combine.USABLE else (
            "positive" if value >= R_LEAN else "negative" if value <= -R_LEAN else "neutral")
        pair = (q_lean, r_lean)
        match = ("none" if r_lean is None else
                 "same" if pair in (("high", "positive"), ("middle", "neutral"), ("low", "negative")) else
                 "opposite" if pair in (("high", "negative"), ("low", "positive")) else "mixed")
        out.append({"dim": d, "cat": cat, "q": round(qv), "q_lean": q_lean, "r_lean": r_lean, "match": match,
                    "word": MATCH_WORDS[match], "text": f"{cat} {round(qv)} of 100 - {MATCH_LEAN[match]}"})
    return out


def firm_level(dims: dict, *, kept, total, main_read: bool) -> dict:
    """Firm, Mixed or Thin: the first rule that applies (13.3), with the counts the card prints."""
    R = settings.FIRM_RULES
    st = [dims[d][0] for d in DIMS if d in dims]
    agreed = st.count("agreed")
    one_apart = st.count("one_apart") + st.count("settled_by_third")
    split, cannot = st.count("split"), st.count("cannot_assess")
    usable = agreed + one_apart
    dropped = (total - kept) / total if total else 0.0
    if usable < R["thin_min_usable"] or not main_read or split >= R["thin_contested"]:
        level = "thin"
    elif split >= 1 or one_apart >= R["mixed_one_apart"] or cannot >= 1 or dropped > R["mixed_dropped_share"]:
        level = "mixed"
    else:
        level = "firm"
    return {"level": level, "agreed": agreed, "one_apart": one_apart, "split": split, "cannot": cannot,
            "kept": int(kept or 0), "total": int(total or 0)}


def watch(entry: dict, dims: dict, earn, run_date, names=()) -> list[dict]:
    """Up to three stated tests, each with a status set by code from the stored state only."""
    points = {(p.get("side"), p.get("point_id")): p for s in ("bull", "bear") for p in entry.get(s) or []}
    stored = entry.get("falsifier_status") or {}
    cands = []
    for d in DIMS:
        status, value, _ = dims.get(d) or combine.CANNOT
        if status not in combine.USABLE:
            continue
        for ref in ((entry.get("dimensions") or {}).get(d) or {}).get("deciding") or []:
            p = points.get((ref.get("side"), ref.get("point_id")))
            f = (p or {}).get("falsifier")
            if not f or not f.get("text") or words.find_banned(f["text"], names):
                continue
            cands.append((settings.WEIGHTS[d] * abs(value), d, p, f))
    cands.sort(key=lambda c: -c[0])
    seen, picked = set(), []
    for c in cands:                                   # one entry per point
        k = (c[2]["side"], c[2]["point_id"])
        if k not in seen:
            seen.add(k)
            picked.append(c)
    top = picked[:3]
    for side in ("bull", "bear"):                     # at least one from each side when both exist
        if top and not any(c[2]["side"] == side for c in top):
            extra = next((c for c in picked if c[2]["side"] == side), None)
            if extra:
                top = top[:2] + [extra]
    out = []
    for _, d, p, f in top:
        row = stored.get(f"{p['side']}:{p['point_id']}") or {}
        st = row.get("status") or "pending"
        when = f"the {row.get('form') or 'filing'} filed {nice(row.get('filed')) or 'since'}"
        due = _day((earn or {}).get("d"))
        if not f.get("checkable") or st in ("not_checkable", "not_resolvable"):
            status, text = "cannot", "Cannot be tested from reported figures."
        elif st == "held":
            status, text = "held", f"Tested at {when}: the point held."
        elif st == "broken":
            status, text = "broken", f"Tested at {when}: the point did not hold."
        elif is_stale(entry):
            status, text = "now", "Can be tested now: newer filing waiting"
        elif due and _day(run_date) and due >= _day(run_date):
            status = "due"
            text = f"Not yet tested; next results due {nice(due.isoformat())}" + (" (estimated)" if (earn or {}).get("est") else "")
        else:
            status, text = "pending", "Not yet tested"
        out.append({"dim": d, "side": p["side"], "text": f["text"], "status": status, "status_text": text,
                    "label": f"{DIM_NAMES[d]} - from the {p['side']} case"})
    return out


def _part_text(status, combined) -> str:
    if status == "split":
        return "Contested"
    if status not in combine.USABLE or combined is None:
        return "Could not assess"
    v = float(combined)
    s = f"{v:+g}" if v else "0"
    return s


def changed(entry: dict, dims: dict, chip: str, history=()) -> dict | None:
    """What changed since the earlier read, from the stored ``previous`` block; None when it is the first."""
    prev = entry.get("previous")
    read_day = str(entry.get("read_at_utc") or "")[:10]
    nights = [h for h in history or () if ((h.get("names") or {}).get(entry.get("ticker")) or {}).get("vintage") == entry.get("vintage")]
    first = min([h.get("run_day") for h in nights if h.get("run_day")] or [None], key=lambda v: v or "9999")
    stood = {"first_date": first, "nights": len(nights) + 1, "read_date": read_day or None}
    if nights:                                        # carried: the same read stood on an earlier night
        return dict(stood, same_filings=True)
    if not prev:
        return None
    parts = []
    for d in DIMS:
        old = (prev.get("dims") or {}).get(d) or {}
        a, b = _part_text(old.get("status"), old.get("combined")), _part_text(*(dims.get(d) or combine.CANNOT)[:2])
        if a != b:
            parts.append({"key": d, "name": DIM_NAMES[d], "from": a, "to": b})
    now_keys = {_sha(p.get("quote")) for s in ("bull", "bear") for p in entry.get(s) or []}
    old_keys = set(prev.get("point_keys") or [])
    trig = max((f for f in entry.get("filings_read") or [] if f.get("filed")), key=lambda f: f["filed"], default={})
    old_places = int(prev.get("places") or 0)
    return {"prev_date": str(prev.get("read_at_utc") or "")[:10] or None, **stood,
            "trigger_form": trig.get("form"), "trigger_date": trig.get("filed"), "parts": parts,
            "added": len(now_keys - old_keys), "removed": len(old_keys - now_keys),
            "chip_from": "About the same place" if not old_places else _places_words(old_places), "chip_to": chip}


def _sha(text) -> str:
    import hashlib
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def why_line(x: dict) -> str:
    """The summary of "Why it sits here": the reason itself, so the shift is explained unopened."""
    own, move, because = x["own"], x["move"], x["because"]
    if x["forced"]:
        if x["forced"] == "few_parts":
            return f"no shift; only {x['usable']} of 5 parts could be scored."
        what = {"stale": "a newer filing waits", "flag": "a filing flag stands", "paused": "the reordering is paused"}[x["forced"]]
        return f"no shift while {what}."
    names = ", ".join(because)
    verb = "moved" if len(because) != 1 else "moved"
    if own == 0 and move == 0:
        return "the read gave no shift."
    if own == 0:
        return f"the read gave no shift; shown {_places_words(move)} because {names} {verb} past it." if because \
            else f"the read gave no shift; shown {_places_words(move)} as names around it moved."
    if move == own:
        return f"the read gave {_places_words(own)}."
    shown = "shown at its published place" if move == 0 else f"shown {_places_words(move)}"
    above = x["pub"] - 1
    if own > 0 and not because and above < own:      # nothing, or too little, above it to pass
        room = "it is already first" if above == 0 else f"only {above} place{'' if above == 1 else 's'} above it"
        return f"the read gave {_places_words(own)}; {room}."
    return f"the read gave {_places_words(own)}; {shown} because {names} {verb} past it." if because \
        else f"the read gave {_places_words(own)}; {shown} as names around it moved."


def _points(entry: dict, side: str, names) -> tuple[list[dict], int]:
    rows = []
    for i, p in enumerate(entry.get(side) or []):
        url = sec_url(p.get("url"), p.get("quote"))
        if not p.get("claim") or not p.get("quote") or url is None or words.find_banned(p["claim"], names):
            continue
        rows.append((-(p.get("cited_by_judge") or 0), 0 if p.get("support") == "yes" else 1, i,
                     {"claim": p["claim"], "quote": p["quote"], "label": p.get("source_label") or "Filing", "url": url,
                      "dim": p.get("dimension"), "support": p.get("support")}))
    rows.sort(key=lambda r: r[:3])
    return [r[3] for r in rows[:3]], len(rows)


def _filings(entry: dict, run_date) -> list[dict]:
    out = []
    for f in entry.get("filings_read") or []:
        url = sec_url(f.get("url"))
        if not url or not f.get("form") or not f.get("filed"):
            continue
        m = re.search(r"\d{4}-\d{2}-\d{2}", str(f.get("period") or ""))
        age = (_day(run_date) - _day(f["filed"])).days if _day(run_date) and _day(f["filed"]) else None
        out.append({"label": f"{f['form']} filed {nice(f['filed'])}", "url": url, "form": f["form"], "filed": f["filed"],
                    "period": m.group(0) if m else None, "age_days": age})
    return sorted(out, key=lambda f: f["filed"], reverse=True)


def _flags(entry: dict) -> list[dict]:
    out = []
    for f in entry.get("flags") or []:
        if not f.get("text") or words.find_banned(f["text"]):
            continue
        out.append({"level": f.get("level") or "info", "text": f["text"], "date": f.get("filed"), "url": sec_url(f.get("url"))})
    return out


def _records(entry: dict) -> list[dict]:
    out = []
    for r in (entry.get("records") or [])[:settings.EVENTS_MAX_LINES]:
        if not r.get("text") or words.find_banned(r["text"]):
            continue
        out.append({"text": r["text"], "url": record_url(r.get("url")), "source": r.get("source"), "first_seen": r.get("first_seen")})
    return out


def _dates(entry: dict, filings, flags, records, earn, run_date) -> list[dict]:
    rows = []
    for f in filings:
        is_release = f["form"].upper().startswith("8-K")
        rows.append({"d": f["filed"], "k": "release" if is_release else "filed", "t": "Earnings release" if is_release else f"{f['form']} filed"})
    read_day = str(entry.get("read_at_utc") or "")[:10]
    if read_day:
        rows.append({"d": read_day, "k": "read", "t": "This read"})
    newer = entry.get("newer_filing_since_read") or {}
    if newer.get("filed"):
        rows.append({"d": newer["filed"], "k": "newer", "t": f"Newer filing: {newer.get('form') or 'filing'}"})
    for f in flags:
        if f.get("date"):
            rows.append({"d": f["date"], "k": "flag", "t": f"Filing flag: {f['text']}"})
    for r in records:
        if r.get("first_seen"):
            rows.append({"d": r["first_seen"], "k": "record", "t": "Official record: " + lines_kind(r.get("source"))})
    due = _day((earn or {}).get("d"))
    if due and _day(run_date) and due >= _day(run_date):
        rows.append({"d": due.isoformat(), "k": "due", "t": "Results due", "est": bool((earn or {}).get("est"))})
    return sorted(rows, key=lambda r: (r["d"], r["k"]))


def lines_kind(source) -> str:
    return {"cms_coverage": "Medicare coverage proposal", "fedreg": "Federal Register document", "openfda": "FDA device recall",
            "cpsc": "consumer product recall", "sec_8k_scan": "current report (8-K)", "catastrophe": "disaster declarations"}.get(source, "record")


def _stale_line(entry: dict) -> str | None:
    n = entry.get("newer_filing_since_read")
    if not n:
        return None
    if n.get("form") and n.get("filed"):
        return f"A newer filing ({n['form']}, {nice(n['filed'])}) came after this read; it is read on the next run."
    return "A newer filing came after this read; it is read on the next run."


def _clean(texts, names, cap) -> list[str]:
    kept = [t for t in (texts or []) if isinstance(t, str) and t.strip() and not words.find_banned(t, names)][:cap]
    # a gap found by code is stored with a "code: " prefix; the card prints the sentence alone
    return [(t[6:7].upper() + t[7:]) if t.startswith("code: ") else t for t in kept]


def marks(out: dict, entry: dict) -> list[str]:
    """The list row's note markers, at most two, in the order 13.3 fixes."""
    short = lambda iso: (nice(iso) or "").rsplit(",", 1)[0]           # noqa: E731
    all_ = []
    if any(f["level"] == "hard" for f in out.get("flags") or []):
        all_.append("Flagged in filings")
    if out.get("stale"):
        all_.append("Newer filing waiting")
    due = next((d for d in out.get("dates") or [] if d["k"] == "due"), None)
    if out.get("due") and due:
        all_.append(f"Results due {short(due['d'])}")
    if out.get("contested_count"):
        all_.append(f"{out['contested_count']} contested")
    m = re.match(r"News, ([A-Z][a-z]{2} \d{1,2}), \d{4}", str(out.get("news") or ""))
    if m:
        all_.append(f"News {m.group(1)}")
    return all_[:2]


def _ind(ticker: str, links) -> dict | None:
    try:
        from . import industry
        return industry.context(ticker, links)[2]
    except Exception:
        return None


def card(x: dict, entry: dict, detail: dict, run_date, names, history, links) -> dict:
    """One name's block (3.7). ``x`` is its row from ``second_order``."""
    out = {"pub": x["pub"], "pos": x["pos"], "move": x["move"], "places": x["own"], "chip": x["chip"], "state": x["state"],
           "company": x.get("company"), "note": state_note(entry, x["state"])}
    flags = _flags(entry)
    records = _records(entry)
    out.update({"flags": flags, "records": records,
                "records_line": NOT_SET_UP if entry.get("records_line") == NOT_SET_UP else None,
                "news": entry.get("news") if isinstance(entry.get("news"), str) and not words.find_banned(entry["news"])
                else ("News not checked tonight." if entry.get("news_checked") is False and entry.get("dimensions") else None),
                "insider": insider_line(entry.get("insider")), "due": results_due_line(detail.get("earn"), run_date),
                "ind": None})
    ind = _ind(x["ticker"], links)
    if ind and ind_line(ind) and not words.find_banned(ind_line(ind), names):
        out["ind"] = dict(ind, line=ind_line(ind))
    out["marks"] = marks(out, entry)
    if not entry.get("dimensions"):
        return out
    # A failed name keeps the earlier read's text; its scores still count for nothing tonight.
    dims = x["dims"] or recompute(entry.get("dimensions"))[0]
    bull, bull_n = _points(entry, "bull", names)
    bear, bear_n = _points(entry, "bear", names)
    filings = _filings(entry, run_date)
    read_day = str(entry.get("read_at_utc") or "")[:10] or None
    rows = []
    for d in DIMS:
        v = entry["dimensions"].get(d) or {}
        status, value, aval = dims[d]
        runs = [_run_text(v.get("run1")), _run_text(v.get("run2"))] + ([_run_text(v.get("run3"))] if v.get("run3") is not None else [])
        reason = v.get("reason") if isinstance(v.get("reason"), str) and not words.find_banned(v["reason"], names) else None
        note = v.get("contested_note") if v.get("contested_note") and not words.find_banned(v["contested_note"], names) else None
        rows.append({"key": d, "name": DIM_NAMES[d], "score": value, "status": status, "runs": runs,
                     "weight": settings.WEIGHTS[d], "w_used": aval if status in combine.USABLE else 0.0,
                     "reason": reason, "contested": note, "note": dim_note(status, runs),
                     "how": how_counts(status, aval), "quant": NO_COUNTERPART.get(d)})
    mon = entry.get("monitors") or {}
    main_read = any(str(f.get("form", "")).upper().startswith(("10-K", "10-Q")) for f in entry.get("filings_read") or [])
    summary = entry.get("summary") if isinstance(entry.get("summary"), str) and not words.find_banned(entry["summary"], names) else None
    q, a = (x["q"], x["a"]) if x["state"] == "read" else combine.q_and_a(dims)[:2]
    latest_filed = max((f["filed"] for f in filings), default=None)
    sub = f"AI read, {nice(read_day)}" + (f" - filings to {nice(latest_filed)}" if latest_filed else "") + (" - Early read" if entry.get("early") else "")
    shift = {"own": x["own"], "net": x["move"], "q": None if q is None else round(q, 5), "a": None if a is None else round(a, 5),
             "scale": settings.PLACES_SCALE, "cap": settings.PLACES_CAP, "forced": x["forced"], "because": x["because"],
             "usable": x["usable"] if x["state"] == "read" else combine.q_and_a(dims)[2]}
    shift["sum"] = receipt_sum(shift)
    firm = firm_level(dims, kept=mon.get("points_kept") or bull_n + bear_n, total=mon.get("points_total") or bull_n + bear_n,
                      main_read=main_read)
    firm["lines"] = firm_lines(firm)
    was = changed(entry, dims, x["chip"], history)
    out.update({
        "early": bool(entry.get("early")), "read_date": read_day, "sub": sub, "summary": summary,
        "bull": bull, "bear": bear, "bull_n": bull_n, "bear_n": bear_n, "dims": rows,
        "contested_count": sum(1 for d in DIMS if dims[d][0] == "split" and _score((entry["dimensions"].get(d) or {}).get("run1")) is not None
                               and _score((entry["dimensions"].get(d) or {}).get("run2")) is not None),
        "filings": filings, "stale": _stale_line(entry),
        "gaps": _clean(entry.get("data_gaps"), names, 4), "pre_mortem": _clean(entry.get("pre_mortem"), names, 3),
        "shift": shift,
        "why": why_line(x) if x["state"] == "read" else None,
        "agree": agreement(dims, detail.get("cat_scores")),
        "dates": _dates(entry, filings, flags, records, detail.get("earn"), run_date),
        "watch": watch(entry, dims, detail.get("earn"), run_date, names),
        "firm": firm,
        "changed": dict(was or {}, lines=changed_lines(was)),
    })
    out["marks"] = marks(out, entry)
    return out


# --- the payload -----------------------------------------------------------------------------------

def _parse(ts) -> datetime | None:
    try:
        return datetime.fromisoformat(str(ts)).replace(tzinfo=None)
    except (TypeError, ValueError):
        return None


def load_latest(latest_path, run_timestamp) -> tuple[dict | None, str | None, float | None]:
    """``(latest, reason it cannot be used, age in hours)``."""
    path = Path(latest_path)
    if not path.is_file():
        return None, "missing", None
    try:
        latest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "error", None
    if not isinstance(latest, dict) or latest.get("schema") != 1 or not isinstance(latest.get("names"), dict):
        return None, "error", None
    if latest.get("status") != "complete":
        return latest, "incomplete", None
    run, done = _parse(run_timestamp), _parse(latest.get("finished_at_local"))
    if run is None or done is None:
        return latest, "error", None
    age = (run - done).total_seconds() / 3600
    if age > settings.FRESH_HOURS or age < -1:
        return latest, "stale", age
    return latest, None, age


def since(order: list[dict], names: dict, history) -> dict | None:
    if not history:
        return None
    prev = history[0]
    before = {row[0]: row[1] for row in prev.get("second_order") or [] if isinstance(row, (list, tuple)) and len(row) >= 2}
    old = prev.get("names") or {}
    return {"prev_date": prev.get("run_day"),
            "read_again": [x["ticker"] for x in order if x["state"] == "read" and x["ticker"] in old
                           and old[x["ticker"]].get("vintage") != (names.get(x["ticker"]) or {}).get("vintage")],
            "changed_place": [x["ticker"] for x in order if x["ticker"] in before and before[x["ticker"]] != x["pos"]],
            "newer_filing_waiting": [x["ticker"] for x in order if x["stale"]]}


def record(history, tracked_since) -> dict:
    shown = [h for h in history or () if h.get("publish_view") and isinstance(h.get("dist"), dict)]
    nights = len(shown) + 1
    ledger = [{"d": h.get("run_day"), "read": h["dist"].get("of", 0) - h["dist"].get("not_read", 0),
               "higher": h["dist"].get("higher", 0), "lower": h["dist"].get("lower", 0), "same": h["dist"].get("same", 0),
               "unread": h["dist"].get("not_read", 0)} for h in shown[:10]]
    show = len(shown) >= LEDGER_AFTER
    return {"tracked_since": tracked_since, "prereg_date": getattr(settings, "PREREG_DATE", None), "nights": nights,
            "show_ledger": show, "ledger": ledger if show else []}


def record_lines(rec: dict) -> list[str]:
    out = [f"Second-opinion order tracked since {nice(rec.get('tracked_since'))}; too early to judge."]
    if rec.get("prereg_date"):
        out.append(f"The test that decides whether this reordering stays was fixed on {nice(rec['prereg_date'])}, before any "
                   "result. If the reordered list lines up with worse outcomes, the reordering is switched off and this page says so.")
    return out


def build_payload(latest_path, table_data, stock_detail, run_timestamp, *, history=(), enabled=None, links=None) -> dict:
    """The payload for tonight's page, or a placeholder that says why there is none."""
    if not (settings.PUBLISH_VIEW if enabled is None else enabled):
        return placeholder("disabled")
    latest, reason, _ = load_latest(latest_path, run_timestamp)
    if reason:
        return placeholder(reason)
    names_in = latest["names"]
    top = top_rows(table_data)
    if not top:
        return placeholder("error")
    run_date = str(run_timestamp)[:10]
    # Today's own log is written minutes before the page: "the last read" is an earlier day's.
    history = [h for h in history or () if str(h.get("run_day") or "") < run_date]
    data_names = [str(v) for r in top for v in (r.get("Ticker"), r.get("Company")) if v]
    order = second_order(top, names_in)
    so, sources = {}, set()
    for x in order:
        entry = names_in.get(x["ticker"]) or {}
        so[x["ticker"]] = card(x, entry, (stock_detail or {}).get(x["ticker"]) or {}, run_date, data_names, history, links)
        sources.update(r.get("source") for r in so[x["ticker"]]["records"])
        sources.update(k for k, v in (entry.get("records_checked") or {}).items() if v == "checked")
    flags_unchecked = sum(1 for x in order if any(v != "checked" for v in ((names_in.get(x["ticker"]) or {}).get("flags_checked") or {"": ""}).values()))
    records_unchecked = sum(1 for x in order if x["ticker"] not in names_in or any(
        v != "checked" for v in (names_in[x["ticker"]].get("records_checked") or {}).values()))
    dist = distribution(order)
    tracked = latest.get("tracked_since") or settings.TRACKED_SINCE or run_date
    last_filing = max((f["filed"] for c in so.values() for f in c.get("filings") or []), default=None)
    meta = {"state": "ok", "message": None, "reason": None, "last_read_local": latest.get("finished_at_local"),
            "tracked_since": tracked, "early": bool(latest.get("early")), "reorder_hidden": bool(settings.REORDER_HIDDEN),
            "cap": settings.PLACES_CAP, "order": [x["ticker"] for x in order],
            "coverage": {"read": sum(1 for x in order if x["state"] == "read"),
                         "not_read_yet": sum(1 for x in order if x["state"] == "not_read_yet"),
                         "failed": sum(1 for x in order if x["state"] == "failed"),
                         "flagged": sum(1 for x in order if x["hard"]), "flags_not_checked": flags_unchecked,
                         "records_not_checked": records_unchecked, "of": len(order)},
            "credits": credits(sources), "dist": dist, "since": since(order, names_in, history),
            "last_filing": last_filing, "record": record(history, tracked), "move_note": MOVE_NOTE}
    meta["head"] = head_text(meta["last_read_local"], meta["early"], meta["reorder_hidden"])
    meta["lines"] = {"count": count_line(dist), "coverage": coverage_line(meta["coverage"]), "since": since_line(meta["since"]),
                     "record": record_lines(meta["record"])}
    return {"so_meta": meta, "so": so}
