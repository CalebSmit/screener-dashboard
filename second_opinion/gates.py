"""The code gate between stages (BUILD-SPEC.md 8.4): what survives of a lens's findings (F2) and
of an advocate's points (F4). Pure: it reads the pack and the answer, nothing else.

Each item is checked against the ONE source it cites: the source exists, the quote is an exact
copy, the speaker and entity are what the pack says, the numbers in its sentence are in the quote
or the computed facts, and its wording carries no advice word. An item that fails is dropped with
a reason; nothing is repaired except the speaker and the entity, which code knows better.
"""

from dataclasses import dataclass, field

from . import falsifiers, numbers, quotes, words

RETRYABLE = ("words", "numbers")             # reasons a second attempt may cure (6.4, 8.2)


@dataclass
class Gate:
    kept: list = field(default_factory=list)
    dropped: list = field(default_factory=list)      # {"index", "id", "reason", "detail"}
    counts: dict = field(default_factory=dict)
    changes: list = field(default_factory=list)      # speaker and entity corrections, for the log
    retry_words: list = field(default_factory=list)  # (field path, word)
    retry_numbers: list = field(default_factory=list)  # field paths

    @property
    def retryable(self) -> bool:
        return bool(self.retry_words or self.retry_numbers)


def facts_text_of(source_map: dict) -> str:
    return "\n".join(s["text"] for s in source_map.values() if s.get("speaker") == "computed_from_xbrl")


def _entity(value, *, combined: bool, cited_text: str, registrants) -> str:
    if not combined:
        return "company"
    v = (value or "").strip()
    if v.lower() == "company":
        return "company"
    hay = (cited_text + "\n" + "; ".join(registrants or ())).lower()
    return v if v and v.lower() in hay else "not_stated"


def run(items, *, kind: str, source_map: dict, combined_filer: bool = False, registrants=(),
        data_names=(), values=None, earnings_quality=None) -> Gate:
    """``kind`` is ``"finding"`` (a lens) or ``"point"`` (an advocate). Kept items are copies with
    ``quote`` replaced by the verified span, ``speaker``/``entity`` as code sets them, the source's
    label and url, and for a point its gated falsifier (None when its text failed a check)."""
    text_key = "finding" if kind == "finding" else "claim"
    list_key = "findings" if kind == "finding" else "points"
    facts_text = facts_text_of(source_map)
    g = Gate()
    reasons: dict[str, int] = {}
    tiers = {"strict": 0, "loose_only": 0, "not_found": 0, "other": 0}
    seen_quotes = set()

    def drop(i, item, reason, detail=None):
        g.dropped.append({"index": i, "id": item.get("point_id"), "reason": reason, "detail": detail})
        reasons[reason] = reasons.get(reason, 0) + 1

    for i, item in enumerate(items):
        src = source_map.get(item.get("source_id"))
        if src is None:
            drop(i, item, "bad_source", item.get("source_id"))
            continue
        verdict = quotes.verify(item.get("quote", ""), src["text"])
        tiers[verdict.reason if verdict.reason in tiers else "other"] += 1
        if not verdict.ok:
            drop(i, item, "quote", verdict.reason)
            continue
        out = dict(item)
        out["quote"] = verdict.span
        if out.get("speaker") != src["speaker"]:
            g.changes.append({"index": i, "field": "speaker", "from": out.get("speaker"), "to": src["speaker"]})
            out["speaker"] = src["speaker"]
        entity = _entity(out.get("entity"), combined=combined_filer, cited_text=src["text"],
                         registrants=registrants)
        if entity != out.get("entity"):
            g.changes.append({"index": i, "field": "entity", "from": out.get("entity"), "to": entity})
            out["entity"] = entity
        out["source_label"], out["url"] = src.get("label"), src.get("url")
        path = f"{list_key}[{i}].{text_key}"
        hits = words.find_banned(out.get(text_key, ""), data_names)
        num = numbers.check(out.get(text_key, ""), src["text"], facts_text)
        if hits:
            g.retry_words += [(path, w) for w in hits]
        if not num.ok:
            g.retry_numbers.append(path)
        if kind == "point":
            out["falsifier"], out["falsifier_removed"] = _falsifier(
                out.get("falsifier") or {}, i, g, entity=entity, src_text=src["text"],
                facts_text=facts_text, data_names=data_names, values=values,
                earnings_quality=earnings_quality)
        if hits:
            drop(i, item, "words", hits)
            continue
        if not num.ok:
            drop(i, item, "numbers", num.unmatched)
            continue
        key = quotes.norm_quote_strict(out["quote"])
        if key in seen_quotes:
            drop(i, item, "duplicate_quote")
            continue
        seen_quotes.add(key)
        g.kept.append(out)

    g.counts = {"total": len(items), "kept": len(g.kept), "dropped": reasons,
                "quote_strict": tiers["strict"], "quote_loose_only": tiers["loose_only"],
                "quote_not_found": tiers["not_found"], "quote_other": tiers["other"],
                "quote_checked": sum(tiers.values())}
    return g


def _falsifier(f: dict, i: int, g: Gate, *, entity, src_text, facts_text, data_names, values,
               earnings_quality):
    """``(falsifier, removed)``: None and True when the sentence failed the word or number check."""
    path = f"points[{i}].falsifier.text"
    text = f.get("text", "")
    hits = words.find_banned(text, data_names)
    num = numbers.check(text, src_text, facts_text)
    # "falls below 0": a sign change needs no quoted zero, in the sentence as in the threshold (10.6 gate 3)
    num_ok = all(n.value == 0 for u in num.unmatched for n in numbers.numbers_in(u, keep_ignored=True))
    if hits:
        g.retry_words += [(path, w) for w in hits]
    if not num_ok:
        g.retry_numbers.append(path)
    if hits or not num_ok:
        return None, True
    return falsifiers.gate(f, entity=entity, values=values or {}, earnings_quality=earnings_quality,
                           cited_text=src_text, facts_text=facts_text), False


def headline_metrics(names, source_map: dict) -> list[str]:
    """Keep a name only if it appears, case-insensitively, in the release or an MD&A source."""
    hay = "\n".join(s["text"] for s in source_map.values()
                    if s.get("speaker") in ("earnings_release", "management_mdna")).lower()
    out = []
    for n in names or []:
        n = str(n).strip()
        if n and n.lower() in hay and n.lower() not in [x.lower() for x in out]:
            out.append(n)
    return out


def metrics_dropped(previous, source_map: dict) -> list[str]:
    """The earlier vintage's kept names that the current release and MD&A no longer carry."""
    still = [x.lower() for x in headline_metrics(previous, source_map)]
    return [n for n in previous or [] if str(n).strip().lower() not in still]


def metrics_sentence(dropped) -> str | None:
    if not dropped:
        return None
    return ("Measures stressed in the earlier release or MD&A and not found in this one: "
            + ", ".join(dropped) + ".")
