"""Canned model answers for a full read of the fake night's pack (tests only).

Every quote is a real sentence of the pack, so the code gate passes it; nothing here calls a
model, the network or the clock.
"""

import re

from second_opinion import llm, pack, paths
from second_opinion.models import DIMENSIONS, LENSES
from tests.so_fakes import AS_OF, TICKER, night

NOT_CHECKABLE = {"metric": "not_checkable", "direction": "none", "threshold": "none", "by": "next_10Q",
                 "text": "No single reported figure tests this point."}
LENS_SOURCES = {"business_quality": ("S13", "S07"), "balance_sheet_cash": ("S03", "S05"),
                "risks_red_flags": ("S12", "S10")}
SIDE_SOURCES = {"bull": ("S07", "S13", "S03"), "bear": ("S12", "S10", "S04")}


def build(tmp_path, monkeypatch, **extra):
    client, _http, kw = night(tmp_path)
    monkeypatch.setattr(paths, "SHARED_ROOT", kw.pop("root"))
    kw["client"] = client
    kw.update(extra)
    return pack.build_full(TICKER, AS_OF, "top25", **kw)


def sentences(b, sid) -> list[str]:
    """Sentences of one source that are safe to quote: 40-250 characters, no digits, no gap."""
    text = b.pack.source_map[sid]["text"]
    out = []
    for part in re.split(r"(?<=[.])\s+", text):
        part = part.strip()
        if 40 <= len(part) <= 250 and not re.search(r"\d|\[\[|\n|[^\x20-\x7e]", part):
            out.append(part)
    return out


def quote(b, sid, n=0) -> str:
    return sentences(b, sid)[n]


def finding(b, sid, n=0, leans="mixed", text=None, **over) -> dict:
    out = {"finding": "",
           "quote": quote(b, sid, n), "source_id": sid, "speaker": b.pack.source_map[sid]["speaker"],
           "entity": "company", "leans": leans}
    out["finding"] = text or f"The filing describes this in its own words, source {'abcdefghijklmnopq'[int(sid[1:])]} passage {'xyz'[n]}."
    out.update(over)
    return out


def lens_answer(b, lens, findings=None, headline=()) -> dict:
    if findings is None:
        findings = [finding(b, sid, 0, leans) for sid, leans in zip(LENS_SOURCES[lens], ("strength", "weakness"))]
    return {"lens": lens, "cannot_assess": False, "findings": findings, "not_covered": [],
            "headline_metrics": list(headline) if lens == "business_quality" else []}


def point(b, pid, dim, sid, n=1, claim=None, falsifier=None, **over) -> dict:
    out = {"point_id": pid, "dimension": dim, "claim": claim or f"The filing supports this point on {dim.replace('_', ' ')}.",
           "quote": quote(b, sid, n), "source_id": sid, "speaker": b.pack.source_map[sid]["speaker"],
           "entity": "company", "falsifier": dict(falsifier or NOT_CHECKABLE)}
    out.update(over)
    return out


def advocate_answer(b, side, points=None) -> dict:
    if points is None:
        dims = DIMENSIONS[:3] if side == "bull" else DIMENSIONS[2:]
        word = "strength" if side == "bull" else "weakness"
        points = [point(b, f"P{i + 1}", d, sid, claim=f"The filing shows {word} on {d.replace('_', ' ')}.")
                  for i, (d, sid) in enumerate(zip(dims, SIDE_SOURCES[side]))]
    return {"side": side, "points": points, "dimensions_without_evidence": []}


def support_answer(n, levels=None) -> dict:
    levels = levels or {}
    checks = []
    for i in range(1, n + 1):
        level = levels.get(f"C{i}", "yes")
        checks.append({"check_id": f"C{i}", "support": level,
                       "issues": ["none"] if level == "yes" else ["overstates"],
                       "reason": "The quote shows what the claim says." if level == "yes" else "The claim goes past the quote."})
    return {"checks": checks}


def judge_answer(scores=None, better="A", **over) -> dict:
    """``scores``: ``{dim: (score, deciding label)}``; unnamed dimensions score 0 on A1."""
    scores = scores or {}
    out = {}
    for d in DIMENSIONS:
        score, label = scores.get(d, ("0", "A1"))
        out[d] = {"score": score, "deciding_point": label, "reason": f"Decided on {label}.", "contested_note": ""}
    out.update({"summary": "The evidence was strongest on business quality.", "data_gaps": ["debt maturities by year"],
                "pre_mortem": ["Costs rise faster than rates allow, as A1 warns."], "better_supported_case": better})
    out.update(over)
    return out


def plain_answer(scores=None) -> dict:
    scores = scores or {}
    out = {}
    for d in DIMENSIONS:
        score, label = scores.get(d, ("0", "L01"))
        out[d] = {"score": score, "deciding_point": label, "reason": f"Decided on {label}."}
    out["summary"] = "The findings show an ordinary picture."
    return out


def prior_answer(score="0") -> dict:
    return {d: score for d in DIMENSIONS}


def responses(b, over=None, **more) -> dict:
    """Every answer of an eleven-call read, keyed for ``FakeClient``; ``over`` replaces by label."""
    out = {"prior": prior_answer()}
    for lens in LENSES:
        out[f"lens.{lens}"] = lens_answer(b, lens)
    for side in ("bull", "bear"):
        out[f"advocate.{side}"] = advocate_answer(b, side)
    out["support.points"] = support_answer(6)
    out["support.findings"] = support_answer(6)
    out["judge.1"] = judge_answer()
    out["judge.2"] = judge_answer()
    out["plain_judge"] = plain_answer()
    keyed = {}
    for label, answer in out.items():
        keyed[(label, TICKER, 1)] = answer
    for key, answer in dict(over or {}, **more).items():
        label, attempt = key if isinstance(key, tuple) else (key, 1)
        if answer is None:
            keyed.pop((label, TICKER, attempt), None)
        else:
            keyed[(label, TICKER, attempt)] = answer
    return keyed


def fake(b, over=None, **more) -> llm.FakeClient:
    return llm.FakeClient(responses(b, over, **more))


def labels(client) -> list[str]:
    return [c["stage"] for c in client.calls]


def sent(client, label, attempt=1) -> dict:
    return next(c for c in client.calls if c["stage"] == label and c["attempt"] == attempt)


def own_words(text: str) -> str:
    """A prompt without the filing's own text (passages, quotes, the pack): what code and models wrote."""
    for tag in ("passage", "quote", "evidence_pack", "computed_facts"):
        text = re.sub(rf"<{tag}\b.*?</{tag}>", "", text, flags=re.S)
    return text
