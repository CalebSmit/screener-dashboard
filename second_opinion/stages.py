"""The full read of one name (BUILD-SPEC.md 7.2, stages F0 to F9).

F0 a name-only prior read (logged, never shown); F1 three lenses; F2 the code gate on their
findings; F3 two advocates who never see each other; F4 the code gate on their points; F5/F6 the
support check; F7 two judge runs with the case order swapped (F7b a third, only when it could
change places); F8 the plain judge (logged, never shown); F9 the combine.

Every model call goes through ``Reader.call``: validate, word-check, retry once, then drop or
fail (6.4). The judge is never given a side's name, the pack or a rank; the advocates are never
given each other's work. Nothing here reads the clock or the network: the pack arrives built and
the client arrives made.
"""

import hashlib
import random
import re
from concurrent.futures import ThreadPoolExecutor

from pydantic import ValidationError

from . import combine, flags as flags_mod, gates, llm, models, ordering, prompting, settings, words
from .models import DIMENSIONS, LENSES
from .pack import _attr, _escape

STEP_ONE = {
    "bull": ("Find the passages in the evidence pack that most strongly show strength, durability or "
             "improvement. Use the lens notes as pointers only."),
    "bear": ("Find the passages in the evidence pack that most strongly show weakness, deterioration, "
             "concentration, leverage, accounting or control problems, or risks specific to this "
             "company. Use the lens notes as pointers only."),
}
SIDES = ("bull", "bear")
MAX_POINTS_CHECKED = 10
MAX_FINDINGS_CHECKED = 24
NO_FLAGS = "None found in the filings checked."
NO_FACTS = "None available."
STEADINESS_ALIAS = "sonnet"                 # Option A's judge, measured beside the default (9.6)
_INDUSTRY = re.compile(r"<industry_context>.*?</industry_context>", re.S)


class StageFailed(Exception):
    def __init__(self, label: str, failure: str):
        super().__init__(f"{label}: {failure}")
        self.label, self.failure = label, failure


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest(), 16)


def first_is_bull(ticker, vintage, prompt_version) -> bool:
    return _seed(ticker, vintage, prompt_version) % 2 == 0


def third_is_bull(ticker, vintage, prompt_version) -> bool:
    return _seed(ticker, vintage, prompt_version, 3) % 2 == 0


def _scrub(text, names):
    """A model-written string, or None when it carries an advice word."""
    return None if text is None or words.find_banned(text, names) else text


# --- rendering ----------------------------------------------------------------------------------

def lens_notes(findings) -> str:
    lines = [f'{f["id"]} [{f["lens"]}, {f["leans"]}, {f["source_id"]}] {f["finding"]}' for f in findings]
    return "\n".join(lines) or "None."


def code_flags_text(flags, flags_checked) -> str:
    lines = flags_mod.pack_lines(flags or [])
    if (flags_checked or {}).get("material_weakness") == "not_checked":
        lines.append("Material-weakness check: Item 9A not found, not checked.")
    return "\n".join(lines) or NO_FLAGS


def computed_facts_text(source_map) -> str:
    """The computed-facts and what-changed sources as plain text: context, never a point."""
    parts = [s["text"] for s in source_map.values() if s.get("kind") in ("facts", "text_change")]
    return "\n".join(parts) or NO_FACTS


def industry_block(pack_text: str) -> str:
    m = _INDUSTRY.search(pack_text or "")
    return m.group(0) if m else ""


def render_falsifier(f) -> str:
    if f is None:
        return '<falsifier metric="not_checkable" direction="none" threshold="none" by="next_10Q">removed</falsifier>'
    return (f'<falsifier metric="{f["metric"]}" direction="{f["direction"]}" threshold="{f["threshold"]}" '
            f'by="{f["by"]}">{_escape(f["text"])}</falsifier>')


def render_point(label: str, p: dict) -> str:
    issues = ",".join(p.get("issues") or []) or "none"
    return (f'<point id="{label}" dimension="{p["dimension"]}" support="{p["support"]}" issues="{issues}" '
            f'speaker="{p["speaker"]}" entity="{_attr(p["entity"])}" source="{_attr(p["source_label"])}">\n'
            f'<claim>{_escape(p["claim"])}</claim>\n<quote>{p["quote"]}</quote>\n'
            f'{render_falsifier(p.get("falsifier"))}\n</point>')


def render_finding(f: dict) -> str:
    issues = ",".join(f.get("issues") or []) or "none"
    return (f'<finding id="{f["id"]}" lens="{f["lens"]}" leans="{f["leans"]}" support="{f["support"]}" '
            f'issues="{issues}" speaker="{f["speaker"]}" entity="{_attr(f["entity"])}" '
            f'source="{_attr(f["source_label"])}">\n<text>{_escape(f["finding"])}</text>\n'
            f'<quote>{f["quote"]}</quote>\n</finding>')


def render_item(check_id: str, item: dict, src: dict) -> str:
    return (f'<item check_id="{check_id}">\n<passage source_id="{item["source_id"]}" form="{_attr(src["form"])}" '
            f'period="{_attr(src["period"])}" section="{_attr(src["section"])}" '
            f'entity_in_claim="{_attr(item["entity"])}">\n{src["text"]}\n</passage>\n'
            f'<claim>{_escape(item["claim"])}</claim>\n<quote>{item["quote"]}</quote>\n</item>')


# --- the reader ---------------------------------------------------------------------------------

class Reader:
    def __init__(self, built, client, *, prompt_version=None, concurrency=None, log=None):
        self.b, self.client = built, client
        self.t = built.ticker
        self.pv = prompt_version or settings.PROMPT_VERSION
        self.names = (built.ticker, built.company)
        self.notes = prompting.sector_notes(built.sector, built.sic)
        self.concurrency = settings.CONCURRENCY if concurrency is None else concurrency
        self.log = log or (lambda *_: None)
        self.stage_log: list[dict] = []
        self.raw: dict = {}                       # label -> the answer used
        self.orders: dict = {}                    # label -> the rubric permutation used
        self.point_maps: dict = {}                # label -> {"A": side, "B": side, "labels": {...}}
        self.gate_counts: dict = {}
        self.support_counts: dict = {}

    # one stage: validate, word-check, retry once, then drop or fail (6.4)
    def call(self, label, user_text, *, context=None, review=None, schema=None, system=None):
        base = llm.base_stage(label)
        model_stage = "judge" if base == "judge_sonnet" else base
        alias = STEADINESS_ALIAS if base == "judge_sonnet" else settings.MODEL_ALIASES[base]
        system_path = prompting.prompt_path(prompting.SYSTEM_PROMPTS[system or model_stage])
        schema = schema or prompting.schema(model_stage)
        rec = {"label": label, "alias": alias, "attempts": 0, "failures": [], "validation": [],
               "words_hits": [], "number_fields": [], "seconds": 0.0, "models": [], "cost_usd_by_model": {},
               "tokens": {}, "input_chars": len(user_text), "used_attempt": None}
        self.stage_log.append(rec)
        text, fallback = user_text, None
        for attempt in (1, 2):
            res = self.client.call(stage=label, model_alias=alias, effort=settings.EFFORT[model_stage],
                                   system_prompt_path=system_path, schema=schema, user_text=text,
                                   timeout_s=settings.CALL_TIMEOUT_S, ticker=self.t, attempt=attempt)
            self._count(rec, res)
            if not res.ok:
                rec["failures"].append(res.failure)
                continue
            answer = res.structured
            try:
                models.validate(model_stage, answer, context)
            except ValidationError as e:
                problems = models.problems(e)
                rec["failures"].append("invalid")
                rec["validation"] = problems
                text = user_text + "\n\n" + prompting.retry_previous_attempt(problems)
                continue
            hits, fields = review(answer) if review else ([], [])
            rec["words_hits"].append([[p, w] for p, w in hits])
            rec["number_fields"].append(list(fields))
            if (hits or fields) and attempt == 1:
                fallback = answer
                blocks = ([prompting.retry_wording(hits)] if hits else []) + \
                         ([prompting.retry_number(fields)] if fields else [])
                text = user_text + "\n\n" + "\n\n".join(blocks)
                continue
            rec["used_attempt"] = attempt
            self.raw[label] = answer
            return answer
        if fallback is not None:                  # the retry itself failed: keep the first answer, minus what the gates drop
            rec["used_attempt"] = 1
            self.raw[label] = fallback
            return fallback
        raise StageFailed(label, rec["failures"][-1] if rec["failures"] else "failed")

    @staticmethod
    def _count(rec, res):
        rec["attempts"] += 1
        rec["seconds"] = round(rec["seconds"] + (res.seconds or 0.0), 1)
        if res.model_observed:
            rec["models"].append(res.model_observed)
        raw = res.raw or {}
        for k, v in (raw.get("cost_usd_by_model") or {}).items():
            if isinstance(v, (int, float)):
                rec["cost_usd_by_model"][k] = round(rec["cost_usd_by_model"].get(k, 0.0) + v, 6)
        for k, v in (raw.get("usage") or {}).items():
            if isinstance(v, (int, float)):
                rec["tokens"][k] = rec["tokens"].get(k, 0) + v

    def together(self, jobs):
        """Run ``jobs`` (no-argument callables) at most ``concurrency`` at a time; results in order."""
        if self.concurrency <= 1 or len(jobs) <= 1:
            return [job() for job in jobs]
        start = getattr(self.client, "start", None)
        if start:
            start()                               # once, before two calls race to do it
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = [pool.submit(job) for job in jobs]
            return [f.result() for f in futures]

    def gate(self, items, kind):
        b = self.b
        return gates.run(items, kind=kind, source_map=b.pack.source_map,
                         combined_filer=b.pack.combined_filer, registrants=b.registrants,
                         data_names=self.names, values=getattr(b.facts, "values", None),
                         earnings_quality=getattr(b.facts, "earnings_quality", None))

    # F0
    def prior(self):
        scored = self.b.selection.tenq or self.b.selection.tenk or {}
        order = ordering.judge_order(self.t, self.b.vintage, self.pv, "prior", 1)
        self.orders["prior"] = order
        user = prompting.prior_user(company=self.b.company, sector=self.b.sector,
                                    form=scored.get("form", ""), filed=scored.get("filed", ""),
                                    period=scored.get("report", ""), order=order)
        try:
            ans = self.call("prior", user, schema=prompting.schema("prior", order["dims"]))
        except StageFailed:
            return None                           # a control, not part of the read (section 14)
        scores = {d: None if ans[d] == "cannot_assess" else int(ans[d]) for d in DIMENSIONS}
        return {"dimensions": {d: ans[d] for d in DIMENSIONS}, "q": combine.q_and_a(combine.single_run(scores))[0]}

    # F1 + F2
    def lens(self, lens):
        label = f"lens.{lens}"

        def loose(ans):
            return [(f"{key}[{i}]", w) for key in ("not_covered", "headline_metrics")
                    for i, t in enumerate(ans.get(key) or []) for w in words.find_banned(str(t), self.names)]

        def review(ans):
            g = self.gate(ans.get("findings") or [], "finding")
            return g.retry_words + loose(ans), g.retry_numbers

        ans = self.call(label, prompting.lens_user(self.b.pack.text, self.notes, lens),
                        context={"lens": lens}, review=review)
        g = self.gate(ans.get("findings") or [], "finding")
        self.gate_counts[label] = g.counts
        clean = [m for m in ans.get("headline_metrics") or [] if not words.find_banned(str(m), self.names)]
        return {"lens": lens, "kept": g.kept, "dropped": g.dropped, "changes": g.changes,
                "headline_metrics": gates.headline_metrics(clean, self.b.pack.source_map)}

    # F3 + F4
    def advocate(self, side, notes_text):
        label = f"advocate.{side}"
        user = prompting.fill(prompting.load("advocate_user.txt"), {
            "PACK": self.b.pack.text, "SECTOR_NOTES": self.notes, "LENS_NOTES": notes_text,
            "STEP_ONE": STEP_ONE[side], "SIDE": side})

        def review(ans):
            g = self.gate(ans.get("points") or [], "point")
            return g.retry_words, g.retry_numbers

        ans = self.call(label, user, context={"side": side}, review=review, system=side)
        g = self.gate(ans.get("points") or [], "point")
        self.gate_counts[label] = g.counts
        for p in g.kept:
            p["side"] = side
        return {"side": side, "kept": g.kept, "dropped": g.dropped, "changes": g.changes,
                "total": len(ans.get("points") or []),
                "dimensions_without_evidence": list(ans.get("dimensions_without_evidence") or [])}

    # F5 / F6 and the recheck (8.5)
    def _support_call(self, kind, items):
        """``{position in items: check}``; a missing id counts as ``no``."""
        order = list(range(len(items)))
        random.Random(_seed(self.t, self.b.vintage, self.pv, "support", kind)).shuffle(order)
        ids = {f"C{n}": i for n, i in enumerate(order, 1)}
        body = "\n".join(render_item(cid, items[i], self.b.pack.source_map[items[i]["source_id"]])
                         for cid, i in ids.items())
        user = prompting.fill(prompting.load("support_user.txt"), {"ITEMS": body})

        def review(ans):
            return [(f"checks[{n}].reason", w) for n, c in enumerate(ans.get("checks") or [])
                    for w in words.find_banned(c.get("reason", ""), self.names)], []

        ans = self.call(f"support.{kind}", user, context={"check_ids": list(ids)}, review=review)
        out = {}
        for c in ans.get("checks") or []:
            if c.get("check_id") in ids:
                out[ids[c["check_id"]]] = {"support": c["support"],
                                           "issues": [x for x in c.get("issues") or [] if x != "none"],
                                           "reason": _scrub(c.get("reason"), self.names)}
        return {i: out.get(i, {"support": "no", "issues": [], "reason": None}) for i in range(len(items))}

    def support(self, points, findings):
        """Sets ``support``/``issues`` on every item and returns ``(points, findings)`` that survive."""
        def as_item(x, text_key):
            return {"source_id": x["source_id"], "entity": x["entity"], "claim": x[text_key], "quote": x["quote"]}

        groups = [("points", points[:MAX_POINTS_CHECKED], "claim"),
                  ("findings", findings[:MAX_FINDINGS_CHECKED], "finding")]
        jobs = [(lambda k=kind, xs=xs, key=key: self._support_call(k, [as_item(x, key) for x in xs]))
                for kind, xs, key in groups if xs]
        results = iter(self.together(jobs))
        partly = []
        for kind, xs, key in groups:
            checks = next(results) if xs else {}
            for i, x in enumerate(xs):
                x["support"], x["issues"] = checks[i]["support"], checks[i]["issues"]
                x["support_reason"] = checks[i]["reason"]
                if x["support"] == "partly":
                    partly.append((x, key))
            self.support_counts[kind] = {v: sum(1 for x in xs if x["support"] == v) for v in ("yes", "partly", "no")}
            self.support_counts[kind]["total"] = len(xs)
        dropped_at_recheck = 0
        if partly:
            checks = self._support_call("recheck", [as_item(x, key) for x, key in partly])
            for i, (x, _key) in enumerate(partly):
                x["recheck"] = checks[i]["support"]
                if x["recheck"] == "no":          # best of two: kept only when the second look does not refuse it
                    x["support"] = "no"
                    dropped_at_recheck += 1
        self.support_counts["recheck"] = {"sent": len(partly), "dropped": dropped_at_recheck}
        keep = lambda xs: [x for x in xs if x.get("support") in ("yes", "partly")]
        return keep(points[:MAX_POINTS_CHECKED]), keep(findings[:MAX_FINDINGS_CHECKED])

    # F7, F7b and the extra runs of the bias check and the steadiness measure
    def judge_inputs(self):
        sm = self.b.pack.source_map
        return {"SECTOR_NOTES": self.notes,
                "CODE_FLAGS": code_flags_text(self.b.flags, self.b.flags_checked),
                "COMPUTED_FACTS": computed_facts_text(sm),
                "INDUSTRY_CONTEXT": industry_block(self.b.pack.text)}

    def case_map(self, by_side, a_side, shuffle_key):
        """The labels of one run: ``{"A1": point, ...}`` and the stored mapping."""
        b_side = "bear" if a_side == "bull" else "bull"
        labels, stored = {}, {"A": a_side, "B": b_side, "labels": {}}
        for letter, side in (("A", a_side), ("B", b_side)):
            pts = list(by_side[side])
            random.Random(_seed(self.t, self.b.vintage, self.pv, shuffle_key, letter)).shuffle(pts)
            for n, p in enumerate(pts, 1):
                labels[f"{letter}{n}"] = p
                stored["labels"][f"{letter}{n}"] = f'{side}:{p["point_id"]}'
        return labels, stored

    def judge_run(self, label, by_side, *, a_side, shuffle_key, order_key):
        labels, stored = self.case_map(by_side, a_side, shuffle_key)
        order = ordering.judge_order(self.t, self.b.vintage, self.pv, *order_key)
        self.orders[label], self.point_maps[label] = order, stored
        case = lambda letter: "\n".join(render_point(k, p) for k, p in labels.items() if k[0] == letter)
        user = prompting.fill(prompting.load("judge_user.txt"), dict(
            self.judge_inputs(), CASE_A=case("A"), CASE_B=case("B"), RUBRIC=prompting.render_rubric(order)))
        user = re.sub(r'(<case id="[AB]">)\n\n(</case>)', r"\1\2", user)       # an empty case (7.2)

        def review(ans):
            hits = []
            for d in DIMENSIONS:
                for key in ("reason", "contested_note"):
                    hits += [(f"{d}.{key}", w) for w in words.find_banned(ans[d].get(key) or "", self.names)]
            hits += [("summary", w) for w in words.find_banned(ans.get("summary") or "", self.names)]
            for key in ("data_gaps", "pre_mortem"):
                hits += [(f"{key}[{i}]", w) for i, t in enumerate(ans.get(key) or [])
                         for w in words.find_banned(t, self.names)]
            return hits, []

        ans = self.call(label, user, context={"labels": set(labels)}, review=review,
                        schema=prompting.schema("judge", order["dims"]))
        scores = {d: combine.run_score(ans, d, labels) for d in DIMENSIONS}
        better = {"A": stored["A"], "B": stored["B"]}.get(ans["better_supported_case"], ans["better_supported_case"])
        return {"label": label, "answer": ans, "scores": scores, "labels": labels, "map": stored,
                "order": order, "better_supported": better, "a_side": a_side}

    # F8
    def plain(self, findings, run=1):
        """The plain judge. Runs 2 and 3 are the plain x3 arm: the same findings, their own rubric order."""
        label = "plain_judge" if run == 1 else f"plain_judge.{run}"
        order = ordering.judge_order(self.t, self.b.vintage, self.pv, "plain_judge", run)
        self.orders[label] = order
        by_id = {f["id"]: f for f in findings}
        user = prompting.fill(prompting.load("plain_judge_user.txt"), dict(
            self.judge_inputs(), FINDINGS="\n".join(render_finding(f) for f in findings),
            RUBRIC=prompting.render_rubric(order)))

        def review(ans):
            hits = [(f"{d}.reason", w) for d in DIMENSIONS
                    for w in words.find_banned(ans[d].get("reason") or "", self.names)]
            return hits + [("summary", w) for w in words.find_banned(ans.get("summary") or "", self.names)], []

        ans = self.call(label, user, context={"labels": set(by_id)}, review=review,
                        schema=prompting.schema("plain_judge", order["dims"]))
        scores = {d: combine.run_score(ans, d, by_id) for d in DIMENSIONS}
        return {"dimensions": {d: ans[d]["score"] if scores[d] is not None else "cannot_assess" for d in DIMENSIONS},
                "stated": {d: ans[d]["score"] for d in DIMENSIONS},
                "q": combine.q_and_a(combine.single_run(scores))[0]}


def _score_text(s) -> str:
    return "cannot_assess" if s is None else (f"+{s}" if s > 0 else str(s))


def _dimension_entry(d, runs, dims, names):
    """One dimension of the per-name entry (3.2): the runs, the combine, and run 1's words."""
    first = runs[0]["answer"][d]
    deciding = []
    for r in runs:
        if r["scores"][d] is None:
            continue
        p = r["labels"][r["answer"][d]["deciding_point"]]
        ref = {"side": p["side"], "point_id": p["point_id"]}
        if ref not in deciding:
            deciding.append(ref)
    status, combined_, weight = dims[d]
    return {"run1": _score_text(runs[0]["scores"][d]), "run2": _score_text(runs[1]["scores"][d]),
            "run3": _score_text(runs[2]["scores"][d]) if len(runs) > 2 else None,
            "stated": [r["answer"][d]["score"] for r in runs],
            "status": status, "combined": combined_, "weight": weight, "deciding": deciding,
            "reason": _scrub(first.get("reason"), names),
            "contested_note": _scrub(first.get("contested_note"), names)}


def _shown_point(p, cited) -> dict:
    f = p.get("falsifier")
    return {"side": p["side"], "point_id": p["point_id"], "dimension": p["dimension"], "claim": p["claim"],
            "quote": p["quote"], "source_label": p["source_label"], "url": p["url"], "speaker": p["speaker"],
            "entity": p["entity"], "support": p["support"], "issues": p.get("issues") or [],
            "falsifier": None if f is None else {k: f[k] for k in
                                                 ("metric", "direction", "threshold", "by", "text", "checkable", "reason")},
            "cited_by_judge": cited}


def _filings_read(source_map) -> list[dict]:
    out: dict = {}
    for s in source_map.values():
        if not s.get("accession"):
            continue
        row = out.setdefault(s["accession"], {"form": s["form"], "filed": s["filed"], "period": s["period"],
                                              "accession": s["accession"], "url": s["url"], "sections": []})
        if s["section"] not in row["sections"]:
            row["sections"].append(s["section"])
    return list(out.values())


def base_entry(built, state, reason=None) -> dict:
    out = {"ticker": built.ticker, "cik": built.cik, "company": built.company, "sector": built.sector,
           "state": state, "vintage": built.vintage or None}
    if reason:
        out["reason"] = reason
    return out


def full_read(built, client, *, bias_check=False, steadiness=False, plain_x3=False, concurrency=None,
              prompt_version=None, read_at_utc=None, log=None) -> dict:
    """Read one name. Returns ``{"entry", "raw_stage_outputs", "judge_order", "point_maps",
    "stage_log", "measures", "extras"}``; ``entry`` is the per-name entry of ``latest.json``.
    A usage limit or a sign-in problem raises out of here; any other failure is a ``failed`` entry."""
    if not built.cik:
        return {"entry": base_entry(built, "no_cik")}
    if built.pack is None or not any(s.get("accession") for s in built.pack.source_map.values()):
        return {"entry": base_entry(built, "no_filing_text")}
    r = Reader(built, client, prompt_version=prompt_version, concurrency=concurrency, log=log)
    try:
        return _read(r, bias_check, steadiness, read_at_utc, plain_x3)
    except StageFailed as e:
        return {"entry": base_entry(built, "failed", f"{llm.base_stage(e.label)}: {e.failure}"),
                "stage_log": r.stage_log, "raw_stage_outputs": r.raw, "failed_stage": e.label}


def _read(r: Reader, bias_check: bool, steadiness: bool, read_at_utc, plain_x3: bool = False) -> dict:
    b, names = r.b, r.names
    # F0 beside F1, then F2
    first = r.together([r.prior] + [(lambda lens=lens: r.lens(lens)) for lens in LENSES])
    prior, lenses = first[0], first[1:]
    findings = []
    for out in lenses:
        for f in out["kept"]:
            findings.append(dict(f, id=f"L{len(findings) + 1:02d}", lens=out["lens"]))
    headline = next((o["headline_metrics"] for o in lenses if o["lens"] == "business_quality"), [])

    # F3 + F4: blind and in parallel
    notes_text = lens_notes(findings)
    advocates = r.together([(lambda side=side: r.advocate(side, notes_text)) for side in SIDES])
    points = [p for a in advocates for p in a["kept"]]
    points_total = sum(a["total"] for a in advocates)

    # F5 + F6
    points, findings = r.support(points, findings)
    by_side = {side: [p for p in points if p["side"] == side] for side in SIDES}

    # F7 (+ F7b)
    runs, extras, third = [], {}, []
    if points:
        bull_first = first_is_bull(r.t, b.vintage, r.pv)
        a1 = "bull" if bull_first else "bear"
        a2 = "bear" if bull_first else "bull"
        runs.append(r.judge_run("judge.1", by_side, a_side=a1, shuffle_key=1, order_key=("judge", 1)))
        runs.append(r.judge_run("judge.2", by_side, a_side=a2, shuffle_key=2, order_key=("judge", 2)))
        run_scores = {1: runs[0]["scores"], 2: runs[1]["scores"]}
        dims, third = combine.combine_two_plus_third(run_scores)
        if third:
            a3 = "bull" if third_is_bull(r.t, b.vintage, r.pv) else "bear"
            try:
                runs.append(r.judge_run("judge.3", by_side, a_side=a3, shuffle_key=3, order_key=("judge", 3)))
                run_scores[3] = runs[2]["scores"]
                dims, _ = combine.combine_two_plus_third(run_scores)
            except StageFailed:
                pass                              # the pivotal dimensions keep their two-run status (section 14)
        if bias_check:                            # run 1 again, twice: same case order and labels, fresh rubric order
            extras["bias"] = [_extra(r.judge_run(f"judge.b{n}", by_side, a_side=a1, shuffle_key=1,
                                                 order_key=("judge_bias", n))) for n in (1, 2)]
        if steadiness:                            # Option A: four runs on the other alias, two per case order
            extras["four_runs"] = [_extra(r.judge_run(f"judge_sonnet.{n}", by_side, a_side=a1 if n % 2 else a2,
                                                      shuffle_key=10 + n, order_key=("judge_sonnet", n)))
                                   for n in (1, 2, 3, 4)]
    else:
        dims = {d: combine.CANNOT for d in DIMENSIONS}

    # F8
    plain = r.plain(findings) if findings else None
    if plain_x3 and plain:                        # Test 1's cost-matched arm: two more plain runs (EVALUATION-SPEC 1)
        extras["plain_x3"] = [plain] + _more_plain(r, findings)

    # F9
    q, a, usable = combine.q_and_a(dims)
    cited: dict = {}
    for run in runs:
        for d in DIMENSIONS:
            if run["scores"][d] is not None:
                p = run["labels"][run["answer"][d]["deciding_point"]]
                cited[(p["side"], p["point_id"])] = cited.get((p["side"], p["point_id"]), 0) + 1
    shown = {side: [_shown_point(p, cited.get((side, p["point_id"]), 0)) for p in by_side[side]] for side in SIDES}
    first_answer = runs[0]["answer"] if runs else {}
    judge_gaps = [f"judge: {g}" for g in first_answer.get("data_gaps") or [] if not words.find_banned(g, names)]
    both_scored = [d for d in DIMENSIONS if runs and runs[0]["scores"][d] is not None and runs[1]["scores"][d] is not None]
    case_chars = lambda side: sum(len(p["claim"]) + len(p["quote"]) for p in by_side[side])
    tc = b.text_change
    entry = base_entry(b, "read")
    entry.update({
        "read_at_utc": read_at_utc, "early": bool(settings.EARLY_LABEL),
        "filings_read": _filings_read(b.pack.source_map),
        "summary": _scrub(first_answer.get("summary"), names),
        "bull": shown["bull"], "bear": shown["bear"],
        "dimensions": ({d: _dimension_entry(d, runs, dims, names) for d in DIMENSIONS} if runs else
                       {d: {"run1": "cannot_assess", "run2": "cannot_assess", "run3": None, "stated": [],
                            "status": "cannot_assess", "combined": None, "weight": None, "deciding": [],
                            "reason": None, "contested_note": None} for d in DIMENSIONS}),
        "q": q, "a": a, "usable_dims": usable, "places": combine.places(q, a),
        "plain": None if plain is None else {"dimensions": plain["dimensions"], "q": plain["q"]},
        "prior": prior,
        "judge_order": {f"run{n}": (r.orders.get(f"judge.{n}")) for n in (1, 2, 3)},
        "text_change": None if tc is None else {k: v for k, v in tc.as_dict().items() if k != "data_gaps"},
        "earnings_quality": {k: (getattr(b.facts, "earnings_quality", None) or {}).get(k)
                             for k in ("accruals_to_assets", "cash_conversion")},
        "headline_metrics": headline, "metrics_dropped": list(getattr(b, "metrics_dropped", []) or []),
        "flags": b.flags, "flags_checked": b.flags_checked,
        "industry_context": industry_block(b.pack.text) or None,
        "xchk_note": getattr(b.facts, "xchk_note", None),
        "data_gaps": [f"code: {g}" if not str(g).startswith("code:") else g for g in b.pack.data_gaps] + judge_gaps,
        "pre_mortem": [s for s in first_answer.get("pre_mortem") or [] if not words.find_banned(s, names)],
        "monitors": {"bull_points": len(by_side["bull"]), "bear_points": len(by_side["bear"]),
                     "bear_conceded": len(by_side["bear"]) <= 1,
                     "bull_chars": case_chars("bull"), "bear_chars": case_chars("bear"),
                     "swap_differences": sum(1 for d in both_scored if runs[0]["scores"][d] != runs[1]["scores"][d]),
                     "swap_pairs": len(both_scored), "third_run": len(runs) > 2, "third_dims": third,
                     "points_total": points_total, "points_kept": len(points),
                     "better_supported": {f"run{n}": run["better_supported"] for n, run in enumerate(runs, 1)}},
        "newer_filing_since_read": None,
    })
    return {"entry": entry, "raw_stage_outputs": r.raw, "judge_order": r.orders, "point_maps": r.point_maps,
            "stage_log": r.stage_log,
            "measures": {"gates": r.gate_counts, "support": r.support_counts,
                         "runs": [_extra(run) for run in runs],
                         "findings_kept": len(findings), "pack_chars": b.pack.chars,
                         "plain_stated": None if plain is None else plain["stated"]},
            "extras": extras}


def _more_plain(r: Reader, findings) -> list:
    out = []
    for n in (2, 3):
        try:
            out.append(r.plain(findings, run=n))
        except StageFailed:
            pass                                  # a failed run is a run not scored; two scored runs still count
    return out


def plain_read(built, client, *, x3=False, concurrency=None, prompt_version=None, log=None) -> dict:
    """The plain setup alone: three lenses, the lens support check and the plain judge (5 calls; 7 with ``x3``)."""
    if not built.cik or built.pack is None:
        return {"plain": None, "reason": "no_filing_text"}
    r = Reader(built, client, prompt_version=prompt_version, concurrency=concurrency, log=log)
    try:
        findings = []
        for out in r.together([(lambda lens=lens: r.lens(lens)) for lens in LENSES]):
            for f in out["kept"]:
                findings.append(dict(f, id=f"L{len(findings) + 1:02d}", lens=out["lens"]))
        _, findings = r.support([], findings)
        if not findings:
            return {"plain": None, "reason": "no_findings", "stage_log": r.stage_log}
        plain = r.plain(findings)
        runs = [plain] + (_more_plain(r, findings) if x3 else [])
        return {"plain": plain, "plain_runs": runs, "judge_order": r.orders, "stage_log": r.stage_log,
                "raw_stage_outputs": r.raw, "measures": {"gates": r.gate_counts, "support": r.support_counts,
                                                         "pack_chars": built.pack.chars}}
    except StageFailed as e:
        return {"plain": None, "reason": f"{llm.base_stage(e.label)}: {e.failure}", "stage_log": r.stage_log}


def _extra(run) -> dict:
    """What the measures need of a judge run, without the points."""
    return {"label": run["label"], "a_side": run["a_side"], "order": run["order"],
            "scores": run["scores"], "stated": {d: run["answer"][d]["score"] for d in DIMENSIONS},
            "better_case": run["answer"]["better_supported_case"], "better_supported": run["better_supported"]}


def freeze(result: dict, *, pack_sha256: str, written_at_utc: str, prompt_version=None):
    """Write the frozen vintage file (3.3) once; an existing file is never rewritten. Returns its path."""
    from . import atomic, paths
    entry = result["entry"]
    pv = prompt_version or settings.PROMPT_VERSION
    path = paths.VINTAGES_DIR / entry["ticker"] / f'{entry["vintage"]}__{pv}.json'
    if not path.exists():
        atomic.write_json_atomic(path, {
            "vintage": entry["vintage"], "prompt_version": pv, "pack_sha256": pack_sha256,
            "written_at_utc": written_at_utc, "read": entry,
            "raw_stage_outputs": result.get("raw_stage_outputs"), "judge_order": result.get("judge_order"),
            "point_maps": result.get("point_maps"),
            "measures": result.get("measures")})     # what each gate dropped: the gate report reads it (EVALUATION-SPEC 2.1)
    return path
