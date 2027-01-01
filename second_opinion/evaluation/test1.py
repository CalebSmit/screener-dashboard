"""Test 1's runner: as-of reads of the registered 10-Qs (EVALUATION-SPEC.md 4.1, 4.2, 4.5).

It runs only when ``settings.TEST1_FILINGS_PER_NIGHT`` is above 0, which milestone 10 sets after
the registry is committed. Always the night's last work. A read is written once and never rewritten.
"""

from datetime import datetime

from second_opinion import atomic, llm, paths, prompting, settings, stages
from second_opinion.evaluation import sample
from second_opinion.models import DIMENSIONS

MODE = "filings_only"


def sample_path():
    return paths.EVAL_DIR / "test1" / "sample.json"


def read_path(ticker: str, accession: str):
    return paths.EVAL_DIR / "reads" / ticker / f"{accession}.json"


def as_of_published(published: dict, ticker: str) -> dict:
    """Only the company's name and sector. Today's page also carries today's figures (the filings
    cross-check, the revenue route); none of that may reach a pack built as of a past date."""
    rows = [{k: r.get(k) for k in ("Ticker", "Company", "Sector")}
            for r in (published or {}).get("table_data") or [] if r.get("Ticker") == ticker]
    return {"table_data": rows}


def acceptance(f: dict) -> datetime:
    return datetime.fromisoformat(str(f["accepted"]).replace("Z", "+00:00"))


def arms(filings: list[dict]) -> dict:
    """``{accession: {"debate": bool, "x3": bool}}`` from the hash order alone."""
    acc = [f["accession"] for f in filings]
    debate, x3 = set(sample.debate_sample(acc)), set(sample.plain_x3_sample(acc))
    return {a: {"debate": a in debate, "x3": a in x3} for a in acc}


def todo(filings: list[dict], limit: int) -> list[dict]:
    """The next ``limit`` filings in the order of work that have no read file yet."""
    out = []
    for f in sample.work_order(filings):
        if len(out) >= limit:
            break
        if not read_path(f["ticker"], f["accession"]).exists():
            out.append(f)
    return out


def _mismatches(stage_log) -> int:
    """Calls the client refused because the model that answered was not the pinned one."""
    return sum(1 for s in stage_log or [] for x in s.get("failures") or [] if x == "model_mismatch")


def _plain_block(plain: dict | None) -> dict | None:
    if not plain:
        return None
    usable = sum(1 for d in DIMENSIONS if plain["dimensions"].get(d) != "cannot_assess")
    return {"dims": plain["dimensions"], "q": plain["q"], "usable_dims": usable}


def record(f: dict, built, result: dict, *, arm: str, read_at_utc: str) -> dict:
    """One evaluation read, in the shape of EVALUATION-SPEC.md section 5."""
    from second_opinion.evaluation import plain as plain_mod
    rec = {"accession": f["accession"], "ticker": f["ticker"], "cik": built.cik, "form": f.get("form", "10-Q"),
           "accepted": f["accepted"], "arm": arm, "test": "test1", "prompt_version": settings.PROMPT_VERSION,
           "pack_sha256": prompting.sha256_text(built.pack.text) if built.pack else None, "read_at_utc": read_at_utc,
           "effort": dict(settings.EFFORT), "judge_design": settings.JUDGE_DESIGN,
           "judge_order": result.get("judge_order"), "measures": result.get("measures"),
           "model_mismatches": _mismatches(result.get("stage_log")),
           "calls": sum(s["attempts"] for s in result.get("stage_log") or []),
           "text_change": built.text_change.as_dict() if built.text_change is not None else None}
    if arm == "debate":
        e = result["entry"]
        rec["state"] = e["state"]
        rec["reason"] = e.get("reason")
        if e["state"] == "read":
            rec["plain"] = _plain_block(e.get("plain"))
            rec["debate"] = {"dims": {d: {k: e["dimensions"][d].get(k) for k in ("run1", "run2", "run3", "status", "combined")}
                                      for d in DIMENSIONS}, "q": e["q"], "a": e["a"], "places": e["places"],
                             "usable_dims": e["usable_dims"]}
            rec["prior"] = e.get("prior")
            rec["monitors"] = e.get("monitors")
            rec["flags"] = [x.get("code") for x in e.get("flags") or []]
            runs = (result.get("extras") or {}).get("plain_x3")
            rec["plain_x3"] = plain_mod.x3(runs) if runs else None
    else:
        rec["state"] = "read" if result.get("plain") else "failed"
        rec["reason"] = result.get("reason")
        rec["plain"] = _plain_block(result.get("plain"))
        runs = result.get("plain_runs") or []
        rec["plain_x3"] = plain_mod.x3(runs) if len(runs) > 1 else None
    return rec


def read_one(f: dict, arm: dict, *, client, build, now, published=None, log=lambda *_: None) -> dict:
    """Read one filing as of its acceptance and store the record. ``build(ticker, as_of, mode, published=)``."""
    built = build(f["ticker"], acceptance(f), MODE, published=as_of_published(published, f["ticker"]))
    scored = getattr(getattr(built, "selection", None), "tenq", None)
    if built.pack is None or (scored and scored.get("accession") != f["accession"]):
        rec = {"accession": f["accession"], "ticker": f["ticker"], "accepted": f["accepted"], "test": "test1",
               "arm": "debate" if arm["debate"] else "plain", "state": "no_pack", "calls": 0,
               "reason": "the as-of pack does not score this filing", "prompt_version": settings.PROMPT_VERSION,
               "read_at_utc": now().isoformat()}
    elif arm["debate"]:
        result = stages.full_read(built, client, plain_x3=arm["x3"], read_at_utc=now().isoformat(), log=log)
        rec = record(f, built, result, arm="debate", read_at_utc=now().isoformat())
    else:
        result = stages.plain_read(built, client, log=log)
        rec = record(f, built, result, arm="plain", read_at_utc=now().isoformat())
    path = read_path(f["ticker"], f["accession"])
    if not path.exists():
        atomic.write_json_atomic(path, rec)
    return rec


def work(filings: list[dict], limit: int, *, client, build, now, published=None, out_of_time=lambda: False,
         log=lambda *_: None) -> dict:
    """Read up to ``limit`` filings, the debate sample first. A usage limit or a sign-in problem raises out."""
    done = {"read": 0, "failed": 0, "calls": 0, "model_mismatches": 0, "stopped": None}
    which = arms(filings)
    for f in todo(filings, limit):
        if out_of_time():
            done["stopped"] = "time_budget"
            break
        rec = read_one(f, which[f["accession"]], client=client, build=build, now=now, published=published, log=log)
        done["calls"] += rec.get("calls", 0)
        done["model_mismatches"] += rec.get("model_mismatches", 0)
        done["read" if rec["state"] == "read" else "failed"] += 1
        log(f"test1 {f['ticker']} {f['accession']}: {rec['state']}, {rec.get('calls', 0)} calls")
    return done


def load_sample() -> list[dict]:
    import json
    try:
        return json.loads(sample_path().read_text(encoding="utf-8"))["filings"]
    except (OSError, ValueError, KeyError):
        return []


def stage(*, client, sec_client, now, out_of_time, log=lambda *_: None, build=None) -> dict:
    """The night's stage H. No registered sample on this PC: nothing is read, and the log says so."""
    from second_opinion import facts as facts_mod, pack
    filings = load_sample()
    if not filings:
        log("Test 1: no registered sample on this PC; nothing read")
        return {"read": 0, "failed": 0, "calls": 0, "stopped": "no_sample"}
    published = facts_mod.read_published()
    if build is None:
        def build(ticker, as_of, mode, published=None):
            return pack.build_full(ticker, as_of, mode, client=sec_client, published=published)
    return work(filings, settings.TEST1_FILINGS_PER_NIGHT, client=client, build=build, now=now,
                published=published, out_of_time=out_of_time, log=log)
