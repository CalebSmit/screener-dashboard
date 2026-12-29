"""One lens call, end to end: pack, prompt, model, validation, word check, quote gate, number check.

``python -m second_opinion smoke --stage lens --ticker T`` (BUILD-ORDER.md milestone 3). It makes
exactly one model call and never retries. The gates here are the ones the full read will run per
finding; the read itself, with its retries and drops, arrives with the stages.
"""

from pydantic import ValidationError

from . import atomic, models, numbers, pack, prompting, quotes, settings, words

STAGES = ("lens",)


def gate_finding(f: dict, source_map: dict, facts_text: str, data_names=()) -> dict:
    """What code makes of one finding: its quote against the one cited source, its speaker, its
    numbers against the quote and the computed facts, and its own wording."""
    src = source_map.get(f.get("source_id"))
    if src is None:
        verdict = quotes.Verdict(False, "unknown_source")
    else:
        verdict = quotes.verify(f.get("quote", ""), src["text"])
    num = numbers.check(f.get("finding", ""), f.get("quote", ""), facts_text)
    return {"source_id": f.get("source_id"), "leans": f.get("leans"), "finding": f.get("finding"),
            "quote": f.get("quote"), "quote_ok": verdict.ok, "quote_reason": verdict.reason,
            "speaker_ok": bool(src) and src["speaker"] == f.get("speaker"),
            "numbers_ok": num.ok, "numbers_unmatched": num.unmatched,
            "words_hits": words.find_banned(f.get("finding", ""), data_names),
            "source": (src or {}).get("label")}


def run(ticker: str, *, as_of: str, client, lens: str = "business_quality", stream: bool = False,
        run_dir=None, build_kwargs=None) -> dict:
    """Build the pack, make the one call, check the answer; returns (and writes) the report."""
    built = pack.build_full(ticker, as_of, "top25", **(build_kwargs or {}))
    user_text = prompting.lens_user(built.pack.text, prompting.sector_notes(built.sector, built.sic), lens)
    extra = {"stream": True} if stream else {}
    result = client.call(stage="lens", model_alias=settings.MODEL_ALIASES["lens"],
                         effort=settings.EFFORT["lens"],
                         system_prompt_path=prompting.prompt_path(prompting.SYSTEM_PROMPTS["lens"]),
                         schema=prompting.schema("lens"), user_text=user_text,
                         timeout_s=settings.CALL_TIMEOUT_S, ticker=ticker, attempt=1, **extra)
    raw = result.raw or {}
    report = {"ticker": ticker, "as_of": as_of, "stage": "lens", "lens": lens, "stream": stream,
              "prompt_version": settings.PROMPT_VERSION, "vintage": built.vintage,
              "pack_chars": built.pack.chars, "input_chars": len(user_text),
              "sources": len(built.pack.source_map), "sector_note": prompting.sector_key(built.sector, built.sic),
              "ok": result.ok, "failure": result.failure, "model_observed": result.model_observed,
              "seconds": result.seconds, "cost_usd": result.cost_usd,
              "call": {k: raw.get(k) for k in (
                  "model_alias", "effort", "model_pinned", "model_pin_ok", "model_family_ok",
                  "exit_code", "is_error", "subtype", "terminal_reason", "api_error_status",
                  "num_turns", "usage", "cost_usd_by_model", "total_cost_usd", "init_tools",
                  "init_mcp_servers", "log_path")},
              "validation_error": None, "findings": [], "not_covered": [], "headline_metrics": [],
              "cannot_assess": None, "words_hits": [], "passed": 0}
    if result.ok:
        answer = result.structured
        try:
            models.validate("lens", answer, {"lens": lens})
        except ValidationError as e:
            report["validation_error"] = models.problems(e)
        names = (ticker, built.company)
        facts_text = "\n".join(s["text"] for s in built.pack.source_map.values()
                               if s["speaker"] == "computed_from_xbrl")
        report["findings"] = [gate_finding(f, built.pack.source_map, facts_text, names)
                              for f in answer.get("findings") or [] if isinstance(f, dict)]
        report["not_covered"] = list(answer.get("not_covered") or [])
        report["headline_metrics"] = list(answer.get("headline_metrics") or [])
        report["cannot_assess"] = answer.get("cannot_assess")
        loose = [("not_covered", i, t) for i, t in enumerate(report["not_covered"])] + \
                [("headline_metrics", i, t) for i, t in enumerate(report["headline_metrics"])]
        report["words_hits"] = [[f"{name}[{i}]", w] for name, i, t in loose
                                for w in words.find_banned(str(t), names)]
        report["words_hits"] += [[f"findings[{i}].finding", w] for i, f in enumerate(report["findings"])
                                 for w in f["words_hits"]]
        report["passed"] = sum(1 for f in report["findings"]
                               if f["quote_ok"] and f["speaker_ok"] and f["numbers_ok"] and not f["words_hits"])
    if run_dir is not None:
        atomic.write_json_atomic(run_dir / "smoke.json", report)
    return report
