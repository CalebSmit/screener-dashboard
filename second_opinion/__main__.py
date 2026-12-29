"""``python -m second_opinion <command>`` (plan/second-opinion/BUILD-SPEC.md 7.5).

``extract`` is offline: it cleans one filing held in a folder or file and prints what the
sectioner found. ``fetch`` (milestone 2) reads SEC for some tickers, paced and cached, with no
model. ``smoke`` (milestone 3) makes exactly one model call for one name and prints its record.
"""

import argparse
import json
import sys
from pathlib import Path

from . import extract


def _fixture_file(path: Path) -> Path:
    if path.is_file():
        return path
    for name in ("primary.htm", "primary.html"):
        if (path / name).is_file():
            return path / name
    only = sorted(path.glob("*.htm"))
    if len(only) == 1:
        return only[0]
    raise SystemExit(f"extract: no primary.htm, primary.html or single .htm file in {path}")


def _cmd_extract(args) -> int:
    source = _fixture_file(Path(args.fixture))
    doc = extract.html_to_text(source.read_text(encoding="utf-8", errors="replace"))
    form = args.form or extract.detect_form(doc.text)
    if form is None:
        print("extract: the form could not be read from the cover; pass --form "
              + " | ".join(f'"{f}"' for f in extract.FORMS), file=sys.stderr)
        return 2
    print(f"file: {source.as_posix()}")
    print(f"form: {form}" + ("" if args.form else " (read from the cover)"))
    print(f"document: {doc.chars:,} characters, {doc.tables_dropped} table(s) dropped, "
          f"extractor version {extract.EXTRACTOR_VERSION}")
    print(f"{'section':<18} {'chars':>8}  {'status':<24} {'headings':>8}  data gap")
    for key, sec in extract.sections(doc, form).items():
        print(f"{key:<18} {sec.chars:>8,}  {sec.status:<24} {sec.candidates:>8}  {sec.data_gap or '-'}")
    return 0


def _stats(values) -> dict:
    v = sorted(values)
    if not v:
        return {"n": 0, "median": 0, "p90": 0, "max": 0}
    return {"n": len(v), "median": v[len(v) // 2], "p90": v[min(len(v) - 1, int(round(0.9 * (len(v) - 1))))],
            "max": v[-1]}


def _cmd_fetch(args) -> int:
    """Live SEC fetch for the named tickers (or tonight's top N); ``--measure`` records the sizes."""
    import time
    from datetime import date

    from . import atomic, edgar, facts, industry, insider, pack, paths

    published = facts.read_published()
    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    else:
        rows = sorted(published.get("table_data") or [], key=lambda r: (r.get("Rank") or 1e9, r.get("Ticker")))
        tickers = [r["Ticker"] for r in rows[:args.top]]
    if not tickers:
        print("fetch: no tickers (pass --tickers, or publish a run first)", file=sys.stderr)
        return 1
    client = edgar.Client(time_left=lambda: 0)          # a refusal stops the fetch at once: report, never loop
    if client.identity_missing:
        print("fetch: no SEC contact identity is configured; working from the cache only")
    today = date.today()                                 # the command line is the one place that reads the clock
    links, cache = industry.load_links(), insider.load_cache()
    started = time.monotonic()
    built, failed = [], []
    for t in tickers:
        try:
            b = pack.build_full(t, today, "top25", client=client, published=published, links=links,
                                insider_cache=cache)
        except Exception as exc:  # noqa: BLE001 - one name never stops the rest
            failed.append(t)
            print(f"{t:<6} FAILED {type(exc).__name__}: {exc}")
            continue
        built.append(b)
        raw = sum(b.sizes.values())
        print(f"{t:<6} pack {b.pack.chars:>8,} (sources before trimming {raw:>9,})  sources {len(b.pack.source_map):>2}  "
              f"flags {len(b.flags)}  vintage {b.vintage}  requests so far {client.requests}")
        if client.stopped:
            print("fetch: SEC refused a request; stopping here")
            break
    seconds = round(time.monotonic() - started, 1)
    print(f"\nrequests: {client.requests} ({client.archive_requests} to the Archive) in {seconds} s; "
          f"404s {len(client.not_found)}, failed {len(client.failed)}")
    for b in built:
        if b.text_change_line:
            print(f"{b.ticker:<6} {b.text_change_line}")
    for b in built:
        for f in b.flags:
            print(f"{b.ticker:<6} flag [{f['level']}{', read this' if f['read_this'] else ''}] {f['text']} ({f['filed']})")
    main_keys = ("10-K Item 1A", "10-K Item 7", "10-Q Part I Item 2")
    for b in built:
        if not any(b.statuses.get(k) == "ok" for k in main_keys):
            print(f"{b.ticker:<6} has none of Item 1A, Item 7 or 10-Q MD&A: "
                  + "; ".join(f"{k}: {b.statuses.get(k, 'no filing')}" for k in main_keys))
    if args.measure and built:
        kinds: dict = {}
        for b in built:
            for k, n in b.sizes.items():
                kinds.setdefault(k, []).append(n)
        tenks = [b for b in built if b.text_change is not None and b.text_change.rf_basis]
        with_release = [b for b in built if b.has_release]
        rec = {
            "date": today.isoformat(), "tickers": [b.ticker for b in built], "failed": failed,
            "kinds": {k: _stats(v) for k, v in sorted(kinds.items(), key=lambda kv: pack.ORDER[kv[0]])},
            "sources_before_trimming": _stats([sum(b.sizes.values()) for b in built]),
            "pack_chars": _stats([b.pack.chars for b in built]),
            "missing": {k: sorted(b.ticker for b in built if b.statuses.get(k) == "missing")
                        for k in sorted({k for b in built for k in b.statuses})},
            "mdna_not_in_primary_doc": sorted(b.ticker for b in built
                                              if b.statuses.get("10-K Item 7") == "mdna_not_in_primary_doc"),
            "heading_fallback": {"tenks": len(tenks),
                                 "fell_back": sorted(b.ticker for b in tenks if b.text_change.rf_basis == "paragraphs")},
            "prepared_remarks": {"with_release": len(with_release),
                                 "with_remarks": sorted(b.ticker for b in built if b.prepared)},
            "industry": {b.ticker: (b.industry or {}).get("drivers") for b in built if b.industry},
            "dropped_sources": {b.ticker: b.pack.dropped_sources for b in built if b.pack.dropped_sources},
            "requests": client.requests, "archive_requests": client.archive_requests, "seconds": seconds,
            "stopped_early": client.stopped_early,
        }
        path = atomic.write_json_atomic(paths.MEASUREMENTS_DIR / f"section-sizes-{today.isoformat()}.json", rec)
        print(f"\n{'source kind':<30} {'n':>3} {'median':>9} {'p90':>9} {'max':>9}")
        for k, st in rec["kinds"].items():
            print(f"{k:<30} {st['n']:>3} {st['median']:>9,} {st['p90']:>9,} {st['max']:>9,}")
        st = rec["sources_before_trimming"]
        print(f"{'all sources, before trimming':<30} {st['n']:>3} {st['median']:>9,} {st['p90']:>9,} {st['max']:>9,}")
        st = rec["pack_chars"]
        print(f"{'pack as built':<30} {st['n']:>3} {st['median']:>9,} {st['p90']:>9,} {st['max']:>9,}")
        fb = rec["heading_fallback"]
        print(f"Item 1A headings fell back to paragraph marks: {len(fb['fell_back'])} of {fb['tenks']}")
        pr = rec["prepared_remarks"]
        print(f"prepared-remarks exhibit with readable text: {len(pr['with_remarks'])} of {pr['with_release']} "
              f"names with a release ({', '.join(pr['with_remarks']) or 'none'})")
        print(f"mdna_not_in_primary_doc: {', '.join(rec['mdna_not_in_primary_doc']) or 'none'}")
        print(f"written: {path}")
    if client.stopped:
        return 4
    return 2 if failed else 0


def _cmd_smoke(args) -> int:
    """One live model call, end to end (milestone 3). Exit 3 not signed in, 5 usage limit,
    2 the call or its checks failed."""
    from datetime import datetime, timezone

    from . import llm, paths, smoke
    now = datetime.now(timezone.utc)
    run_dir = paths.RUNS_DIR / f"smoke-{now:%Y%m%dT%H%M%SZ}"
    client = llm.ClaudeCodeClient(run_dir=run_dir, log=print)
    try:
        report = smoke.run(args.ticker.upper(), as_of=f"{datetime.now():%Y-%m-%d}", client=client,
                           lens=args.lens, stream=args.stream, run_dir=run_dir)
    except llm.AuthProblem:
        print("ATTENTION - SECOND OPINION: Claude Code is not signed in on this PC")
        return 3
    except llm.UsageLimitReached:
        print(f"Usage limit reached; marker written to {client.usage_marker}")
        return 5
    finally:
        client.close()
    call = report["call"]
    print(f"\n{report['ticker']} lens={report['lens']} pack {report['pack_chars']:,} chars, "
          f"{report['sources']} sources, input {report['input_chars']:,} chars")
    print(f"ok={report['ok']} failure={report['failure']} model={report['model_observed']} "
          f"seconds={report['seconds']} turns={call['num_turns']} terminal_reason={call['terminal_reason']!r}")
    print(f"usage={json.dumps(call['usage'])}")
    print(f"total_cost_usd={call['total_cost_usd']} by_model={json.dumps(call['cost_usd_by_model'])}")
    if args.stream:
        print(f"init tools={call['init_tools']} mcp_servers={call['init_mcp_servers']}")
    if report["validation_error"]:
        print("validation problems:", *report["validation_error"], sep="\n  ")
    for i, f in enumerate(report["findings"], 1):
        marks = (f"quote {'ok' if f['quote_ok'] else 'FAILED ' + f['quote_reason']}, "
                 f"speaker {'ok' if f['speaker_ok'] else 'WRONG'}, "
                 f"numbers {'ok' if f['numbers_ok'] else 'UNMATCHED ' + str(f['numbers_unmatched'])}"
                 + (f", words {f['words_hits']}" if f["words_hits"] else ""))
        print(f"{i}. [{f['source_id']} {f['leans']}] {f['finding']}\n   \"{f['quote']}\"\n   {marks}")
    print(f"headline_metrics={report['headline_metrics']}")
    print(f"not_covered={report['not_covered']}")
    print(f"{report['passed']} of {len(report['findings'])} findings pass every check; record: {run_dir}")
    return 0 if report["ok"] and not report["validation_error"] else 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m second_opinion")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract", help="clean one filing offline and print its sections")
    p.add_argument("--fixture", required=True,
                   help="a folder holding primary.htm (or its only .htm), or the HTML file itself")
    p.add_argument("--form", choices=extract.FORMS, help="override the form read from the cover")
    p.set_defaults(func=_cmd_extract)
    p = sub.add_parser("fetch", help="live SEC fetch, cache and sections for some tickers")
    p.add_argument("--tickers", help="comma-separated; default is the published top N")
    p.add_argument("--top", type=int, default=30, help="how many of the published ranking when --tickers is absent")
    p.add_argument("--measure", action="store_true", help="write measurements/section-sizes-<date>.json")
    p.set_defaults(func=_cmd_fetch)
    p = sub.add_parser("smoke", help="one live model call end to end; prints the call record")
    p.add_argument("--stage", required=True, choices=("lens",))
    p.add_argument("--ticker", required=True)
    p.add_argument("--lens", default="business_quality",
                   choices=("business_quality", "balance_sheet_cash", "risks_red_flags"))
    p.add_argument("--stream", action="store_true",
                   help="ask for stream-json and check the init event lists no tool or MCP server")
    p.set_defaults(func=_cmd_smoke)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
