"""``python -m second_opinion <command>`` (plan/second-opinion/BUILD-SPEC.md 7.5).

``extract`` is offline: it cleans one filing held in a folder or file and prints what the
sectioner found. ``fetch`` (milestone 2) reads SEC for some tickers, paced and cached, with no
model. ``smoke`` (milestone 3) makes exactly one model call for one name and prints its record.
"""

import argparse
import json
import sys
from pathlib import Path

from . import extract, settings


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


def _read_dir(run_id=None):
    """The folder of a ``read`` run: the one named, or the newest."""
    from . import paths
    if run_id:
        return paths.RUNS_DIR / run_id
    found = sorted(p for p in paths.RUNS_DIR.glob("read-*") if p.is_dir()) if paths.RUNS_DIR.exists() else []
    return found[-1] if found else None


def _load_reads(run_dir) -> dict:
    out = {}
    for p in sorted((run_dir / "reads").glob("*.json")) if run_dir and (run_dir / "reads").exists() else []:
        out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _cmd_read(args) -> int:
    """Full reads of the named tickers, no budgets (milestone 4). A name already read in this run
    folder is not read again, so a stopped run resumes with ``--run-id``. Exit 3 not signed in,
    5 usage limit, 4 SEC refused, 2 some names failed."""
    from datetime import datetime, timezone

    from . import atomic, llm, measure, pack, paths, prompting, stages
    now = datetime.now(timezone.utc)
    as_of = args.as_of or f"{datetime.now():%Y-%m-%d}"
    run_dir = _read_dir(args.run_id) if args.run_id else paths.RUNS_DIR / f"read-{now:%Y%m%dT%H%M%SZ}"
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    done = _load_reads(run_dir)
    client = llm.ClaudeCodeClient(run_dir=run_dir, log=print)
    code = 0
    try:
        for t in tickers:
            if t in done and done[t]["entry"]["state"] == "read":
                print(f"{t}: already read in {run_dir.name}")
                continue
            built = pack.build_full(t, as_of, "top25")
            if built.stopped_early == "sec_refused":
                print("ATTENTION - SECOND OPINION: SEC refused the requests; stopping")
                code = 4
                break
            print(f"{t}: pack {built.pack.chars:,} chars, {len(built.pack.source_map)} sources, vintage {built.vintage}",
                  flush=True)
            result = stages.full_read(built, client, bias_check=args.bias_check, steadiness=args.steadiness,
                                      read_at_utc=f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}")
            result["pack_sha256"] = prompting.sha256_text(built.pack.text)
            result["as_of"] = as_of
            atomic.write_json_atomic(run_dir / "reads" / f"{t}.json", result)
            done[t] = result
            e = result["entry"]
            calls = sum(s["attempts"] for s in result.get("stage_log") or [])
            print(f"{t}: {e['state']}" + (f" ({e['reason']})" if e.get("reason") else "")
                  + f", {calls} calls" + (f", Q {e['q']}, places {e['places']}" if e["state"] == "read" else ""), flush=True)
    except llm.AuthProblem:
        print("ATTENTION - SECOND OPINION: Claude Code is not signed in on this PC")
        return 3
    except llm.UsageLimitReached:
        print(f"Usage limit reached; marker written to {client.usage_marker}")
        return 5
    finally:
        client.close()
    asked = {t: done[t] for t in tickers if t in done}
    if asked:
        summary = measure.summarise(asked)
        summary.update({"date": as_of, "run": run_dir.name, "tickers": tickers, "prompt_version": settings.PROMPT_VERSION,
                        "bias_check": args.bias_check, "steadiness": args.steadiness,
                        "cli_version": client.version_line})
        out = paths.MEASUREMENTS_DIR / f"steadiness-{as_of}.json"
        atomic.write_json_atomic(out, summary)
        print(f"READ DONE: {summary['names_read']} of {len(tickers)} read; measures: {out}")
    failed = [t for t in tickers if t not in done or done[t]["entry"]["state"] != "read"]
    return code or (2 if failed else 0)


def _cmd_nightly(args) -> int:
    """The scheduled job (7.5). ``--dry-run`` reads SEC and the headlines, prints the plan, calls no model."""
    from . import nightly
    force = [t for t in (args.force or "").split(",") if t.strip()]
    return nightly.run(dry_run=args.dry_run, max_calls=args.max_calls, force=force, argv=sys.argv[1:])


def _cmd_preview(args) -> int:
    from . import preview
    print(f"preview written: {preview.build()}")
    print("open it in a browser; nothing in that folder is tracked or published")
    return 0


def _cmd_placeholder(args) -> int:
    """The first payload file in the repo (BUILD-SPEC.md 12.3), written by the generator's own writer."""
    import generate_dashboard as gd
    from . import paths, view
    path = paths.REPO_ROOT / gd.SECOND_OPINION_FILE
    version = gd.write_second_opinion_payload(path, view.placeholder("disabled"))
    print(f"{path.name}: {path.stat().st_size} bytes, version {version}")
    return 0


def _cmd_events(args) -> int:
    """Stage A2 alone: every "Official records" line it would show. No model call."""
    from datetime import datetime, timezone
    from . import edgar, nightly
    from .events import lines, run as events_run
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    top = nightly.read_top_list(sleep=lambda s: None, log=print)
    if top is None:
        print("The published top list could not be read.")
        return 1
    wanted = [t.strip().upper() for t in (args.tickers or "").split(",") if t.strip()]
    tickers = wanted or [r["ticker"] for r in top["rows"]]
    now = datetime.now(timezone.utc)
    as_of = f"{now.astimezone():%Y-%m-%d}"
    build = nightly._default_build(edgar.Client())
    flags, filings = {}, {}
    for t in tickers:                               # the 8-K scan reads the flags the pack build already made
        try:
            b = build(t, as_of)
            flags[t], filings[t] = b.flags, getattr(b.selection, "visible", None) or []
        except Exception as e:  # noqa: BLE001
            print(f"{t}: filings not built ({type(e).__name__})")
    got = events_run.run(tickers, as_of=as_of, now_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"), flags_by_ticker=flags,
                         filings_by_ticker=filings, save_fixtures=args.save_fixtures, log=print)
    for t in tickers:
        v = got["by_ticker"][t]
        if v["records_line"]:
            print(f"{t}: {v['records_line']}")
        for r in v["records"]:
            print(f"{t}: {r['text']}" + (f"\n      {r['url']}" if r["url"] else "\n      (no link)"))
        off = sorted(s for s, state in v["records_checked"].items() if state == "not_checked")
        if off:
            print(f"{t}: not checked tonight: {', '.join(off)}")
    log = got["log"]
    clause = lines.coverage_clause(got["by_ticker"])
    print(f"{log['requests']} requests in {log['seconds']}s, {log['refusals']} refused; {log['new']} new records, "
          f"{log['merged']} merged, {log['shown']} lines" + (f"; {clause}" if clause else ""))
    for host, h in sorted(log["hosts"].items()):
        print(f"  {host}: {h['requests']} requests, {h['refusals']} refused, {h['bytes']:,} bytes")
    for s, why in sorted(log["reasons"].items()):
        print(f"  {s}: not checked ({why})")
    return 0


def _cmd_falsifiers(args) -> int:
    """Stored "would be wrong if" tests and how each stands. No calls."""
    from . import falsifiers
    rows = falsifiers.load(args.ticker.upper()) if args.ticker else falsifiers.all_rows()
    if not rows:
        print("No stored falsifiers.")
        return 0
    counts: dict = {}
    for r in rows:
        state = r["status"] if r["checkable"] else "cannot be tested"
        counts[state] = counts.get(state, 0) + 1
        test = f'{r["metric"]} {r["direction"]} {r["threshold"]} by {r["by"]}' if r["checkable"] else f'({r.get("reason")})'
        end = f' -> {r.get("value")} in {r.get("resolved_accession")}' if r["status"] != "pending" else ""
        print(f'{r["ticker"]:<6} {r["read_date"]} {r["side"]:<4} {r["point_id"]} {r["dim"]:<21} {state:<16} {test}{end}')
    print(f"{len(rows)} stored: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    return 0


def _print_night() -> None:
    from . import news, paths
    try:
        st = json.loads((paths.STATUS_DIR / "last_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("No night has run on this PC yet.")
        return
    print(f'Last night: {st["run_id"]}, exit {st["exit_code"]}'
          + (f', stood down ({st["stood_down"]})' if st.get("stood_down") else "")
          + (f', stopped early ({st["stopped_early"]})' if st.get("stopped_early") else ""))
    print(f'  {st["names_read"]} read, {st["names_carried"]} carried, {len(st["names_failed"])} failed; '
          f'{st["calls"]} calls ({st["failed_calls"]} failed); SEC requests {st["sec_requests"]}, '
          f'news requests {st["news_requests"]}; model mismatches {st["model_mismatches"]}')
    for f in st["names_failed"]:
        print(f'  failed: {f["ticker"]} ({f["reason"]})')
    for a in st.get("alerts") or []:
        print(f"  ATTENTION - SECOND OPINION {a}")
    try:
        latest = json.loads(paths.LATEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("No latest.json.")
        return
    print(f'latest.json: run {latest["run_id"]}, finished {latest["finished_at_local"]}, '
          f'{len(latest["names"])} names, prompts {latest["prompt_version"]}')
    for t, e in latest["names"].items():
        if e["state"] == "read":
            q = "no Q" if e["q"] is None else f'Q {e["q"]:+.2f}'
            what = f'read {str(e.get("read_at_utc"))[:10]}, {q}, places {e["places"]:+d}'
            if e.get("newer_filing_since_read"):
                what += ", a newer filing is waiting"
        else:
            what = e["state"] + (f' ({e["reason"]})' if e.get("reason") else "")
        line = news.line_text(e.get("news"))
        print(f"  {t:<6} {what}" + (f"\n         {line}" if line else ""))


def _cmd_status(args) -> int:
    """``status``: the last night and ``latest.json``. ``status --cards``: the reads of a ``read``
    run as plain text. No calls."""
    from . import cards
    if hasattr(sys.stdout, "reconfigure"):          # filings use curly quotes; a Windows pipe is not UTF-8
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not args.cards:
        _print_night()
        return 0
    run_dir = _read_dir(args.run_id)
    reads = _load_reads(run_dir)
    if not reads:
        print("No reads found. Run: python -m second_opinion read --tickers T1,T2")
        return 0
    print(f"Reads of {run_dir.name} ({len(reads)} name(s)); nothing here is published.\n")
    for _t, r in reads.items():
        print(cards.render(r["entry"]))
        print()
    return 0


def _probe_truth(cutoff: str, log=print) -> dict:
    """The probe's questions need month-end closes as traded and each month's results 8-Ks: free data, no model call."""
    import json
    from datetime import date

    import pandas as pd
    import yfinance as yf

    from . import edgar, paths
    from .evaluation import knowledge_probe as kp
    months = kp.months(cutoff)
    snaps = json.loads((paths.SHARED_ROOT / "data/universe_history/sp500_membership.json").read_text(encoding="utf-8"))["snapshots"]
    tickers = sorted(max(snaps, key=lambda s: s["as_of"])["tickers"])
    start = date(int(months[0][:4]), int(months[0][5:]), 1)
    end = date(int(kp._shift(months[-1], 1)[:4]), int(kp._shift(months[-1], 1)[5:]), 1)
    df = yf.download(tickers, start=start.isoformat(), end=end.isoformat(), auto_adjust=False, actions=True,
                     progress=False, threads=True)
    close, splits = df["Close"], df["Stock Splits"]
    raw = pd.DataFrame({t: kp.unsplit(close[t], splits[t]) for t in close.columns if close[t].notna().any()})
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    closes = kp.month_end_closes(raw)
    client, by, names = edgar.Client(), {}, {}
    for t in tickers:
        cik = edgar.cik_for(t, client)
        sub = client.submissions(cik) if cik else None
        if client.stopped_early:
            raise SystemExit(f"SEC stopped the session: {client.stopped_early}")
        if sub:
            by[t], names[t] = edgar.filings(sub), sub.get("name")
    events = kp.results_events(by)
    log(f"truth: {len(raw.columns)} price series, {len(by)} filing lists, months {months[0]}..{months[-1]}")
    return {"cutoff": cutoff, "closes": {m: closes.get(m, {}) for m in months},
            "events": {m: events.get(m, {}) for m in months}, "names": names}


def _cmd_knowledge_probe(args) -> int:
    """Where each pinned model's knowledge ends (EVALUATION-SPEC.md 3.1). About 48 live calls an alias."""
    import json
    from datetime import datetime, timezone

    from . import atomic, llm, paths
    from .evaluation import knowledge_probe as kp
    day = f"{datetime.now():%Y-%m-%d}"
    truth_path = paths.EVAL_DIR / f"knowledge-probe-truth-{args.cutoff}.json"
    if truth_path.exists():
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
    else:
        truth = _probe_truth(args.cutoff)
        atomic.write_json_atomic(truth_path, truth)
    closes = {m: {t: tuple(v) for t, v in d.items()} for m, d in truth["closes"].items()}
    qs = kp.questions(args.cutoff, closes, truth["events"])
    print(f"{len(qs)} questions over {len(kp.months(args.cutoff))} months")
    if args.dry_run:
        for q in qs:
            print(f"  {q['month']} {q['kind']:<5} {q['ticker']:<6} {q['truth']}")
        return 0
    run_dir = paths.RUNS_DIR / f"probe-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    client = llm.ClaudeCodeClient(run_dir=run_dir, log=print)
    try:
        for alias in args.alias or sorted(kp.ALIAS_STAGE):
            out = kp.run(alias, args.cutoff, closes, truth["events"], client=client, names=truth["names"])
            atomic.write_json_atomic(paths.EVAL_DIR / f"knowledge-probe-{alias}-{day}.json", out)
            right = sum(1 for r in out["questions"] if r["correct"])
            print(f"{alias}: {right} of {out['calls']} correct, {out['failed_calls']} failed calls, "
                  f"boundary {out['behavioural_boundary']}, Test 1 window from {out['test1_window_start']}")
    except llm.AuthProblem:
        print("ATTENTION - SECOND OPINION: Claude Code is not signed in on this PC")
        return 3
    except llm.UsageLimitReached:
        print(f"Usage limit reached; marker written to {client.usage_marker}")
        return 5
    finally:
        client.close()
    return 0


def _cmd_memorization_check(args) -> int:
    """Does a model recall prices or earnings from inside Test 1's window? (EVALUATION-SPEC.md 3). 20 live calls an alias."""
    import json
    from datetime import datetime, timezone

    import pandas as pd
    import yfinance as yf

    from . import atomic, edgar, facts as facts_mod, llm, paths
    from .evaluation import knowledge_probe as kp, memorization as mz
    day = f"{datetime.now():%Y-%m-%d}"
    truth_path = paths.EVAL_DIR / "memorization-truth.json"
    if truth_path.exists():
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
    else:
        snaps = json.loads((paths.SHARED_ROOT / "data/universe_history/sp500_membership.json").read_text(encoding="utf-8"))["snapshots"]
        tickers = sorted(max(snaps, key=lambda s: s["as_of"])["tickers"])
        eps = {}

        def has(t):
            eps[t] = mz.quarter_eps(facts_mod.load_facts(t))
            return eps[t] is not None
        pool = mz.sample(tickers, has)
        df = yf.download(pool, start="2026-08-01", end="2026-12-01", auto_adjust=False, actions=True, progress=False)
        client, truth = edgar.Client(), {}
        for t in mz.sample(pool, lambda x: x in df["Close"].columns and df["Close"][x].notna().any()):
            raw = kp.unsplit(df["Close"][t], df["Stock Splits"][t])
            raw.index = pd.to_datetime(raw.index).tz_localize(None)
            sub = client.submissions(edgar.cik_for(t, client))
            truth[t] = {"name": (sub or {}).get("name"), "closes": [float(raw.loc[d]) for d in mz.DAYS],
                        "quarter_end": eps[t]["end"], "eps": eps[t]["eps"]}
        atomic.write_json_atomic(truth_path, truth)
    print(f"{len(truth)} names: {' '.join(truth)}")
    if args.dry_run:
        return 0
    client = llm.ClaudeCodeClient(run_dir=paths.RUNS_DIR / f"memorization-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}", log=print)
    results = {}
    try:
        for alias in args.alias or sorted(kp.ALIAS_STAGE):
            results[alias] = out = mz.run(alias, truth, client=client)
            print(f"{alias}: prices not recalled {out['prices_not_recalled']} of {out['prices']} (needs {mz.PRICE_PASS}), "
                  f"EPS not recalled {out['eps_not_recalled']} of {out['eps']} (needs {mz.EPS_PASS}), "
                  f"{out['failed_calls']} failed calls -> {'passes' if out['passes'] else 'FAILS'}")
    except llm.AuthProblem:
        print("ATTENTION - SECOND OPINION: Claude Code is not signed in on this PC")
        return 3
    except llm.UsageLimitReached:
        print(f"Usage limit reached; marker written to {client.usage_marker}")
        return 5
    finally:
        client.close()
        if results:
            atomic.write_json_atomic(paths.EVAL_DIR / f"memorization-{day}.json", results)
    return 0 if all(r["passes"] for r in results.values()) else 2


def _cmd_test1_sample(args) -> int:
    """List Test 1's registered filings from SEC's filing lists and the membership history; no model call."""
    import hashlib
    import json

    from . import atomic, edgar, paths
    from .evaluation import registry, sample, test1
    reg = registry.load()
    if reg is None:
        print("No committed registry: the sample's window is not fixed yet")
        return 2
    start = reg["test1"]["window"]["start"]
    snaps = sorted(json.loads((paths.SHARED_ROOT / "data/universe_history/sp500_membership.json")
                              .read_text(encoding="utf-8"))["snapshots"], key=lambda s: s["as_of"])

    def members_on(day):
        ok = [s for s in snaps if s["as_of"] <= day]
        return set(ok[-1]["tickers"]) if ok else set()
    client, by = edgar.Client(), {}
    for t in sorted(set().union(*[set(s["tickers"]) for s in snaps if s["as_of"] >= "2026-05-31"])):
        cik = edgar.cik_for(t, client)
        sub = client.submissions(cik) if cik else None
        if client.stopped_early:
            print(f"SEC stopped the session: {client.stopped_early}")
            return 6
        if sub:
            by[t] = edgar.filings(sub)
    filings = [{k: f.get(k) for k in ("ticker", "accession", "form", "accepted")}
               for f in sample.eligible(by, members_on, start=start)]
    acc = sorted(f["accession"] for f in filings)
    digest = hashlib.sha256("\n".join(acc).encode("utf-8")).hexdigest()
    arms = test1.arms(filings)
    print(f"{len(filings)} filings from {start}; debate {sum(1 for a in arms.values() if a['debate'])}, "
          f"plain x3 {sum(1 for a in arms.values() if a['x3'])}; sha256 of the sorted accessions {digest}")
    if test1.sample_path().exists() and not args.force:
        print("A sample file exists; left as it is (--force rewrites it)")
        return 0
    atomic.write_json_atomic(test1.sample_path(), {"window_start": start, "window_end": sample.WINDOW_END,
                                                   "accessions_sha256": digest, "filings": filings})
    return 0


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
    p = sub.add_parser("read", help="full reads of some tickers, no budgets; live model calls")
    p.add_argument("--tickers", required=True, help="comma-separated")
    p.add_argument("--bias-check", action="store_true", help="two same-order judge repeats in fresh rubric orders")
    p.add_argument("--steadiness", action="store_true", help="four judge runs on the other alias (section 9.6)")
    p.add_argument("--as-of", help="YYYY-MM-DD; default today")
    p.add_argument("--run-id", help="resume a read run by its folder name")
    p.set_defaults(func=_cmd_read)
    p = sub.add_parser("nightly", help="the scheduled job: filings, headlines, the chosen reads, latest.json")
    p.add_argument("--dry-run", action="store_true", help="print the plan; no model call, nothing written but caches")
    p.add_argument("--max-calls", type=int, help="lower the night's call cap")
    p.add_argument("--force", help="comma-separated tickers to read whatever the rules say")
    p.set_defaults(func=_cmd_nightly)
    p = sub.add_parser("events", help="official records alone: every line it would show; no model call")
    p.add_argument("--tickers", help="comma-separated tickers; default tonight's top 30")
    p.add_argument("--save-fixtures", help="a folder to keep the raw agency responses in")
    p.set_defaults(func=_cmd_events)
    p = sub.add_parser("falsifiers", help="stored falsifiers and their resolution")
    p.add_argument("--ticker")
    p.set_defaults(func=_cmd_falsifiers)
    p = sub.add_parser("status", help="the last night and latest.json; --cards prints a read run's cards")
    p.add_argument("--cards", action="store_true", help="each read as a plain-text card")
    p.add_argument("--run-id", help="a read run's folder name; default the newest")
    p.set_defaults(func=_cmd_status)
    p = sub.add_parser("placeholder", help="write the committed placeholder payload file (no read, no network)")
    p.set_defaults(func=_cmd_placeholder)
    p = sub.add_parser("preview", help="build a local page with the view on (data/second_opinion/preview/; never published)")
    p.set_defaults(func=_cmd_preview)
    p = sub.add_parser("knowledge-probe", help="where each pinned model's knowledge ends; live model calls unless --dry-run")
    p.add_argument("--cutoff", required=True, help="the published cutoff month, YYYY-MM, copied from the model's page")
    p.add_argument("--alias", action="append", choices=("haiku", "sonnet", "opus"))
    p.add_argument("--dry-run", action="store_true", help="build and print the questions; no model call")
    p.set_defaults(func=_cmd_knowledge_probe)
    p = sub.add_parser("memorization-check", help="does a model recall prices or earnings from the test window; live calls unless --dry-run")
    p.add_argument("--alias", action="append", choices=("haiku", "sonnet", "opus"))
    p.add_argument("--dry-run", action="store_true", help="build the truth and name the sample; no model call")
    p.set_defaults(func=_cmd_memorization_check)
    p = sub.add_parser("test1-sample", help="list Test 1's registered filings (SEC filing lists; no model call)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_cmd_test1_sample)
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
