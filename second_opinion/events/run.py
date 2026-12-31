"""Stage A2: read each enabled source once, record what is new, write each name's lines.

No model call. Nothing here raises to the night: a source that fails is ``not_checked`` for
every name, and the page says so.
"""

import json
import time
from pathlib import Path

from .. import paths, settings
from . import catastrophe, cms_coverage, cpsc, fedreg, lines, openfda, sec_8k_scan, store
from .http import Http

ADAPTERS = (("cms_coverage", cms_coverage), ("openfda", openfda), ("fedreg", fedreg), ("cpsc", cpsc),
            ("catastrophe", catastrophe))
LISTS = ("names", "fda_firms", "cpsc_entities", "coverage_terms", "fr", "sector_lines")
MIN_TERM = 4


def load_entities(path=None) -> dict:
    import yaml
    data = yaml.safe_load(Path(path or paths.EVENT_ENTITIES).read_text(encoding="utf-8")) or {}
    return {t: dict({k: [] for k in LISTS}, **(e or {})) for t, e in data.items()}


def problems(entities: dict, cik_for=None) -> list[str]:
    """What is wrong with the hand-written file; empty when it is sound."""
    out = []
    for t, e in entities.items():
        if not isinstance(e.get("cik"), int):
            out.append(f"{t}: no cik")
        elif cik_for and cik_for(t) not in (None, e["cik"]):
            out.append(f"{t}: cik {e['cik']} is not the ticker map's {cik_for(t)}")
        for k in LISTS:
            if not isinstance(e.get(k), list):
                out.append(f"{t}: {k} is not a list")
        terms = [(k, v) for k in ("names", "fda_firms", "cpsc_entities", "coverage_terms") for v in e.get(k) or []]
        for i, rule in enumerate(e.get("fr") or []):
            if not (isinstance(rule, dict) and rule.get("agencies") and rule.get("terms") and rule.get("types")):
                out.append(f"{t}: fr[{i}] needs agencies, terms and types")
                continue
            terms += [("fr.terms", v) for v in rule["terms"]]
            out += [f"{t}: fr[{i}] type {x}" for x in rule["types"] if x not in fedreg.TYPES]
        out += [f"{t}: {k} term {v!r} is under {MIN_TERM} characters" for k, v in terms
                if not isinstance(v, str) or len(v.strip()) < MIN_TERM]
        if t.lower() in {str(v).lower() for _k, v in terms}:
            out.append(f"{t}: a bare ticker is not a term")
    return out


def run(tickers, *, as_of: str, now_utc: str, flags_by_ticker=None, filings_by_ticker=None, read_text=store.cached_text,
        http=None, entities=None, sources=None, folder=None, save_fixtures=None, clock=time.monotonic,
        log=lambda *_: None) -> dict:
    """``{"by_ticker": {T: {"records", "records_checked", "records_line"}}, "log": {...}}``."""
    t0 = clock()
    enabled = [s for s, on in (sources or settings.EVENT_SOURCES).items() if on]
    by_ticker = {t: {"records": [], "records_checked": {s: "not_checked" for s in enabled}, "records_line": None}
                 for t in tickers}
    out_log = {"requests": 0, "refusals": 0, "hosts": {}, "new": 0, "merged": 0, "shown": 0, "not_checked": enabled[:],
               "reasons": {}, "seconds": 0.0}
    try:
        entities = load_entities() if entities is None else entities
        ents = {t: entities[t] for t in tickers if t in entities}
        for t in tickers:
            if t not in ents:
                by_ticker[t] = {"records": [], "records_checked": {}, "records_line": lines.NOT_SET_UP}
        http = http if isinstance(http, Http) else Http(http, clock=clock)
        st = store.Store(folder)
        failed: dict = {}
        for name, adapter in ADAPTERS:
            if name not in enabled:
                continue
            before = set(http.raw)
            try:
                found = adapter.fetch(http, ents, as_of)
                for t, evs in found.items():
                    out_log["new"] += st.add(name, t, store.entry_hash(ents[t], adapter.ENTRY_FIELDS), evs, now_utc, as_of)
            except Exception as e:  # noqa: BLE001 - a source that fails is "not checked", never a crash
                failed[name] = f"{type(e).__name__}: {e}"[:120]
                log(f"official records: {name} not checked ({failed[name]})")
            bodies = {u: http.raw[u] for u in http.raw if u not in before}
            store.save_raw(name, as_of, bodies, folder)
            if save_fixtures and bodies:
                _save_fixtures(Path(save_fixtures), name, bodies)
        scan_missing = set()
        if "sec_8k_scan" in enabled:
            for t in ents:
                if flags_by_ticker is None or t not in flags_by_ticker:
                    scan_missing.add(t)
                    continue
                evs = sec_8k_scan.events(flags_by_ticker[t], (filings_by_ticker or {}).get(t) or (), read_text)
                out_log["new"] += st.add("sec_8k_scan", t, "-", evs, now_utc, as_of)
        st.save()
        for t in ents:
            recs, merged = lines.select(st.for_ticker(t), as_of, filings=(filings_by_ticker or {}).get(t) or (),
                                        read_text=read_text)
            checked = {s: "not_checked" if s in failed or (s == "sec_8k_scan" and t in scan_missing) else "checked"
                       for s in enabled}
            by_ticker[t] = {"records": recs, "records_checked": checked, "records_line": None}
            out_log["merged"] += merged
            out_log["shown"] += len(recs)
        out_log.update(hosts=http.stats, requests=sum(h["requests"] for h in http.stats.values()),
                       refusals=sum(h["refusals"] for h in http.stats.values()),
                       not_checked=sorted(failed), reasons=failed)
    except Exception as e:  # noqa: BLE001 - stage A2 never stops the night
        out_log["reasons"]["stage"] = f"{type(e).__name__}: {e}"[:160]
        log(f"official records: stage failed ({out_log['reasons']['stage']})")
    out_log["seconds"] = round(clock() - t0, 1)
    return {"by_ticker": by_ticker, "log": out_log}


def _save_fixtures(folder: Path, source: str, bodies: dict) -> None:
    target = folder / source
    target.mkdir(parents=True, exist_ok=True)
    index = {}
    for i, (url, body) in enumerate(sorted(bodies.items()), 1):
        name = f"{i:02d}.json"
        (target / name).write_text(body, encoding="utf-8")
        index[name] = url
    (target / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
