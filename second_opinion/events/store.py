"""The append-only record of official events, dated by the night code first saw each one.

``first_seen_utc`` is the date of record: written once, never moved. The first time a source is
read for a ticker (or after that ticker's terms change) everything found is ``backfill``: it was
on record before tracking began, carries no first-seen date and is never used point-in-time.
"""

import gzip
import hashlib
import json
import re
from datetime import date, timedelta

from .. import atomic, paths

RAW_KEEP_DAYS = 30


def entry_hash(entry: dict, fields) -> str:
    return hashlib.sha256(json.dumps({f: entry.get(f) for f in fields}, sort_keys=True).encode()).hexdigest()[:8]


def term_pattern(term: str) -> "re.Pattern[str]":
    """Exact, word-bounded, case-insensitive; a plural "s" is the one variation allowed."""
    return re.compile(r"(?<!\w)" + re.escape(term) + r"s?(?!\w)", re.I)


def matches(term: str, text) -> bool:
    return bool(text) and bool(term_pattern(term).search(str(text)))


class Store:
    def __init__(self, folder=None):
        self.folder = folder or paths.EVENTS_DIR
        self.path = self.folder / "events.jsonl"
        self.state_path = self.folder / "state.json"
        self.rows: list[dict] = []
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.rows.append(json.loads(line))
        except OSError:
            pass
        try:
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.state = {"pairs": {}}
        self._index = {(r["event_key"], r["tickers"][0]) for r in self.rows}
        self._same = {(r["same_as"], r["tickers"][0]) for r in self.rows if r.get("same_as")}
        self._new: list[dict] = []

    def add(self, source: str, ticker: str, ehash: str, found: list, now_utc: str, day: str | None = None) -> int:
        """Record what one source found for one ticker tonight; returns how many rows are new."""
        pair = f"{source}|{ticker}|{ehash}"
        backfill = pair not in self.state["pairs"]
        n = 0
        for ev in found:
            key = (ev["event_key"], ticker)
            same = (ev.get("same_as"), ticker)
            if key in self._index or (ev.get("same_as") and same in self._same):
                continue                               # seen before: its date of record stands
            row = dict(ev, tickers=[ticker], first_seen_utc=None if backfill else now_utc,
                       first_seen_date=None if backfill else (day or now_utc[:10]), backfill=backfill)
            self.rows.append(row)
            self._new.append(row)
            self._index.add(key)
            if ev.get("same_as"):
                self._same.add(same)
            n += 1
        self.state["pairs"][pair] = self.state["pairs"].get(pair) or now_utc
        return n

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        if self._new:
            with open(self.path, "a", encoding="utf-8") as f:
                for row in self._new:
                    f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            self._new = []
        atomic.write_json_atomic(self.state_path, self.state)

    def for_ticker(self, ticker: str) -> list[dict]:
        return [r for r in self.rows if r["tickers"] == [ticker]]


def point_in_time(rows) -> list[dict]:
    """Only rows whose first sight was recorded; backfill is never evidence of timing."""
    return [r for r in rows if not r.get("backfill") and r.get("first_seen_utc")]


def save_raw(source: str, day: str, bodies: dict, folder=None) -> None:
    """Tonight's raw responses for one source, gzipped; files over 30 days old are removed."""
    if not bodies:
        return
    folder = (folder or paths.EVENTS_DIR) / "raw" / source
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / f"{day}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(bodies, f)
    cutoff = (date.fromisoformat(day) - timedelta(days=RAW_KEEP_DAYS)).isoformat()
    for old in folder.glob("*.json.gz"):
        if old.name[:10] < cutoff:
            try:
                old.unlink()
            except OSError:
                pass


def cached_text(accession: str, cache_dir=None) -> str | None:
    """A filing's cleaned text if this PC has it: the 8-K scan text, or a 10-K/10-Q's sections."""
    cache_dir = cache_dir or paths.CACHE_DIR
    nodash = accession.replace("-", "")
    for path in sorted((cache_dir / "flag_text").glob(f"{nodash}__x*.json")):
        try:
            text = json.loads(path.read_text(encoding="utf-8")).get("text")
        except (OSError, ValueError):
            continue
        if text:
            return text
    parts = []
    for path in sorted((cache_dir / "text" / nodash).glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        parts += [s.get("text") or "" for s in (rec.get("sections") or {}).values()]
    return "\n".join(p for p in parts if p) or None
