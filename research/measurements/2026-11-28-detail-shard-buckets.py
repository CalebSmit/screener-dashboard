"""What one sheet open costs from dashboard_detail.js now, against the same data cut into buckets.

plan/universe-expansion.md phase 1, the step after `summary` left first paint (2026-11-28 06:00):
"bucketing the shard (one file per ~32-stock bucket keyed by a function of the ticker)". Before
building it, three questions the plan does not answer:

1. What does a sheet open cost today (the whole file, gzipped), and what would one bucket cost?
2. **A sheet does not read only its own stock.** The peer table builds a row for each default peer
   from that peer's `raw` + `financials` (`buildPeerRow`), and the Reporting calendar's "Last
   quarter" column reads `eq4` for every company reporting in the window. So the cost of an open is
   the buckets of the stock *and its peers*, and of a calendar the buckets of every row. How many
   distinct buckets does each touch, under a ticker-hash key and under a sector key?
3. How does each scale to 1,500 and 5,000 stocks?

Read-only: reads the committed payload files, writes nothing. Run from the repo root:
    python research/measurements/2026-11-28-detail-shard-buckets.py
"""
from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(name: str, var: str) -> dict:
    s = (ROOT / name).read_text(encoding="utf-8")
    head = f"window.{var} = "
    assert s.startswith(head), name
    return json.loads(s[len(head):].rstrip().rstrip(";"))


def gz(obj) -> int:
    # The generator writes compact JSON (separators default to ", " / ": " in json.dumps; match the
    # committed file's style by measuring the same serialisation for whole and parts alike).
    return len(gzip.compress(json.dumps(obj, ensure_ascii=False).encode("utf-8"), 9))


def fnv1a(t: str) -> int:
    h = 0x811C9DC5
    for ch in t.encode("utf-8"):
        h ^= ch
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def main() -> int:
    data = load("dashboard_data.js", "SCREENER_DATA")
    det = load("dashboard_detail.js", "SCREENER_DETAIL")["detail"]
    sd = data["stock_detail"]
    n = len(det)
    whole_gz = len(gzip.compress((ROOT / "dashboard_detail.js").read_bytes(), 9))
    whole_gz_same = gz({"detail": det})
    print(f"run_timestamp {data['kpis'].get('run_timestamp')}; stocks in detail file: {n}")
    print(f"whole file: {(ROOT / 'dashboard_detail.js').stat().st_size:,} bytes, "
          f"{whole_gz:,} gzipped (re-serialised: {whole_gz_same:,})")
    per_stock = {t: gz({"detail": {t: v}}) for t, v in det.items()}
    print(f"one stock alone, gzipped: median {statistics.median(per_stock.values()):,.0f}, "
          f"max {max(per_stock.values()):,}")

    # What each surface reads: a sheet = the stock + its default peers; the calendar = its rows.
    opens = {t: [t] + [p["ticker"] for p in (sd[t].get("peers") or []) if p.get("ticker") in det]
             for t in sd if t in det}
    peer_counts = [len(v) - 1 for v in opens.values()]
    same_sector = sum(sd[p]["sector"] == sd[t]["sector"] for t, v in opens.items() for p in v[1:])
    print(f"default peers per sheet: median {statistics.median(peer_counts)}; "
          f"same sector as the stock: {same_sector}/{sum(peer_counts)}")
    run_day = date.fromisoformat(str(data["kpis"]["run_timestamp"])[:10])
    cal = {}
    for days in (7, 14):
        rows = [t for t, s in sd.items() if t in det and (s.get("earn") or {}).get("d")
                and 0 <= (date.fromisoformat(s["earn"]["d"][:10]) - run_day).days <= days]
        cal[days] = rows
    print(f"Reporting calendar rows ('All 500'): 7 days {len(cal[7])}, 14 days {len(cal[14])}")

    def scheme(name: str, key) -> None:
        buckets = defaultdict(dict)
        for t, v in det.items():
            buckets[key(t)][t] = v
        size = {b: gz({"detail": part}) for b, part in buckets.items()}
        counts = [len(p) for p in buckets.values()]
        open_b = [len({key(x) for x in v}) for v in opens.values()]
        open_bytes = [sum(size[b] for b in {key(x) for x in v}) for v in opens.values()]
        own_bytes = [size[key(t)] for t in opens]
        print(f"\n{name}: {len(buckets)} files, {min(counts)}-{max(counts)} stocks each; "
              f"sum of files {sum(size.values()):,} gzipped ({sum(size.values()) / whole_gz - 1:+.1%} vs one file)")
        print(f"  the stock's own file: median {statistics.median(own_bytes):,.0f} bytes")
        print(f"  a sheet with its peers: median {statistics.median(open_b)} files, "
              f"{statistics.median(open_bytes):,.0f} bytes; worst {max(open_b)} files, {max(open_bytes):,} bytes "
              f"({statistics.median(open_bytes) / whole_gz:.0%} / {max(open_bytes) / whole_gz:.0%} of the whole file)")
        for days, rows in cal.items():
            bs = {key(t) for t in rows}
            print(f"  calendar, {days} days: {len(bs)} files, {sum(size[b] for b in bs):,} bytes")

    for B in (8, 16, 32):
        scheme(f"ticker hash (FNV-1a mod {B})", lambda t, B=B: fnv1a(t) % B)
    scheme("sector", lambda t: sd[t]["sector"])

    # Peers are the five nearest by market cap inside the sector (`_get_peers`), so a sector cut
    # into contiguous market-cap runs keeps most peer sets inside one or two runs. The key is not a
    # function of the ticker: the generator would publish each stock's bucket in first paint.
    def mcap(t):
        v = ((det[t].get("financials") or {}).get("market_cap"))
        return v if isinstance(v, (int, float)) else 0.0
    for size in (32, 16):
        run_of = {}
        by_sec = defaultdict(list)
        for t in det:
            by_sec[sd[t]["sector"]].append(t)
        for sec, ts in by_sec.items():
            ts.sort(key=lambda t: (-mcap(t), t))
            k = max(1, round(len(ts) / size))
            for i, t in enumerate(ts):
                run_of[t] = f"{sec}#{i * k // len(ts)}"
        scheme(f"sector, cut into ~{size}-stock market-cap runs", lambda t, m=run_of: m[t])
    map_gz = gz({t: i for i, t in enumerate(sorted(det))})
    print(f"\na ticker -> bucket map for {n} stocks in first paint: ~{map_gz:,} bytes gzipped")

    # Scaling, per stock cost held at today's median: one file grows with N; a sector file with N
    # over 11; a 32-stock hash bucket stays 32 stocks but a sheet touches ~1 + peers of them.
    med = statistics.median(per_stock.values())
    by_sector = defaultdict(int)
    for t in det:
        by_sector[sd[t]["sector"]] += 1
    big = max(by_sector.values())
    print("\nscaling at today's per-stock gzipped cost (first-order; gzip shares more across a bigger file):")
    for N in (500, 1500, 5000):
        f = N / n
        print(f"  N={N:>5}: one file ~{whole_gz * f / 1e6:.2f} MB; largest sector file ~{big * f * med / 1e3:,.0f} KB; "
              f"hash buckets of 32 with 1+5 reads ~{6 * 32 * med / 1e3:,.0f} KB worst case")
    return 0


if __name__ == "__main__":
    sys.exit(main())
