"""The industry view and each stock's tie to crude oil. Context beside the score, never in it.

WHY THIS EXISTS - 2026-12-13 (owner, in chat): *"i just bought a stock (APA and CF), because it
looked good from this screeners standpoint, however i did not realize those are very closely
alligned with commodities like oil ... it should say on each stock like for example if they are
heavily tied to how oil does, just so people know a little more research will need to be done. and
then they can look at the indsutry section."*

The score ranks a company against its sector on its own figures. It has no input for the price of
what the company sells, so a stock whose price follows crude oil ranks the same the day before oil
falls as the day after. Measured that evening on the published page (``research/2026-12-13-
commodity-ties.md``): crude oil's weekly moves explained 49% of CF Industries' and 36% of APA's,
beyond the market's, over the past year - second and eighth of 497 stocks - and crude was down 11%
in a month. Nothing on either stock's page said so.

Two things are built here, both from what the page already carries plus one public series:

* **The tie.** For each stock, the squared partial correlation of its weekly log return with crude
  oil's, the market's move taken out of both (the market is the median stock's return that week).
  Signed: positive when they moved the same way. FRED series ``DCOILWTICO`` (WTI spot, daily).
  The stock's page shows a note only at ``TIE_THRESHOLD``.
* **The industries.** Each industry's companies in rank order with the median one- and three-month
  price move beside the same median for every stock, and the median tie.

**A description of the past year, not a forecast, and never an input to the score.** No scoring
module may import this one (``tests/test_industry_view.py``). The tie says how a price *has* moved;
it does not say the company is good or bad, nor where oil goes next.

**Second pass, the same night** (owner: *"add gold and copper too. if there are any stocks in there
that have significant ties to any commodity or industry, those should be added and connected to
the stock"*). The same statistic now runs against every series in ``COMMODITIES`` and against
every industry's median weekly move. Twelve commodities were tried under a rule written before the
run (``research/measurements/2026-12-13-commodity-and-industry-ties.py``): crude oil, gold and
copper are shown; gasoline, silver and platinum passed the count but repeat crude and gold; natural
gas, aluminum, corn, wheat and soybeans flag nothing. For industries a stock's page gives the share
its **own** industry's moves explained (the stock left out of that median), and names **another**
industry only when that one explained more, at ``IND_THRESHOLD``.

**Third pass, the same night** (owner: *"make sure they are accurate, like this doesnt really make
sense, for moderna with gold and nvidia and micron with copper ... you should do research online and
like pin each one, and what it is connected to"*). **A link is now stated because research says the
business depends on it, never because two prices moved together.** ``industry_links.json`` pins each
industry (and a company that differs from its industry) to the commodities and input prices an
authoritative source says move its revenue or its costs, each with the source. The statistic above
is shown beside a pinned link as evidence of how the price has actually moved; a tie no source
explains is counted in the build's log line and not printed.

``TIE_THRESHOLD`` was set from the size of chance, before the page was built: with about 52 weekly
moves, a share of 0.20 or more arises by chance about six times in ten thousand (simulated in the
note's measurement script), so well under one of ~500 notes should be an accident - for stocks
that move independently, which stocks in one sector do not. ``IND_THRESHOLD`` is higher for the
same reason, not a different one: the industry named is the strongest of about 69, and 0.30 keeps
that at about one stock in 500 by chance (a two-sided 3e-5 a test, times 69). It is not tuned to which names it shows. One year
of weekly data is the limit of what the page carries; the note says the window it used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LINKS_PATH = Path(__file__).with_name("industry_links.json")
ROLES = ("sells", "buys", "tied")     # its price is revenue; it is a cost; another documented tie

OIL_ID = "DCOILWTICO"
OIL_LABEL = "Crude oil"
OIL_SOURCE = "FRED series DCOILWTICO, West Texas Intermediate spot"
# The commodities shown, in the page's order. ``fred`` is a FRED series id, ``yahoo`` a Yahoo
# Finance front-month futures symbol; both are free and need no key.
COMMODITIES = (
    {"k": "oil", "label": OIL_LABEL, "short": "Oil", "unit": "a barrel", "fred": OIL_ID, "source": OIL_SOURCE},
    {"k": "gas", "label": "Natural gas", "short": "Gas", "unit": "per million BTU", "yahoo": "NG=F",
     "source": "front-month natural gas futures, Yahoo Finance NG=F"},
    {"k": "gold", "label": "Gold", "short": "Gold", "unit": "an ounce", "yahoo": "GC=F",
     "source": "front-month gold futures, Yahoo Finance GC=F"},
    {"k": "copper", "label": "Copper", "short": "Copper", "unit": "a pound", "yahoo": "HG=F",
     "source": "front-month copper futures, Yahoo Finance HG=F"},
)
TIE_THRESHOLD = 0.20     # |signed share| at which a stock's page names a commodity
IND_THRESHOLD = 0.30     # share at which a stock's page names an industry other than its own
MIN_WEEKS = 40           # weekly moves needed in common before a tie is measured at all
MIN_OTHERS = 3           # an industry's median needs this many stocks other than the one measured
STALE_DAYS = 4           # a week whose newest commodity price is older than this is not used
KEEP_DAYS = 430          # daily history kept in data/market_context.json for the generator

# The flow each weighted metric of the generic Valuation profile divides by or into (claim
# context.sells_valuation), and the order the card names them in.
VALUATION_FLOWS = {"ev_sales": "revenue", "earnings_yield": "earnings", "ev_ebitda": "earnings",
                   "fcf_yield": "cash flow"}
FLOW_ORDER = ("revenue", "earnings", "cash flow")


def valuation_flows(detail: dict) -> list[str] | None:
    """The flows a stock's own Valuation score read, when that is fewer than all three; else None.

    A metric the stock has no percentile for carried no weight in its score (its weight went to
    the category's other metrics), so the flow it divides by was not read. Synthesis 2026-12-16:
    with revenue read from the filings, APA's and XOM's Valuation read no revenue at all while
    the card said it did. Only for the generic Valuation profile; the card says nothing for a
    bank's. Display only - reads the payload, never the scorer."""
    if (detail.get("wp") or {}).get("valuation", "generic") != "generic":
        return None
    pct = detail.get("pct") or {}
    read = {VALUATION_FLOWS[m] for m in VALUATION_FLOWS if pct.get(m) is not None}
    words = [w for w in FLOW_ORDER if w in read]
    return None if len(words) == len(FLOW_ORDER) else words


# --------------------------------------------------------------------------- the researched links
def load_links(path: Path | None = None) -> dict:
    """``{"industries": {name: [link, ...]}, "stocks": {ticker: [link, ...]}, "researched": date}``
    from ``industry_links.json``, each link as the page carries it: ``d`` the driver's name, ``k``
    its key in ``COMMODITIES`` when there is a price series for it (else ``None``), ``r`` one of
    ``ROLES``, ``w`` one sentence saying why, ``s`` / ``sn`` the source's address and name. A link
    without a source, a sentence or a known role is dropped: an unsourced link is an opinion. A
    company listed with no links is kept: its industry's links do not describe it. ``read`` lists the
    companies whose own filing was read (the file's ``checked`` block, each with what the filing does
    name and its address); a company set apart with no link *and* read is published under the block's
    ``read`` and the page says none was found in its own filing (2026-12-21). One not read gets
    nothing stated, as every empty list did until then, when three had not been read. A missing or
    unreadable file is no links at all, never a failed build."""
    out = {"industries": {}, "stocks": {}, "researched": None}
    try:
        raw = json.loads((path or LINKS_PATH).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return out
    keys = {c["k"] for c in COMMODITIES}

    def clean(links) -> list:
        kept = []
        for x in links or []:
            d, r, w, src = (str(x.get(f) or "").strip() for f in ("driver", "role", "why", "source"))
            if not d or r not in ROLES or not w or not src.startswith("http"):
                continue
            kept.append({"d": d, "k": x.get("key") if x.get("key") in keys else None, "r": r, "w": w,
                         "s": src, "sn": str(x.get("source_name") or "").strip() or "source"})
        return kept
    for field in ("industries", "stocks"):
        for name, v in (raw.get(field) or {}).items():
            out[field][name] = clean((v or {}).get("links") if isinstance(v, dict) else v)
    out["researched"] = raw.get("researched")
    # companies whose own filing was read, with what it names and where (the file's `checked` block)
    out["read"] = sorted(t for t, v in (raw.get("checked") or {}).items() if "https://" in str(v or ""))
    return out


# --------------------------------------------------------------------------- the price series
def commodity_block(spec: dict, raw: pd.Series, today=None) -> dict:
    """What ``market_context.build`` stores for one commodity: the latest price, its change over
    one, three and twelve months as fractions, and the daily history the ties are measured from.
    A futures bar dated on a weekend or on/after ``today`` is a session still trading, not a
    close, and is left out - every quote says when it was taken."""
    s = raw.dropna()
    s = s[s > 0]                      # WTI settled below zero on 2020-04-20; a log needs a price
    if spec.get("yahoo"):
        s = s[s.index.dayofweek < 5]
        if today is not None:
            s = s[s.index < pd.Timestamp(today)]
    if s.empty:
        return {}
    last_d, last = s.index[-1], float(s.iloc[-1])
    out = {"k": spec["k"], "label": spec["label"], "short": spec["short"], "unit": spec["unit"],
           "source": spec["source"], "last": round(last, 2), "date": last_d.strftime("%Y-%m-%d")}
    if spec.get("fred"):
        out["id"] = spec["fred"]
    for tag, days in (("c1m", 30), ("c3m", 91), ("c1y", 365)):
        prior = s.loc[s.index <= last_d - pd.Timedelta(days=days)]
        if len(prior):
            out[tag] = round(last / float(prior.iloc[-1]) - 1, 4)
    keep = s.loc[s.index >= last_d - pd.Timedelta(days=KEEP_DAYS)]
    out["d"] = [d.strftime("%Y-%m-%d") for d in keep.index]
    out["v"] = [round(float(v), 4) for v in keep.values]
    return out


def oil_block(raw: pd.Series) -> dict:
    """``commodity_block`` for crude oil."""
    return commodity_block(COMMODITIES[0], raw)


def weekly_moves(block: dict | None, weeks: pd.DatetimeIndex) -> pd.Series:
    """A commodity's log return between consecutive ``weeks``, from the price on or before each.
    A week whose newest price is more than ``STALE_DAYS`` old has none (FRED runs a few days
    behind), and neither has the week after it."""
    if not block or not block.get("d") or not block.get("v") or len(weeks) < 2:
        return pd.Series(dtype=float)
    s = pd.Series(block["v"], index=pd.to_datetime(block["d"]), dtype=float).sort_index()
    level = []
    for w in weeks:
        prior = s.loc[s.index <= w]
        ok = len(prior) and (w - prior.index[-1]).days <= STALE_DAYS
        level.append(float(prior.iloc[-1]) if ok else np.nan)
    return np.log(pd.Series(level, index=weeks)).diff()


oil_weekly = weekly_moves


# --------------------------------------------------------------------------- the tie
def _resid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """What is left of ``y`` after a straight line on ``x``."""
    slope, icpt = np.polyfit(x, y, 1)
    return y - (slope * x + icpt)


def tie(stock: pd.Series, market: pd.Series, oil: pd.Series, min_weeks: int = MIN_WEEKS) -> dict | None:
    """``{"s": signed share, "n": weeks}``: the squared correlation of the stock's weekly return
    with the other series', the market's taken out of both, carrying the correlation's sign.
    ``None`` when there are fewer than ``min_weeks`` weeks in common or any of the three did not
    move. ``oil`` is any weekly series: a commodity's moves or an industry's median."""
    df = pd.concat([stock.rename("r"), market.rename("m"), oil.rename("o")], axis=1, join="inner").dropna()
    if len(df) < min_weeks:
        return None
    r, m, o = (df[c].to_numpy(dtype=float) for c in ("r", "m", "o"))
    if min(np.var(r), np.var(m), np.var(o)) <= 0:
        return None
    rs, ro = _resid(r, m), _resid(o, m)
    if np.var(rs) <= 0 or np.var(ro) <= 0:
        return None
    c = float(np.corrcoef(rs, ro)[0, 1])
    if not np.isfinite(c):
        return None
    return {"s": float(np.sign(c) * c * c), "n": int(len(df))}


def ties_to(series: pd.Series, rets: pd.DataFrame, market: pd.Series, min_weeks: int = MIN_WEEKS) -> dict:
    """``tie`` of every column of ``rets`` with one series: ``{column: {"s", "n"}}``. The same
    numbers as calling ``tie`` a column at a time (a test holds them equal); the columns with no
    gap on the usable weeks go through one matrix pass, because the industry ties are ~34,000
    pairs and the generator runs on every build."""
    out: dict = {}
    if rets.empty:
        return out
    x = series.reindex(rets.index)
    ok = (x.notna() & market.reindex(rets.index).notna()).to_numpy()
    if ok.sum() < min_weeks:
        return out
    sub = rets.loc[ok]
    whole = sub.columns[sub.notna().all(axis=0).to_numpy()]
    xv, mv = x[ok].to_numpy(dtype=float), market.reindex(rets.index)[ok].to_numpy(dtype=float)
    if len(whole) and np.var(xv) > 0 and np.var(mv) > 0:
        A = np.column_stack([mv, np.ones_like(mv)])
        P = A @ np.linalg.pinv(A)
        xr = xv - P @ xv
        Y = sub[whole].to_numpy(dtype=float)
        R = Y - P @ Y
        if np.var(xr) > 0:
            xc = xr - xr.mean()
            Rc = R - R.mean(axis=0)
            den = np.sqrt((Rc ** 2).sum(axis=0) * (xc ** 2).sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                c = (Rc * xc[:, None]).sum(axis=0) / den
            live = (Y.var(axis=0) > 0) & (R.var(axis=0) > 0) & np.isfinite(c)
            for t, ci, good in zip(whole, c, live):
                if good:
                    out[t] = {"s": float(np.sign(ci) * ci * ci), "n": int(ok.sum())}
    for t in sub.columns.difference(whole):
        got = tie(rets[t], market, x, min_weeks)
        if got:
            out[t] = got
    return out


def weekly_returns(stock_detail: dict) -> pd.DataFrame:
    """Each stock's weekly log return, one column a stock, indexed by week - from the weekly
    closes the context layer already carries (``ctx.wk``), read before the dates are shared out."""
    cols = {}
    for t, s in stock_detail.items():
        wk = (s.get("ctx") or {}).get("wk") or {}
        d, c = wk.get("d"), wk.get("c")
        if not d or not c or len(d) != len(c) or len(c) < 3:
            continue
        px = pd.Series(c, index=pd.to_datetime(d), dtype=float)
        px = px[px > 0]
        cols[t] = np.log(px).diff()
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).sort_index().iloc[1:]


def _series_for(block: dict | None, rets: pd.DataFrame) -> pd.Series:
    w = weekly_moves(block, rets.index.insert(0, rets.index[0] - pd.Timedelta(days=7)))
    return w.reindex(rets.index)


def ties(stock_detail: dict, oil: dict | None) -> dict:
    """``{ticker: {"s", "n"}}`` against one commodity block, for every stock with enough weeks;
    empty without a series."""
    rets = weekly_returns(stock_detail)
    if rets.empty:
        return {}
    return ties_to(_series_for(oil, rets), rets, rets.median(axis=1))


# --------------------------------------------------------------------------- the industries
def _groups(stock_detail: dict, table_data: list) -> tuple[dict, dict]:
    """``(rank by ticker, tickers by industry)`` for the ranked stocks that name an industry."""
    rank = {r.get("Ticker"): r.get("Rank") for r in table_data or []}
    groups: dict[str, list] = {}
    for t, s in stock_detail.items():
        name = (s.get("industry") or "").strip()
        if name and rank.get(t) is not None:
            groups.setdefault(name, []).append(t)
    return rank, groups


def industry_ties(rets: pd.DataFrame, market: pd.Series, groups: dict) -> dict:
    """``{ticker: {"own": {"s", "n"} | None, "other": (industry, {"s", "n"}) | None}}``.

    ``own`` is the tie to the median weekly move of the **other** stocks in the stock's industry,
    measured when there are at least ``MIN_OTHERS`` of them. ``other`` is the industry, not its
    own and with at least ``MIN_OTHERS`` stocks, whose median explained the largest share of the
    stock's moves in the same direction - whatever its size; the caller applies ``IND_THRESHOLD``."""
    out = {t: {"own": None, "other": None} for t in rets}
    if rets.empty:
        return out
    for name in sorted(groups):
        members = [t for t in groups[name] if t in rets]
        if len(members) >= MIN_OTHERS:
            outside = rets.drop(columns=members)
            for t, got in ties_to(rets[members].median(axis=1), outside, market).items():
                best = out[t]["other"]
                if got["s"] > 0 and (best is None or got["s"] > best[1]["s"]):
                    out[t]["other"] = (name, got)
        if len(members) - 1 >= MIN_OTHERS:
            for t in members:
                out[t]["own"] = tie(rets[t], market, rets[[m for m in members if m != t]].median(axis=1))
    return out


def _median(vals) -> float | None:
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return round(float(np.median(vals)), 4) if vals else None


def industries(stock_detail: dict, table_data: list, links: dict | None = None) -> dict:
    """Every industry: its sector, its tickers in rank order, the median one- and three-month
    price move of its stocks - beside the same medians for every stock - and, under ``lk``, the
    researched links ``load_links`` gives for it."""
    rank, groups = _groups(stock_detail, table_data)
    ctx = lambda t: stock_detail[t].get("ctx") or {}                      # noqa: E731
    pinned = (links or {}).get("industries") or {}
    rows = []
    for name in sorted(groups):
        ts = sorted(groups[name], key=lambda t: (rank[t], t))
        sectors = [stock_detail[t].get("sector") for t in ts if stock_detail[t].get("sector")]
        row = {"n": name, "sec": max(set(sectors), key=sectors.count) if sectors else "", "t": ts}
        for key in ("r1m", "r3m"):
            med = _median(ctx(t).get(key) for t in ts)
            if med is not None:
                row[key] = med
        if name in pinned:                  # [] is a finding - researched, none found; absent is not researched
            row["lk"] = pinned[name]
        rows.append(row)
    ranked = [t for t in stock_detail if rank.get(t) is not None]
    everyone = {"n": len(ranked)}
    for key in ("r1m", "r3m"):
        med = _median(ctx(t).get(key) for t in ranked)
        if med is not None:
            everyone[key] = med
    return {"list": rows, "all": everyone, "tie_threshold": TIE_THRESHOLD, "ind_threshold": IND_THRESHOLD,
            "min_weeks": MIN_WEEKS, "min_others": MIN_OTHERS}


def attach(stock_detail: dict, table_data: list, market: dict | None, links: dict | None = None) -> dict | None:
    """Write each stock's ties into its ``ctx``, replace the market block's commodity histories
    with their summaries, and return the industries block. Call before the weekly dates are
    shared out of ``ctx.wk``. ``links`` is ``load_links()`` unless given.

    Per stock: ``tie`` - ``[[commodity key, signed share, weeks], ...]`` for the commodities **its
    researched links name** and a price series measures, in the links' order, whatever the share
    (the page says when a price has not followed a link); ``io`` - ``[share, weeks]`` against its
    own industry; ``ix`` - ``[industry, share, weeks]`` for another industry at ``IND_THRESHOLD``
    that explained more than its own. ``market["commodities"]`` becomes a list in ``COMMODITIES``
    order, each with ``measured`` and ``tied`` (stocks a link names it for) and no daily history.
    The block's ``stocks`` holds the links of a company pinned apart from its industry, and
    ``price_only`` counts stock-commodity pairs at ``TIE_THRESHOLD`` that no link explains: they
    are not printed anywhere."""
    links = load_links() if links is None else links
    blocks = (market or {}).get("commodities") or {}
    if isinstance(blocks, list):                     # already summarised: nothing to measure from
        blocks = {}
    rets = weekly_returns(stock_detail)
    mkt = rets.median(axis=1) if not rets.empty else None
    rank, groups = _groups(stock_detail, table_data)
    own = {t: name for name, ts in groups.items() for t in ts}
    of = {t: (links["stocks"][t] if t in links["stocks"] else links["industries"].get(name) or [])
          for t, name in own.items()}
    measured: dict = {}
    for spec in COMMODITIES:
        b = blocks.get(spec["k"])
        if b:
            measured[spec["k"]] = ties_to(_series_for(b, rets), rets, mkt) if mkt is not None else {}
    price_only = 0
    for k, got in measured.items():
        for t, g in got.items():
            if abs(round(g["s"], 3)) >= TIE_THRESHOLD and not any(x["k"] == k for x in of.get(t, [])):
                price_only += 1
    for t, lk in of.items():
        ties, seen = [], set()
        for x in lk:
            k = x["k"]
            if k and k not in seen and t in measured.get(k, {}):
                seen.add(k)
                ties.append([k, round(measured[k][t]["s"], 3), measured[k][t]["n"]])
        if ties:
            stock_detail[t].setdefault("ctx", {})["tie"] = ties
    summaries = []
    for spec in COMMODITIES:
        b = blocks.get(spec["k"])
        if not b:
            continue
        summary = {k: v for k, v in b.items() if k not in ("d", "v")}
        summary["measured"] = len(measured[spec["k"]])
        summary["tied"] = sum(1 for lk in of.values() if any(x["k"] == spec["k"] for x in lk))
        summaries.append(summary)
    if market is not None:
        if summaries:
            market["commodities"] = summaries
        else:
            market.pop("commodities", None)
    block = industries(stock_detail, table_data, links)
    if not block["list"]:
        return None
    if mkt is not None:
        for t, got in industry_ties(rets, mkt, groups).items():
            c = stock_detail[t].setdefault("ctx", {})
            mine = got["own"]
            if mine:
                c["io"] = [round(mine["s"], 3), mine["n"]]
            if got["other"]:
                name, g = got["other"]
                share = round(g["s"], 3)
                if share >= IND_THRESHOLD and (not mine or share > round(mine["s"], 3)):
                    c["ix"] = [name, share, g["n"]]
    apart = {t: links["stocks"][t] for t in own if t in links["stocks"]}
    if apart:
        block["stocks"] = apart
    # set apart with no link, and its own filing read: the page says none was found in it
    read = sorted(t for t, lk in apart.items() if not lk and t in set(links.get("read") or ()))
    if read:
        block["read"] = read
    block["measured"] = len({t for got in measured.values() for t in got})
    block["tied"] = sum(1 for lk in of.values() if lk)
    block["price_only"] = price_only
    if links.get("researched"):
        block["researched"] = links["researched"]
    return block


# --------------------------------------------------------------------------- the record
def record(stock_detail: dict, table_data: list, market: dict | None, links: dict | None = None) -> pd.DataFrame:
    """One row per stock with every tie ``attach`` measures, for ``data/context_log/`` (plan item 2,
    2026-12-26): settled row "ctx" logs every context signal per run, and this one was not, so
    nobody could later say how often a stock's commodity note comes and goes.

    The numbers are ``attach``'s own - the same weekly returns, market median, series and
    industry groups - but **unrounded and for every stock measured**, not only those a link names
    or a threshold shows, so stability can be read at any threshold later. Columns:
    ``_ctx_tie_<k>`` / ``_ctx_tie_<k>_n`` per commodity in ``COMMODITIES`` (signed share, weeks);
    ``_ctx_tie_own`` / ``_ctx_tie_own_n`` against the stock's own industry; ``_ctx_tie_other_ind``
    / ``_ctx_tie_other`` the strongest other industry, at any share; ``_ctx_tie_linked`` the
    commodity keys the stock's researched links named that day, comma-joined (links are edited,
    so which were in force is part of the record). Reads, never writes, ``stock_detail``.
    Empty frame when there are no weekly returns. Never reaches a score (rule 1 above)."""
    links = load_links() if links is None else links
    rets = weekly_returns(stock_detail)
    if rets.empty:
        return pd.DataFrame()
    mkt = rets.median(axis=1)
    blocks = (market or {}).get("commodities") or {}
    if isinstance(blocks, list):
        blocks = {}
    _, groups = _groups(stock_detail, table_data)
    own = {t: name for name, ts in groups.items() for t in ts}
    cols: dict[str, dict] = {}
    for spec in COMMODITIES:
        b = blocks.get(spec["k"])
        got = ties_to(_series_for(b, rets), rets, mkt) if b else {}
        cols[f"_ctx_tie_{spec['k']}"] = {t: g["s"] for t, g in got.items()}
        cols[f"_ctx_tie_{spec['k']}_n"] = {t: g["n"] for t, g in got.items()}
    ind = industry_ties(rets, mkt, groups)
    cols["_ctx_tie_own"] = {t: g["own"]["s"] for t, g in ind.items() if g["own"]}
    cols["_ctx_tie_own_n"] = {t: g["own"]["n"] for t, g in ind.items() if g["own"]}
    cols["_ctx_tie_other_ind"] = {t: g["other"][0] for t, g in ind.items() if g["other"]}
    cols["_ctx_tie_other"] = {t: g["other"][1]["s"] for t, g in ind.items() if g["other"]}
    linked = {}
    for t, name in own.items():
        lk = links["stocks"][t] if t in links["stocks"] else links["industries"].get(name) or []
        keys = list(dict.fromkeys(x["k"] for x in lk if x["k"]))
        if keys:
            linked[t] = ",".join(keys)
    cols["_ctx_tie_linked"] = linked
    out = pd.DataFrame({"Ticker": list(rets.columns)})
    for c, vals in cols.items():
        out[c] = out["Ticker"].map(vals)
    for c in out.columns:
        if c.endswith("_n"):
            out[c] = out[c].astype("Int64")
    return out
