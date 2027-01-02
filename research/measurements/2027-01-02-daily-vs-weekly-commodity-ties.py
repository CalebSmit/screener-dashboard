"""Daily or weekly moves for a stock's tie to a commodity? (`plan/industry-view.md` queue item 3, 2027-01-02)

The page measures each stock's tie to crude oil, natural gas, gold and copper as the squared partial
correlation of its **weekly** log return with the commodity's, the market's (the median stock's)
taken out of both, over the 53 weekly closes the context layer carries (`industry_view.tie`). Item 3
asks whether a daily version - five times the observations - would be better. This compares the two
on the same year, for the same stocks, with the same statistic, and prints:

1. **Agreement** - the rank correlation of the daily and weekly shares, per commodity, and the two
   sets each flags (weekly at the page's 0.20; daily at 0.20 and at the share with the same chance
   rate for ~250 days).
2. **The closing-time mismatch** - WTI spot and the futures settle before the 16:00 NYSE close, so a
   stock's day t can carry news the commodity prints only on day t+1. The script measures the tie
   at lags -1, 0 and +1 (commodity day t+1 against stock day t), and the daily share with the next
   day's commodity move added (a Dimson 1979 sum), against the plain daily share.
3. **Stability** - split-half reliability: the share measured on the first half of the year against
   the second half, across stocks, for daily and weekly. The more reliable measure is the one whose
   halves agree.
4. **Sanity** - the weekly shares rebuilt here from the daily download against the run's own weekly
   shares (`industry_view.record` on the run's `_ctx_weekly`), which must agree closely, or the
   daily download is not the same prices.

    python research/measurements/2027-01-02-daily-vs-weekly-commodity-ties.py

Reads: runs/<published run>/00_raw_fetch.parquet and 05_final_scored.parquet, data/market_context.json
(the commodity series the generator used), industry_links.json; downloads one year of daily closes
for the run's ranked tickers from Yahoo once (auto-adjusted), cached in
data/measurements/2027-01-02-daily-closes.parquet (gitignored). Writes nothing else.
Note: research/2027-01-02-daily-or-weekly-commodity-ties.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import industry_view as iv  # noqa: E402
import market_context as mc  # noqa: E402

RUN = "cb5b123f9b2c"           # the run published 2027-01-01 02:57 (kpis.run_id)
CACHE = ROOT / "data" / "measurements" / "2027-01-02-daily-closes.parquet"
MIN_DAYS = 200                 # daily moves needed in common (the weekly rule's 40 of 52, scaled)


def run_frames():
    rd = ROOT / "runs" / RUN
    raw = pd.read_parquet(rd / "00_raw_fetch.parquet", columns=["Ticker", "_ctx_weekly", "industry"])
    scored = pd.read_parquet(rd / "05_final_scored.parquet", columns=["Ticker", "Rank"])
    by = raw.drop_duplicates("Ticker").set_index("Ticker")
    detail, table = {}, []
    for t, rank in zip(scored["Ticker"], scored["Rank"]):
        if t not in by.index or not isinstance(by.at[t, "_ctx_weekly"], str):
            continue
        detail[t] = {"ctx": {"wk": json.loads(by.at[t, "_ctx_weekly"])},
                     "industry": str(by.at[t, "industry"] or "").strip()}
        table.append({"Ticker": t, "Rank": rank})
    return detail, table


def daily_closes(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    import yfinance as yf
    ysym = {t: t.replace(".", "-") for t in tickers}
    df = yf.download(list(ysym.values()), start=start, end=end, auto_adjust=True, progress=False,
                     threads=True, group_by="column")["Close"]
    df = df.rename(columns={v: k for k, v in ysym.items()})
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE)
    return df


def commodity_daily(block: dict) -> pd.Series:
    s = pd.Series(block["v"], index=pd.to_datetime(block["d"]), dtype=float).sort_index()
    return np.log(s).diff().dropna()


def shares(rets: pd.DataFrame, x: pd.Series, min_obs: int) -> pd.Series:
    got = iv.ties_to(x, rets, rets.median(axis=1), min_obs)
    return pd.Series({t: v["s"] for t, v in got.items()}, dtype=float)


def partial(rets: pd.DataFrame, x: pd.Series) -> pd.DataFrame:
    """Market-residual stock returns and commodity returns on the days all are present."""
    m = rets.median(axis=1)
    ok = x.reindex(rets.index).notna() & m.notna()
    R = rets.loc[ok]
    keep = R.columns[R.notna().all()]
    R, mv, xv = R[keep].to_numpy(float), m[ok].to_numpy(float), x.reindex(rets.index)[ok].to_numpy(float)
    A = np.column_stack([mv, np.ones_like(mv)])
    P = A @ np.linalg.pinv(A)
    return pd.DataFrame(R - P @ R, index=rets.index[ok], columns=keep), pd.Series(xv - P @ xv, index=rets.index[ok])


def corr_cols(R: pd.DataFrame, x: pd.Series) -> pd.Series:
    j = pd.concat([R, x.rename("__x")], axis=1, join="inner").dropna()
    xc = j.pop("__x")
    Rc, xc = j - j.mean(), xc - xc.mean()
    return (Rc.mul(xc, axis=0).sum() / np.sqrt((Rc ** 2).sum() * (xc ** 2).sum()))


def chance_share(n: int, p: float = 6e-4, sims: int = 200_000, seed: int = 7) -> float:
    """The squared correlation reached by chance with probability ``p``, for ``n`` unrelated
    observations (the rule `industry_view` states for 52 weeks, at another ``n``)."""
    rng = np.random.default_rng(seed)
    r = np.empty(sims)
    for i in range(0, sims, 20_000):
        a, b = rng.standard_normal((20_000, n)), rng.standard_normal((20_000, n))
        a -= a.mean(1, keepdims=True); b -= b.mean(1, keepdims=True)
        r[i:i + 20_000] = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return float(np.quantile(r * r, 1 - p))


def main() -> None:
    detail, table = run_frames()
    weekly_pub = iv.record(detail, table, mc.load())
    wk = iv.weekly_returns(detail)
    weeks = wk.index
    print(f"run {RUN}: {len(detail)} ranked stocks with weekly closes; weeks {weeks[0].date()} to {weeks[-1].date()} ({len(weeks)} moves)")

    start = (weeks[0] - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end = (weeks[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    px = daily_closes(sorted(detail), start, end)
    px = px.loc[(px.index > weeks[0] - pd.Timedelta(days=7)) & (px.index <= weeks[-1])]
    dr = np.log(px.where(px > 0)).diff().iloc[1:]
    dr = dr.loc[:, dr.notna().sum() >= MIN_DAYS]
    print(f"daily closes: {px.shape[1]} tickers, {len(dr)} daily moves {dr.index[0].date()} to {dr.index[-1].date()}; {dr.shape[1]} with >= {MIN_DAYS}")

    # weekly rebuilt from the daily download, on the run's own week dates
    wpx = px.reindex(px.index.union(weeks)).ffill().reindex(weeks.insert(0, weeks[0] - pd.Timedelta(days=7)))
    wk2 = np.log(wpx).diff().iloc[1:]

    mkt = mc.load()
    blocks = {b["k"]: b for b in (mkt.get("commodities") or {}).values()} if isinstance(mkt.get("commodities"), dict) else {}
    links = iv.load_links()
    linked = {}
    for ind_links in links["industries"].values():
        pass
    for t, d in detail.items():
        ls = links["stocks"].get(t)
        if ls is None:
            ls = links["industries"].get(d["industry"], [])
        for l in ls:
            if l["k"]:
                linked.setdefault(l["k"], set()).add(t)

    n_daily = len(dr)
    thr_d = chance_share(n_daily)
    thr_w = chance_share(len(weeks))
    print(f"chance share at p=6e-4: weekly n={len(weeks)} {thr_w:.3f}; daily n={n_daily} {thr_d:.3f}")

    half = dr.index[len(dr) // 2]
    whalf = weeks[len(weeks) // 2]
    for k in ("oil", "gas", "gold", "copper"):
        b = blocks.get(k)
        if not b:
            print(f"\n== {k}: no series"); continue
        x = commodity_daily(b)
        # a commodity move counts on a stock day only when it is that day's own price
        xd = x.reindex(dr.index)
        w_pub = weekly_pub.set_index("ticker")[f"_ctx_tie_{k}"] if "ticker" in weekly_pub.columns else None
        w_s = iv.ties_to(iv._series_for(b, wk), wk, wk.median(axis=1))
        w_s = pd.Series({t: v["s"] for t, v in w_s.items()})
        w2 = shares(wk2, iv._series_for(b, wk2), iv.MIN_WEEKS)
        d_s = shares(dr, xd, MIN_DAYS)
        both = w_s.index.intersection(d_s.index)
        print(f"\n== {k} ({b['source']}): weekly {len(w_s)}, daily {len(d_s)} stocks; {xd.notna().sum()} days with a commodity move")
        print(f"  sanity: weekly rebuilt from the daily download vs the run's weekly  Pearson {w_s.corr(w2.reindex(w_s.index)):.3f}, "
              f"max abs diff {(w_s - w2.reindex(w_s.index)).abs().max():.3f}")
        print(f"  daily vs weekly (signed share): Spearman {w_s[both].corr(d_s[both], method='spearman'):.3f}, Pearson {w_s[both].corr(d_s[both]):.3f}")
        print(f"  magnitude: median |weekly| {w_s.abs().median():.3f}, median |daily| {d_s.abs().median():.3f}; "
              f"top-20 by |weekly|: mean weekly {w_s.abs().nlargest(20).mean():.3f} vs same stocks' daily {d_s.reindex(w_s.abs().nlargest(20).index).abs().mean():.3f}")
        fw = set(w_s[w_s.abs() >= iv.TIE_THRESHOLD].index)
        fd20 = set(d_s[d_s.abs() >= iv.TIE_THRESHOLD].index)
        fdc = set(d_s[d_s.abs() >= thr_d].index)
        print(f"  flagged: weekly>=0.20 {len(fw)}; daily>=0.20 {len(fd20)} (both {len(fw & fd20)}); daily>={thr_d:.3f} (same chance rate) {len(fdc)} (both with weekly {len(fw & fdc)})")
        print(f"    weekly only (vs daily 0.20): {sorted(fw - fd20)}")
        print(f"    daily-0.20 only: {sorted(fd20 - fw)}")
        L = sorted(linked.get(k, set()) & set(both))
        if L:
            lw, ld = w_s[L], d_s[L]
            print(f"  researched-link stocks ({len(L)}): weekly>=0.20 {int((lw.abs() >= .2).sum())}, daily>=0.20 {int((ld.abs() >= .2).sum())}; "
                  f"median weekly {lw.median():+.3f}, daily {ld.median():+.3f}; Spearman {lw.corr(ld, method='spearman'):.3f}")
            # the page's verdict for a linked stock: "moved with" at +0.20, "against" at -0.20, else "not followed"
            vw = np.sign(lw.where(lw.abs() >= iv.TIE_THRESHOLD, 0))
            vd = np.sign(ld.where(ld.abs() >= iv.TIE_THRESHOLD, 0))
            flip = sorted(t for t in L if vw[t] != vd[t])
            near = sorted(t for t in L if abs(abs(lw[t]) - iv.TIE_THRESHOLD) < 0.05)
            print(f"    verdict would change under daily at 0.20: {len(flip)} {[(t, round(lw[t], 2), round(ld[t], 2)) for t in flip]}")
            print(f"    weekly within 0.05 of the bar (a close call either way): {len(near)} {near}")
            noise = 1 / (len(weeks) - 2), 1 / (n_daily - 2)
            print(f"    null mean share weekly {noise[0]:.3f}, daily {noise[1]:.3f}; linked median net of it: weekly {lw.abs().median() - noise[0]:.3f}, daily {ld.abs().median() - noise[1]:.3f}")
        # closing-time mismatch: stock day t against commodity day t-1, t, t+1
        Rres, xres = partial(dr, xd)
        lagc = {}
        for lag, name in ((1, "commodity t-1"), (0, "same day"), (-1, "commodity t+1")):
            c = corr_cols(Rres, xres.shift(lag))
            lagc[name] = c
        top = w_s.abs().nlargest(30).index.intersection(Rres.columns)
        print("  mean signed corr, 30 strongest weekly ties: " + ", ".join(f"{n} {float((v[top] * np.sign(w_s[top])).mean()):+.3f}" for n, v in lagc.items()))
        print("  mean |corr|, all stocks: " + ", ".join(f"{n} {float(v.abs().mean()):.3f}" for n, v in lagc.items()))
        # Dimson sum: regress stock residual on commodity residual at t and t+1; share explained
        j = pd.concat([Rres, xres.rename("x0"), xres.shift(-1).rename("x1")], axis=1).dropna()
        X = np.column_stack([j["x0"], j["x1"], np.ones(len(j))])
        Y = j[Rres.columns].to_numpy(float)
        B, *_ = np.linalg.lstsq(X, Y, rcond=None)
        fit = X @ B
        r2 = 1 - ((Y - fit) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
        dim = pd.Series(r2 * np.sign(B[0] + B[1]), index=Rres.columns)
        print(f"  Dimson (t and t+1) share, 30 strongest weekly: mean |.| {dim[top].abs().mean():.3f} vs plain daily {d_s.reindex(top).abs().mean():.3f} vs weekly {w_s[top].abs().mean():.3f}")
        print(f"    beta_t / (beta_t + beta_t+1), median over the 30: {float(np.median(B[0][[Rres.columns.get_loc(t) for t in top]] / (B[0] + B[1])[[Rres.columns.get_loc(t) for t in top]])):.3f}")
        # split-half reliability
        d1, d2 = shares(dr.loc[:half], xd.loc[:half], 90), shares(dr.loc[half:].iloc[1:], xd.loc[half:].iloc[1:], 90)
        w_first, w_second = wk.loc[:whalf], wk.loc[whalf:].iloc[1:]
        w1 = shares(w_first, iv._series_for(b, w_first), 20)
        w2h = shares(w_second, iv._series_for(b, w_second), 20)
        cd, cw = d1.index.intersection(d2.index), w1.index.intersection(w2h.index)
        print(f"  split-half (first half vs second half, across stocks): daily Spearman {d1[cd].corr(d2[cd], method='spearman'):.3f} "
              f"Pearson {d1[cd].corr(d2[cd]):.3f} (n={len(cd)}); weekly Spearman {w1[cw].corr(w2h[cw], method='spearman'):.3f} "
              f"Pearson {w1[cw].corr(w2h[cw]):.3f} (n={len(cw)})")


if __name__ == "__main__":
    main()
