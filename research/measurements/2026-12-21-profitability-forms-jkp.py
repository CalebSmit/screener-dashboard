"""The form of profitability among large US companies, on the JKP factor portfolios.

Read-only measurement for research/2026-12-21-the-form-of-profitability.md (section 5).

Reads the gitignored JKP files in data/lab/jkp/ (Jensen, Kelly & Pedersen 2023, CC BY-NC 4.0 -
a research note may quote derived figures; nothing here feeds the screener, the bot or a weight).
Each file is a capped value-weighted high-minus-low tercile portfolio of the characteristic, NOT
re-signed by the factor's published direction (factor_lab.py multiplies by `direction`; this
script does not, so operating accruals show the anomaly as a NEGATIVE mean - high accruals earn
less), inside one size group: "mega" (above the NYSE 80th percentile of market value) and
"large" (NYSE 50th-80th). The S&P 500 sits almost wholly in those two groups.

Prints, per factor and size group, over one common window: mean monthly return (%), its t-stat,
annualised Sharpe ratio; then the correlation of the mega-cap returns; then spanning regressions
(alpha of one profitability factor after the other), which is the test Ball et al. (2016) and
Fama & French (2018) use to say one measure subsumes another.

Writes the figures to the .json beside this file. Run: python research/measurements/2026-12-21-profitability-forms-jkp.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JKP = ROOT / "data" / "lab" / "jkp"
OUT = Path(__file__).with_suffix(".json")

# JKP name -> (what it is, which paper)
FACTORS = {
    "gp_at": "gross profit / assets (Novy-Marx 2013)",
    "op_at": "operating profit / assets (Ball et al. 2015)",
    "cop_at": "cash-based operating profit / assets (Ball et al. 2016)",
    "ope_be": "operating profit / book equity (Fama-French 2015 RMW)",
    "ebit_bev": "EBIT / book enterprise value, RNOA (Soliman 2008) - the ROIC analogue",
    "niq_be": "quarterly ROE (Hou-Xue-Zhang 2015)",
    "niq_at": "quarterly ROA",
    "ocf_at": "operating cash flow / assets",
    "oaccruals_at": "operating accruals / assets, low minus high (Sloan 1996)",
    "f_score": "Piotroski F-score (2000)",
    "qmj_prof": "AQR QMJ profitability composite",
}
SIZES = ("mega", "large")
START, END = "1972-01-31", "2020-12-31"   # niq_* start in 1972; JKP's paper sample ends 2020


def load(name: str, size: str) -> pd.Series:
    path = JKP / f"usa_{name}_{size}.zip"
    with zipfile.ZipFile(path) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), parse_dates=["date"])
    s = df.set_index("date")["ret"].astype(float)
    return s


def stats(s: pd.Series) -> dict:
    s = s.dropna()
    m, sd, n = s.mean(), s.std(ddof=1), len(s)
    return {"mean_pct": round(100 * m, 3), "t": round(m / (sd / np.sqrt(n)), 2),
            "sharpe_ann": round(m / sd * np.sqrt(12), 2), "months": n}


def span(y: pd.Series, xs: list[pd.Series]) -> dict:
    df = pd.concat([y] + xs, axis=1).dropna()
    Y = df.iloc[:, 0].to_numpy()
    X = np.column_stack([np.ones(len(df))] + [df.iloc[:, i].to_numpy() for i in range(1, df.shape[1])])
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    s2 = e @ e / (len(Y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return {"alpha_pct": round(100 * b[0], 3), "alpha_t": round(b[0] / se[0], 2),
            "betas": [round(v, 2) for v in b[1:]], "months": len(Y)}


def main() -> None:
    data = {(f, s): load(f, s).loc[START:END] for f in FACTORS for s in SIZES}
    res: dict = {"window": [START, END], "table": {}, "corr_mega": {}, "spanning_mega": {},
                 "spanning_large": {}}
    print(f"Window {START[:7]} .. {END[:7]}\n")
    print(f"{'factor':14s} {'size':5s} {'mean%':>7s} {'t':>6s} {'SR':>5s}  n")
    for f in FACTORS:
        for s in SIZES:
            st = stats(data[(f, s)])
            res["table"][f"{f}|{s}"] = st
            print(f"{f:14s} {s:5s} {st['mean_pct']:7.3f} {st['t']:6.2f} {st['sharpe_ann']:5.2f}  {st['months']}")

    mega = pd.DataFrame({f: data[(f, "mega")] for f in FACTORS})
    c = mega.corr().round(2)
    res["corr_mega"] = c.to_dict()
    print("\nCorrelation of the mega-cap factor returns")
    print(c.to_string())

    pairs = [
        ("ebit_bev", ["cop_at"]), ("cop_at", ["ebit_bev"]),
        ("ebit_bev", ["gp_at"]), ("gp_at", ["ebit_bev"]),
        ("ebit_bev", ["op_at"]), ("op_at", ["ebit_bev"]),
        ("cop_at", ["gp_at"]), ("gp_at", ["cop_at"]),
        ("cop_at", ["op_at"]), ("op_at", ["cop_at"]),
        ("ope_be", ["cop_at"]), ("cop_at", ["ope_be"]),
        ("oaccruals_at", ["cop_at"]), ("oaccruals_at", ["op_at"]),
        ("oaccruals_at", ["ebit_bev"]),
        ("ebit_bev", ["cop_at", "gp_at"]), ("cop_at", ["ebit_bev", "gp_at"]),
        ("gp_at", ["ebit_bev", "cop_at"]),
        # operating cash flow / assets: the cash measure the fetch already carries
        ("ocf_at", ["cop_at"]), ("cop_at", ["ocf_at"]),
        ("ocf_at", ["ebit_bev", "gp_at"]), ("ebit_bev", ["ocf_at"]), ("gp_at", ["ocf_at"]),
        ("oaccruals_at", ["ocf_at"]),
    ]
    for size, key in (("mega", "spanning_mega"), ("large", "spanning_large")):
        print(f"\nSpanning regressions, {size}: alpha of y after x (monthly %, t)")
        for y, xs in pairs:
            r = span(data[(y, size)], [data[(x, size)] for x in xs])
            res[key][f"{y} ~ {'+'.join(xs)}"] = r
            print(f"  {y:13s} ~ {'+'.join(xs):18s} alpha {r['alpha_pct']:7.3f} (t {r['alpha_t']:5.2f})  betas {r['betas']}")

    # Second window: the last twenty years, the stretch the reading rules call short.
    res["recent"] = {}
    print("\n2001-01 .. 2020-12")
    for f in FACTORS:
        for s in SIZES:
            st = stats(data[(f, s)].loc["2001-01-31":])
            res["recent"][f"{f}|{s}"] = st
            print(f"{f:14s} {s:5s} {st['mean_pct']:7.3f} {st['t']:6.2f} {st['sharpe_ann']:5.2f}  {st['months']}")

    res["spanning_recent_mega"] = {}
    print("\nSpanning regressions, mega, 2001-01 .. 2020-12")
    for y, xs in pairs:
        r = span(data[(y, "mega")].loc["2001-01-31":], [data[(x, "mega")].loc["2001-01-31":] for x in xs])
        res["spanning_recent_mega"][f"{y} ~ {'+'.join(xs)}"] = r
        print(f"  {y:13s} ~ {'+'.join(xs):18s} alpha {r['alpha_pct']:7.3f} (t {r['alpha_t']:5.2f})  betas {r['betas']}")

    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
