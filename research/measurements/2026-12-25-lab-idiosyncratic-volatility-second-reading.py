"""Second reading of Factor Lab experiment 20 (Ang, Hodrick, Xing & Zhang 2006, idiosyncratic
volatility) - a different session from the one that built it (2026-11-25 13:00).

The note's section 7 asks a second reader to:
  1. re-download the working paper and confirm the six reference figures in Table VI Panel B;
  2. recompute the six library figures and the two alphas WITHOUT importing factor_lab;
  3. confirm in git log that the pre-registration (1c9aa54) precedes every figure;
  4. try to obtain the published article's Table VI.

This script does 1-3. It never imports factor_lab: the French files are parsed here with zipfile
and csv, the regression is numpy least squares, and the Newey-West errors come from statsmodels
(a third implementation, beside factor_lab's hand-written one and the 11-25 numpy check).

Run: python -I -X utf8 research/measurements/2026-12-25-lab-idiosyncratic-volatility-second-reading.py
(-I because it reads a downloaded PDF). Writes the .json beside it. Descriptive; decides nothing.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
FRENCH = ROOT / "data" / "lab" / "french"
DL_DIR = ROOT / "data" / "lab" / "second-read-2026-12-25"       # its own new directory (untrusted)
PAPER_URL = "https://www.nber.org/system/files/working_papers/w10852/w10852.pdf"
WAYBACK_URL = "https://web.archive.org/web/2024id_/" + PAPER_URL   # 'id_': the archived bytes, unwrapped
UA ="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
OUT = Path(__file__).with_suffix(".json")


# ---------------------------------------------------------------- 1. the paper
def paper() -> dict:
    DL_DIR.mkdir(parents=True, exist_ok=True)
    pdf = DL_DIR / "w10852.pdf"
    tried = []
    for url in (PAPER_URL, WAYBACK_URL):
        if pdf.exists():
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                body = r.read()
            tried.append((url, "ok", len(body)))
            if body[:4] == b"%PDF":
                pdf.write_bytes(body)
        except Exception as e:                      # a refusal is recorded, never worked around
            tried.append((url, repr(e)[:120], 0))
    print("download attempts:", tried)
    raw = pdf.read_bytes()
    assert raw[:4] == b"%PDF", raw[:20]
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(raw))
    hits = {}
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if "-7.68" in text and "-1.27" in text and "Table VI" in text:
            hits[i + 1] = text
    text23 = reader.pages[24].extract_text() if len(reader.pages) > 24 else ""
    first = ROOT / "data" / "lab" / "papers" / "ahxz2006_w10852.pdf"     # the 11-25 session's copy
    same = first.exists() and hashlib.sha256(first.read_bytes()).hexdigest() == hashlib.sha256(raw).hexdigest()
    return {"tried": tried, "same_bytes_as_first_reading": same,
            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "pages": len(reader.pages),
            "table_pages": hits, "text_mentions": [m for m in re.findall(r"[^.]*-1\.06[^.]*\.", text23 or "")]}


# ---------------------------------------------------------------- 2. the library
def french_sections(zname: str) -> dict[str, dict[str, list[float]]]:
    """Every monthly section of a French CSV: section title -> {YYYYMM: [values]}."""
    z = zipfile.ZipFile(FRENCH / zname)
    text = z.read(z.namelist()[0]).decode("latin-1")
    out, title, cur = {}, "first", None
    for row in csv.reader(io.StringIO(text)):
        if not row or not "".join(row).strip():
            cur = None
            continue
        head = row[0].strip()
        if re.fullmatch(r"\d{6}", head):
            if cur is None:
                cur = out.setdefault(title, {})
            cur[head] = [float(v) for v in row[1:] if v.strip()]
        elif head and not re.fullmatch(r"\d{4}", head):
            title = head
            cur = None
        elif not head and len(row) > 1:      # a column-header row: keep the title
            cur = None
    return out


def window(series: dict, a: str, b: str) -> list[str]:
    return sorted(m for m in series if a <= m <= b)


def plain_t(x: np.ndarray) -> float:
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def nw_alpha(y: np.ndarray, f: np.ndarray, lags: int = 6) -> dict:
    X = sm.add_constant(f)
    ols = np.linalg.lstsq(X, y, rcond=None)[0]
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})
    assert np.allclose(ols, fit.params)
    return {"n": len(y), "alpha": round(float(fit.params[0]), 4), "t": round(float(fit.tvalues[0]), 3),
            "loadings": [round(float(v), 3) for v in fit.params[1:]]}


def library() -> dict:
    sec = french_sections("Portfolios_Formed_on_RESVAR_CSV.zip")
    vw = sec["Value Weighted Returns -- Monthly"]
    ew = sec["Equal Weighted Returns -- Monthly"]
    res = {"last_month": max(vw)}
    for label, data in (("vw", vw), ("ew", ew)):
        for a, b in (("196307", "200012"), ("200101", "209912"), ("201001", "209912")):
            ms = window(data, a, b)
            q = np.array([data[m][:5] for m in ms])
            gap = q[:, 4] - q[:, 0]
            res[f"{label} {a}-{b}"] = {"n": len(ms), "means": [round(float(v), 4) for v in q.mean(axis=0)],
                                        "sd": [round(float(v), 3) for v in q.std(axis=0, ddof=1)],
                                        "gap": round(float(gap.mean()), 4), "gap_plain_t": round(plain_t(gap), 3)}
    # the two factor sets the note regressed on
    three = french_sections("F-F_Research_Data_Factors_CSV.zip")
    three = next(v for k, v in three.items() if len(next(iter(v.values()))) == 4 and "Annual" not in k)
    five = french_sections("F-F_Research_Data_5_Factors_2x3_CSV.zip")
    five = next(v for k, v in five.items() if len(next(iter(v.values()))) == 6 and "Annual" not in k)
    alphas = {}
    for fname, fac in (("three-factor file", three), ("lab's 2x3 file", five)):
        for a, b in (("196307", "200012"), ("200101", "209912"), ("200101", "202608")):
            ms = [m for m in window(vw, a, b) if m in fac]
            y = np.array([vw[m][4] - vw[m][0] for m in ms])
            f = np.array([fac[m][:3] for m in ms])
            alphas[f"{fname} {a}-{b}"] = {**nw_alpha(y, f), "last": ms[-1]}
    res["alphas"] = alphas
    return res


# ---------------------------------------------------------------- 3. the order of commits
def commit_order() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    pre = git("show", "-s", "--format=%H %cI", "1c9aa54")
    later = git("log", "--format=%h %cI %s", "1c9aa54..HEAD", "--", "factor_lab.py",
                "research/2026-11-25-lab-idiosyncratic-volatility.md").splitlines()
    # every commit since the pre-registration that touched experiment 20's six figures or tolerances
    moved = []
    pat = re.compile(r'"key": "(mean[1-5]|spread)".*"Table VI B"')
    for line in later:
        sha = line.split()[0]
        diff = git("show", sha, "--", "factor_lab.py")
        if any(pat.search(l) for l in diff.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))):
            moved.append(line)
    first_result = git("log", "--reverse", "--format=%h %cI %s", "1c9aa54..HEAD", "--grep", "3 of 6").splitlines()[:1]
    return {"preregistration": pre, "first_result_commit": first_result, "commits_moving_the_figures": moved}


def main() -> None:
    p = paper()
    out = {"paper": {k: v for k, v in p.items() if k != "table_pages"},
           "table_pages": sorted(p["table_pages"]), "library": library(), "commits": commit_order()}
    for pg, text in p["table_pages"].items():
        print(f"--- PDF page {pg} ---")
        print(text[:2500])
    print(json.dumps(out, indent=1))
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
