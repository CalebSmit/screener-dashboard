import sys, tarfile, zipfile, io, math
import numpy as np

dm2017, dm2014, ffzip, pdfpath = sys.argv[1:5]

PAPER15 = ["1932-08", "1932-07", "2001-01", "2009-04", "1939-09", "1933-04", "2009-03",
           "2002-11", "1938-06", "2009-08", "1931-06", "1933-05", "2001-11", "2001-10", "1974-01"]


def load_wml(path):
    with tarfile.open(path, "r:gz") as tf:
        mems = [m for m in tf.getmembers() if m.name.split("/")[-1] == "m_m_pt_tot.txt"]
        assert len(mems) == 1, [m.name for m in tf.getmembers()][:50]
        txt = tf.extractfile(mems[0]).read().decode("latin-1")
    d = {}
    for line in txt.splitlines():
        p = line.split()
        if len(p) < 3:
            continue
        ym = p[0][:4] + "-" + p[0][4:6]
        d.setdefault(ym, {})[int(p[1])] = float(p[2])
    out = {}
    for ym, v in d.items():
        if 1 in v and 10 in v:
            out[ym] = round((v[10] - v[1]) * 100, 2)
    return out, mems[0].name


def load_ff(path):
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        txt = z.read(name).decode("latin-1")
    out = {}
    started = False
    for line in txt.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5 and p[1] == "Mkt-RF":
            if started:
                break
            started = True
            continue
        if started:
            if len(p) < 5 or not p[0].isdigit() or len(p[0]) != 6:
                if out:
                    break
                continue
            out[p[0][:4] + "-" + p[0][4:]] = (float(p[1]), float(p[4]))
    return out


def months(a, b):
    y, m = map(int, a.split("-"))
    res = []
    while True:
        s = "%04d-%02d" % (y, m)
        res.append(s)
        if s == b:
            return res
        m += 1
        if m > 12:
            y, m = y + 1, 1


def ols(y, X):
    X = np.asarray(X, float); y = np.asarray(y, float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    n, k = X.shape
    s2 = e @ e / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b, b / se


ff = load_ff(ffzip)
ffm = sorted(ff)
print("FF monthly range", ffm[0], ffm[-1], len(ffm))
mkt = {k: round(v[0], 2) for k, v in ff.items()}
tot = {k: v[0] + v[1] for k, v in ff.items()}
bear = {}
for i, k in enumerate(ffm):
    prev = ffm[max(0, i - 24):i]
    if len(prev) < 6:
        continue
    c = 1.0
    for p in prev:
        c *= 1 + tot[p] / 100
    bear[k] = 1 if c - 1 < 0 else 0

full = months("1927-01", "2013-03")
for path in (dm2017, dm2014):
    wml, mname = load_wml(path)
    ks = sorted(wml)
    print("\n====", path.split("\\")[-1].split("/")[-1], "member", mname, "range", ks[0], ks[-1], len(ks))
    miss = [m for m in full if m not in wml]
    print("missing in window:", len(miss))
    w = np.array([wml[m] for m in full]); r = np.array([mkt[m] for m in full])
    n = len(full)
    mu, sd = 12 * w.mean(), math.sqrt(12) * w.std(ddof=1)
    print("n=%d WML mean %.2f sd %.2f SR %.3f" % (n, mu, sd, mu / sd))
    print("Mkt mean %.2f sd %.2f SR %.3f" % (12 * r.mean(), math.sqrt(12) * r.std(ddof=1), 12 * r.mean() / (math.sqrt(12) * r.std(ddof=1))))
    b, t = ols(w, np.column_stack([np.ones(n), r]))
    print("Reg1 alpha0 %.3f (t %.1f) beta0 %.3f (t %.1f)" % (b[0], t[0], b[1], t[1]))
    sel = [m for m in full if m in bear]
    ib = np.array([bear[m] for m in sel]); ws = np.array([wml[m] for m in sel]); rs = np.array([mkt[m] for m in sel])
    b, t = ols(ws, np.column_stack([np.ones(len(sel)), ib, rs, ib * rs]))
    print("Reg2 n=%d alpha0 %.3f alphaB %.3f (t %.1f) beta0 %.3f betaB %.3f (t %.1f)" % (len(sel), b[0], b[1], t[1], b[2], b[3], t[3]))
    print("months I_B=1:", int(ib.sum()), "of", len(sel))
    sel5 = [m for m in months("1927-07", "2013-03") if m in bear]
    ib5 = np.array([bear[m] for m in sel5]); w5 = np.array([wml[m] for m in sel5])
    b, t = ols(w5, np.column_stack([np.ones(len(sel5)), ib5]))
    print("Tab5(1) n=%d gamma0 %.3f (t %.1f) gammaB %.3f (t %.1f)" % (len(sel5), b[0], t[0], b[1], t[1]))
    worst = sorted(full, key=lambda m: wml[m])[:15]
    print("worst15:", ", ".join("%s %.2f" % (m, wml[m]) for m in worst))
    print("in paper list:", sum(m in PAPER15 for m in worst), "/15; same order:", worst == PAPER15)
    if path == dm2017:
        post = months("2013-04", "2016-12")
        have = [m for m in post if m in wml]
        x = np.array([wml[m] for m in have])
        print("post 2013:04-2016:12 n=%d (of %d) mean %.3f t %.2f" % (len(x), len(post), x.mean(), x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))))

# pypdf check of the quoted strings
from pypdf import PdfReader
rd = PdfReader(pdfpath)
checks = {"Table 1": ["17.9", "30.0", "0.60", "7.7", "18.8"], "Table 3": ["1.852", "−0.576", "−2.040", "−1.131"],
          "1,035 months": ["183"], "Table 5": ["1.955", "−2.626"]}
for i, pg in enumerate(rd.pages):
    tx = pg.extract_text() or ""
    for key, vals in checks.items():
        if key in tx and all(v in tx for v in vals):
            print("PDF page index", i + 1, "printed page", tx[:60].replace("\n", " "), "has", key, vals)
