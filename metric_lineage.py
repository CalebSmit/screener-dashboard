"""Where every scored metric comes from: formula, inputs, caveats - and a check.

WHY THIS EXISTS - 2026-10-07 (``plan/calculation-transparency.md``, stages T1/T2).

The owner asked to *see the numbers going into the calculations* behind each score.
This is the single table behind that: for every metric the dashboard publishes it says
what the formula is, which reported figures feed it, what period they cover, and where
the scorer does something a reader would not guess from the name. The drilldown renders
it; ``tests/test_metric_lineage.py`` holds it to account.

Three rules, all learned from the 2026-10-06 audit:

1. **The inputs are the figures the scorer used, as fetched.** ``ev_used`` is the EV the
   scorer settled on (Yahoo's value unless it failed a cross-check), not the raw API
   field the page used to show. Nothing is clipped or rounded for display.
2. **An equation is only shown when it reproduces.** ``RECOMPUTE`` holds a function for
   each metric whose value can be rebuilt from the inputs published beside it. The build
   and the tests rebuild it for every stock; a stock whose inputs do not reproduce its
   value is flagged on the page rather than shown with a formula that does not hold.
   Metrics built from a price series, analyst history or a provider ratio say so and show
   no equation.
3. **Caveats are written down, not discovered.** Where the code differs from the label
   (a "1-year" growth rate that spans 12-21 months, a "6-month" return that skips the
   latest month, a ratio where negative values rank best) the registry says so in words.
   These are *descriptions of what the code does*, not changes to it - methodology
   changes need research (CLAUDE.md rule 4) and are tracked as open items.

Display-only: nothing here feeds a metric, a weight or a rank.
"""

from __future__ import annotations

import math

# fmt codes understood by the page: usd ($B/$M), price ($0.00), pct (fraction -> %),
# ratio (0.00), num (as is), shares (millions). `date` is an ISO day printed as it
# stands - `fmtInput` falls through to String(v) for any code it does not special-case.
USD, PRICE, PCT, RATIO, NUM, DATE = "usd", "price", "pct", "ratio", "num", "date"

# Clamp bounds the scorer applies (config.yaml metric_clamps); pinned by a test.
FEG_CLAMP = (-0.75, 1.50)
PTU_CLAMP = (-0.50, 1.00)
PEG_CAP = 50.0
MIN_ANALYSTS = 3

# Metrics the scorer clamps *after* the arithmetic the row prints. The row has to say so,
# or for a stock on the bound it prints an equality that is false.
#
# It did, until 2026-11-06. ``price_target_upside``'s line is exact, so the page renders
# "(mean target - price) / price = <scored>" - and for SNDK that morning the arithmetic gave
# +150.9% against a scored +100.0%. Eleven of 496 stocks sat on the +100% cap, which put
# ``test_the_equation_on_the_row_gives_the_value_that_was_scored`` under its 99% bar and
# discarded the whole data run. The bar had been held the morning before by two stocks.
# Measured: research/measurements/2026-11-06-publish-gate-failures.py.
#
# ``CLIPS`` is pinned against ``config.yaml``'s ``metric_clamps`` in *both* directions, so a
# third clamp cannot be added to the scorer without the page learning about it.
CLIPS = {
    "forward_eps_growth": FEG_CLAMP,
    "price_target_upside": PTU_CLAMP,
}


def _ok(*xs):
    return all(x is not None and not (isinstance(x, float) and math.isnan(x)) for x in xs)


def _first(i, *keys):
    for k in keys:
        v = i.get(k)
        if _ok(v):
            return v
    return None


# --------------------------------------------------------------------------- recompute
def _ev_ebitda(i):
    ev, e = i.get("ev_used"), i.get("ebitda_used")
    return ev / e if _ok(ev, e) and e > 0 and ev > 0 else None


def _fcf_yield(i):
    f, ev = i.get("fcf_used"), i.get("ev_used")
    return f / ev if _ok(f, ev) and ev > 0 else None


def _earnings_yield(i):
    ni, mc = i.get("netIncome"), i.get("marketCap")
    return ni / mc if _ok(ni, mc) and mc > 0 else None


def _ev_sales(i):
    ev, r = i.get("ev_used"), i.get("totalRevenue")
    return ev / r if _ok(ev, r) and r > 0 and ev > 0 else None


def _pb(i):
    mc, ce = i.get("marketCap"), i.get("commonEquity")
    return mc / ce if _ok(mc, ce) and mc > 0 and ce > 0 else None


def _roic(i):
    ebit = i.get("ebit")
    if not _ok(ebit):
        return None
    tax, pre = i.get("incomeTaxExpense"), i.get("pretaxIncome")
    rate = 0.21
    if _ok(pre) and pre <= 0:
        rate = 0.0
    elif _ok(tax, pre) and pre > 0:
        rate = max(0.0, min(tax / pre, 0.5))
    nopat = ebit * (1 - rate)
    eq = i.get("totalEquity")
    debt = _first(i, "totalDebt_bs", "totalDebt")
    cash = _first(i, "cash_bs", "totalCash")
    if not _ok(eq, debt, cash):
        return None
    rev = i.get("totalRevenue")
    operating = 0.02 * rev if _ok(rev) and rev > 0 else 0.0
    excess = min(max(0.0, cash - operating), 0.5 * cash)
    ic = eq + debt - excess
    ta = i.get("totalAssets")
    if _ok(ta) and ta > 0:
        ic = max(ic, 0.10 * ta)
    return nopat / ic if ic > 0 else None


def _gpa(i):
    gp, ta = i.get("grossProfit"), i.get("totalAssets")
    return gp / ta if _ok(gp, ta) and ta > 0 else None


def _accruals(i):
    ni, ocf, ta = i.get("netIncome"), i.get("operatingCashFlow"), i.get("totalAssets")
    return (ni - ocf) / ta if _ok(ni, ocf, ta) and ta > 0 else None


def _net_debt_ebitda(i):
    debt = _first(i, "totalDebt_bs", "totalDebt")
    e = i.get("ebitda_nd_used")
    if not (_ok(debt) and _ok(e) and e > 0):
        return None
    cash = _first(i, "cash_sti_bs", "cash_bs", "totalCash") or 0.0   # as the engine, since 2026-10-09
    nd = debt - cash
    return 0.0 if nd <= 0 else nd / e


def _op_leverage(i):
    e0 = _first(i, "ebit_annual", "ebit")
    e1 = i.get("ebit_prior")
    r0 = _first(i, "totalRevenue_annual", "totalRevenue")
    r1 = _first(i, "totalRevenue_annual_prior", "totalRevenue_prior")
    if not _ok(e0, e1, r0, r1) or e1 == 0 or r1 <= 0 or (e0 > 0) != (e1 > 0):
        return None
    rc = (r0 - r1) / abs(r1)
    if abs(rc) < 0.01:
        return None
    return ((e0 - e1) / abs(e1)) / rc


def _feg(i):
    # Since 2026-10-09: MSCI's 12-month forward over the last four quarters, from the engine's
    # own blend (feg_f12 / feg_b12); the old forward-over-trailing form only as its fallback.
    f12, b12 = i.get("feg_f12"), i.get("feg_b12")
    if _ok(f12, b12):
        if b12 <= 0:
            return None                        # no growth rate from a loss (engine: loss_base)
        g = (f12 - b12) / max(abs(b12), 1.0)
        return min(max(g, FEG_CLAMP[0]), FEG_CLAMP[1])
    f, t = i.get("forwardEps"), i.get("trailingEps")
    if not (_ok(f, t) and abs(t) > 0.01):
        return None
    ratio = f / t
    if ratio > 2.0 or ratio < 0.3:
        return None
    g = (f - t) / max(abs(t), 1.0)
    return min(max(g, FEG_CLAMP[0]), FEG_CLAMP[1])


def _peg(i):
    p, t, g = _first(i, "currentPrice", "price_latest"), i.get("trailingEps"), _feg(i)
    if not (_ok(p, t) and t > 0.01 and g is not None and g > 0):
        return None
    return min((p / t) / (g * 100), PEG_CAP)


def _rev_growth(i):
    q0, q4 = i.get("_rev_q0"), i.get("_rev_q4")
    if _ok(q0, q4) and q4 > 0:
        return (q0 - q4) / q4
    a0, a1 = i.get("totalRevenue_annual"), i.get("totalRevenue_annual_prior")
    return (a0 - a1) / a1 if _ok(a0, a1) and a1 > 0 else None


def _rev_cagr(i):
    r3 = i.get("totalRevenue_3yr_ago")
    r0 = _first(i, "totalRevenue_annual", "totalRevenue")
    return (r0 / r3) ** (1 / 3) - 1 if _ok(r0, r3) and r3 > 0 and r0 > 0 else None


def _ptu(i):
    t, p, n = i.get("targetMeanPrice"), _first(i, "currentPrice", "price_latest"), i.get("numberOfAnalystOpinions")
    if not (_ok(t, p, n) and p > 0 and n >= MIN_ANALYSTS):
        return None
    return min(max((t - p) / p, PTU_CLAMP[0]), PTU_CLAMP[1])


def _short(i):
    s = i.get("shortRatio")
    return s if _ok(s) and s >= 0 else None


def _size(i):
    mc = i.get("marketCap")
    return -math.log(mc) if _ok(mc) and mc > 0 else None


def _asset_growth(i):
    a, p = i.get("totalAssets"), i.get("totalAssets_prior")
    return (a - p) / p if _ok(a, p) and p > 0 else None


def _equity_ratio(i):
    e, a = i.get("totalEquity"), i.get("totalAssets")
    return e / a if _ok(e, a) and a > 0 else None


def _roe(i):
    ni, e, p = i.get("netIncome"), i.get("totalEquity"), i.get("totalEquity_prior")
    return ni / ((e + p) / 2) if _ok(ni, e, p) and e > 0 and p > 0 else None


def _roa(i):
    ni, a, p = i.get("netIncome"), i.get("totalAssets"), i.get("totalAssets_prior")
    return ni / ((a + p) / 2) if _ok(ni, a, p) and a > 0 and p > 0 else None


def _ret_12_1(i):
    a, b = i.get("price_12m_ago"), i.get("price_1m_ago")
    return (b - a) / a if _ok(a, b) and a > 0 else None


def _ret_6m(i):
    a, b = i.get("price_6m_ago"), i.get("price_1m_ago")
    return (b - a) / a if _ok(a, b) and a > 0 else None


def _fy1_rev(i):
    c, a, p = i.get("_fy1_eps_current"), i.get("_fy1_eps_90d_ago"), _first(i, "currentPrice", "price_latest")
    # an exact 0.0 is Yahoo's placeholder for "no estimate" (factor_engine._estimate)
    return (c - a) / p if _ok(c, a, p) and p > 0 and c != 0 and a != 0 else None


def _max_drawdown(i):
    """The fall between the two closes the engine measured it between.

    Scale-invariant, so the rebasing `factor_engine` applies to turn its cumulative
    series back into prices cannot move the answer.
    """
    pk, tr = i.get("mdd_peak"), i.get("mdd_trough")
    return (tr - pk) / pk if _ok(pk, tr) and pk > 0 else None


def _volatility(i):
    """The daily standard deviation the engine annualised, times sqrt(252)."""
    s = i.get("vol_sd")
    return s * math.sqrt(252) if _ok(s) else None


def _beta(i):
    """cov / var as the engine took them (both annualised; the factor cancels)."""
    c, v = i.get("beta_cov"), i.get("beta_var")
    return c / v if _ok(c, v) and v > 0 else None


def _residual_momentum(i):
    """The formation months' residuals summed, over their standard deviation - the engine's own
    two figures (factor_engine.residual_momentum)."""
    t, sd = i.get("rm_sum"), i.get("rm_sd")
    return t / sd if _ok(t, sd) and sd > 0 else None


def _sharpe(i):
    """The engine's own three terms (factor_engine step 16b): excess return over volatility."""
    r, rf, v = i.get("sr_ret"), i.get("sr_rf"), i.get("sr_vol")
    return (r - rf) / v if _ok(r, rf, v) and v > 0 else None


def _sortino(i):
    """The same excess return over the downside deviation the engine measured (step 16c)."""
    r, rf, dd = i.get("sr_ret"), i.get("sr_rf"), i.get("so_dd")
    return (r - rf) / dd if _ok(r, rf, dd) and dd > 0 else None


RECOMPUTE = {
    "ev_ebitda": _ev_ebitda, "fcf_yield": _fcf_yield, "earnings_yield": _earnings_yield,
    "ev_sales": _ev_sales, "pb_ratio": _pb, "roic": _roic, "gross_profit_assets": _gpa,
    "accruals": _accruals, "net_debt_to_ebitda": _net_debt_ebitda,
    "operating_leverage": _op_leverage, "forward_eps_growth": _feg, "peg_ratio": _peg,
    "revenue_growth": _rev_growth, "revenue_cagr_3yr": _rev_cagr,
    "price_target_upside": _ptu, "short_interest_ratio": _short, "size_log_mcap": _size,
    "asset_growth": _asset_growth, "equity_ratio": _equity_ratio, "roe": _roe, "roa": _roa,
    "return_12_1": _ret_12_1, "return_6m": _ret_6m, "fy1_revision_3m": _fy1_rev,
    "max_drawdown_1y": _max_drawdown, "beta": _beta, "residual_momentum": _residual_momentum,
    "volatility": _volatility, "sharpe_ratio": _sharpe, "sortino_ratio": _sortino,
}


# --------------------------------------------------------------------------- the table
def _L(formula, inputs=(), caveat=None, how=None, kind="ratio"):
    return {"formula": formula, "how": how, "inputs": [list(x) for x in inputs],
            "caveat": caveat, "kind": kind}


EV_NOTE = ("Uses the scorer's own enterprise value: Yahoo's figure, unless it is missing or "
           "more than 10% (25% for financials) away from market cap + debt - cash, in which "
           "case that sum is used.")
GROWTH_WINDOW = ("The 'prior' figure is the fiscal year before the latest completed fiscal year, "
                 "so this covers roughly 12-21 months, not exactly one year.")
REVENUE_GROWTH_HOW = ("The latest reported quarter against the same quarter a year earlier, so the "
                      "comparison is exactly 12 months apart and seasonally matched; where Yahoo has "
                      "no such pair, the latest fiscal year against the one before. Until "
                      "2026-10-09 the comparison spanned 12-23 months depending on the fiscal calendar.")

LINEAGE = {
    # ---- valuation
    "ev_ebitda": _L("Enterprise value / EBITDA",
                    [("Enterprise value (used)", "ev_used", USD), ("EBITDA (used)", "ebitda_used", USD),
                     ("Operating income (EBIT)", "ebit", USD), ("D&A (cash-flow)", "da_cf", USD)],
                    how="EBITDA = trailing-12-month operating income + depreciation & amortisation (the last fiscal year's D&A where the quarters do not report it); Yahoo's reported EBITDA only when one is missing, and not when it merely repeats EBIT. Needs EBITDA > 0.",
                    caveat=EV_NOTE),
    "fcf_yield": _L("Free cash flow / enterprise value",
                    [("Free cash flow (used)", "fcf_used", USD), ("Enterprise value (used)", "ev_used", USD),
                     ("Operating cash flow", "operatingCashFlow", USD), ("Capital expenditure", "capex", USD)],
                    how="Free cash flow = trailing-12-month operating cash flow - capital expenditure. Divided by enterprise value, not market cap.",
                    caveat=EV_NOTE),
    "earnings_yield": _L("Net income / market cap",
                         [("Net income (TTM)", "netIncome", USD), ("Market cap", "marketCap", USD)],
                         how="One definition for every stock: trailing-12-month net income over market cap. Negative earnings give a negative yield."),
    "ev_sales": _L("Enterprise value / revenue",
                   [("Enterprise value (used)", "ev_used", USD), ("Revenue (TTM)", "totalRevenue", USD)],
                   caveat=EV_NOTE),
    "pb_ratio": _L("Market value / common shareholders' equity",
                   [("Market value", "marketCap", USD), ("Common equity", "commonEquity", USD)],
                   how="Market value over common shareholders' equity - stockholders' equity less preferred stock - at the balance-sheet date, both from the same filing. Banks and insurers only. A company-level ratio, so no per-share figure can be on the wrong share class's unit; before 2026-10-20 this read the source's price-to-book, and Berkshire's book value per Class A share against a Class B price published a P/B of 0.0010 instead of 1.52."),
    # ---- quality
    "roic": _L("After-tax operating profit / invested capital",
               [("Operating income (TTM)", "ebit", USD), ("Income tax", "incomeTaxExpense", USD), ("Pre-tax income", "pretaxIncome", USD),
                ("Equity", "totalEquity", USD), ("Debt (balance sheet)", "totalDebt_bs", USD),
                ("Cash (balance sheet)", "cash_bs", USD), ("Revenue (TTM)", "totalRevenue", USD),
                ("Total assets", "totalAssets", USD)],
               how="NOPAT = operating income x (1 - tax rate) - operating income, not Yahoo's 'EBIT', which adds non-operating gains (since 2026-10-09). This is Yahoo's 'Operating Income' line, which leaves out some special charges (impairments, acquired R&D), so it can sit above the GAAP figure in a year with such a charge; the tax rate is tax / pre-tax income capped at 50%, zero for a loss, 21% if unreported. Invested capital = equity + debt - excess cash (cash above 2% of revenue, at most half of cash), floored at 10% of total assets."),
    "gross_profit_assets": _L("Gross profit / total assets",
                              [("Gross profit (TTM)", "grossProfit", USD), ("Total assets", "totalAssets", USD)],
                              how="Novy-Marx's gross profitability. Uses ending, not average, assets."),
    "net_debt_to_ebitda": _L("Net debt / EBITDA",
                             [("Debt (balance sheet)", "totalDebt_bs", USD),
                              ("Cash and short-term investments (balance sheet)", "cash_sti_bs", USD),
                              ("Cash (balance sheet)", "cash_bs", USD),
                              ("EBITDA (used)", "ebitda_nd_used", USD)],
                             how="Net debt = debt - cash and short-term investments (cash alone where the balance sheet has no such line), the same cash enterprise value nets off; a net-cash company is set to exactly 0.0. Needs EBITDA > 0.",
                             caveat="The same EBITDA as EV/EBITDA and the Company Snapshot: trailing operating income + D&A, Yahoo's reported EBITDA only when a component is missing and it is not just EBIT again (one definition since 2026-10-09)."),
    "piotroski_f_score": _L("Count of nine pass/fail financial-health signals",
                            how="Each signal is 1 (pass) or 0 (fail); a signal whose inputs are missing is not testable and is neither. A score needs at least 6 testable signals, so scores based on 6 and on 9 signals are not strictly comparable.",
                            caveat="Signal 1 is 'net income > 0' (the published test uses ROA > 0, which has the same sign). Signals 3, 8 and 9 compare the latest fiscal year with the one before, as Piotroski (2000) defines them, with return on assets and asset turnover on beginning-of-year assets; signals 5-7 compare the latest quarter-end balance sheet with the same quarter a year earlier, and are not testable when no balance sheet a year earlier is available. Until 2026-10-09 signals 3, 8 and 9 compared trailing-twelve-month figures with the fiscal year before last.",
                            kind="components"),
    "accruals": _L("(Net income - operating cash flow) / total assets",
                   [("Net income (TTM)", "netIncome", USD), ("Operating cash flow (TTM)", "operatingCashFlow", USD),
                    ("Total assets", "totalAssets", USD)],
                   how="Sloan's accruals, cash-flow form. Lower is better, so negative accruals rank best."),
    "operating_leverage": _L("% change in EBIT / % change in revenue (annual)",
                             [("EBIT (annual)", "ebit_annual", USD), ("EBIT (prior year)", "ebit_prior", USD),
                              ("Revenue (annual)", "totalRevenue_annual", USD),
                              ("Revenue (prior year)", "totalRevenue_annual_prior", USD)],
                             how="Missing when EBIT changes sign, prior EBIT is zero, or revenue moves less than 1%.",
                             caveat="A one-year ratio of changes, not a measure of cost structure: a negative value means profit and revenue moved in opposite directions, and a small revenue change inflates it. Given no weight since 2026-10-09 for that reason."),
    "earnings_variability": _L("Standard deviation of annual ROE over five years", kind="series",
                               how="Net income / shareholders' equity at the same fiscal year-end, for each of the company's last five fiscal years, from its own 10-K filings with the SEC; sample standard deviation; all five years needed, consecutive and recent, and equity must be positive. Lower is steadier.",
                               caveat="A candidate with no weight yet (2026-10-09). A small equity base - often from buybacks - makes ROE, and so this, large."),
    "beneish_m_score": _L("Beneish (1999) eight-index manipulation score",
                          how="M = -4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI - 0.172 SGAI + 4.679 TATA - 0.327 LVGI, from annual statements. Lower is better. Needs at least 5 of the 8 indices computed from real data; the rest default to neutral values.",
                          caveat="TATA uses the cash-flow form of accruals, not Beneish's original balance-sheet form. Not computed for any Financials stock: Beneish's sample excluded financial firms, whose sales and receivables mean something else (since 2026-10-09 this covers insurance brokers, asset managers, exchanges and payment processors too).",
                          kind="components"),
    "roe": _L("Return on equity (banks and insurers)",
              [("Net income (TTM)", "netIncome", USD),
               ("Equity", "totalEquity", USD),
               ("Equity a year earlier", "totalEquity_prior", USD)],
              how="Net income over the last four quarters, divided by the average of shareholders' equity at the latest balance-sheet date and a year earlier. Average balances are the FDIC's, the FFIEC's and the banks' own convention: the income was earned on the balance sheet the company carried through the year. Both balances must be positive, and the year-ago one is matched by date (330-400 days), never by column position.",
              caveat="Until 2026-10-20 this read the data provider's own return-on-equity figure, which has no published definition and is built on consolidated income and equity including the minority holders' share of partly-owned subsidiaries. Against the companies' own SEC filings it agreed within 2% for 21 of 35 bank-like stocks; the figure above agrees within 0.5% for 37 of 37."),
    "roa": _L("Return on assets (banks and insurers)",
              [("Net income (TTM)", "netIncome", USD),
               ("Total assets", "totalAssets", USD),
               ("Total assets a year earlier", "totalAssets_prior", USD)],
              how="Net income over the last four quarters, divided by the average of total assets at the latest balance-sheet date and a year earlier. The same averaging as ROE, and the FDIC's \"average total (consolidated) assets\".",
              caveat="The numerator is the income belonging to this company's shareholders; the denominator is the whole consolidated balance sheet, which is the FDIC's and JPMorgan's construction. Where a company consolidates entities it only partly owns - Interactive Brokers, KKR and Apollo here - the ratio states what the shareholder earns per dollar of consolidated assets, not how productively the group uses them."),
    "equity_ratio": _L("Equity / total assets (banks and insurers)",
                       [("Equity", "totalEquity", USD), ("Total assets", "totalAssets", USD)]),
    # ---- growth
    "forward_eps_growth": _L("(EPS expected over the next 12 months - EPS over the last 4 quarters) / max(|last 4 quarters|, $1)",
                             [("Next 12 months' EPS (consensus blend)", "feg_f12", PRICE),
                              ("Last 4 quarters' EPS (reported, consensus basis)", "feg_b12", PRICE),
                              ("Months left in the current fiscal year", "feg_m", NUM),
                              ("Current fiscal year, consensus", "_fy1_eps_current", PRICE),
                              ("Next fiscal year, consensus", "_fy2_eps_current", PRICE)],
                             how="MSCI's short-term forward EPS growth: next 12 months = (M x current-year consensus + (12 - M) x next-year consensus) / 12, where M is the months left in the current fiscal year; compared with the sum of the last four reported quarters on the same basis. Clipped to -75% .. +150%. Not computed when the last four quarters sum to a loss: a growth rate from a negative base has no meaning.",
                             caveat="Since 2026-10-09. It used to be Yahoo's forward EPS (the fiscal year after the current one) over GAAP trailing EPS - a 13-24 month span that depended on the fiscal calendar, on two accounting bases; that form is used only where the consensus inputs are missing."),
    "peg_ratio": _L("(Price / trailing EPS) / (forward EPS growth x 100)",
                    [("Price", "currentPrice", PRICE), ("Trailing EPS", "trailingEps", PRICE),
                     ("Forward EPS", "forwardEps", PRICE)],
                    how="Capped at 50; missing unless growth and trailing EPS are positive."),
    "revenue_growth": _L("(Revenue - revenue a year earlier) / revenue a year earlier",
                         [("Revenue, latest quarter", "_rev_q0", USD), ("Quarter ended", "_rev_q0_date", DATE),
                          ("Revenue, same quarter a year earlier", "_rev_q4", USD), ("Quarter ended", "_rev_q4_date", DATE),
                          ("Revenue, latest fiscal year", "totalRevenue_annual", USD),
                          ("Revenue, the fiscal year before", "totalRevenue_annual_prior", USD)],
                         how=REVENUE_GROWTH_HOW),
    "revenue_cagr_3yr": _L("(Revenue / revenue three years earlier) ^ (1/3) - 1",
                           [("Revenue (latest annual)", "totalRevenue_annual", USD),
                            ("Revenue (three years earlier)", "totalRevenue_3yr_ago", USD)],
                           how="Both endpoints are annual statements."),
    "sustainable_growth": _L("Return on equity x retention ratio",
                             [("Net income (TTM)", "netIncome", USD), ("Equity", "totalEquity", USD),
                              ("Equity (year earlier)", "totalEquity_prior", USD),
                              ("Dividends paid", "dividendsPaid", USD), ("Payout ratio", "payoutRatio", PCT)],
                             how="ROE uses average equity; retention = 1 - dividends / net income. Clipped to 0..100%. Needs positive net income and positive equity now and a year earlier (no fallback to an ending balance, since 2026-11-19).",
                             caveat="This ROE is computed on the same basis as the ROE shown for banks and insurers - net income over average equity (one construction since 2026-10-20; it used to differ, because the bank metric read the data source's own ratio)."),
    # ---- momentum
    "return_12_1": _L("(Price 1 month ago - price 12 months ago) / price 12 months ago",
                      [("Price ~12 months ago", "price_12m_ago", PRICE), ("Price ~1 month ago", "price_1m_ago", PRICE)],
                      how="Dividend- and split-adjusted closing prices; 'a month' is 30 calendar days.",
                      caveat="Skips the most recent month on purpose (Jegadeesh & Titman)."),
    "return_6m": _L("(Price 1 month ago - price ~6 months ago) / price ~6 months ago",
                    [("Price ~6 months ago", "price_6m_ago", PRICE), ("Price ~1 month ago", "price_1m_ago", PRICE)],
                    caveat="The return from about six months ago to about one month ago - it skips the latest month, like 12-1 (labelled '6-1M' since 2026-10-09; it was '6M')."),
    "residual_momentum": _L("Sum of the monthly residuals from 12 months ago to 1 month ago / their standard deviation",
                            [("Sum of the 11 monthly residuals", "rm_sum", PCT),
                             ("Their standard deviation", "rm_sd", PCT),
                             ("Beta over the 36 months", "rm_beta", RATIO)],
                            how="36 monthly returns, each month ending on the run's own date, are regressed on the S&P 500 total-return index's (^SP500TR, dividends reinvested) for the same months. A residual is what the stock returned beyond what that fit predicts from the market's move. The residuals of the 11 months from 12 months ago to 1 month ago are summed and divided by their own standard deviation; the latest month is skipped, as in 12-1 and 6-1, and the fit's intercept is left out of the signal. Needs three years of prices: a stock listed more recently has no value, and the other momentum metrics share its weight.",
                            caveat="Blitz, Huij & Martens (2011) fit three Fama-French factors; this uses the market alone (a stated simplification) and leaves out the risk-free rate, which cannot change the residuals when it is held constant. Replaced Jensen's alpha on 2026-11-24 - that metric ranked stocks almost exactly like the plain 12-month return.",
                            kind="series"),
    # ---- risk
    "volatility": _L("Annualised standard deviation of daily log returns",
                     [("Daily standard deviation", "vol_sd", PCT)],
                     how="About 13 months of daily adjusted closes, sample standard deviation x sqrt(252). Needs at least 200 daily returns.",
                     caveat="About 13 months of trading days, not exactly one year.", kind="series"),
    "beta": _L("Slope of the stock's daily log returns on the S&P 500's",
               [("Covariance with the S&P 500 (annualised)", "beta_cov", NUM),
                ("Variance of the S&P 500 (annualised)", "beta_var", NUM)],
               how="cov(stock, market) / var(market) over the past 12 months of common trading days, against the S&P 500 with dividends reinvested; needs at least 200 and 80% overlap. Raw, not shrunk toward 1. Lower is scored as better.",
               kind="series"),
    "sharpe_ratio": _L("(12-month return - risk-free) / volatility",
                       [("12-month return", "sr_ret", PCT), ("Risk-free rate", "sr_rf", PCT),
                        ("Volatility", "sr_vol", PCT)],
                       kind="series",
                       how="Weight 0 in the composite since 2026-09-02; shown for reference. The 12-month return is the full year, no month skipped, from adjusted closes. The risk-free rate is the 13-week Treasury bill yield (^IRX) read during the run, or 4.5% if that read fails. Volatility is the Volatility row's figure."),
    "sortino_ratio": _L("(12-month return - risk-free) / downside deviation",
                        [("12-month return", "sr_ret", PCT), ("Risk-free rate", "sr_rf", PCT),
                         ("Downside deviation", "so_dd", PCT)],
                        kind="series",
                        how="Weight 0 in the composite; shown for reference. Downside deviation: the daily returns below the daily risk-free rate, each less that rate, their standard deviation x sqrt(252). Needs at least 200 daily returns, 20 of them below the rate.",
                        caveat="The denominator is the standard deviation of the shortfalls about their own mean, not the root-mean-square shortfall."),
    "max_drawdown_1y": _L("(Lowest close after the peak - the peak) / the peak",
                          # Each date is labelled with the close it belongs to: the inputs
                          # grid reflows, so a bare "On" can end up a row away from its
                          # price (seen at 1440px on 2026-10-08).
                          [("Peak close", "mdd_peak", PRICE),
                           ("Peak date", "mdd_peak_date", DATE),
                           ("Trough close", "mdd_trough", PRICE),
                           ("Trough date", "mdd_trough_date", DATE)],
                          kind="series",
                          how="The two closes are the ends of the largest fall in about 13 months of daily adjusted closes; needs at least 200 daily returns. A negative fraction, so a smaller fall scores higher.",
                          caveat="About 13 months of daily closes (labelled 13M since 2026-10-09; it was 1Y). Until 2026-10-08 the fall was measured on cumprod(1 + log return) rather than on the price path, which overstated it for all 499 stocks that carry the metric - median 1.3pp, up to 13.5pp (METHODOLOGY_CHANGELOG.md 2026-10-08)."),
    # ---- revisions
    "fy1_revision_3m": _L("(Current-year EPS estimate now - 90 days ago) / price",
                          [("Estimate now", "_fy1_eps_current", PRICE), ("Estimate 90 days ago", "_fy1_eps_90d_ago", PRICE),
                           ("Price", "currentPrice", PRICE)],
                          how="Scaled by price, not by the estimate, so a near-zero estimate cannot blow it up."),
    "analyst_surprise": _L("Median of (actual EPS - estimate) / max(|estimate|, $0.10) over the last 4 quarters", kind="series",
                           how="Quarters with a missing figure or an estimate near zero are skipped; at least 2 valid quarters are needed."),
    "price_target_upside": _L("(Mean analyst target - price) / price",
                              [("Mean target", "targetMeanPrice", PRICE), ("Price", "currentPrice", PRICE),
                               ("Last close", "price_latest", PRICE),
                               ("Analysts", "numberOfAnalystOpinions", NUM)],
                              how="Clipped to -50% .. +100%; needs at least 3 analysts."),
    "earnings_acceleration": _L("Latest quarter's surprise - previous quarter's surprise", kind="series",
                                how="Both of the two latest quarters must have a surprise; quarters are put in date order first, and a history whose newest quarter ended more than 200 days ago is not scored.",
                                caveat="A change in the surprise ratio between the two most recent quarters, not an acceleration of earnings growth."),
    "consecutive_beat_streak": _L("Recency-weighted share of quarters that beat estimates, 0-10", kind="series",
                                  how="Each quarter's weight is its position counted back from the newest (4, 3, 2, 1); the score is the beating quarters' weight over the weight of the quarters with data, times 10. Needs two quarters with data; not scored when the newest quarter ended more than 200 days ago.",
                                  caveat="Not a streak length: beats in the oldest and newest of four quarters score (1 + 4) / 10 x 10 = 5. With four quarters it equals the plain sum 1 + 2 + 3 + 4 of beating positions."),
    "short_interest_ratio": _L("Days to cover (Yahoo 'short ratio')",
                               [("Short ratio", "shortRatio", RATIO)],
                               how="Shares sold short / average daily volume, passed through unchanged. Lower is scored as better."),
    # ---- size / investment
    "size_log_mcap": _L("- ln(market cap)",
                        [("Market cap", "marketCap", USD)],
                        how="Sign-flipped so that a smaller company scores higher. The raw value is a negative number."),
    "asset_growth": _L("(Total assets - assets a year earlier) / assets a year earlier",
                       [("Total assets", "totalAssets", USD), ("Total assets (year earlier)", "totalAssets_prior", USD)],
                       how="Lower is scored as better (Fama-French conservative investment)."),
}

# --------------------------------------------------------------------------- equations
# The line printed under every metric in the workings, filled with that stock's own figures:
# "$4.53B free cash flow ÷ $31.2B enterprise value = 14.5%". Owner, 2026-10-07: "we don't
# see any numbers anywhere ... the numbers going into the scoring."
#
# Each entry is (exact, [templates]). A template is text with {input_key|label} slots; the
# page uses the FIRST template whose slots all have a value for the stock (that is how the
# scorer's own fallbacks run - e.g. Yahoo's price-to-book before price / book per share).
#
# exact=True means the template IS the arithmetic: with ÷ × − ^ ln read as operators,
# ``evaluate_template`` turns it into a number, and tests/test_metric_lineage.py checks that
# number against the published value for every stock. So if the scoring formula changes in
# factor_engine and this line is not updated, the suite fails - the page cannot drift from
# the engine. exact=False is for a formula with steps a one-line equation cannot carry
# (tax rates, floors, clamps); its line lists the real inputs and points at the full detail.
EQUATIONS = {
    "ev_ebitda": (True, ["{ev_used|enterprise value} ÷ {ebitda_used|EBITDA}"]),
    "fcf_yield": (True, ["{fcf_used|free cash flow} ÷ {ev_used|enterprise value}"]),
    "earnings_yield": (True, ["{netIncome|net income} ÷ {marketCap|market cap}"]),
    "ev_sales": (True, ["{ev_used|enterprise value} ÷ {totalRevenue|revenue}"]),
    "pb_ratio": (True, ["{marketCap|market value} ÷ {commonEquity|common equity}"]),
    "roic": (False, ["{ebit|operating income} after tax ÷ ({totalEquity|equity} + {totalDebt_bs|debt} − excess cash)",
                     "{ebit|operating income} after tax ÷ invested capital"]),
    "gross_profit_assets": (True, ["{grossProfit|gross profit} ÷ {totalAssets|total assets}"]),
    "accruals": (True, ["({netIncome|net income} − {operatingCashFlow|operating cash flow}) ÷ {totalAssets|total assets}"]),
    "net_debt_to_ebitda": (False, ["({totalDebt_bs|debt} − {cash_sti_bs|cash and short-term investments}) ÷ {ebitda_nd_used|EBITDA}, and 0 for net cash",
                                   "({totalDebt_bs|debt} − {cash_bs|cash}) ÷ {ebitda_nd_used|EBITDA}, and 0 for net cash",
                                   "net debt ÷ {ebitda_nd_used|EBITDA}, and 0 for net cash"]),
    "operating_leverage": (False, ["EBIT change ({ebit_prior|prior} → {ebit_annual|latest}) ÷ revenue change ({totalRevenue_annual_prior|prior} → {totalRevenue_annual|latest})"]),
    "forward_eps_growth": (False, ["({feg_f12|next 12 months' EPS} − {feg_b12|last 4 quarters' EPS}) ÷ last 4 quarters (at least $1), clipped",
                                   "({forwardEps|forward EPS} − {trailingEps|trailing EPS}) ÷ trailing EPS (at least $1), clipped"]),
    "peg_ratio": (False, ["({currentPrice|price} ÷ {trailingEps|trailing EPS}) ÷ (EPS growth × 100), capped at 50"]),
    "revenue_growth": (True, ["({_rev_q0|latest quarter} − {_rev_q4|same quarter a year earlier}) ÷ {_rev_q4|same quarter a year earlier}",
                              "({totalRevenue_annual|latest fiscal year} − {totalRevenue_annual_prior|the year before}) ÷ {totalRevenue_annual_prior|the year before}"]),
    "revenue_cagr_3yr": (True, ["({totalRevenue_annual|revenue} ÷ {totalRevenue_3yr_ago|revenue 3 years earlier}) ^ (1/3) − 1",
                                "({totalRevenue|revenue} ÷ {totalRevenue_3yr_ago|revenue 3 years earlier}) ^ (1/3) − 1"]),
    "sustainable_growth": (False, ["ROE ({netIncome|net income} ÷ average equity) × share of earnings kept"]),
    "price_target_upside": (True, ["({targetMeanPrice|mean target} − {currentPrice|price}) ÷ {currentPrice|price}",
                                   "({targetMeanPrice|mean target} − {price_latest|price}) ÷ {price_latest|price}"]),
    "short_interest_ratio": (True, ["{shortRatio|days of trading to cover the short position}"]),
    "size_log_mcap": (True, ["−ln({marketCap|market cap})"]),
    "asset_growth": (True, ["({totalAssets|total assets} − {totalAssets_prior|a year earlier}) ÷ {totalAssets_prior|a year earlier}"]),
    "equity_ratio": (True, ["{totalEquity|equity} ÷ {totalAssets|total assets}"]),
    "roe": (True, ["{netIncome|net income} ÷ (({totalEquity|equity} + {totalEquity_prior|equity a year earlier}) ÷ 2)"]),
    "roa": (True, ["{netIncome|net income} ÷ (({totalAssets|total assets} + {totalAssets_prior|total assets a year earlier}) ÷ 2)"]),
    "return_12_1": (True, ["({price_1m_ago|price 1 month ago} − {price_12m_ago|12 months ago}) ÷ {price_12m_ago|12 months ago}"]),
    "return_6m": (True, ["({price_1m_ago|price 1 month ago} − {price_6m_ago|6 months ago}) ÷ {price_6m_ago|6 months ago}"]),
    "fy1_revision_3m": (True, ["({_fy1_eps_current|EPS estimate now} − {_fy1_eps_90d_ago|90 days ago}) ÷ {currentPrice|price}",
                               "({_fy1_eps_current|EPS estimate now} − {_fy1_eps_90d_ago|90 days ago}) ÷ {price_latest|price}"]),
    "max_drawdown_1y": (True, ["({mdd_trough|at the trough} − {mdd_peak|at the prior peak}) ÷ {mdd_peak|at the prior peak}"]),
    "beta": (True, ["{beta_cov|covariance with the S&P 500} ÷ {beta_var|variance of the S&P 500}"]),
    "volatility": (True, ["{vol_sd|daily standard deviation} × 252 ^ 0.5"]),
    "residual_momentum": (True, ["{rm_sum|sum of the 11 monthly residuals} ÷ {rm_sd|their standard deviation}"]),
    "sharpe_ratio": (True, ["({sr_ret|12-month return} − {sr_rf|risk-free rate}) ÷ {sr_vol|volatility}"]),
    "sortino_ratio": (True, ["({sr_ret|12-month return} − {sr_rf|risk-free rate}) ÷ {so_dd|downside deviation}"]),
}

# Metrics with no per-stock equation: one plain line saying what the number is made of.
SOURCES = {
    "piotroski_f_score": "Pass/fail financial-health signals that passed",
    "beneish_m_score": "−4.84 plus eight weighted indices from the annual statements",
    "sharpe_ratio": "12-month return above the risk-free rate, per unit of volatility",
    "sortino_ratio": "12-month return above the risk-free rate, per unit of downside swing",
    "analyst_surprise": "Median beat or miss against the EPS estimate, last 4 quarters",
    "earnings_variability": "How much return on equity has swung over five years of SEC filings",
    "earnings_acceleration": "Latest quarter's surprise minus the one before it",
    "consecutive_beat_streak": "Quarters that beat the estimate, recent ones counting more",
}

def template_slots(template: str) -> list[tuple[str, str]]:
    """The (input_key, label) pairs in a template, in order."""
    import re
    return [(k, lab) for k, lab in re.findall(r"\{([A-Za-z0-9_]+)\|([^}]*)\}", template)]


def choose_template(metric: str, inp: dict):
    """The template the page shows for this stock: the first whose slots all have values."""
    entry = EQUATIONS.get(metric)
    if not entry:
        return None
    for t in entry[1]:
        if all(_ok(inp.get(k)) for k, _ in template_slots(t)):
            return t
    return None


def evaluate_template(template: str, inp: dict):
    """Read an exact template as arithmetic and return its value (or None)."""
    import re
    # Fixed-point, never repr(): a small input such as an annualised covariance of 5e-05 would
    # otherwise bring an 'e' into the expression and read as a word left over (2026-10-09).
    expr = re.sub(r"\{([A-Za-z0-9_]+)\|[^}]*\}", lambda m: f"({float(inp[m.group(1)]):.20f})", template)
    expr = (expr.replace("÷", "/").replace("×", "*").replace("−", "-")
            .replace("^", "**").replace("ln(", "_ln("))
    if re.search(r"[A-Za-z]", expr.replace("_ln", "")):
        raise ValueError(f"template has words left after substitution: {template!r}")
    try:
        v = eval(expr, {"__builtins__": {}}, {"_ln": math.log})  # noqa: S307 - our own templates
    except (ZeroDivisionError, ValueError, OverflowError):
        return None
    return v.real if isinstance(v, complex) else v


def clip_value(metric: str, v):
    """The scorer's clamp for this metric applied to the row's arithmetic (CLIPS above)."""
    bounds = CLIPS.get(metric)
    if bounds is None or v is None:
        return v
    return min(max(v, bounds[0]), bounds[1])


def equation_value(metric: str, inp: dict):
    """What the exact equation printed on the row resolves to for this stock.

    The template's arithmetic put through the scorer's clamp - which is what makes the
    printed "=" true for a stock on a bound. One function, read by the build (to decide
    whether the row must show the cap) and by the test that holds the row to the scored
    value, so the two can never disagree. ``None`` when no template fits this stock, or
    when the metric's line is prose rather than arithmetic.
    """
    entry = EQUATIONS.get(metric)
    if not entry or not entry[0]:
        return None
    tpl = choose_template(metric, inp)
    if tpl is None:
        return None
    return clip_value(metric, evaluate_template(tpl, inp))


# --------------------------------------------------------------------------- not used
# Why a metric listed under a category carries no weight in the score a reader is looking
# at (owner, 2026-10-07: "it should say a little bit about why something was not used in the
# score"). The page picks the reason by rule from the published weight tables:
#   - weighted in the bank table but not in this one      -> BANK_ONLY
#   - this IS the bank table and the metric is weighted in the generic one -> NOT_FOR_BANKS
#   - a specific, documented reason below                  -> NOT_USED_BECAUSE[metric]
#   - otherwise                                           -> CANDIDATE
# Every specific reason cites a decision that is written down (config.yaml comments and
# METHODOLOGY_CHANGELOG.md); none is new methodology.
BANK_ONLY = ("Used only for banks and insurers, where it replaces measures built on enterprise "
             "value, cash flow or operating profit, which do not mean the same thing for a lender.")
NOT_FOR_BANKS = ("Not used for banks and insurers: a lender's debt is its raw material, so measures "
                 "built on enterprise value, free cash flow, operating profit or leverage do not "
                 "describe it the way they describe other companies.")
CANDIDATE = ("Tracked, but given no weight: a candidate the screener records so its record can be "
             "measured before it is ever allowed to move a score.")
NOT_USED_BECAUSE = {
    "peg_ratio": ("Removed from the score: P/E divided by growth counts valuation a second time "
                  "(earnings yield is already 1 / P/E) and breaks when growth is negative."),
    "sharpe_ratio": ("Removed from the score 2026-09-02: it is 12-month return divided by risk, so it "
                     "mostly repeated the momentum signal (correlation +0.94 with 12-1 return)."),
    "sortino_ratio": ("Removed from the score 2026-09-02, with Sharpe: return divided by downside "
                      "risk, so it mostly repeated the momentum signal."),
    "operating_leverage": ("Removed from the score 2026-10-09: one year's change in operating profit "
                           "over one year's change in revenue ranked companies whose margins were "
                           "shrinking as the best, and research finds higher operating leverage is "
                           "paid for with higher returns, not a sign of weakness. Still recorded."),
    "earnings_acceleration": ("Removed from the score 2026-10-09: the latest earnings surprise minus the "
                              "one before it marks a stock down for having beaten last quarter, though "
                              "surprises tend to repeat; its extremes were mostly one-off accounting "
                              "items. Still recorded and shown."),
}


def published_not_used() -> dict:
    return {"bank_only": BANK_ONLY, "not_for_banks": NOT_FOR_BANKS, "candidate": CANDIDATE,
            "because": dict(NOT_USED_BECAUSE)}


# Figures the engine computed rather than fetched, published from the scored frame's
# `_`-prefixed columns. These are the engine's own numbers, taken from the one place it
# computed them - the page must never re-derive them (CLAUDE.md priority 0.8).
ENGINE_KEYS = ("ev_used", "ebitda_used", "fcf_used", "ebitda_nd_used",
               "mdd_peak", "mdd_trough", "mdd_peak_date", "mdd_trough_date",
               "beta_cov", "beta_var", "rm_sum", "rm_sd", "rm_beta", "rm_from", "vol_sd",
               "feg_f12", "feg_b12", "feg_m",
               "sr_ret", "sr_rf", "sr_vol", "so_dd")

# Fetch fields the page needs per stock, in a stable order. Derived from the table so a
# new input cannot be named without being published.
INPUT_KEYS = tuple(dict.fromkeys(
    k for entry in LINEAGE.values() for _, k, _ in entry["inputs"]
    if k not in ENGINE_KEYS))

# Metrics whose value is a provider ratio, an analyst figure or a long price series: no
# per-stock equation is shown for these, and the page says so.
NOT_RECOMPUTED = tuple(m for m, e in LINEAGE.items() if m not in RECOMPUTE)


def published_lineage() -> dict:
    """What goes to the browser: no functions, and which metrics carry an equation."""
    out = {}
    for m, e in LINEAGE.items():
        out[m] = {"f": e["formula"], "in": e["inputs"], "k": e["kind"]}
        if e["how"]:
            out[m]["how"] = e["how"]
        if e["caveat"]:
            out[m]["cav"] = e["caveat"]
        if m in RECOMPUTE:
            out[m]["eq"] = 1
        if m in EQUATIONS:
            out[m]["x"] = EQUATIONS[m][1]
            out[m]["xe"] = 1 if EQUATIONS[m][0] else 0
        if m in CLIPS:
            out[m]["clip"] = [CLIPS[m][0], CLIPS[m][1]]
        if m in SOURCES:
            out[m]["src"] = SOURCES[m]
    return out
