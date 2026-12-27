"""The inputs the run scored with, checked against the companies' own SEC filings.

WHY THIS EXISTS - 2026-10-14, ``research/2026-10-14-yahoo-vs-sec.md``. Every fundamental the
screener scores comes from Yahoo through ``yfinance``. That week Yahoo silently stopped serving one
field (``dividendRate``), and the availability check added the same day catches a field that
*vanishes*. It cannot catch one that changes scale or meaning while still being served. The SEC's
own XBRL figures can: rebuilt for the same quarter, total assets agreed with Yahoo to within 0.5%
for 99.8% of companies on 2026-10-14, so a field that suddenly disagrees for dozens of companies is
a source event, the morning it appears.

**Read-only and offline.** It reads the weekly ``companyfacts`` cache the run already maintains
(``sec_fundamentals.FACTS_PATH``) and the payload's ``inp`` / ``asof``. No network, no write, and
nothing here can reach a score.

How a figure is rebuilt for the quarter ending E:

* a trailing-twelve-month **flow** is the fiscal year if E ends one, otherwise
  year-to-date(E) + prior fiscal year - year-to-date(E a year earlier);
* a **balance** is the instant value at E;
* each period's value is the one **first filed** - later filings' comparative columns are where
  mis-tagged contexts appear (FIX's Q1 2026 10-Q tags a quarter's revenue as fiscal 2025's);
* **revenue** is compared with the company's filed revenue line **nearest** the run's figure
  (2026-10-15). Companies file several "revenue" lines - gross and net, contract revenue and total -
  and which one Yahoo reports varies: Williams' is the filing's ``Revenues`` to the dollar, Republic
  Services' and Hasbro's the contract-revenue line, the ``Revenues`` tag being their gross figure.
  The "largest line" rule used until then made all three look like disagreements. A corrupted
  figure (DuPont's -$1.871bn derived quarter) still matches no line the company filed, so the check
  keeps its point: is the run's number one the company actually reported? Camden's component tag
  ($12.6M of non-rental income) is never nearest a $1.57bn figure.
"""
from __future__ import annotations

from datetime import timedelta

REVENUE = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
           "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
           "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense",
           "RegulatedAndUnregulatedOperatingRevenue")   # the reader's family (2026-12-27)
# (name, payload `inp` key, SEC concepts in priority order, "flow" or "instant", `asof` statement)
FIELDS = [
    ("revenue", "totalRevenue", REVENUE, "flow", "is"),
    ("net_income", "netIncome", ("NetIncomeLoss", "ProfitLoss"), "flow", "is"),
    ("gross_profit", "grossProfit", ("GrossProfit",), "flow", "is"),
    ("operating_cash_flow", "operatingCashFlow", ("NetCashProvidedByUsedInOperatingActivities",), "flow", "cf"),
    ("capex", "capex", ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"), "flow", "cf"),
    ("total_assets", "totalAssets", ("Assets",), "instant", "bs"),
    ("equity", "totalEquity", ("StockholdersEquity",
                               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"), "instant", "bs"),
]
FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A")
FAR = 0.10        # a disagreement "over 10%" - of the larger of the two figures


def first_filed(rows):
    """The value as first filed, or None."""
    if rows.empty:
        return None
    return float(rows.sort_values("filed").iloc[0]["val"])


def _near(series, when, days: int):
    return (series - when).abs() <= timedelta(days=days)


def flow_ttm(f, end):
    """Trailing twelve months ending ``end`` from one concept's facts: (value or None, how)."""
    dur = (f["end"] - f["start"]).dt.days
    at = f[_near(f["end"], end, 3) & f["start"].notna()]
    d_at = (at["end"] - at["start"]).dt.days
    fy = at[(d_at >= 350) & (d_at <= 380)]
    if not fy.empty:
        return first_filed(fy), "fiscal year"
    ytd = at[(d_at >= 80) & (d_at < 350)]
    if ytd.empty:
        return None, "no period ending at that quarter"
    span = (ytd["end"] - ytd["start"]).dt.days
    ytd = ytd[span == span.max()]
    start = ytd["start"].iloc[0]
    prior_fy = f[_near(f["end"], start - timedelta(days=1), 7) & (dur >= 350) & (dur <= 380)]
    prior_ytd = f[_near(f["end"], end - timedelta(days=365), 7) & _near(f["start"], start - timedelta(days=365), 7)]
    if prior_fy.empty or prior_ytd.empty:
        return None, "prior-year columns missing"
    return first_filed(ytd) + first_filed(prior_fy) - first_filed(prior_ytd), "ytd + prior fy - prior ytd"


def instant(f, end):
    at = f[_near(f["end"], end, 3) & f["start"].isna()]
    return (first_filed(at), "instant") if not at.empty else (None, "no balance at that date")


def sec_value(facts, concepts, kind: str, end, largest: bool = False, near: float | None = None):
    """(value, concept, how) for one company's facts, or (None, None, why).

    The first concept in order with a value; with ``largest``, the largest; with ``near``, the one
    closest to that figure (revenue - see the module docstring)."""
    rebuild = flow_ttm if kind == "flow" else instant
    got = []
    for c in concepts:
        f = facts[facts["concept"] == c]
        if f.empty:
            continue
        v, how = rebuild(f, end)
        if v is not None:
            if not largest and near is None:
                return v, c, how
            got.append((v, c, how))
    if got:
        if near is not None:
            return min(got, key=lambda g: abs(g[0] - near))
        return max(got, key=lambda g: abs(g[0]))
    return None, None, "no concept with a value at that date"


def compare(payload: dict, facts, fields=FIELDS):
    """One row per (stock, field): the run's figure, the filing's, and how far apart."""
    import pandas as pd
    facts = facts[facts["form"].isin(FORMS)]
    by_ticker = dict(tuple(facts.groupby("ticker")))
    rows = []
    for t, det in (payload.get("stock_detail") or {}).items():
        inp, asof = det.get("inp") or {}, det.get("asof") or {}
        f_t = by_ticker.get(t)
        for name, key, concepts, kind, stmt in fields:
            y, when = inp.get(key), asof.get(stmt)
            rec = {"ticker": t, "field": name, "yahoo": y, "asof": when, "sector": det.get("sector")}
            if y is None or when is None:
                rec["status"] = "no yahoo value"
            elif f_t is None:
                rec["status"] = "not in SEC cache"
            else:
                v, concept, how = sec_value(f_t, concepts, kind, pd.Timestamp(when),
                                            near=float(y) if name == "revenue" else None)
                rec.update(sec=v, concept=concept, how=how)
                if v is None:
                    rec["status"] = "no SEC value: " + how
                else:
                    if name == "capex":
                        y = abs(y)                  # Yahoo signs capex negative; the SEC tag is a payment
                        rec["yahoo"] = y
                    rec["rel_diff"] = (y - v) / max(abs(v), abs(y), 1.0)
                    rec["status"] = "compared"
            rows.append(rec)
    return pd.DataFrame(rows)


NEWER_FILING_DAYS = 45      # a period end this much later than the run's is a newer quarter, not a date wobble


def newer_filings(payload: dict, facts, today=None) -> dict:
    """``{ticker: {"end", "filed", "form"}}`` for every stock whose income statement in the run ends
    a quarter or more before the newest period the company had filed with the SEC by the run date.

    2026-10-15: 32 of 501 stocks were scored a quarter behind a filed 10-Q, 16 of them by more than
    70 days (Amazon, Bank of America, Boeing - the source lists the newer quarter as a column with 4
    or 5 rows and nothing in it). The engine is right not to read an empty column; the reader should
    still know the figures are the quarter before, and why. Display and reporting only.
    research/measurements/2026-10-15-statement-lag.py"""
    import pandas as pd
    run = pd.Timestamp(today) if today is not None else pd.Timestamp(
        str((payload.get("kpis") or {}).get("run_timestamp") or pd.Timestamp.today())[:10])
    f = facts[facts["form"].isin(("10-K", "10-Q")) & facts["start"].notna() & (facts["filed"] <= run)]
    newest = {t: g.loc[g["end"].idxmax()] for t, g in f.groupby("ticker")}
    out = {}
    for t, det in (payload.get("stock_detail") or {}).items():
        used = (det.get("asof") or {}).get("is")
        r = newest.get(t)
        if not used or r is None:
            continue
        if (r["end"] - pd.Timestamp(used)).days > NEWER_FILING_DAYS:
            out[t] = {"end": str(r["end"].date()), "filed": str(pd.Timestamp(r["filed"]).date()),
                      "form": str(r["form"])}
    return out


# `research/2026-11-30-a-hole-in-the-quarterly-series.md` section 10: the score keeps the fiscal
# year, and the page says what the company's own filings give for the later twelve months. The
# concept must be the line the run used: it has to give the run's figure, within the page's own
# 2%, for the period the run read - otherwise the two would differ by definition as well as date.
FILED_TWELVE_TOL = 0.02
FILED_TWELVE = (("ni", "netIncome", "is", "income statement"),
                ("ocf", "operatingCashFlow", "cf", "cash-flow statement"))


def filed_twelve_months(payload: dict, facts, today=None) -> dict:
    """``{ticker: {"end", "ni": [used, filed], "ocf": [used, filed]}}`` for every stock scored on
    its last fiscal year because the source's quarters could not be summed, where the company's
    filings give the twelve months to the newest period filed by the run date. A line is left out
    where the statement was not replaced, the filings have no twelve months, or no filed concept
    matches the figure used for the period used. Display only; no filing enters a score."""
    import pandas as pd
    run = pd.Timestamp(today) if today is not None else pd.Timestamp(
        str((payload.get("kpis") or {}).get("run_timestamp") or pd.Timestamp.today())[:10])
    concepts = dict((key, c) for _, key, c, _, _ in FIELDS)
    f = facts[facts["form"].isin(FORMS) & (facts["filed"] <= run)]
    newer = newer_filings(payload, facts, today=run)
    by_ticker = dict(tuple(f[f["ticker"].isin(list(newer))].groupby("ticker")))
    out = {}
    for t, nf in newer.items():
        det = payload["stock_detail"][t]
        flags, inp, asof = det.get("flags") or {}, det.get("inp") or {}, det.get("asof") or {}
        replaced, f_t, end = flags.get("annual_instead"), by_ticker.get(t), pd.Timestamp(nf["end"])
        if not replaced or flags.get("q_rejected") or f_t is None:
            continue
        rec = {}
        for short, key, stmt, name in FILED_TWELVE:
            used, when = inp.get(key), asof.get(stmt)
            if name not in replaced or not used or not when or pd.Timestamp(when) >= end:
                continue
            for c in concepts[key]:
                g = f_t[f_t["concept"] == c]
                if g.empty:
                    continue
                same, _ = flow_ttm(g, pd.Timestamp(when))
                if same is None or abs(same - used) > FILED_TWELVE_TOL * abs(used):
                    continue
                later, _ = flow_ttm(g, end)
                if later is not None:
                    rec[short] = [float(used), float(later)]
                    break
        if rec:
            out[t] = {"end": nf["end"], **rec}
    return out


# Two periodic filings of a large accelerated filer are never further apart than a third-quarter
# 10-Q filed in mid-October and a 10-K due 60 days after the year end - about 142 days. 165 is
# that plus the same two weeks `data_quality.stale_data_threshold_days` allows, so a company past
# it has filed something the cache does not hold.
NO_RECENT_FILING_DAYS = 165


def no_recent_filing(payload: dict, facts, today=None) -> dict:
    """``{ticker: date of the newest 10-K/10-Q fact in the cache}`` for every scored stock whose
    newest one was filed more than ``NO_RECENT_FILING_DAYS`` before the run - or ``None`` where
    the cache holds no periodic filing for it at all.

    **Every comparison in this module is blind for these stocks' recent quarters**, and nothing
    said so. 2026-11-18: the cache was "0 days old" and 20 of 499 scored companies had nothing
    filed in it since May or earlier - nineteen utilities and REITs that file one combined report
    with their subsidiaries or operating partnership, and Citigroup, whose newest was its 10-K of
    2026-02-20. The gap is in the SEC's ``companyfacts`` itself, not in what the refresh keeps of
    it: asked directly that morning, Regency Centers' record carried no fact of any kind filed
    after 2026-05-04, and Citigroup's nothing from a 10-Q in 2026. So a fresh cache file says
    nothing about whether a company's filings are in it. Reporting only; never a refusal.
    research/2026-11-18-synthesis-what-the-screener-knows-about-its-inputs.md section 5.

    **Why, found the same afternoon:** the SEC now holds a jointly filed report's facts under one
    of the *other* registrants on it. ``sec_fundamentals.refresh_companyfacts`` follows them
    there, which took this count from 20 to 1 (Citigroup, which files alone and whose 2026 10-Qs
    are in no record). This count is what is left after that - keep it, it is how the next such
    change will show. research/2026-11-18-combined-filings-under-a-co-registrant.md"""
    import pandas as pd
    run = pd.Timestamp(today) if today is not None else pd.Timestamp(
        str((payload.get("kpis") or {}).get("run_timestamp") or pd.Timestamp.today())[:10])
    f = facts[facts["form"].isin(FORMS) & (facts["filed"] <= run)]
    newest = f.groupby("ticker")["filed"].max()
    out = {}
    for t in (payload.get("stock_detail") or {}):
        last = newest.get(t)
        if last is None or pd.isna(last):
            out[t] = None
        elif (run - pd.Timestamp(last)).days > NO_RECENT_FILING_DAYS:
            out[t] = str(pd.Timestamp(last).date())
    return out


def summary(df) -> dict:
    """Per field: how many were compared, how many agree within 0.5%, how many differ by over 10%."""
    import pandas as pd
    out = {}
    if df.empty:
        return out
    for name in df["field"].unique():
        c = df[(df["field"] == name) & (df["status"] == "compared")]
        # a field with nothing compared has no rel_diff column at all, not an empty one
        a = c["rel_diff"].abs() if "rel_diff" in c else pd.Series(dtype=float)
        out[name] = {"compared": int(len(c)), "within_half_pct": int((a <= 0.005).sum()), "over_10pct": int((a > FAR).sum())}
    return out


# --------------------------------------------------------------- what the capex figure contains
# 2026-10-15, research/2026-10-14-capex-definition.md section 5. Yahoo's `Capital Expenditure`
# row is a sum, and for a company with a captive finance arm most of it can be the vehicles or
# equipment that arm buys to lease to customers - 61% of GM's. The companies themselves report
# free cash flow for the industrial business only, from that segment's own operating cash flow,
# which this screener's consolidated ratio does not separate. Refusing to publish the figure, or
# restating it, were both weighed and refused (section 5); saying what it contains is what is
# left, and every number in the note below is the company's own filed figure.
#
# Display-only, like everything else in this module: a test fails if a scoring module imports it.
LEASE_PURCHASE = ("PaymentsToAcquireLeasesHeldForInvestment", "PaymentsToAcquireEquipmentOnLease",
                  "PaymentsToAcquireLoansAndLeasesHeldForInvestment")
LEASE_PROCEEDS = ("ProceedsFromLeasesHeldForInvestment", "ProceedsFromSaleOfEquipmentOnLease")
PPE_PURCHASE = ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets")
# A share of capex below this is not worth a sentence on the row. 10% is a tenth of the metric's
# input, pre-registered rather than fitted: on the 2026-10-15 cache it selects GM (61%), DE (69%),
# CAT (37%) and PCAR (53%) - the four the proposal named - and nothing else.
LEASE_SHARE_MIN = 0.10
# The note tells the reader the lease purchases are *part of* the capex above, so that has to be
# true of this company and not merely of the four that were checked by hand. It is asserted:
# filed PP&E + filed lease purchases must come within 5% of the capex the run used. Ford is why -
# it files $55.7B of loan and lease purchases, 5.8x its capex, because Yahoo's Ford capex already
# excludes Ford Credit (section 4 of the note). Without this check the row would tell a reader
# that 577% of Ford's capex was vehicles for lease.
LEASE_RECONCILE_TOL = 0.05


def lease_book(payload: dict, facts):
    """``{ticker: {...}}`` for every stock whose own filings report purchases of assets to lease
    out worth ``LEASE_SHARE_MIN`` or more of the capex the run used **and** account for the
    difference between that capex and the company's filed property, plant and equipment.

    Each value holds the run's ``capex``, the filed ``ppe`` and ``purchases`` it splits into, the
    purchases' ``share`` of it, the ``proceeds`` leg where the company files one (only GM of the
    four, 2026-10-15), the concepts the company tags, and the cash-flow quarter the twelve months
    end at. Figures are rebuilt for the same period as the cash flow the run scored, by the same
    code as the filing check above."""
    import pandas as pd
    facts = facts[facts["form"].isin(FORMS)]
    by_ticker = dict(tuple(facts.groupby("ticker")))
    out = {}
    for t, det in (payload.get("stock_detail") or {}).items():
        inp, asof = det.get("inp") or {}, det.get("asof") or {}
        capex, when, f_t = inp.get("capex"), asof.get("cf"), by_ticker.get(t)
        if capex is None or not when or f_t is None:
            continue
        capex = abs(float(capex))
        if capex <= 0:
            continue
        end = pd.Timestamp(when)
        purchases, concept, _ = sec_value(f_t, LEASE_PURCHASE, "flow", end)
        if purchases is None or purchases <= 0:
            continue
        share = purchases / capex
        if share < LEASE_SHARE_MIN or share > 1:
            continue
        ppe, ppe_concept, _ = sec_value(f_t, PPE_PURCHASE, "flow", end)
        if ppe is None or abs(ppe + purchases - capex) > LEASE_RECONCILE_TOL * capex:
            continue
        proceeds, p_concept, _ = sec_value(f_t, LEASE_PROCEEDS, "flow", end)
        out[t] = {"capex": capex, "ppe": float(ppe), "purchases": float(purchases),
                  "share": round(share, 4),
                  "proceeds": None if proceeds is None else float(proceeds),
                  "concept": concept, "ppe_concept": ppe_concept, "proceeds_concept": p_concept,
                  "asof": str(when)[:10]}
    return out


def _usd(v) -> str:
    """$1.2B / $340M, the page's own scale for a cash-flow figure."""
    a = abs(float(v))
    return f"${a / 1e9:,.1f}B" if a >= 1e9 else f"${a / 1e6:,.0f}M"


def lease_capex_note(entry: dict) -> str:
    """The sentence the FCF-yield row carries for one stock, from `lease_book`'s filed figures.

    Says three things and nothing else: how much of the capex above is assets bought to lease to
    customers, the proceeds leg where the company files it, and that the company's own free cash
    flow covers the industrial business only. It never says what to do about any of that - the
    note is provenance, not a verdict (claim `drilldown.capex_lease_note`)."""
    s = (f"The {_usd(entry['capex'])} of capital expenditure above is {_usd(entry['ppe'])} of "
         f"property, plant and equipment plus {_usd(entry['purchases'])} "
         f"({entry['share'] * 100:.0f}% of it) that this company's own filings report as equipment "
         f"or vehicles bought to lease to customers - the asset side of its finance arm, which it "
         f"tags {entry['concept']}.")
    if entry.get("proceeds"):
        s += (f" The {_usd(entry['proceeds'])} received when those assets are sold at the end of a "
              f"lease is an investing receipt ({entry['proceeds_concept']}) and is in neither "
              f"figure above.")
    return s + (" A company with a finance arm reports free cash flow for its industrial business "
                "only, starting from that segment's own operating cash flow; this ratio uses the "
                "consolidated figure on both sides, so it is not the company's own measure.")


# --- one-off charges inside the earnings the screener scored (2026-10-16) ---
#
# WHY: `research/2026-10-15-earnings-definition.md`, section 8. The proposal to score earnings
# yield on the source's "Normalized Income" - net income without its unusual items - was refused:
# at the four-quarter window the engine sums, 23 companies have no normalized figure at all
# (Amazon, Bank of America, Berkshire, Boeing among them), so the metric would rank them on
# earnings *including* their one-off items beside 265 companies ranked excluding them, which is
# the defect `factor_engine.py:2094` records Phase 13 fixing in this exact metric. The evidence
# for removing one-off items is good (Rouen, So & Wang 2021: next-year persistence 0.810 for core
# earnings against 0.637 for net income); the input that would do it is not available on one basis.
#
# So the figure stays as reported and the row says what is inside it - the same remedy the refused
# capex proposal got above. The complementary half of `ranking_audit`'s earnings-yield note, which
# fires only when net income runs *above* after-tax operating income and so catches the gain
# direction; it is correctly one-sided, because interest expense routinely puts net income below
# after-tax operating income for sound reasons. The charge direction had nothing on the page.
#
# Display-only, like everything else here: a test fails if a scoring module imports this module.
#
# The company's own tags, in priority order. `sec_value(..., largest=True)` returns the **single
# largest** line, never a sum: these tags overlap (a restructuring-and-impairment roll-up contains
# what the separate impairment tags report), and summing them would publish a figure larger than
# the company reported. One line, named by its tag, is checkable in the filing and cannot double
# count - so the note says "at least", which understates rather than overstates.
SPECIAL_ITEM_CONCEPTS = (
    "RestructuringCostsAndAssetImpairmentCharges", "RestructuringSettlementAndImpairmentProvisions",
    "GoodwillAndIntangibleAssetImpairment", "GoodwillImpairmentLoss",
    "AssetImpairmentCharges", "OtherAssetImpairmentCharges",
    "ImpairmentOfIntangibleAssetsExcludingGoodwill",
    "ImpairmentOfIntangibleAssetsIndefinitelivedExcludingGoodwill",
    "ImpairmentOfLongLivedAssetsHeldForUse", "RestructuringCharges",
)
# Plain English for each tag, so the sentence does not make a reader decode a tag name to read it.
SPECIAL_ITEM_WORDS = {
    "RestructuringCostsAndAssetImpairmentCharges": "restructuring and asset impairment charges",
    "RestructuringSettlementAndImpairmentProvisions": "restructuring, settlement and impairment provisions",
    "GoodwillAndIntangibleAssetImpairment": "goodwill and intangible asset impairment",
    "GoodwillImpairmentLoss": "goodwill impairment",
    "AssetImpairmentCharges": "asset impairment charges",
    "OtherAssetImpairmentCharges": "other asset impairment charges",
    "ImpairmentOfIntangibleAssetsExcludingGoodwill": "impairment of intangible assets other than goodwill",
    "ImpairmentOfIntangibleAssetsIndefinitelivedExcludingGoodwill":
        "impairment of indefinite-lived intangible assets",
    "ImpairmentOfLongLivedAssetsHeldForUse": "impairment of long-lived assets",
    "RestructuringCharges": "restructuring charges",
}
# A charge below this share of the net income the run scored is not worth a sentence on the row.
# A tenth of the metric's numerator, pre-registered rather than fitted - the same reasoning and the
# same number as LEASE_SHARE_MIN above, written before the selection was run. What it picks on the
# 2026-10-16 payload is recorded in `tests/test_special_item_note.py` and in the research note.
SPECIAL_ITEM_SHARE_MIN = 0.10


# Concepts every filer reports annually, used only to enumerate which fiscal years a company has
# filed. The window must NOT be derived from the special-item tags themselves: a year without a
# charge files no such tag, so counting only years that carry one makes "N of M" report N of N.
# That was the first draft's defect, found 2026-10-16 by its own output - 37 of 47 selected stocks
# read "4 of 4", which is the bug and not the companies.
YEAR_ANCHORS = ("NetIncomeLoss", "IncomeTaxExpenseBenefit", "Revenues", "Assets")


def _charge_years(f_t, end, back: int = 4) -> tuple:
    """(fiscal years carrying a tagged charge, fiscal years filed) over the last `back` years.

    The note's point turns on this. Measured 2026-10-16
    (`research/2026-10-16-unusual-items-vs-filings.py`): of 493 companies with four fiscal years
    filed, **120 tagged a restructuring or impairment charge in every one of them**. So "one-off"
    is not a safe word, and the honest thing to put beside the charge is how often the company has
    reported one. Counted from the companies' own tags, annual periods only."""
    import pandas as pd
    fy = f_t[f_t["fp"] == "FY"].copy()
    if fy.empty:
        return 0, 0
    fy["_end"] = pd.to_datetime(fy["end"])
    fy["_start"] = pd.to_datetime(fy["start"])
    span = (fy["_end"] - fy["_start"]).dt.days
    fy = fy[span.between(330, 400)]
    if fy.empty:
        return 0, 0
    filed_years = sorted({d.year for d in fy[fy["concept"].isin(YEAR_ANCHORS)]["_end"]})
    window = [y for y in filed_years if y <= pd.Timestamp(end).year][-back:]
    charged = fy[fy["concept"].isin(SPECIAL_ITEM_CONCEPTS) & (fy["val"] > 0)]
    charge_years = {d.year for d in charged["_end"]}
    return sum(1 for y in window if y in charge_years), len(window)


def special_items(payload: dict, facts):
    """``{ticker: {...}}`` for every stock whose own filings report a one-off charge worth
    ``SPECIAL_ITEM_SHARE_MIN`` or more of the trailing net income the run scored.

    The charge is rebuilt for the **same twelve months as the income statement the run used**
    (``asof['is']``), by the same code as the filing check above, so the two figures describe one
    period. Each value holds the ``charge``, the ``net_income`` it sits inside, the ``share``, the
    ``concept`` the company tagged, how many of its last four fiscal years carried a charge of the
    same kind, and the period end."""
    import pandas as pd
    facts = facts[facts["form"].isin(FORMS)]
    by_ticker = dict(tuple(facts.groupby("ticker")))
    out = {}
    for t, det in (payload.get("stock_detail") or {}).items():
        inp, asof = det.get("inp") or {}, det.get("asof") or {}
        ni, when, f_t = inp.get("netIncome"), asof.get("is"), by_ticker.get(t)
        if ni is None or not when or f_t is None:
            continue
        ni = float(ni)
        if abs(ni) < 1e6:            # too small a bottom line to state a share against
            continue
        end = pd.Timestamp(when)
        charge, concept, _ = sec_value(f_t, SPECIAL_ITEM_CONCEPTS, "flow", end, largest=True)
        # A charge is filed positive. A negative value is a reversal, a different story, not claimed.
        if charge is None or charge <= 0:
            continue
        share = charge / abs(ni)
        if share < SPECIAL_ITEM_SHARE_MIN:
            continue
        years, of_years = _charge_years(f_t, end)
        out[t] = {"charge": float(charge), "net_income": ni, "share": round(share, 4),
                  "concept": concept, "charge_years": years, "of_years": of_years,
                  "asof": str(when)[:10]}
    return out


def special_item_note(entry: dict) -> str:
    """The sentence the earnings-yield row carries for one stock, from `special_items`' figures.

    Says what is inside the published figure and nothing about what to do with it - the note is
    provenance, not a verdict (claim ``drilldown.special_item_note``). Four things it is careful
    about, three of them found by reading the first draft's own output on 2026-10-16:

    * a **loss** is called a loss. ``_usd`` takes an absolute value, so the first draft told readers
      of Gilead, Kraft Heinz, General Mills and Intel that a loss "includes" a charge, which reads
      as though the bottom line were a profit;
    * the **share is printed only when the bottom line is a profit**. "7,887% of the net income"
      against Air Products' $47M loss is arithmetic, not information;
    * the charge is **before tax** while net income is after it, so the share is labelled as such
      rather than presented as a decomposition;
    * it is the largest **single** line the company tagged, never a sum of overlapping tags, so it
      says "at least"."""
    ni, charge = entry["net_income"], entry["charge"]
    words = SPECIAL_ITEM_WORDS.get(entry["concept"], "one-off charges")
    bottom = (f"The {_usd(ni)} of net income above" if ni > 0
              else f"The {_usd(ni)} loss above")
    # "is after", not "includes": net income is struck after the charge is deducted, and that
    # reads correctly when the charge is larger than the bottom line - which it is for 9 of the
    # 47 stocks selected on 2026-10-16 (General Mills' $3.0B against an $88M loss).
    s = (f"{bottom} is after at least {_usd(charge)} of {words} that this company's own filings "
         f"report for the same twelve months, tagged {entry['concept']}")
    if ni > 0:
        share = entry["share"]
        s += (f" - equal to {share * 100:.0f}% of that net income" if share < 1
              else f" - equal to {share:.1f} times that net income")
        s += ", before any tax effect."
    else:
        s += ", before any tax effect."
    s += " This yield is computed from earnings as reported, so the charge is in it."
    years, of_years = entry.get("charge_years") or 0, entry.get("of_years") or 0
    if of_years:
        s += (f" Its filings report a charge of this kind in {years} of its last "
              f"{of_years} fiscal years.")
    return s


SHARE_CONCEPTS = ("WeightedAverageNumberOfDilutedSharesOutstanding",
                  "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
                  "WeightedAverageNumberOfSharesOutstandingBasic")
SHARES_RECENT_DAYS = 270


def market_value_check(payload: dict, facts, today=None):
    """Market value / price - the share count scoring implicitly uses - against the latest filed
    weighted-average share count (a quarter ending within 9 months). One row per stock with
    ``ratio`` = implied / filed. Added 2026-10-14: within 5% for 91.8% of stocks; the gaps over
    10% traced to splits after the filed quarter (KLAC, APH, MNST), partnership-unit structures
    (IBKR, TKO, BX, CVNA) and two filers' own scale errors (MCD, WAT)."""
    import pandas as pd
    if today is None:                       # the run's own date, so a fixture never ages (2026-10-15)
        stamp = (payload.get("kpis") or {}).get("run_timestamp")
        today = pd.Timestamp(str(stamp)[:10]) if stamp else pd.Timestamp.now()
    today = pd.Timestamp(today)
    f = facts[facts["concept"].isin(SHARE_CONCEPTS) & facts["start"].notna()]
    f = f[(f["end"] - f["start"]).dt.days.between(80, 100) & (f["end"] >= today - pd.Timedelta(days=SHARES_RECENT_DAYS))]
    by_ticker = dict(tuple(f.groupby("ticker")))
    rows = []
    for t, det in (payload.get("stock_detail") or {}).items():
        mc, px = (det.get("financials") or {}).get("market_cap"), det.get("price")
        g = by_ticker.get(t)
        if not mc or not px or px <= 0 or g is None:
            continue
        for c in SHARE_CONCEPTS:
            h = g[g["concept"] == c]
            if h.empty:
                continue
            last = h[h["end"] == h["end"].max()].sort_values("filed").iloc[0]
            if last["val"] > 0:
                rows.append({"ticker": t, "implied": mc / px, "filed": float(last["val"]),
                             "ratio": (mc / px) / float(last["val"])})
            break
    return pd.DataFrame(rows, columns=["ticker", "implied", "filed", "ratio"])


# --- a year-to-date figure in the source's quarterly cash-flow column (2026-11-17) ---
#
# WHY: `research/2026-11-17-ytd-in-a-quarterly-column.md`. A 10-Q's cash-flow statement is
# cumulative - six months, nine months - and the source derives each quarter by subtraction. When
# it does not subtract, its "quarterly" column carries the year-to-date figure, and the four
# quarters the engine sums count the earlier part of the year twice. DexCom, 2026-11-03 to
# 2026-11-17: the September-quarter column carried $1.120bn, the nine months as filed; the
# twelve months came to $2.209bn against $1.414bn filed, on the stock ranked 8th.
#
# Measured that day on 2,300 quarterly columns of 497 stocks: 3 are year-to-date figures (DexCom
# twice, General Motors once), 1 inside the four the engine sums. Nothing the source itself
# returns can tell them apart from a seasonal quarter - "at least the earlier quarters of its
# fiscal year" fires on 63 of 379 newest columns for that one true case, a completed fiscal year
# reconciles for 61 of 61 and cannot see the current one, and the source's own trailing figure
# repeats the error. The filings can, exactly: **the run's figure exceeds the filed twelve
# months by the filed year-to-date figure one quarter before one of the last four quarter
# ends.** That is an identity between three filed numbers and the run's, not a heuristic.
#
# So the two metric rows that read operating cash flow say so, with the filed figures. The score
# is not changed - whether a filing may act on a score is an open proposal in that note, and
# this module stays display-only: a test fails if a scoring module imports it.
YTD_TOL = 0.005        # the gap matches the filed excess within this share of the run's figure
YTD_MIN_SHARE = 0.02   # an excess smaller than this share of the run's figure is not worth a note
OCF_CONCEPT = "NetCashProvidedByUsedInOperatingActivities"
YTD_METRICS = ("fcf_yield", "accruals")     # the scored metrics that read operating cash flow


def filed_quarter(f, end):
    """``(quarter, year_to_date, fiscal_position, period_end)`` the filings imply for the fiscal
    quarter ending within ten days of ``end`` - any of the first three None where they cannot say.
    One concept's facts; each period's value as first filed."""
    with_start = f[f["start"].notna()]
    near = with_start[(with_start["end"] - end).abs() <= timedelta(days=10)]
    if near.empty:
        return None, None, None, None
    gap = (near["end"] - end).abs()
    at = near[near["end"] == near.loc[gap.idxmin(), "end"]]
    span = (at["end"] - at["start"]).dt.days
    longest = at[span == span.max()]
    days, when = int(span.max()), at["end"].iloc[0]
    if days < 80 or days > 380:
        return None, None, None, when
    ytd = first_filed(longest)
    pos = min(4, max(1, round(days / 91.3)))
    if pos == 1:
        return ytd, ytd, 1, when
    start = longest["start"].iloc[0]
    prev = with_start[_near(with_start["end"], when - timedelta(days=91), 10) & _near(with_start["start"], start, 4)]
    if prev.empty:
        return None, ytd, pos, when
    pspan = (prev["end"] - prev["start"]).dt.days
    return ytd - first_filed(prev[pspan == pspan.max()]), ytd, pos, when


def ytd_columns(payload: dict, facts) -> dict:
    """``{ticker: entry}`` for every stock whose operating cash flow in the run exceeds the filed
    twelve months by exactly the amount one year-to-date figure in a quarterly column adds."""
    import pandas as pd
    f_all = facts[facts["form"].isin(FORMS) & (facts["concept"] == OCF_CONCEPT)]
    by_ticker = dict(tuple(f_all.groupby("ticker")))
    out = {}
    for t, det in (payload.get("stock_detail") or {}).items():
        run, when = (det.get("inp") or {}).get("operatingCashFlow"), (det.get("asof") or {}).get("cf")
        f = by_ticker.get(t)
        if run is None or when is None or f is None:
            continue
        end = pd.Timestamp(when)
        ttm, _ = flow_ttm(f, end)
        if ttm is None:
            continue
        gap = float(run) - ttm
        for k in range(4):                  # the four quarter ends the engine's twelve months cover
            q, ytd, pos, q_end = filed_quarter(f, end - timedelta(days=round(91.31 * k)))
            if q is None or ytd is None or not pos or pos < 2:
                continue
            excess = ytd - q
            if abs(excess) < YTD_MIN_SHARE * abs(run) or abs(gap - excess) > YTD_TOL * abs(run):
                continue
            out[t] = {"run": float(run), "filed": ttm, "asof": str(end.date()), "column_end": str(q_end.date()),
                      "months": 3 * pos, "column_ytd": ytd, "column_quarter": q,
                      "rel": (float(run) - ttm) / max(abs(run), abs(ttm), 1.0)}
            break
    return out


def _signed_usd(v) -> str:
    return ("-" if float(v) < 0 else "") + _usd(v)


def _long_date(iso: str) -> str:
    import pandas as pd
    d = pd.Timestamp(iso)
    return f"{d:%B} {d.day}, {d.year}"


def ytd_column_note(entry: dict) -> str:
    """The sentence the FCF-yield and accruals rows carry for one stock, from `ytd_columns`.

    Says what the figure above contains, what the company filed for the same twelve months, and
    that the score was computed from the figure as delivered. It never says what to do about it
    (claim `drilldown.ytd_column_note`)."""
    months = {6: "six", 9: "nine", 12: "twelve"}[entry["months"]]
    pct = abs(entry["rel"]) * 100
    word = "below" if entry["filed"] < entry["run"] else "above"
    return (f"The {_signed_usd(entry['run'])} of operating cash flow above counts part of the year twice. "
            f"The data source's column for the quarter to {_long_date(entry['column_end'])} carries "
            f"{_signed_usd(entry['column_ytd'])}, which is this company's filed figure for the {months} months "
            f"to that date; the quarter alone was {_signed_usd(entry['column_quarter'])} as filed. With that "
            f"quarter, the twelve months to {_long_date(entry['asof'])} come to {_signed_usd(entry['filed'])} "
            f"in the company's filings, {pct:.0f}% {word} the figure used here. This score is computed "
            f"from the source's figure as delivered and has not been adjusted.")
