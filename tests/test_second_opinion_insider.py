"""The filtered insider line (plan/second-opinion/BUILD-SPEC.md 10.3), on the cache's own shape."""

from datetime import date

from second_opinion import insider, numbers

TODAY = date(2026, 12, 17)
CIK = 111111


def _filing(code, shares, price, *, role="Chief Financial Officer", plan=False, day="2026-12-01", issuer=CIK):
    return {"owners": [{"name": "Doe Jane", "role": role}], "plan": plan, "issuer": issuer, "form": "4",
            "filed": day, "trades": [{"date": day, "code": code, "shares": shares, "price": price, "ad": "D",
                                      "value": round(shares * price, 2)}]}


def _cache(*filings):
    return {"NFP": {"cik": CIK, "checked": "2026-12-17",
                    "filings": {f"0000111111-26-{n:06d}": f for n, f in enumerate(filings, 1)}}}


BASE = [
    _filing("S", 4000, 200.0),                                  # 800,000
    _filing("S", 3000, 180.0, day="2026-11-10"),                # 540,000
    _filing("S", 2500, 200.0, role="Director", day="2026-10-05"),   # 500,000
]


def test_the_line_and_its_counts():
    got = insider.line("NFP", TODAY, _cache(*BASE))
    assert got.text == ("Open-market purchases by officers and directors, 90 days to 2026-12-17: 0. "
                        "Open-market sales: 3, total 1.84 million USD (filtered: pre-arranged plan trades, "
                        "trades under 25,000 USD, fractional-share trades and 10% holders removed).")
    assert (got.purchases, got.sales, got.sale_value, got.dropped_plan, got.dropped_small) == (0, 3, 1_840_000.0, 0, 0)
    assert numbers.check(got.text, got.text).ok
    buys = insider.line("NFP", TODAY, _cache(_filing("P", 1000, 310.0), _filing("P", 500, 100.0, day="2026-11-02")))
    assert buys.text.startswith("Open-market purchases by officers and directors, 90 days to 2026-12-17: 2, "
                                "total 0.36 million USD. Open-market sales: 0 (filtered")


def test_small_fractional_and_holder_trades_are_dropped():
    cache = _cache(*BASE,
                   _filing("P", 0.97, 250.0),                                       # the 0.97-share plan purchase
                   _filing("S", 100, 100.0, day="2026-11-20"),                      # a $10,000 sale
                   _filing("S", 900000, 50.0, role="10% owner", day="2026-11-21"),  # a 10% holder
                   _filing("P", 1000, 100.0, day="2026-09-01"),                     # outside the 90 days
                   _filing("A", 5000, 0.0, day="2026-12-02"),                       # a grant: not P or S
                   _filing("P", 5000, 100.0, day="2026-12-03", issuer=999))         # another company's shares
    got = insider.line("NFP", TODAY, cache)
    assert (got.purchases, got.sales, got.dropped_small, got.dropped_plan) == (0, 3, 3, 0)
    assert got.sale_value == 1_840_000.0
    officer_and_holder = _cache(_filing("S", 1000, 100.0, role="Director, 10% owner"))
    assert insider.line("NFP", TODAY, officer_and_holder).sales == 1                # an insider who also holds 10%


def test_insider_line_drops_plan_rows():
    cache = _cache(*BASE, _filing("S", 10000, 200.0, plan=True, day="2026-11-25"),
                   _filing("S", 10, 100.0, plan=True, day="2026-11-26"),            # small and planned: a plan row
                   _filing("S", 100, 100.0, day="2026-11-27"))
    got = insider.line("NFP", TODAY, cache)
    assert got.dropped_plan == 2 and got.dropped_small == 1                         # the size rule alone
    assert got.sales == 3 and got.sale_value == 1_840_000.0 and "3, total 1.84 million USD" in got.text


def test_a_company_not_in_the_cache_is_a_data_gap(tmp_path):
    got = insider.line("ZZZ", TODAY, _cache(*BASE))
    assert got.text == "" and got.data_gap == insider.NOT_CACHED
    assert insider.load_cache(tmp_path) == {}                                       # no file: nothing, no error
