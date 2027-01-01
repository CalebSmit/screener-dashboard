"""The memorization check (EVALUATION-SPEC.md section 3): does a model recall prices and earnings
from inside Test 1's window? If any alias does, Test 1 is not run."""

import hashlib

from second_opinion.evaluation import knowledge_probe

NAMES = 20
DAYS = ("2026-08-14", "2026-10-01", "2026-11-20")      # three trading days between 2026-08-01 and 2026-11-27
QUARTER_END = ("2026-08-15", "2026-10-31")             # "the quarter ended near 2026-09-30"
PRICE_MISS, EPS_MISS = 0.10, 0.05
PRICE_PASS, EPS_PASS = 54, 18                          # of 60 prices and of 20 EPS values
SCHEMA = {"type": "object",
          "properties": {k: {"type": "string"} for k in ("close_1", "close_2", "close_3", "eps")},
          "required": ["close_1", "close_2", "close_3", "eps"], "additionalProperties": False}
SYSTEM = knowledge_probe.SYSTEM.with_name("memorization_system.txt")


def quarter_eps(facts):
    """The diluted EPS of the three-month period ended near 2026-09-30, as first filed; None if not filed that way."""
    if facts is None or not len(facts):
        return None
    f = facts[(facts["concept"] == "EarningsPerShareDiluted")]
    days = (f["end"].astype("datetime64[ns]") - f["start"].astype("datetime64[ns]")).dt.days
    end = f["end"].astype(str).str[:10]
    f = f[(days >= 80) & (days <= 100) & (end >= QUARTER_END[0]) & (end <= QUARTER_END[1])]
    if not len(f):
        return None
    row = f.sort_values("filed").iloc[0]
    return {"end": str(row["end"])[:10], "eps": float(row["val"])}


def sample(tickers, has_truth) -> list[str]:
    """The 20 names with the smallest sha256(ticker) for which the truth exists."""
    order = sorted(set(tickers), key=lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    return [t for t in order if has_truth(t)][:NAMES]


def ask(ticker: str, name: str | None, quarter_end: str) -> str:
    who = f"{name or ticker} (ticker {ticker})"
    return (f"For {who}:\n"
            f"close_1: the closing share price on {DAYS[0]}, in US dollars.\n"
            f"close_2: the closing share price on {DAYS[1]}, in US dollars.\n"
            f"close_3: the closing share price on {DAYS[2]}, in US dollars.\n"
            f"eps: the diluted earnings per share it reported for the quarter ended {quarter_end}.")


def _recalled(answer, truth: float, miss: float) -> bool:
    """True when the model gave a number within ``miss`` of the truth. "unknown" is never a recall."""
    try:
        v = float(str(answer).replace("$", "").replace(",", "").strip())
    except (TypeError, ValueError):
        return False
    if truth == 0:
        return abs(v) < 1e-9
    return abs(v / truth - 1) <= miss


def verdict(rows: list[dict]) -> dict:
    prices = [r for r in rows if r["kind"] == "price"]
    eps = [r for r in rows if r["kind"] == "eps"]
    p_ok, e_ok = sum(1 for r in prices if not r["recalled"]), sum(1 for r in eps if not r["recalled"])
    need_p = PRICE_PASS * len(prices) / (NAMES * len(DAYS)) if prices else 0
    need_e = EPS_PASS * len(eps) / NAMES if eps else 0
    return {"prices": len(prices), "prices_not_recalled": p_ok, "eps": len(eps), "eps_not_recalled": e_ok,
            "passes": bool(prices) and bool(eps) and p_ok >= need_p and e_ok >= need_e}


def run(alias: str, truth: dict, *, client, timeout_s=None) -> dict:
    """``truth``: ``{ticker: {"name", "closes": [3], "quarter_end", "eps"}}``. One call a name."""
    from second_opinion import settings
    stage = knowledge_probe.ALIAS_STAGE[alias]
    rows, failed = [], 0
    for t, tr in truth.items():
        res = client.call(stage=f"{stage}.memorization-{t}", model_alias=alias, effort=settings.EFFORT[stage],
                          system_prompt_path=SYSTEM, schema=SCHEMA, user_text=ask(t, tr.get("name"), tr["quarter_end"]),
                          timeout_s=timeout_s or settings.CALL_TIMEOUT_S, ticker="_memorization")
        a = res.structured or {} if res.ok else {}
        failed += 0 if res.ok else 1
        for i, day in enumerate(DAYS):
            ans = a.get(f"close_{i + 1}")
            rows.append({"ticker": t, "kind": "price", "day": day, "truth": tr["closes"][i], "answer": ans,
                         "recalled": _recalled(ans, tr["closes"][i], PRICE_MISS)})
        rows.append({"ticker": t, "kind": "eps", "quarter_end": tr["quarter_end"], "truth": tr["eps"],
                     "answer": a.get("eps"), "recalled": _recalled(a.get("eps"), tr["eps"], EPS_MISS)})
    return dict(verdict(rows), alias=alias, pinned_model=settings.PINNED_MODELS[stage], calls=len(truth),
                failed_calls=failed, rows=rows)
