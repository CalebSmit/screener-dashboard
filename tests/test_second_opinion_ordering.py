"""The seeded rubric order (BUILD-SPEC.md 9.7): pure, repeatable, different between runs."""

from second_opinion import models, ordering, prompting


def test_order_is_seeded():
    a = ordering.judge_order("NFP", "v-1", "v1", "judge", 1)
    assert a == ordering.judge_order("NFP", "v-1", "v1", "judge", 1)
    assert sorted(a["dims"]) == sorted(models.DIMENSIONS) and a["anchors"] in ("up", "down")
    tickers = [f"T{i:02d}" for i in range(40)]
    by_run = {run: [ordering.judge_order(t, "v-1", "v1", "judge", run) for t in tickers] for run in (1, 2, 3)}
    assert by_run[1] != by_run[2] != by_run[3]
    differ = sum(by_run[1][i]["dims"] != by_run[2][i]["dims"] for i in range(40))
    assert differ >= 30                                   # 119 of 120 orders differ by chance
    all_orders = [o for runs in by_run.values() for o in runs]
    assert {o["anchors"] for o in all_orders} == {"up", "down"}
    assert len({tuple(o["dims"]) for o in all_orders}) > 40
    # every input matters
    base = ordering.judge_order("NFP", "v-1", "v1", "judge", 1)
    others = [ordering.judge_order("NFQ", "v-1", "v1", "judge", 1), ordering.judge_order("NFP", "v-2", "v1", "judge", 1),
              ordering.judge_order("NFP", "v-1", "v2", "judge", 1), ordering.judge_order("NFP", "v-1", "v1", "prior", 1)]
    assert any(o != base for o in others)


def test_an_order_reaches_the_rubric_and_the_schema():
    order = ordering.judge_order("NFP", "v-1", "v1", "judge", 2)
    rubric = prompting.render_rubric(order)
    at = [rubric.index("\n" + d) for d in order["dims"]]
    assert at == sorted(at)
    assert list(prompting.schema("judge", order["dims"])["properties"])[:5] == order["dims"]
    assert ordering.DEFAULT_ORDER == {"dims": list(models.DIMENSIONS), "anchors": "up"}
