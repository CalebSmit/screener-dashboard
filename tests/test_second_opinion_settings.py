"""The settings the rest of the second opinion rests on (BUILD-SPEC.md 15.1)."""

import math

from second_opinion import models, paths, settings


def test_weights_sum_to_one_over_the_five_dimensions():
    assert list(settings.WEIGHTS) == ["business_quality", "financial_strength", "risk_red_flags",
                                      "fundamental_momentum", "capital_allocation"]
    assert math.isclose(sum(settings.WEIGHTS.values()), 1.0, abs_tol=1e-12)
    assert all(w > 0 for w in settings.WEIGHTS.values())
    assert models.DIMENSIONS == tuple(settings.WEIGHTS)


def test_a_name_moves_at_most_five_places():
    assert settings.PLACES_CAP == 5
    assert settings.TOP_N_SHOWN == 25 and settings.TOP_N_READ == 30


def test_the_view_is_published_on_the_owners_word_and_the_reorder_is_not_hidden():
    assert settings.PUBLISH_VIEW is True           # the owner's word, 2026-12-31 (OPEN-QUESTIONS Q1)
    assert settings.REORDER_HIDDEN is False        # True only by the pre-registered hide rule


def test_model_aliases_and_the_prior_reads_with_the_judge():
    assert set(settings.MODEL_ALIASES) == {"news", "lens", "support", "advocate", "plain_judge", "judge", "prior"}
    assert settings.MODEL_ALIASES["prior"] == settings.MODEL_ALIASES["judge"]
    assert set(settings.EFFORT) == set(settings.MODEL_ALIASES)
    # filled from observed calls: the haiku stages at milestone 3, the rest at milestone 4
    assert set(settings.PINNED_MODELS) == set(settings.MODEL_ALIASES)          # every stage is pinned
    assert settings.PINNED_MODELS["prior"] == settings.PINNED_MODELS["judge"]
    assert settings.PINNED_MODELS["advocate"] == settings.PINNED_MODELS["plain_judge"]
    for stage, model_id in settings.PINNED_MODELS.items():
        assert settings.MODEL_ALIASES[stage] in model_id and model_id != settings.MODEL_ALIASES[stage]


def test_the_call_caps_share_one_night():
    assert settings.MAX_CALLS_PER_NIGHT + settings.INVESTOR_CALLS_RESERVED == settings.NIGHT_CALL_CAP_TOTAL == 150
    assert settings.TOP25_CALL_BUDGET + settings.FOLLOW_CALL_BUDGET <= settings.MAX_CALLS_PER_NIGHT
    assert settings.TEST1_FILINGS_PER_NIGHT == 30  # on since the pre-registration (2027-01-01); test_registry_matches_code refuses it with no registry
    assert settings.EVENT_SOURCES["cpsc"] is False and settings.EVENT_SOURCES["catastrophe"] is False


def test_paths_stay_inside_the_ignored_folder(tmp_path):
    # tests/conftest.py points these three away from the real files for every test.
    assert not paths.LATEST.exists() and paths.LATEST.name == "absent.json"
    assert paths.LOG_DIR.is_dir() and not list(paths.LOG_DIR.iterdir())
    assert paths.FEED_DIR.is_dir() and not list(paths.FEED_DIR.iterdir())
    assert settings.FOLLOW_FILE and not __import__("pathlib").Path(settings.FOLLOW_FILE).exists()
    assert paths.DATA_DIR == paths.REPO_ROOT / "data" / "second_opinion"
    for p in (paths.SETTINGS_LOCAL, paths.STATUS_DIR, paths.CACHE_DIR, paths.VINTAGES_DIR, paths.RUNS_DIR,
              paths.EVAL_DIR, paths.MEASUREMENTS_DIR):
        assert paths.DATA_DIR in p.parents


def test_call_budgets_add_up():
    from second_opinion import nightly
    assert settings.MAX_CALLS_PER_NIGHT + settings.INVESTOR_CALLS_RESERVED == settings.NIGHT_CALL_CAP_TOTAL == 150
    assert settings.TOP25_CALL_BUDGET + settings.FOLLOW_CALL_BUDGET <= settings.MAX_CALLS_PER_NIGHT == 130
    assert nightly.call_cap(None, {"max_calls_per_night": 131}) == 130          # a local value above the cap is refused
    assert nightly.call_cap(None, {"max_calls_per_night": 130}) == 130 and nightly.call_cap(None, {"max_calls_per_night": 50}) == 50
    assert len(settings.NEWS_DOMAINS) == 14 and settings.NEWS_GAP_S >= 6
