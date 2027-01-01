"""The pre-registration (EVALUATION-SPEC.md section 2): everything fixed before the first Test 1 read.

``from_code()`` is the part the code decides. ``observed`` (the dates, the model ids seen, the
knowledge boundary, the memorization line) is recorded at registration and never derived later.
The committed file is ``research/experiments/second-opinion-registry.yaml``; a test holds it to the code.
"""

import hashlib
from pathlib import Path

from second_opinion import extract, llm, paths, settings
from second_opinion.evaluation import controls, fundamentals, gate_report, knowledge_probe, metrics, placebo, q_code, sample
from second_opinion.models import DIMENSIONS

PATH = paths.REPO_ROOT / "research" / "experiments" / "second-opinion-registry.yaml"
RUBRIC_AUDIT = "plan/second-opinion/measurements/rubric-audit-2026-12-31.md"
VARIANTS = {
    1: "debate 21d (primary)", 2: "plain all 21d", 3: "debate 63d (Q2 only)", 4: "plain 63d (Q2 only)",
    5: "debate top-quintile 21d", 6: "plain top-quintile 21d", 7: "plain x3 21d (first 150)",
    8: "q_code 21d (all filings)", 9: "debate 21d with q_code added to the controls",
    10: "debate 21d with q_prior and text change added to the controls", 11: "debate 21d, filings with Q > 0",
    12: "debate 21d, filings with Q < 0", 13: "debate Q vs fundamentals index",
    14: "debate fundamental_momentum score vs fundamentals index",
}
OBSERVED_KEYS = ("registered_at", "models_observed", "cli_version_line", "fallback_model_in_user_settings",
                 "knowledge_boundary", "memorization")


def _hashes(folder: Path) -> dict:
    """sha256 of each file with line ends normalised, so a checkout's line-ending setting changes nothing."""
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(folder.iterdir()) if p.is_file()}


def from_code(window_start: str = sample.WINDOW_START) -> dict:
    return {
        "id": "second-opinion-v1",
        "prompt_version": settings.PROMPT_VERSION,
        "prompt_sha256": _hashes(paths.PROMPTS_DIR),
        "schema_sha256": _hashes(paths.SCHEMAS_DIR),
        "pinned_models": dict(settings.PINNED_MODELS),
        "model_aliases": dict(settings.MODEL_ALIASES),
        "effort": dict(settings.EFFORT),
        "judge_design": settings.JUDGE_DESIGN,
        "ordering": {"scheme": "judge_order_v1", "key": "ticker|vintage|prompt_version|stage|run"},
        "falsifier_metrics": list(settings.FALSIFIER_METRICS),
        "text_change": {"heading_ratio": settings.TEXT_CHANGE_HEADING_RATIO,
                        "min_headings": settings.TEXT_CHANGE_MIN_HEADINGS,
                        "q_update_max_chars": settings.Q_UPDATE_MAX_CHARS},
        "prepared_remarks": {"pattern": settings.PREPARED_REMARKS_PATTERN, "cap": settings.PREPARED_REMARKS_CAP,
                             "qa_cut": True, "modes": ["top25", "followed", "filings_only"]},
        "industry_context": {"modes": ["top25", "followed"], "in_test1": False},
        "rubric_audit": {"record": RUBRIC_AUDIT,
                         "sha256": hashlib.sha256((paths.REPO_ROOT / RUBRIC_AUDIT).read_bytes()
                                                  .replace(b"\r\n", b"\n")).hexdigest()},
        "cli_env": {"drop": list(llm.DROP) + [llm.DROP_PREFIX + "*"],
                    "set": {k: v for k, v in llm.SET.items() if k.startswith("CLAUDE_CODE_")}},
        "pipeline_choices": {
            "acceptance": {"quote_gate": "point", "support_gate": "point",
                           "advocate_gate_empty_both": "read_unscored", "falsifier_gate": "field",
                           "words_gate": "field", "min_usable_dims": settings.MIN_USABLE_DIMS},
            "sections_read": ["10-K Item 1", "10-K Item 1A", "10-K Item 3", "10-K Item 7", "10-K Item 9A",
                              "10-Q Part I Item 2", "10-Q Part II Item 1", "10-Q Part II Item 1A", "EX-99.1",
                              "Prepared remarks", "Computed facts", "Text change"],
            "label_sets": {"dimensions": list(DIMENSIONS),
                           "statuses": ["agreed", "one_apart", "settled_by_third", "split", "cannot_assess"],
                           "falsifier_metrics": list(settings.FALSIFIER_METRICS)},
            "gate_report": {"gates": list(gate_report.GATES), "flag_points": gate_report.FLAG_POINTS,
                            "length_basis": "pack_chars"},
        },
        "followed_reads": "excluded",
        "sector_percentiles": settings.SECTOR_PERCENTILES,
        "rubric_weights": dict(settings.WEIGHTS),
        "combine_rule": "same->score w1; one apart->mean w0.5; 2+ apart, sign flip or one cannot_assess->split excluded",
        "places": {"scale": settings.PLACES_SCALE, "cap": settings.PLACES_CAP,
                   "min_usable_dims": settings.MIN_USABLE_DIMS, "rounding": "half away from zero"},
        "extractor_version": extract.EXTRACTOR_VERSION,
        "pack_cap_chars": settings.PACK_CAP_CHARS,
        "test1": {
            "universe": "S&P 500 members at each filing's acceptance date (data/universe_history/sp500_membership.json)",
            "filings": f"original 10-Q, acceptance {window_start}..{sample.WINDOW_END}",
            "window": {"start": window_start, "end": sample.WINDOW_END,
                       "rule": f"later of {knowledge_probe.EARLIEST_START} and the first day of the month after "
                               f"(behavioural boundary + {knowledge_probe.BOUNDARY_LAG_MONTHS} months)",
                       "min_eligible": knowledge_probe.MIN_ELIGIBLE, "min_debate": knowledge_probe.MIN_DEBATE},
            "plain_sample": "all",
            "debate_sample": f"the {sample.DEBATE_N} with the smallest sha256(accession_number) hex",
            "pack_mode": "filings_only (no news, no insider), as of acceptance time",
            "prior_sample": f"the debate {sample.DEBATE_N} (one name-only prior call each)",
            "plain_x3_sample": f"the first {sample.PLAIN_X3_N} of the debate {sample.DEBATE_N} in hash order",
            "primary": {"setup": "debate", "horizon": 21, "metric": "incremental rank IC",
                        "cohorts": "filing week", "min_cohort": metrics.MIN_COHORT},
            "controls": list(controls.REGISTERED_PRIMARY),
            "control_columns": list(controls.PRIMARY_CONTROLS),
            "extra_controls": {k: list(v) for k, v in controls.EXTRA_CONTROLS.items()},
            "baseline": {"id": q_code.BASELINE_ID, "components": dict(q_code.COMPONENTS),
                         "construction": "within-cohort fractional rank per component, missing -> 0.5, "
                                         "q_code = mean(1 - rank), equal weights, no fitting"},
            "fundamentals_index": {"components": list(fundamentals.REGISTERED),
                                   "construction": "sector-demeaned within cohort, fractional rank, index = mean of "
                                                   f"at least {fundamentals.MIN_COMPONENTS} of 3, else excluded and counted",
                                   "extra_controls": ["current-quarter value of each component"],
                                   "readout": {"partial": "2027-01-25", "final": "2027-03-31"}},
            "variants": dict(VARIANTS),
            "not_counted": ["raw rank IC", "placebo percentiles (4.8)", "Spearman and mean-difference comparisons",
                            "falsifier resolution rates", "gate report (2.1)"],
            "placebo": {"permutations": placebo.PERMUTATIONS, "seed": placebo.SEED, "kinds": list(placebo.KINDS)},
            "hide_rule": f"debate 21d incremental IC point estimate < {metrics.HIDE_IC} with n_usable >= "
                         f"{metrics.HIDE_MIN_N} -> REORDER_HIDDEN true",
            "readout": "on or after 2027-01-25 once scoring is complete and 21d returns exist; final by 2027-02-15",
        },
        "test2": {"filings": "every new original 10-K and 10-Q of S&P 500 members after registration, counted by vintage",
                  "debate_fraction": sample.DEBATE_FRACTION,
                  "debate_rule": "int(sha256(accession)[:8], 16) / 2**32 < debate_fraction",
                  "entry": "first close after read written"},
        "variants_count": len(VARIANTS),
        "standing_rules": [
            "The second opinion never joins the composite or signals.json without a new research note, a measured record and a changelog entry.",
            "Prompt tuning uses December 2026 filings only, never the July-November test filings.",
            "Raising places scale or cap needs Test 2 incremental IC with t > 3 counting every variant, after at least 12 months.",
        ],
    }


def differences(registered: dict) -> list[str]:
    """Where the committed registry and the code disagree. Empty when they agree."""
    window = ((registered.get("test1") or {}).get("window") or {}).get("start") or sample.WINDOW_START
    code, out = from_code(window), []
    for k, v in code.items():
        if registered.get(k) != v:
            out.append(k)
    out += [f"missing: {k}" for k in OBSERVED_KEYS if k not in registered and k != "memorization"]
    return out


def load(path: Path = None) -> dict | None:
    import yaml
    p = path or PATH
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else None


def write(observed: dict, window_start: str = sample.WINDOW_START, path: Path = None) -> Path:
    import yaml
    doc = dict(from_code(window_start), **{k: observed[k] for k in OBSERVED_KEYS if k in observed})
    p = path or PATH
    p.write_text("# Pre-registration of the second opinion's evaluation (plan/second-opinion/EVALUATION-SPEC.md 2).\n"
                 "# Written by second_opinion.evaluation.registry.write; tests hold it to the code. Do not edit by hand.\n"
                 + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
    return p
