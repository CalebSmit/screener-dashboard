"""Every tunable of the second opinion (plan/second-opinion/BUILD-SPEC.md section 15.1).

Tracked, not an engine file, and deliberately not a ``config.yaml`` key: nothing here may move
``kpis.methodology_version``. After the pre-registration (milestone 10) a change to ``WEIGHTS``,
``PLACES_SCALE``, ``PLACES_CAP``, ``MIN_USABLE_DIMS``, ``EFFORT``, ``JUDGE_DESIGN``,
``MODEL_ALIASES``, ``PINNED_MODELS``, ``SECTOR_PERCENTILES`` or any prompt needs a new registry
entry (EVALUATION-SPEC.md).
"""

PROMPT_VERSION = "v1"                # frozen 2026-12-31 with the audited rubric (PROMPTS.md 7.1); any prompt/schema edit bumps it
PUBLISH_VIEW = True                  # the owner's word, 2026-12-31 (OPEN-QUESTIONS.md Q1); public once merged to main
REORDER_HIDDEN = False               # set True only by the pre-registered hide rule (EVALUATION-SPEC.md)
TRACKED_SINCE = "2027-01-01"         # the first run day after the merge to main (owner, 2027-01-01: "yes merge it")
EARLY_LABEL = True                   # cards say "Early read" until the owner says otherwise (BUILD-ORDER.md M9)

MODEL_ALIASES = {"news": "haiku", "lens": "haiku", "support": "haiku",
                 "advocate": "sonnet", "plain_judge": "sonnet", "judge": "opus", "prior": "opus"}
#                                      "prior" always equals the judge's alias (a test pins it)
EFFORT = {"news": "low", "lens": "low", "support": "low", "advocate": "medium",
          "plain_judge": "medium", "prior": "medium", "judge": "high"}   # --effort per stage; in the registry
JUDGE_DESIGN = "two_plus_adaptive_third"   # kept at milestone 4 (2026-12-29, six names): neither design split a
#                                      dimension, and a tie keeps this one (9.6). "four_runs" is Option A.


def max_calls_per_read() -> int:
    """Worst case of one full read without retries (the 7.3 start guard)."""
    return 13 if JUDGE_DESIGN == "four_runs" else 12


ALLOWED_HELPER_FAMILIES = ()         # empty: the 2026-12-29 smoke call's modelUsage held one key, no helper (6.3)
PINNED_MODELS: dict[str, str] = {   # stage -> exact model id, copied from a call record's model_observed,
    "news": "claude-haiku-5-5",      # never typed from memory; in the registry. The three haiku stages are
    "lens": "claude-haiku-5-5",      # from the milestone-3 smoke call of 2026-12-29; the sonnet and opus
    "support": "claude-haiku-5-5",   # stages are from the first full read (APA, 2026-12-29, read-20261229-m4),
    "advocate": "claude-sonnet-5-5",     # whose every call reported one id per alias.
    "plain_judge": "claude-sonnet-5-5",
    "judge": "claude-opus-5-5",
    "prior": "claude-opus-5-5",          # the prior read runs on the judge's model, always (9.8)
}
NORMAL_TERMINAL_REASONS = {None, "completed"}   # the 2026-12-29 smoke call's success value; the trial's
#                                      failure value was "api_error". A test pins both.
CLI_MIN_VERSION = "2.1.285"          # the env-vars page, read 2026-12-29: CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK
#                                      "Requires Claude Code v2.1.285 or later"; below it, refuse (cli_too_old).
#                                      Same page: CLAUDE_CODE_MAX_RETRIES default 10, capped at 15 as of v2.1.186;
#                                      CLAUDE_CODE_RETRY_WATCHDOG (v2.1.186) retries 429/529 past that and, from
#                                      v2.1.199, removes the cap; _MAX_WAIT_MS v2.1.295, _USAGE_LIMIT_RECHECK_MS
#                                      v2.1.305. CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK, CLAUDE_CODE_DISABLE_ARTIFACT
#                                      and CLAUDE_CODE_DISABLE_CLAUDE_MDS are documented with no version stated.
INIT_TOOLS_ALLOWED = ("StructuredOutput",)   # the only tools a call's system/init event may list (6.2). Observed
#                                      2026-12-29 (stream smoke call, CLI 2.1.322): tools ["StructuredOutput"],
#                                      MCP servers []. Anything else fails the call as init_not_empty.
MAX_TURNS = None                     # not passed. The 2026-12-29 smoke call reported num_turns 2: the answer
#                                      comes back through one StructuredOutput tool call, then the turn that
#                                      ends. That is one structured answer, not a call running past one (6.2),
#                                      and the installed CLI's --help (2.1.322) does not list --max-turns.
CALL_TIMEOUT_S = 600
CONCURRENCY = 2
NIGHT_CALL_CAP_TOTAL = 150           # one cap shared with the paper investor's own job (7.3)
INVESTOR_CALLS_RESERVED = 20         # the investor's cap, mirrored here only for the budget test
MAX_CALLS_PER_NIGHT = 130            # top-25, followed and evaluation-track work
TOP25_CALL_BUDGET = 96               # full top-30 reads take from here first
FOLLOW_CALL_BUDGET = 24              # followed-name reads (17.4), two reads a night at most
FOLLOW_MAX = 20                      # followed names outside ranks 1-30; held first, then watch, in file order
FOLLOW_FILE = None                   # path to the investor's followed.json, from settings.local.json; None = no list
FEED_CODE_STALE_HOURS = 30           # code fields older than this count as not checked (17.3)
SKEW_ALERT_SHARE = 0.80              # 7.4
PREPARED_REMARKS_CAP = 15_000        # 4.2 rule 6; the SECTION_CAPS entry repeats it
PREPARED_REMARKS_PATTERN = (r"prepared remarks|CFO commentary|shareholder letter|letter to shareholders"
                            r"|supplemental|transcript")
EVAL_READS_PER_NIGHT = 8
TEST1_FILINGS_PER_NIGHT = 30         # 0 = Test 1 off. On since 2027-01-01, after the registry commit, on the owner's word; the spec's starting pace
TIME_BUDGET_S = 9600                 # stop starting work after 2h40m (task limit 3h)
TOP_N_READ = 30
TOP_N_SHOWN = 25
REREAD_MIN_DAYS = 7
FRESH_HOURS = 36

WEIGHTS = {"business_quality": .25, "financial_strength": .15, "risk_red_flags": .20,
           "fundamental_momentum": .20, "capital_allocation": .20}
PLACES_SCALE = 2.5
PLACES_CAP = 5
MIN_USABLE_DIMS = 3

# Set 2026-12-29 from the first live measurement (top 30 of the 2026-12-29 run, 381 SEC requests;
# data/second_opinion/measurements/section-sizes-2026-12-29.json). With these section caps the packs
# run median 155k, 90th percentile 173k and largest 181k characters before the pack cap, so at about
# 4 characters a token the 90th percentile is about 43k tokens and one pack in 30 loses a source.
PACK_CAP_CHARS = 180_000
SECTION_CAPS = {                     # table 5.2; keys are the pack's order keys; None = never trimmed
    "facts": None, "text_change": None, "10-Q Part I Item 2": 40_000,
    "10-K Item 1A added_headings": 2_000, "10-K Item 1A new_changed": 30_000,
    "Release": 20_000, "Prepared remarks": 15_000, "10-K Item 7": 40_000, "10-Q Part II Item 1A": 8_000,
    "10-K Item 9A": 8_000, "10-K Item 3": 6_000, "10-Q Part II Item 1": 5_000,
    "10-K Item 1A unchanged": 15_000, "10-K Item 1": 15_000, "insider": None,
}                                    # measured medians: Release 20k, Item 9A 3k, Item 3 1k, 10-Q Item 1 1k

SEC_ARCHIVE_MIN_INTERVAL_S = 1.0
SEC_REFUSAL_PAUSE_S = 600
NEWS_DOMAINS: tuple = ("reuters.com", "apnews.com", "bloomberg.com", "wsj.com", "ft.com", "cnbc.com",
                       "marketwatch.com", "barrons.com", "nytimes.com", "washingtonpost.com", "axios.com",
                       "businesswire.com", "prnewswire.com", "globenewswire.com")   # the allowlist (10.2)
NEWS_COMMON_WORD_TICKERS: tuple = ("APA", "ALL", "CF", "ED", "ES", "HST", "MAS", "SWK")   # the legal name is used (10.2)
NEWS_GAP_S = 6
NEWS_MAX_PER_NAME = 20
NEWS_GIVE_UP_AFTER = 2                # names in a row the source refused: stop asking tonight (found live, 2026-12-30)
INSIDER_WINDOW_DAYS = 90
INSIDER_MIN_VALUE_USD = 25_000
USAGE_MARKER_HOURS = 24
LOCK_STALE_HOURS = 4
SECTOR_PERCENTILES = False           # 4.5; turning on needs a new registry entry
TEXT_CHANGE_HEADING_RATIO = 0.80
TEXT_CHANGE_MIN_HEADINGS = 5
Q_UPDATE_MAX_CHARS = 1_500
COMMENT_TOPIC_WORDS = {"revenue_recognition": "revenue recognition", "non_gaap": "non-GAAP measures",
                       "segments": "segment reporting", "impairment": "impairment",
                       "liquidity": "liquidity or going concern", "other": "other matters"}   # 10.1 flag text
TIMING_SLIP_LAG_DAYS = 10
TIMING_SLIP_SCHEDULE_DAYS = 7
REGULATOR_SCAN_DAYS = 90
FALSIFIER_METRICS = ("revenue_growth_yoy", "operating_margin", "net_income", "operating_cash_flow",
                     "free_cash_flow", "net_debt", "cash", "diluted_shares", "dividends_paid",
                     "accruals_to_assets", "cash_conversion", "not_checkable")   # same list as the schema enum
EVENT_SOURCES = {"cms_coverage": True, "fedreg": True, "openfda": True, "sec_8k_scan": True,
                 "cpsc": False,           # on only on the owner's yes (OPEN-QUESTIONS Q11)
                 "catastrophe": False}    # optional insurer line (Q12)
EVENTS_TIME_BUDGET_S = 120
EVENTS_HOST_GAP_S = 1.0
EVENTS_WINDOW_DAYS = 90
EVENTS_MAX_LINES = 3
RECORD_URL_PREFIXES = ("https://www.cms.gov/medicare-coverage-database/",
                       "https://www.federalregister.gov/documents/",
                       "https://www.cpsc.gov/Recalls/",
                       # FDA's recall database page for one product record; checked live 2026-12-30
                       # (id 220303 loads and shows recall number Z-2574-2026).
                       "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfRES/res.cfm?id=")
NHC_STORMS_URL = "https://www.nhc.noaa.gov/CurrentStorms.json"   # milestone 6 confirms it live
OPENFEMA_CREDIT = ("This product uses the Federal Emergency Management Agency's OpenFEMA API, "
                   "but is not endorsed by FEMA.")          # required wording (10.5)
FIRM_RULES = {"thin_min_usable": 3, "thin_contested": 2, "mixed_one_apart": 2, "mixed_dropped_share": 1 / 3}
AGREE_HIGH = 67
AGREE_LOW = 33
READ_LEAN = 0.5
LEDGER_MIN_NIGHTS = 10
LEDGER_ROWS = 10
MONITOR_READS = 20                   # the night monitors look at the trailing 20 full reads (7.4)
MONITOR_MIN_READS = 10               # under this many reads a share or a correlation raises no alert
BEAR_CONCEDED_ALERT = 0.70
SWAP_DISAGREEMENT_ALERT = 0.20
Q_VS_COMPOSITE_ALERT = 0.8
Q_VS_LENGTH_ALERT = 0.5
PRIOR_CORR_ALERT = 0.6
POSITION_EFFECT_ALERT = 0.3
FALSIFIER_NOT_CHECKABLE_ALERT = 0.5
