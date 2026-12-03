# Morning Brief - Thursday 03 December 2026, 02:20

Written automatically after each run. Newest state only - the full
history is in `NIGHTLY_LOG.md`.

## At a glance

| | |
|---|---|
| Data run (2 AM) | **refused by its publish gates (published-claims check failed)** - last ran today |
| Code session (latest) | **held back by its gates, and that work has since reached main** - last ran today |
| Dashboard data from | 2026-12-02 02:00 |
| Stocks scored | 499 |
| With a price | 499/499 |
| With an analyst target | 497/499 |
| Top 5 | EXPE, APA, VLO, SNDK, EG |
| Ranking's lean on growth | -0.021 (within the review's +-0.05 band; 2026-10-13 read -0.009) |
| Shipped to readers | 15 commit(s) changed what a reader sees, 0 methodology change(s), in the last 7 days |
| Evidence for weight changes | 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 158 rows across all horizons), newest 1m run date 2026-10-30 (34 days ago, bound 40) |
| Context signals | up to 1 effective observations of 8 needed. Not enough for a t-statistic yet. |
| Inputs vs SEC filings | total assets 459/459 within 0.5%; operating cash flow 445/446 within 0.5%; net income 433/457 within 0.5%; market value 452/487 within 5%; 23 scored a quarter behind a filing over 30 days old; 1 with no filing in the cache for 165 days; filings cached 7 days ago |
| Top 25, worth a look | EXPE (#1: equity 6.2% of assets); HST (#2: net income 1.29x after-tax operating income); PSX (#9: net income 1.28x after-tax operating income); DXCM (#13: operating cash flow 36% off the filing); CF (#25: net income 15% off the filing) |
| Data run timing | **17 min** total; slowest `fetch.tickers` 546 s, `context.sec_insider` 158 s, `snapshot` 140 s; 0 tickers rate-limited |
| Code-session login | 2026-12-30 20:32 (27 days) |
| Context coverage | options usable 469/499 (30 quotes-closed) - insider from SEC 499/499 - earnings variability 440 |

## Coming up

Dates the project has committed to. A past-due line stays until the session that
does it deletes it from `COMING_UP` in `scripts/write_brief.py`.

- 2026-12-04 (in 1 day) - The expected move's first one-month reading: readings before 2026-11-04 recorded no price and are excluded, not spliced. (The ATM volatility and the skew restart under our own construction from the 2026-11-27 log - see 2026-12-28.) `METHODOLOGY_CHANGELOG.md`
- 2026-12-15 (in 12 days) - Decide the year-to-date-column proposal (score a stock on the filed twelve months when its operating cash flow provably counts part of a year twice): re-run `research/measurements/2026-11-17-ytd-signature-history.py`; section 7's four conditions were written before any further page was read. Its status line reads WAITING, not OPEN, until then. `research/2026-11-17-ytd-in-a-quarterly-column.md`
- 2026-12-15 (in 12 days) - Re-run the filing cross-check's range table over the runs from 2026-11-18 (`research/measurements/2026-11-17-filing-crosscheck-range.py`); promote total assets, equity and operating cash flow to a gate at 25 only if each stayed <= 5 on every one. The 2026-11-16 re-run was NOT met (operating cash flow 10; section 6). Read section 7 first: the check cannot see 20 companies whose filings the SEC's record stopped carrying, and the rule is unchanged by that. `research/2026-10-14-yahoo-vs-sec.md`

## Things that needed attention

- The regenerated artifacts contradict claims this project asserts about them.
- Refusing to publish. The live site keeps the last good version.
- Run discarded: published-claims check failed - fix the generator, not the file.
- BASELINE main was RED on arrival: 150 pre-existing failure(s). The session did not cause these:
- tests/test_context_layer.py::test_context_log_writes_one_file_per_date
- tests/test_context_layer.py::test_context_log_takes_the_gics_sector_from_the_scored_table
- tests/test_context_layer.py::test_every_price_is_downloaded_whole_and_the_cache_is_never_spliced_on
- tests/test_context_layer.py::test_a_split_between_two_runs_is_not_a_loss
- tests/test_context_layer.py::test_a_hole_in_the_download_is_filled_only_from_a_cache_on_the_same_basis
- tests/test_context_layer.py::test_a_failed_download_keeps_the_cache
- tests/test_context_layer.py::test_a_pick_that_stopped_trading_is_priced_from_the_record_until_it_stopped
- tests/test_context_layer_claims.py::test_every_number_the_panel_shows_is_logged
- tests/test_context_layer_claims.py::test_a_mid_session_run_does_not_replace_the_log
- tests/test_context_layer_claims.py::test_an_evening_run_still_records
- tests/test_context_layer_claims.py::test_the_committed_logs_hold_closes_only
- tests/test_dashboard_printed_figures.py::test_the_snapshot_prints_net_income_growth_and_days_to_cover_from_the_runs_own_fetch
- tests/test_dead_badges.py::test_the_caveat_column_is_absent_from_the_scored_output
- tests/test_context_eval.py::test_a_planted_signal_is_found
- tests/test_context_eval.py::test_overlapping_days_count_once
- tests/test_context_eval.py::test_stale_option_readings_are_not_evaluated
- tests/test_context_eval.py::test_no_record_yet_is_said_plainly
- tests/test_context_eval.py::test_the_logs_own_closes_do_not_reach_the_record
- tests/test_context_eval.py::test_the_ic_is_the_rank_correlation_with_the_panels_return
- tests/test_context_eval.py::test_a_panel_that_is_missing_or_behind_writes_nothing
- tests/test_evidence_integrity.py::TestHorizonAwareReprocessing::test_one_month_return_is_filled_in_later
- tests/test_evidence_integrity.py::TestHorizonAwareReprocessing::test_revisiting_does_not_duplicate_rows
- tests/test_evidence_integrity.py::TestHorizonAwareReprocessing::test_a_fully_processed_date_is_not_refetched
- tests/test_evidence_integrity.py::TestHorizonAwareReprocessing::test_price_window_is_bounded_by_the_horizon
- tests/test_evidence_integrity.py::TestSnapshotDeduplication::test_four_runs_on_one_day_produce_one_observation
- tests/test_evidence_integrity.py::TestSnapshotDeduplication::test_weekend_snapshots_are_not_processed
- tests/test_evidence_integrity.py::TestLiveICAccrual::test_recording_a_snapshot_advances_the_ic_series
- tests/test_evidence_integrity.py::TestHorizonEndClose::test_a_frame_ending_the_day_before_the_end_leaves_the_horizon_unfilled
- tests/test_evidence_integrity.py::TestHorizonEndClose::test_a_recorded_horizon_is_not_rewritten_by_a_later_pass
- tests/test_evidence_integrity.py::TestEntryCloseOnAHoliday::test_good_friday_enters_at_mondays_close_through_the_whole_pass
- tests/test_evidence_integrity.py::TestPriceCacheCompleteness::test_a_complete_window_is_cached
- tests/test_evidence_integrity.py::TestPriceCacheCompleteness::test_a_truncated_cache_file_is_refetched
- tests/test_evidence_integrity.py::TestPriceCacheCompleteness::test_a_complete_cache_file_is_served
- tests/test_capex_lease_note.py::test_the_published_payload_agrees_with_the_filings
- tests/test_backtest_v2.py::test_the_cached_history_reproduces_the_live_fetch_exactly
- tests/test_backtest_v2.py::test_a_month_without_a_cached_universe_is_skipped_and_said
- tests/test_integration.py::TestRunContext::test_save_artifact
- tests/test_improvement_engine.py::TestRecordSnapshot::test_creates_parquet
- tests/test_improvement_engine.py::TestRecordSnapshot::test_portfolio_membership_marked
- tests/test_improvement_engine.py::TestRecordSnapshot::test_no_portfolio
- tests/test_improvement_engine.py::TestRecordSnapshot::test_records_dispersion
- tests/test_investor_profiles.py::test_each_profile_is_what_the_preset_would_publish
- tests/test_metric_lineage.py::test_a_regenerated_page_attaches_the_uncapped_figure_to_the_stock
- tests/test_input_churn.py::test_build_history_carries_ch_into_the_payload
- tests/test_one_observation_per_run_date.py::test_a_second_snapshot_for_a_date_supersedes_the_first
- tests/test_one_observation_per_run_date.py::test_snapshots_for_other_dates_survive
- tests/test_one_observation_per_run_date.py::test_the_file_count_equals_the_number_of_distinct_dates
- tests/test_one_observation_per_run_date.py::test_the_surviving_snapshot_is_the_one_that_was_written_last
- tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-26-Mon]
- tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-27-Tue]
- tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-28-Wed]
- tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-29-Thu]
- tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-30-Fri]
- tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-31-Sat]
- tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-11-01-Sun]
- tests/test_forward_return_download_skip.py::test_the_skip_reads_the_earliest_due_end_not_the_latest[2026-07-29-2026-10-27]
- tests/test_forward_return_download_skip.py::test_the_skip_reads_the_earliest_due_end_not_the_latest[2026-07-27-2026-10-26]
- tests/test_forward_returns_lost_tickers.py::test_a_renamed_stock_is_priced_under_its_new_symbol
- tests/test_forward_returns_lost_tickers.py::test_a_stock_that_stopped_trading_is_held_at_its_last_recorded_close
- tests/test_forward_returns_lost_tickers.py::test_no_position_is_held_without_an_observed_entry
- tests/test_forward_returns_lost_tickers.py::test_a_stock_still_in_the_universe_is_never_filled
- tests/test_forward_returns_lost_tickers.py::test_a_renamed_stock_whose_new_symbol_is_missing_is_not_held_as_cash
- tests/test_forward_returns_lost_tickers.py::test_the_stayers_are_unchanged
- tests/test_per_band_gates.py::TestRunSizeBands::test_a_run_without_the_column_reads_as_unknown
- tests/test_per_band_gates.py::TestRunSizeBands::test_an_all_blank_column_reads_as_unknown
- tests/test_per_band_gates.py::TestRunSizeBands::test_the_bands_are_returned_per_ticker
- tests/test_per_band_gates.py::TestRunSizeBands::test_a_partly_blank_column_keeps_the_rows_that_have_one
- tests/test_golden.py::test_golden_file
- tests/test_metric_evolution.py::TestSnapshotExtension::test_snapshot_includes_pct_cols
- tests/test_rehearse_publish.py::test_a_ticker_trial_is_never_mistaken_for_the_universe
- tests/test_positive_control.py::test_the_arm_is_named_by_content_because_content_hash_cannot_see_it
- tests/test_positive_control.py::test_months_outside_the_registered_window_are_dropped
- tests/test_history.py::test_snapshot_index_keeps_one_file_per_date
- tests/test_history.py::test_degraded_run_is_excluded
- tests/test_history.py::test_run_after_a_degraded_run_is_compared_to_the_last_good_one
- tests/test_history.py::test_duplicate_run_is_excluded
- tests/test_history.py::test_degraded_first_run_does_not_reject_the_whole_series
- tests/test_history.py::test_every_exclusion_is_reported_with_a_reason
- tests/test_history.py::test_frame_without_required_columns_is_excluded
- tests/test_history.py::test_up_to_date_truncates_rather_than_mixing_eras
- tests/test_history.py::test_build_history_is_unavailable_with_fewer_than_two_runs
- tests/test_history.py::test_build_history_shape
- tests/test_history.py::test_series_is_restricted_to_the_current_universe
- tests/test_history.py::test_a_name_that_left_keeps_only_its_last_rank_and_date
- tests/test_published_claims_gate.py::test_the_listed_modules_collect
- tests/test_history.py::test_new_ticker_is_marked_rather_than_shown_as_a_mover
- tests/test_history.py::test_rank_delta_sign_means_moved_up_the_table
- tests/test_history.py::test_live_run_is_appended_when_not_yet_in_the_snapshot_dir
- tests/test_history.py::test_live_run_is_not_duplicated_when_already_on_disk
- tests/test_history.py::test_the_published_run_defines_its_own_dates_point
- tests/test_history.py::test_movers_report_the_full_count_even_when_the_list_is_capped
- tests/test_history.py::test_movers_exclude_moves_below_the_material_threshold
- tests/test_run_fingerprint.py::test_the_generator_publishes_the_fingerprint_it_reads
- tests/test_history.py::test_lookback_is_skipped_when_no_run_is_old_enough
- tests/test_history.py::test_lookback_picks_the_run_nearest_a_month_back
- tests/test_history.py::test_category_deltas_answer_what_changed
- tests/test_same_day_rerun.py::test_the_premise_the_cache_cannot_carry_the_bank_flag
- tests/test_same_day_rerun.py::test_the_rehearsal_skips_a_run_that_fetched_nothing
- tests/test_same_day_rerun.py::test_a_newer_run_that_fetched_is_still_chosen
- tests/test_run_health.py::TestMetricAvailability::test_a_weighted_metric_lost_by_the_universe_discards_the_run
- tests/test_run_health.py::TestMetricAvailability::test_an_unweighted_metric_is_reported_and_published
- tests/test_run_health.py::TestMetricAvailability::test_one_stock_losing_a_metric_is_not_a_source_event
- tests/test_run_health.py::TestMetricAvailability::test_a_metric_regained_by_the_universe_does_not_discard_the_run
- tests/test_history.py::test_real_snapshots_exclude_the_known_degraded_run
- tests/test_run_health.py::TestMetricAvailability::test_cannot_read_the_weights_is_a_note_not_a_failure
- tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_this_runs_snapshot_is_compared
- tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_a_newest_snapshot_from_an_earlier_day_cannot_be_evaluated
- tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_a_same_day_snapshot_from_another_run_cannot_be_evaluated
- tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_the_first_ever_snapshot_is_this_runs_and_passes
- tests/test_sec_crosscheck.py::test_the_note_says_how_old_the_sec_cache_is
- tests/test_sec_crosscheck.py::test_a_cache_that_stopped_refreshing_calls_attention_but_does_not_fail
- tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_a_run_that_records_no_snapshot_by_design_is_a_note
- tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_main_exits_2_when_the_snapshot_is_missing
- tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_main_passes_on_a_complete_run
- tests/test_sec_fundamentals.py::test_a_partial_refresh_never_replaces_a_complete_cache
- tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_a_real_failure_still_exits_1
- tests/test_sec_fundamentals.py::test_a_subset_run_never_rewrites_the_cache
- tests/test_share_classes_page.py::test_the_price_gap_is_the_only_valuation_difference
- tests/test_sec_fundamentals.py::test_a_combined_filing_is_read_from_the_co_registrant_that_holds_it
- tests/test_sec_fundamentals.py::test_a_filing_the_listed_company_does_not_lead_is_not_followed
- tests/test_sec_fundamentals.py::test_a_company_filing_alone_is_left_as_it_is_and_named
- tests/test_sec_fundamentals.py::test_a_company_with_no_gap_costs_one_request
- tests/test_sec_fundamentals.py::test_a_failed_follow_up_keeps_the_companys_own_facts
- tests/test_special_item_note.py::test_the_published_payload_agrees_with_the_filings
- tests/test_snapshot_run_time.py::test_the_snapshot_records_the_run_start_with_its_offset
- tests/test_snapshot_run_time.py::test_a_naive_start_is_stamped_with_this_machines_offset
- tests/test_snapshot_run_time.py::test_without_a_start_time_the_snapshot_is_as_before
- tests/test_snapshot_run_time.py::test_a_recorded_evening_run_is_read_as_after_the_close
- tests/test_snapshot_run_time.py::test_the_backfill_records_each_runs_own_start
- tests/test_review_cadence.py::test_the_published_turnover_is_the_snapshots_own
- tests/test_history.py::test_real_snapshots_produce_a_usable_history
- tests/test_track_record_claims.py::test_a_run_that_saw_its_own_close_enters_at_the_next_close
- tests/test_track_record_claims.py::test_a_run_made_before_the_close_enters_at_that_close
- tests/test_track_record_claims.py::test_a_settled_late_run_does_not_depend_on_restated_prices
- tests/test_track_record_claims.py::test_a_snapshot_with_no_recorded_prices_is_named_as_untimed
- tests/test_track_record_claims.py::test_a_recorded_start_time_after_the_close_enters_at_the_next_close
- tests/test_track_record_claims.py::test_a_recorded_start_time_before_the_close_overrides_the_prices
- tests/test_track_record_claims.py::test_a_snapshot_without_a_start_time_keeps_the_price_inference
- tests/test_track_record_claims.py::test_a_snapshot_with_a_start_time_is_not_untimed
- tests/test_unscored_members.py::test_the_run_s_own_failed_list_is_published_with_names
- tests/test_unscored_members.py::test_a_ticker_the_table_carries_is_never_listed
- tests/test_v2_data_fixes.py::test_load_facts_without_the_side_file_is_not_an_error
- tests/test_v2_data_fixes.py::test_load_facts_concatenates_the_side_file
- tests/test_v2_data_fixes.py::test_each_admitted_rename_names_a_company_in_todays_universe[BFB-BF-B]
- tests/test_v2_data_fixes.py::test_each_admitted_rename_names_a_company_in_todays_universe[MHP-SPGI]
- tests/test_v2_data_fixes.py::test_each_admitted_rename_names_a_company_in_todays_universe[SAI-LDOS]
- tests/test_v2_experiments.py::test_the_fingerprint_covers_the_records_contents_not_only_their_members
- tests/test_ytd_column_note.py::test_the_published_payload_agrees_with_the_filings
- test_screener.py::TestCacheRoundTrip::test_parquet_roundtrip
- test_screener.py::TestFullPipeline::test_end_to_end
- BASELINE fixing a red main outranks the day's focus - gate 1 below will refuse the merge until it is green.
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-12-02_130001-midday.baseline.txt
- GATE 1 tests: FAIL (ERROR tests/test_size_bands.py::test_grouping_the_composite_by_one_band_is_the_ungrouped_rank ERROR tests/test_size_bands.py::test_the_composite_percentile_would_move_on_a_two_band_split 150 failed, 4450 passed, 1 skipped, 370 warnings, 5 errors in 244.42s (0:04:04))
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-12-02_130001-midday.gate1.txt
- GATE 1 attribution: 0 new, 150 inherited from a main that was already red.
- inherited: tests/test_context_layer.py::test_context_log_writes_one_file_per_date
- inherited: tests/test_context_layer.py::test_context_log_takes_the_gics_sector_from_the_scored_table
- inherited: tests/test_context_layer.py::test_every_price_is_downloaded_whole_and_the_cache_is_never_spliced_on
- inherited: tests/test_context_layer.py::test_a_split_between_two_runs_is_not_a_loss
- inherited: tests/test_context_layer.py::test_a_hole_in_the_download_is_filled_only_from_a_cache_on_the_same_basis
- inherited: tests/test_context_layer.py::test_a_failed_download_keeps_the_cache
- inherited: tests/test_context_layer.py::test_a_pick_that_stopped_trading_is_priced_from_the_record_until_it_stopped
- inherited: tests/test_context_layer_claims.py::test_every_number_the_panel_shows_is_logged
- inherited: tests/test_context_layer_claims.py::test_a_mid_session_run_does_not_replace_the_log
- inherited: tests/test_context_layer_claims.py::test_an_evening_run_still_records
- inherited: tests/test_context_layer_claims.py::test_the_committed_logs_hold_closes_only
- inherited: tests/test_dashboard_printed_figures.py::test_the_snapshot_prints_net_income_growth_and_days_to_cover_from_the_runs_own_fetch
- inherited: tests/test_dead_badges.py::test_the_caveat_column_is_absent_from_the_scored_output
- inherited: tests/test_context_eval.py::test_a_planted_signal_is_found
- inherited: tests/test_context_eval.py::test_overlapping_days_count_once
- inherited: tests/test_context_eval.py::test_stale_option_readings_are_not_evaluated
- inherited: tests/test_context_eval.py::test_no_record_yet_is_said_plainly
- inherited: tests/test_context_eval.py::test_the_logs_own_closes_do_not_reach_the_record
- inherited: tests/test_context_eval.py::test_the_ic_is_the_rank_correlation_with_the_panels_return
- inherited: tests/test_context_eval.py::test_a_panel_that_is_missing_or_behind_writes_nothing
- inherited: tests/test_evidence_integrity.py::TestHorizonAwareReprocessing::test_one_month_return_is_filled_in_later
- inherited: tests/test_evidence_integrity.py::TestHorizonAwareReprocessing::test_revisiting_does_not_duplicate_rows
- inherited: tests/test_evidence_integrity.py::TestHorizonAwareReprocessing::test_a_fully_processed_date_is_not_refetched
- inherited: tests/test_evidence_integrity.py::TestHorizonAwareReprocessing::test_price_window_is_bounded_by_the_horizon
- inherited: tests/test_evidence_integrity.py::TestSnapshotDeduplication::test_four_runs_on_one_day_produce_one_observation
- inherited: tests/test_evidence_integrity.py::TestSnapshotDeduplication::test_weekend_snapshots_are_not_processed
- inherited: tests/test_evidence_integrity.py::TestLiveICAccrual::test_recording_a_snapshot_advances_the_ic_series
- inherited: tests/test_evidence_integrity.py::TestHorizonEndClose::test_a_frame_ending_the_day_before_the_end_leaves_the_horizon_unfilled
- inherited: tests/test_evidence_integrity.py::TestHorizonEndClose::test_a_recorded_horizon_is_not_rewritten_by_a_later_pass
- inherited: tests/test_evidence_integrity.py::TestEntryCloseOnAHoliday::test_good_friday_enters_at_mondays_close_through_the_whole_pass
- inherited: tests/test_evidence_integrity.py::TestPriceCacheCompleteness::test_a_complete_window_is_cached
- inherited: tests/test_evidence_integrity.py::TestPriceCacheCompleteness::test_a_truncated_cache_file_is_refetched
- inherited: tests/test_evidence_integrity.py::TestPriceCacheCompleteness::test_a_complete_cache_file_is_served
- inherited: tests/test_capex_lease_note.py::test_the_published_payload_agrees_with_the_filings
- inherited: tests/test_backtest_v2.py::test_the_cached_history_reproduces_the_live_fetch_exactly
- inherited: tests/test_backtest_v2.py::test_a_month_without_a_cached_universe_is_skipped_and_said
- inherited: tests/test_integration.py::TestRunContext::test_save_artifact
- inherited: tests/test_improvement_engine.py::TestRecordSnapshot::test_creates_parquet
- inherited: tests/test_improvement_engine.py::TestRecordSnapshot::test_portfolio_membership_marked
- inherited: tests/test_improvement_engine.py::TestRecordSnapshot::test_no_portfolio
- inherited: tests/test_improvement_engine.py::TestRecordSnapshot::test_records_dispersion
- inherited: tests/test_investor_profiles.py::test_each_profile_is_what_the_preset_would_publish
- inherited: tests/test_metric_lineage.py::test_a_regenerated_page_attaches_the_uncapped_figure_to_the_stock
- inherited: tests/test_one_observation_per_run_date.py::test_a_second_snapshot_for_a_date_supersedes_the_first
- inherited: tests/test_one_observation_per_run_date.py::test_snapshots_for_other_dates_survive
- inherited: tests/test_one_observation_per_run_date.py::test_the_file_count_equals_the_number_of_distinct_dates
- inherited: tests/test_one_observation_per_run_date.py::test_the_surviving_snapshot_is_the_one_that_was_written_last
- inherited: tests/test_input_churn.py::test_build_history_carries_ch_into_the_payload
- inherited: tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-26-Mon]
- inherited: tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-27-Tue]
- inherited: tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-28-Wed]
- inherited: tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-29-Thu]
- inherited: tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-30-Fri]
- inherited: tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-10-31-Sat]
- inherited: tests/test_forward_return_download_skip.py::test_skipping_changes_no_output_only_the_downloads[2026-11-01-Sun]
- inherited: tests/test_forward_return_download_skip.py::test_the_skip_reads_the_earliest_due_end_not_the_latest[2026-07-29-2026-10-27]
- inherited: tests/test_forward_return_download_skip.py::test_the_skip_reads_the_earliest_due_end_not_the_latest[2026-07-27-2026-10-26]
- inherited: tests/test_forward_returns_lost_tickers.py::test_a_renamed_stock_is_priced_under_its_new_symbol
- inherited: tests/test_forward_returns_lost_tickers.py::test_a_stock_that_stopped_trading_is_held_at_its_last_recorded_close
- inherited: tests/test_forward_returns_lost_tickers.py::test_no_position_is_held_without_an_observed_entry
- inherited: tests/test_forward_returns_lost_tickers.py::test_a_stock_still_in_the_universe_is_never_filled
- inherited: tests/test_forward_returns_lost_tickers.py::test_a_renamed_stock_whose_new_symbol_is_missing_is_not_held_as_cash
- inherited: tests/test_forward_returns_lost_tickers.py::test_the_stayers_are_unchanged
- inherited: tests/test_golden.py::test_golden_file
- inherited: tests/test_positive_control.py::test_the_arm_is_named_by_content_because_content_hash_cannot_see_it
- inherited: tests/test_positive_control.py::test_months_outside_the_registered_window_are_dropped
- inherited: tests/test_history.py::test_snapshot_index_keeps_one_file_per_date
- inherited: tests/test_history.py::test_degraded_run_is_excluded
- inherited: tests/test_history.py::test_run_after_a_degraded_run_is_compared_to_the_last_good_one
- inherited: tests/test_per_band_gates.py::TestRunSizeBands::test_a_run_without_the_column_reads_as_unknown
- inherited: tests/test_history.py::test_duplicate_run_is_excluded
- inherited: tests/test_per_band_gates.py::TestRunSizeBands::test_an_all_blank_column_reads_as_unknown
- inherited: tests/test_history.py::test_degraded_first_run_does_not_reject_the_whole_series
- inherited: tests/test_per_band_gates.py::TestRunSizeBands::test_the_bands_are_returned_per_ticker
- inherited: tests/test_history.py::test_every_exclusion_is_reported_with_a_reason
- inherited: tests/test_per_band_gates.py::TestRunSizeBands::test_a_partly_blank_column_keeps_the_rows_that_have_one
- inherited: tests/test_history.py::test_frame_without_required_columns_is_excluded
- inherited: tests/test_history.py::test_up_to_date_truncates_rather_than_mixing_eras
- inherited: tests/test_run_fingerprint.py::test_the_generator_publishes_the_fingerprint_it_reads
- inherited: tests/test_history.py::test_build_history_is_unavailable_with_fewer_than_two_runs
- inherited: tests/test_history.py::test_build_history_shape
- inherited: tests/test_run_health.py::TestMetricAvailability::test_a_weighted_metric_lost_by_the_universe_discards_the_run
- inherited: tests/test_history.py::test_series_is_restricted_to_the_current_universe
- inherited: tests/test_run_health.py::TestMetricAvailability::test_an_unweighted_metric_is_reported_and_published
- inherited: tests/test_history.py::test_a_name_that_left_keeps_only_its_last_rank_and_date
- inherited: tests/test_run_health.py::TestMetricAvailability::test_one_stock_losing_a_metric_is_not_a_source_event
- inherited: tests/test_history.py::test_new_ticker_is_marked_rather_than_shown_as_a_mover
- inherited: tests/test_run_health.py::TestMetricAvailability::test_a_metric_regained_by_the_universe_does_not_discard_the_run
- inherited: tests/test_history.py::test_rank_delta_sign_means_moved_up_the_table
- inherited: tests/test_run_health.py::TestMetricAvailability::test_cannot_read_the_weights_is_a_note_not_a_failure
- inherited: tests/test_history.py::test_live_run_is_appended_when_not_yet_in_the_snapshot_dir
- inherited: tests/test_history.py::test_live_run_is_not_duplicated_when_already_on_disk
- inherited: tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_this_runs_snapshot_is_compared
- inherited: tests/test_history.py::test_the_published_run_defines_its_own_dates_point
- inherited: tests/test_published_claims_gate.py::test_the_listed_modules_collect
- inherited: tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_a_newest_snapshot_from_an_earlier_day_cannot_be_evaluated
- inherited: tests/test_history.py::test_movers_report_the_full_count_even_when_the_list_is_capped
- inherited: tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_a_same_day_snapshot_from_another_run_cannot_be_evaluated
- inherited: tests/test_rehearse_publish.py::test_a_ticker_trial_is_never_mistaken_for_the_universe
- inherited: tests/test_history.py::test_movers_exclude_moves_below_the_material_threshold
- inherited: tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_the_first_ever_snapshot_is_this_runs_and_passes
- inherited: tests/test_history.py::test_lookback_is_skipped_when_no_run_is_old_enough
- inherited: tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_a_run_that_records_no_snapshot_by_design_is_a_note
- inherited: tests/test_history.py::test_lookback_picks_the_run_nearest_a_month_back
- inherited: tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_main_exits_2_when_the_snapshot_is_missing
- inherited: tests/test_history.py::test_category_deltas_answer_what_changed
- inherited: tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_main_passes_on_a_complete_run
- inherited: tests/test_run_health.py::TestTheSnapshotIsThisRuns::test_a_real_failure_still_exits_1
- inherited: tests/test_sec_crosscheck.py::test_the_note_says_how_old_the_sec_cache_is
- inherited: tests/test_sec_crosscheck.py::test_a_cache_that_stopped_refreshing_calls_attention_but_does_not_fail
- inherited: tests/test_sec_fundamentals.py::test_a_partial_refresh_never_replaces_a_complete_cache
- inherited: tests/test_sec_fundamentals.py::test_a_subset_run_never_rewrites_the_cache
- inherited: tests/test_sec_fundamentals.py::test_a_combined_filing_is_read_from_the_co_registrant_that_holds_it
- inherited: tests/test_sec_fundamentals.py::test_a_filing_the_listed_company_does_not_lead_is_not_followed
- inherited: tests/test_sec_fundamentals.py::test_a_company_filing_alone_is_left_as_it_is_and_named
- inherited: tests/test_sec_fundamentals.py::test_a_company_with_no_gap_costs_one_request
- inherited: tests/test_sec_fundamentals.py::test_a_failed_follow_up_keeps_the_companys_own_facts
- inherited: tests/test_share_classes_page.py::test_the_price_gap_is_the_only_valuation_difference
- inherited: tests/test_history.py::test_real_snapshots_exclude_the_known_degraded_run
- inherited: tests/test_same_day_rerun.py::test_the_premise_the_cache_cannot_carry_the_bank_flag
- inherited: tests/test_same_day_rerun.py::test_the_rehearsal_skips_a_run_that_fetched_nothing
- inherited: tests/test_same_day_rerun.py::test_a_newer_run_that_fetched_is_still_chosen
- inherited: tests/test_review_cadence.py::test_the_published_turnover_is_the_snapshots_own
- inherited: tests/test_history.py::test_real_snapshots_produce_a_usable_history
- inherited: tests/test_track_record_claims.py::test_a_recorded_start_time_after_the_close_enters_at_the_next_close
- inherited: tests/test_track_record_claims.py::test_a_recorded_start_time_before_the_close_overrides_the_prices
- inherited: tests/test_track_record_claims.py::test_a_snapshot_without_a_start_time_keeps_the_price_inference
- inherited: tests/test_track_record_claims.py::test_a_snapshot_with_a_start_time_is_not_untimed
- inherited: tests/test_unscored_members.py::test_the_run_s_own_failed_list_is_published_with_names
- inherited: tests/test_unscored_members.py::test_a_ticker_the_table_carries_is_never_listed
- inherited: tests/test_v2_data_fixes.py::test_load_facts_without_the_side_file_is_not_an_error
- inherited: tests/test_v2_data_fixes.py::test_load_facts_concatenates_the_side_file
- inherited: tests/test_v2_data_fixes.py::test_each_admitted_rename_names_a_company_in_todays_universe[BFB-BF-B]
- inherited: tests/test_v2_data_fixes.py::test_each_admitted_rename_names_a_company_in_todays_universe[MHP-SPGI]
- inherited: tests/test_v2_data_fixes.py::test_each_admitted_rename_names_a_company_in_todays_universe[SAI-LDOS]
- inherited: tests/test_track_record_claims.py::test_a_run_that_saw_its_own_close_enters_at_the_next_close
- inherited: tests/test_track_record_claims.py::test_a_run_made_before_the_close_enters_at_that_close
- inherited: tests/test_track_record_claims.py::test_a_settled_late_run_does_not_depend_on_restated_prices
- inherited: tests/test_track_record_claims.py::test_a_snapshot_with_no_recorded_prices_is_named_as_untimed
- inherited: tests/test_metric_evolution.py::TestSnapshotExtension::test_snapshot_includes_pct_cols
- inherited: tests/test_v2_experiments.py::test_the_fingerprint_covers_the_records_contents_not_only_their_members
- inherited: tests/test_ytd_column_note.py::test_the_published_payload_agrees_with_the_filings
- inherited: test_screener.py::TestCacheRoundTrip::test_parquet_roundtrip
- inherited: test_screener.py::TestFullPipeline::test_end_to_end
- inherited: tests/test_snapshot_run_time.py::test_the_snapshot_records_the_run_start_with_its_offset
- inherited: tests/test_snapshot_run_time.py::test_a_naive_start_is_stamped_with_this_machines_offset
- inherited: tests/test_snapshot_run_time.py::test_without_a_start_time_the_snapshot_is_as_before
- inherited: tests/test_snapshot_run_time.py::test_a_recorded_evening_run_is_read_as_after_the_close
- inherited: tests/test_snapshot_run_time.py::test_the_backfill_records_each_runs_own_start
- inherited: tests/test_special_item_note.py::test_the_published_payload_agrees_with_the_filings
- GATE 5 publish rehearsal: FAIL ( - Missing optional dependency 'fastparquet'. fastparquet is required for parquet support. Use pip or conda to install fastparquet.)
- full output: C:\Users\smitc\OneDrive\Documents\Screener\logs\nightly-2026-12-02_130001-midday.gate5.txt
- SHIP GATES FAILED: tests, publish-rehearsal. Not merging.
- Work pushed to nightly/2026-12-02-2 for inspection. origin/main verified clean (reverted if the earlier push had reached it).
- Run finished with failing gates - see above.

## What changed in the repo

- `0d5ad5f NIGHTLY_LOG 2026-12-02 (22:45): the gates as they actually ran - gate 5's wrapper was interrupted, its halves passed separately`
- `cc557cd NIGHTLY_LOG 2026-12-02 (owner-run, 22:45): the held-back sessions merged; the parquet block was not in effect tonight`
- `929ef8f brief: code session 2026-12-02-midday`
- `b635d22 NIGHTLY_LOG 2026-12-02 (13:00): second reader on share-count 9c; parquet still blocked`
- `3fdb91e Share-count note 9e: second reader on Visa's as-converted average - cleared, period rule and 10-K step pinned`
- `b67543b brief: code session 2026-12-02`
- `89eda75 NIGHTLY_LOG 2026-12-02: Smart App Control blocks parquet (owner decision); Visa/Berkshire criteria written`
- `aa5e969 Share-count note section 9: Visa and Berkshire class-level count - source measured, criteria e-k fixed before the build`
- `63401a2 NIGHTLY_LOG 2026-12-02 (owner-run, overnight): the engine's share counts built, months rebuilt, ledger rerun`
- `9b7a35f Research engine rerun on the rebuilt share counts: 32 rows, the answer did not move`
- `74f7e48 brief: data run 2026-12-02`
- `b1f24b9 data: screener run 2026-12-02 - 499 scored, top: EXPE APA VLO SNDK EG`
- `06b919b Share-count note: the four criteria on the rebuilt months - two met, two not, nothing adjusted`
- `191b32d Measurement: the built share-count rule against its four pre-written criteria`
- `0c59bc8 Research engine: the share count is voted on, refereed and put on the filing's own split basis`

## The session's own account

> 2026-12-02 (owner-run, 22:45) - The day's two held-back sessions merged: the parquet block was not in effect tonight (suite 4,643 passed), though Smart App Control still reads "enforcing"
> 
> **Health (rule 8, all five):** last code session ran? **held back by its gates (work kept on its branch, not on main)** - `logs/nightly-2026-12-02_130001-midday.log` (held back by its gates (work kept on its branch, not on main): Run finished with failing gates - see above.). Data loop published? yes - `logs/datarun-2026-12-02_020001.log` (completed; HEALTH: PASS). Evidence base at `1m`: 6 of 8 needed at the 1m horizon (62 rows, but overlapping windows are not independent; 158 rows across all horizons), newest 1m run date 2026-10-30 (33 days ago, bound 40). Priority 0: `allow_auto_apply` **false**. Top open roadmap item: **0.13, The Factor Lab** (age **51 days**; a standing programme, last advanced **7 days** ago per `plan/factor-lab.md` (bound 21)); also open: 0.14 49d. Shipped to readers: 15 commit(s) changed what a reader sees, 1 methodology change(s), in the last 7 days. **Held back by the gates, not on main:** `origin/nightly/2026-12-02-2` (5 commits, newest: NIGHTLY_LOG 2026-12-02 (13:00): second reader on share-count 9c; parquet still blocked); `origin/nightly/2026-12-02` (2 commits, newest: NIGHTLY_LOG 2026-12-02: Smart App Control blocks parquet (owner decision); Visa/Berkshire ) - see prompts/nightly.md, "Work the gates held back".
> 
> **Owner, in chat:** *"ok, how did the runs go last night"*, then, told that both of the day's code
> sessions were held back and the suite was green again, *"Yes, merge it"*.
> `logs/.owner-session` held from 22:49; removed at the end.
> 
> ### Found
> 
> - The 02:00 run published normally (499 scored, HEALTH: PASS, live in 62 s). The 18:00 retry was a
>   no-op, as designed.
> - The 06:00 and 13:00 sessions both ran and both failed gate 1 on **150 inherited failures**: the
>   two entries above this one say why (Windows Smart App Control enforcing; pyarrow's and QuantLib's
>   DLLs refused). Their work stayed on `origin/nightly/2026-12-02` and `-2`.
> - **At 22:38-22:44 the block was not in effect.** `VerifiedAndReputablePolicyState` is still **1**
>   (enforcing), but `QuantLib`, `pyarrow.parquet`, `pyarrow.dataset` and `pyarrow.acero` all import,
>   a month file reads, and the full suite is **4,643 passed, 1 skipped**, no "Application Control"
>   line anywhere in its output. **Why it lifted is not known** - nothing in this folder changed, and
>   nothing ran between 13:16 and 22:38 to say when. It may return. Nothing was done to the setting.
> 
> ### Did
> 
> - Merged `origin/nightly/2026-12-02-2` (which contains `-2026-12-02`): the share-count note's
>   section 9 (Visa and Berkshire - the source measured, criteria e-k fixed before the build) and 9e
>   (the second reader: cleared, two specifications pinned), four measurement scripts, and both
>   sessions' log entries. Prose and read-only scripts; no engine file, so the ledger stays level.
> - `OWNER_FOCUS.md`: the 2026-12-01 item no longer says the build is waiting on the block.
> 
> ### Evidence / research
> 
> - None new. The registry value and the four imports are the measurement.
> 
> ### Methodology changed
> 
> - None.
> 
> ### Ship gates
> 
> - Gate 1: **4,643 passed, 1 skipped** on the merged tree (4 min 35 s). Gate 2: dry run OK. Gate 3:
>   `node --check` on all three payload files OK. Gate 4: clean.
> - **Gate 5 did not print its verdict, and that is stated rather than papered over.**
>   `scripts/rehearse_publish.py --changed-since origin/main` was stopped from outside three times
>   in a row - exit 1, no traceback, no "REHEARSAL" line: once after its page tests had finished
>   (**381 passed**) and the claims gate had begun, once 60% through the page tests, once 18 tests
> ...

---

If a run says **refused by its publish gates** or **held back by its gates**, that is the safety
gates working: the live dashboard was left untouched rather than published with bad data.
`logs/` has the detail, and `ROLLBACK.md` covers undoing anything.

