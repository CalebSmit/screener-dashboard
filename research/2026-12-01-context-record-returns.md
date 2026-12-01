# The context record's returns came from two downloads

2026-12-01, 13:00 session. A measurement fix, not methodology: nothing here reaches a score or the page.
Scripts: `research/measurements/2026-12-01-context-eval-returns.py` (prices) and
`...-context-record-before-after.py` (ICs). No literature: arithmetic.

## What was wrong

`context_eval.daily_ics` measured a signal's one-month return as the close in a later context log over
the close in an earlier one. Each log's close is adjusted as of its own day. Three consequences, read on
the 16 start dates that had closed by 2026-12-01:

1. **A split is a loss.** Sandisk split 8-for-1 on 2026-11-20: -92% to -94% on the seven start dates from
   2026-10-21. A large dividend is a smaller one of the same kind (Costco, 3.2pp on four dates).
2. **A stale close is a return to another day.** Yahoo served Sandisk no close from Nov 20 to 27, so
   the later logs carried its Nov 19 close. In the 2026-11-10 log, 69 closes are Nov 9's and 433 Nov 10's;
   two start dates end there, with 16 and 17 stocks more than 2pp out (Moderna 9pp).
3. **A stale reading is ranked against a return that starts later.**

## What replaced it

Both closes come from the panel `track_record.load_prices` downloads whole each run, just before this
step, on the sessions the two logs describe (the mode of `_ctx_last_date`). No new request. The return is
now total rather than price. A stock with no close on either session, or a reading dated another day,
is left out. If the panel is missing or ends before the newest log's session, nothing is written and the
previous record stands: a failed download must not read as lost evidence. Each log stays as it was written.

## What it changed

Nothing a reader would have acted on. 237 ICs before and after; the 15 signals' means move by at most 0.005,
one day's IC by at most 0.010, and no mean changes sign. Rank correlation is why: one false loss in 500
moves a rank, not the order of the rest. It still mattered to fix before 2026-12-04: the expected move's first
reading uses about 379 stocks, Sandisk is 7th of them, and a record kept for years meets many splits.

## Not fixed here

The signals themselves are read from the logs. On the five runs where Sandisk's history ended early its
trend readings describe Nov 19; they are excluded as start dates, but the page showed them. See the log's Next.
