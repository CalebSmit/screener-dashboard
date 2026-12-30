# Proposal, 2026-12-30: check that a filed fiscal year is the year Yahoo's annual lines are on

**Session:** 06:00 scheduled, Wednesday (synthesis). **Written for a second reader**; the author did
not build it. The finding and every measurement are in
`research/2026-12-30-synthesis-the-filings-reader-as-it-has-grown.md` section 4a; this note is the
proposal alone.

## The defect

While the 2026-12-10 revenue switch is on, three things put a **filed** fiscal-year revenue beside
**Yahoo's** fiscal-year lines and assume they are the same year: Beneish (`_beneish_revenue`,
`_beneish_revenue_p` beside Yahoo's receivables, cost of goods, SG&A, assets...; 8 points of Quality),
Piotroski's gross-margin and asset-turnover signals, and the fragment guard ("smaller than its own
profit for the same fiscal year"). Nothing checks it by date.

On the 2026-12-30 run it fails for **one stock, CLX**: the SEC's companyfacts record omits Clorox's
fiscal-2026 10-K (filed 2026-08-07, accession 0000021076-26-000034, present in the submissions record),
so the filed fiscal year is June 2025 while Yahoo's annual lines are June 2026. Beneish -2.456 as
scored against -2.424 with one year's revenue; F-score 3 -> 4 across the switch; at most 1.35 composite
points, at #437 (`research/measurements/2026-12-30-clx-beneish-inputs.py`,
`2026-12-30-filed-vs-yahoo-fiscal-year.py`).

## The proposal

**Proposal status: OPEN** - record the date of Yahoo's annual statement column in the fetch
(`_stmt_date_annual`, display and provenance only) and, while the revenue switch is on, leave a stock's
filed fiscal-year revenue fields empty, with a sentence as the fragment guard has, when its filed latest
fiscal year ends more than `filed_revenue.TOL` (10 days) before that date.

Today it would empty CLX alone. The November year-ends that `nextFiscalYearEnd` flags (CCL, LEN, ADBE)
are excluded by construction, because the rule compares with the column Yahoo served rather than with
Yahoo's calendar; FERG and SKYD are excluded because their Beneish is unchanged across the switch (the
two sources are on the same year).

**For.** A formula that mixes two years is not a year-old figure but a figure of no year, and the
guard's own premise is currently unchecked. The fragment guard already prefers empty to wrong ("left
empty rather than scored on a part").

**Against.** One stock, at most 1.35 composite points, far from the top 25, caused by a gap in the
SEC's data that the page now partly discloses ("figures that need a fiscal year read the latest full
one those filings report" - it does not say the year is a year old). It also empties CLX's 3-year
growth, which is a legitimate if year-old figure; the "Last fiscal year used" route keeps a year-old
statement and says so. It is an engine change, which the publish rehearsal cannot see (it reaches the
claims gate first at 02:00). A narrower form - empty only Beneish's two revenue fields and the two
Piotroski signals - avoids the 3-year growth cost but is a second rule inside two metrics.

**Pre-written criterion if built:** on the first run under it, every stock it empties must be one whose
filed and Yahoo fiscal years differ by about a year by `2026-12-30-filed-vs-yahoo-fiscal-year.py` *and*
whose Yahoo annual column is dated after the filed year; no other stock's Beneish, Piotroski or 3-year
growth may move.

**Reopens by itself** (if refused) when a second scored non-financial stock shows the same mix.
