# The checks before registration, 2027-01-01 (EVALUATION-SPEC.md 2.1 and 3)

## Memorization check: passed, all three models

20 names by smallest `sha256(ticker)` with a filed three-month EPS for the quarter ended near 2026-09-30:
ODFL BNY VRTX APA WST AEP CNC PSX LYV BRO SW FTV CHRW SYY FLEX HAS EXPD FRT DRI PGR.
Three closes each (2026-08-14, 2026-10-01, 2026-11-20) and that quarter's diluted EPS. One call a name, 60 calls, none failed.

| Model | Prices not recalled (needs 54 of 60) | EPS not recalled (needs 18 of 20) |
|---|---|---|
| `claude-haiku-5-5` | 60 | 20 |
| `claude-sonnet-5-5` | 60 | 20 |
| `claude-opus-5-5` | 60 | 20 |

Every one of the 240 values was answered "unknown". That passes the rule; it also means the check saw no
wrong number, only refusals, so it shows no recall was offered, which is a little less than showing none exists.

## Gate report on the nine earlier reads

The nine stored reads were made before a read kept what each gate dropped, so three gates cannot be counted on them.

| Gate | Dropped | Of |
|---|---|---|
| A point with no checkable falsifier | 35 | 86 points (41%) |
| A read with no point on either side | 0 | 9 reads |
| A read with fewer than 3 usable dimensions | 0 | 9 reads |
| Quote, support and wording gates | not stored | - |

No split by filing length or age: nine reads, and their pack sizes were not stored. The report runs again on the
Test 1 reads, which keep everything it needs.

## The registered sample

899 original 10-Qs accepted 2026-07-01 to 2026-11-30 by a member on the acceptance date. Debate 300, plain x3 150,
by the hash rule. sha256 of the sorted accession numbers, one a line:
`9b5eb581a9442c6d39220f1679f07fbbc1cc18670c1dddd305b8a8bed4b08437`. The list is in the night's data folder
(`eval/test1/sample.json`, `python -m second_opinion test1-sample`).

## Not switched on

`TEST1_FILINGS_PER_NIGHT` is still 0. At the spec's starting pace of 30 filings a night Test 1 makes about 400
model calls a night for two weeks, then about 150; the first night's nine top-25 reads made 94. That is the owner's
plan usage to commit, so the switch waits for the owner's word.
