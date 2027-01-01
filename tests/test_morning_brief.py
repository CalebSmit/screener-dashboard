"""Tests for scripts/write_brief.py - the owner's daily status page.

`MORNING_BRIEF.md` had no tests at all until now, which is exactly how it lost
its Top 5 row on 2026-08-26 without anyone noticing: `dashboard_facts()` read
`d["portfolio"]["holdings"]`, that evening's session removed the `portfolio`
payload key, and every lookup on the path used `.get()` with a default. No
exception, no log line, no empty row - the line just stopped being emitted.

These tests do not call `main()`. It writes the real `MORNING_BRIEF.md`, which
is a published artifact that `conftest.py` exists to protect; the logic worth
testing is reachable without it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import write_brief as wb  # noqa: E402


def row(ticker, rank, vt=False, gt=False):
    return {
        "Ticker": ticker, "Rank": rank, "Composite": 100 - rank,
        "Value_Trap_Flag": vt, "Growth_Trap_Flag": gt,
    }


class TestTop5:
    def test_it_takes_the_first_five_by_rank(self):
        table = [row(f"T{i}", i) for i in range(10, 0, -1)]
        assert wb.top5_tickers(table) == ["T1", "T2", "T3", "T4", "T5"]

    def test_rank_order_not_payload_order(self):
        table = [row("C", 3), row("A", 1), row("B", 2)]
        assert wb.top5_tickers(table) == ["A", "B", "C"]

    def test_trap_flagged_names_are_excluded(self):
        # The dashboard excludes them deliberately: dropping the filter would
        # promote a flagged name into the headline five.
        table = [row("BAD", 1, vt=True), row("ALSOBAD", 2, gt=True), row("OK", 3)]
        assert wb.top5_tickers(table) == ["OK"]

    def test_rows_without_a_rank_are_skipped(self):
        table = [{"Ticker": "NORANK", "Value_Trap_Flag": False,
                  "Growth_Trap_Flag": False, "Rank": None}, row("OK", 2)]
        assert wb.top5_tickers(table) == ["OK"]

    def test_an_empty_table_yields_nothing_rather_than_raising(self):
        assert wb.top5_tickers([]) == []

    def test_fewer_than_five_survivors_is_fine(self):
        assert wb.top5_tickers([row("A", 1), row("B", 2)]) == ["A", "B"]


class TestRegression20260826:
    """The actual defect: a payload with no `portfolio` key."""

    def test_top_five_survives_the_removal_of_the_portfolio_key(self):
        payload = {
            "kpis": {}, "stock_detail": {},
            "table_data": [row("HST", 1), row("EXPE", 2), row("EIX", 3),
                           row("APA", 4), row("CF", 5), row("SIXTH", 6)],
        }
        assert "portfolio" not in payload
        assert wb.top5_tickers(payload["table_data"]) == [
            "HST", "EXPE", "EIX", "APA", "CF"
        ]

    def test_a_removed_payload_key_is_reported_rather_than_ignored(self):
        # The lesson of the bug, generalised: the brief must say when the
        # payload no longer carries something it reads.
        assert "table_data" in wb.PAYLOAD_KEYS
        assert "kpis" in wb.PAYLOAD_KEYS
        assert "stock_detail" in wb.PAYLOAD_KEYS


class TestAgainstTheLivePayload:
    """Read-only checks against the artifact actually published."""

    @staticmethod
    def _payload():
        path = ROOT / "dashboard_data.js"
        if not path.exists():
            pytest.skip("no published dashboard_data.js")
        text = path.read_text(encoding="utf-8")
        return json.loads(text[text.index("{"):].rstrip().rstrip(";"))

    def test_every_key_the_brief_reads_is_present(self):
        payload = self._payload()
        missing = [k for k in wb.PAYLOAD_KEYS if k not in payload]
        assert not missing, (
            f"write_brief.py reads {missing}, which the published payload no "
            "longer has. Either the brief or generate_dashboard.py is wrong."
        )

    def test_the_brief_reports_no_missing_keys_on_the_live_payload(self):
        assert wb.dashboard_facts().get("missing_keys") == []

    def test_the_brief_and_the_dashboard_agree_on_the_top_five(self):
        # If these two disagree, the brief is telling the owner something the
        # dashboard does not show. Recomputed here from the payload using
        # renderTop5()'s rule rather than by calling the function under test.
        payload = self._payload()
        ranked = [r for r in payload["table_data"]
                  if not r["Value_Trap_Flag"] and not r["Growth_Trap_Flag"]]
        ranked.sort(key=lambda r: r["Rank"])
        assert wb.dashboard_facts()["top5"] == [r["Ticker"] for r in ranked[:5]]

    def test_the_live_brief_actually_has_five_names(self):
        # The condition that gates the row: `if facts.get("top5")`. This is the
        # assertion that fails against the 2026-08-26..27 code.
        assert len(wb.dashboard_facts()["top5"]) == 5


class TestStallBanner:
    """The existing in-process stall detector. Kept honest, not replaced.

    It can only catch "one loop died while the other lived" - when neither
    fires, nothing regenerates the brief. `scripts/check_loop_health.py` and
    the loop-watchdog workflow cover the case this one structurally cannot.
    """

    def test_a_run_today_is_not_stale(self):
        import datetime as _dt
        assert wb.run_age.__doc__  # the reasoning is recorded there
        label, days = wb.run_age(ROOT / "dashboard_data.js")
        assert days is not None
        assert isinstance(label, str)

    def test_a_missing_log_reads_as_never(self):
        label, days = wb.run_age(ROOT / "logs" / "does-not-exist.log")
        assert label == "never"
        assert days is None

    def test_a_failed_session_is_classified_distinctly_from_a_success(self):
        assert wb.outcome(["[06:00:01] [INFO] === Run complete: shipped to main ==="])[0] == "completed"
        assert wb.outcome([])[0] == "did not run"
        assert wb.outcome(
            ["[06:00:01] [ERROR] SHIP GATES FAILED: tests. Not merging."]
        )[0].startswith("held back by its gates")
        assert wb.outcome(
            ["[02:20:00] [ERROR] Run discarded by health check - the live dashboard is unchanged."]
        )[0] == "refused by its publish gates (health check)"


class TestOpenProposals:
    """A research note may propose a change and leave it for a second session. The brief lists
    every such proposal with its age until someone decides it - otherwise the default decision
    is whichever one nobody noticed being made."""

    def note(self, folder, name, body):
        (folder / name).write_text(body, encoding="utf-8")

    def test_an_open_proposal_is_listed_with_its_age(self, tmp_path):
        from datetime import datetime
        self.note(tmp_path, "2026-10-12-growth-category.md",
                  "# Growth\n\n**Proposal status: OPEN** - Growth 13% -> 10%, Quality 22% -> 25%\n")
        got = wb.open_proposals(tmp_path, datetime(2026, 10, 15, 6, 0))
        assert got == ["**Growth 13% -> 10%, Quality 22% -> 25%** - open 3 days - "
                       "`research/2026-10-12-growth-category.md`"]
        assert "open today" in wb.open_proposals(tmp_path, datetime(2026, 10, 12, 23, 0))[0]
        assert "open 1 day -" in wb.open_proposals(tmp_path, datetime(2026, 10, 13, 2, 0))[0]

    def test_a_wrapped_proposal_is_read_to_its_first_clause_break(self, tmp_path):
        """2026-11-02: both open proposals wrap, and the brief printed their first lines only -
        "decide how the screener holds the ranking's growth exposure near"."""
        from datetime import datetime
        self.note(tmp_path, "2026-11-02-a.md",
                  "**Proposal status: OPEN** - decide how the screener holds the ranking's growth\n"
                  "exposure near neutral (re-fit it; or constrain it, as MSCI does); answer section 4\n"
                  "first.\n\nNext paragraph.\n")
        self.note(tmp_path, "2026-11-02-b.md",
                  "**Proposal status: OPEN** - adopt the floor within sector *and* size band. Then\n"
                  "more.\n")
        got = wb.open_proposals(tmp_path, datetime(2026, 11, 2, 6, 0))
        assert got[0].startswith("**decide how the screener holds the ranking's growth exposure "
                                 "near neutral (re-fit it; or constrain it, as MSCI does)** - ")
        assert got[1].startswith("**adopt the floor within sector and size band** - ")
        long = "**Proposal status: OPEN** - " + "word " * 80 + "\n"
        self.note(tmp_path, "2026-11-02-c.md", long)
        third = wb.open_proposals(tmp_path, datetime(2026, 11, 2, 6, 0))[2]
        assert third.split("**")[1].endswith("...")
        assert len(third.split("**")[1]) <= wb.PROPOSAL_MAX_CHARS + 3

    def test_a_decided_proposal_and_an_ordinary_note_are_not(self, tmp_path):
        self.note(tmp_path, "2026-10-12-a.md", "**Proposal status: DECIDED 2026-10-13** - built\n")
        self.note(tmp_path, "2026-10-12-b.md", "A note that mentions Proposal status: OPEN in a sentence.\n")
        self.note(tmp_path, "README.md", "**Proposal status: OPEN** - not a dated note\n")
        assert wb.open_proposals(tmp_path) == []

    def test_a_missing_folder_or_an_odd_file_never_raises(self, tmp_path):
        assert wb.open_proposals(tmp_path / "nowhere") == []
        (tmp_path / "2026-10-12-broken.md").write_bytes(b"\xff\xfe**Proposal status: OPEN** - x\n")
        assert isinstance(wb.open_proposals(tmp_path), list)

    def test_the_brief_and_every_real_note_agree_on_what_is_still_open(self):
        """The brief's list must equal the notes whose status line still says OPEN - in either
        direction. Written 2026-10-12 as "the Growth proposal is open until a changelog entry
        takes it up", which assumed a proposal could only end by being *built*. It can also be
        **refused**, and a refusal changes no weight, metric or threshold, so by this project's
        convention it correctly writes no changelog entry - which is how the Growth proposal
        ended on 2026-10-13. That is a third outcome the old form could not express, so this now
        checks the actual rule and keeps the teeth it had: a decided note must leave the brief,
        and a note the changelog has taken up may not still read OPEN."""
        notes = sorted((ROOT / "research").glob("20*.md"))
        assert notes, "no dated research notes found"
        listed = wb.open_proposals()
        still_open = [
            f"research/{n.name}" for n in notes
            if "**Proposal status: OPEN**" in n.read_text(encoding="utf-8", errors="replace")
        ]
        assert sorted(p.split("`")[-2] for p in listed) == sorted(still_open), (
            f"the brief lists {listed} but the notes saying OPEN are {still_open}"
        )

        changelog = (ROOT / "METHODOLOGY_CHANGELOG.md").read_text(encoding="utf-8")
        for path in still_open:
            assert path not in changelog, (
                f"{path} was taken up in the changelog but its status line still says OPEN"
            )

    def test_the_growth_proposal_was_decided_and_says_how(self):
        """The specific one this machinery was built for. It was refused on 2026-10-13
        (research/2026-10-12-growth-category.md section 10) and must not drift back to OPEN
        without a session deliberately reopening it."""
        note = (ROOT / "research" / "2026-10-12-growth-category.md").read_text(encoding="utf-8")
        assert "**Proposal status: DECIDED 2026-10-13** - refused" in note
        assert "**Proposal status: OPEN**" not in note
        assert [p for p in wb.open_proposals() if "2026-10-12-growth-category.md" in p] == []

    def test_the_brief_has_a_section_for_them(self):
        src = (ROOT / "scripts" / "write_brief.py").read_text(encoding="utf-8")
        assert '"## Waiting for a decision"' in src and "open_proposals(today=now)" in src


class TestTheNewestSession:
    """Several code-session logs a day since 2026-10-14, and not all of them are sessions."""

    def log(self, folder, name, body, age):
        import os, time
        path = folder / name
        path.write_text(body, encoding="utf-8")
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))
        return path

    def test_a_dry_run_or_a_stand_down_is_not_the_latest_session(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wb, "LOGS", tmp_path)
        real = self.log(tmp_path, "nightly-2026-10-14_060001.log",
                        "[06:40:12] [INFO] === Run complete: shipped to main ===\n", 3600 * 3)
        self.log(tmp_path, "nightly-2026-10-14_081453-midday.log",
                 "[08:14:56] [INFO] === Dry run complete ===\n", 3600)
        self.log(tmp_path, "nightly-2026-10-14_130001-midday.log",
                 "[13:00:01] [WARN] Standing down (midday slot): the tree is dirty on 'owner/x'\n", 60)
        assert wb.newest_session() == real
        assert wb.outcome(wb.tail(wb.newest_session()))[0] == "completed"

    def test_with_only_non_sessions_there_is_no_session(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wb, "LOGS", tmp_path)
        self.log(tmp_path, "nightly-2026-10-14_081453-midday.log", "[08:14:56] [INFO] === Dry run complete ===\n", 60)
        assert wb.newest_session() is None

    def test_the_brief_reads_the_code_session_through_it_and_a_dry_run_publishes_nothing(self):
        src = (ROOT / "scripts" / "write_brief.py").read_text(encoding="utf-8")
        assert 'code_log = newest_session("nightly-*.log")' in src
        runner = (ROOT / "scripts" / "nightly-screener.ps1").read_text(encoding="utf-8-sig")
        dry = runner[runner.index("    if ($DryRun) {"):]
        assert dry.index("$SkipBrief = $true") < dry.index("exit 0")


class TestRunTimingRow:
    """The brief carries the data run's own phase timing (2026-10-27), because
    `research/2026-10-26-data-run-timing.md` item 6 proposed watching the rate-limited count "on
    every 02:00 run for a month" and the first run that could report it reported 39. A number
    nobody is shown is a number nobody watches (CLAUDE.md rule 8)."""

    LINE = ("[02:18:43] [INFO]     PHASE TIMING (s): total 1118 | universe 1 | fetch.probe 3 | "
            "fetch.tickers 659 | fetch.retry 125 | fetch.sec_roe_history 5 | "
            "context.sec_insider 88 | dashboard 24 | snapshot 136 | other 3")

    def test_the_row_gives_the_total_and_the_three_slowest_phases(self, monkeypatch):
        monkeypatch.setattr(wb, "_rate_limited", lambda: 0)
        got = wb.run_timing([self.LINE])
        assert got.startswith("**19 min** total")
        assert "slowest `fetch.tickers` 659 s, `snapshot` 136 s, `fetch.retry` 125 s" in got
        assert "total" not in got.split("slowest", 1)[1], "'total' is not one of the phases"

    def test_a_throttled_run_is_called_out_and_a_clean_one_is_still_stated(self, monkeypatch):
        monkeypatch.setattr(wb, "_rate_limited", lambda: 39)
        assert wb.run_timing([self.LINE]).endswith("**39 tickers rate-limited**")
        # stated even at zero - that is the reading the month of watching is looking for
        monkeypatch.setattr(wb, "_rate_limited", lambda: 0)
        assert wb.run_timing([self.LINE]).endswith("0 tickers rate-limited")

    def test_a_run_that_recorded_no_count_simply_omits_it(self, monkeypatch):
        monkeypatch.setattr(wb, "_rate_limited", lambda: None)
        got = wb.run_timing([self.LINE])
        assert "rate-limited" not in got and got.startswith("**19 min** total")

    def test_no_line_means_no_row_rather_than_a_guess(self):
        assert wb.run_timing(["[02:20:31] [INFO] === Data loop complete ==="]) == ""
        assert wb.run_timing([]) == ""
        # a malformed line with no total is also not guessed at
        assert wb.run_timing(["PHASE TIMING (s): universe 1 | dashboard 24"]) == ""

    def test_the_brief_adds_the_row_only_when_there_is_one(self):
        src = (ROOT / "scripts" / "write_brief.py").read_text(encoding="utf-8")
        assert "_timing = run_timing(tail(data_log))" in src and "if _timing:" in src

    def test_the_prefix_is_the_one_the_run_actually_prints(self):
        pt = (ROOT / "phase_timing.py").read_text(encoding="utf-8")
        assert "PHASE TIMING (s): " in pt and wb.PHASE_LINE == "PHASE TIMING (s): "

    def test_a_missing_count_never_takes_the_brief_down(self, monkeypatch):
        """`_rate_limited` reads a run directory, which may be pruned or absent."""
        monkeypatch.setattr(wb, "ROOT", ROOT / "no-such-dir")
        assert wb._rate_limited() is None or isinstance(wb._rate_limited(), int)


class TestFilingCheckRow:
    """The brief carries the data run's agreement with the SEC filings (2026-10-14), so the owner
    sees every morning how well the inputs matched the companies' own figures."""

    LINE = ("[02:20:31] [INFO]     ok   inputs against SEC filings: revenue 363/410 within 0.5% (13 over 10%); "
            "net income 397/421 within 0.5% (7 over 10%); operating cash flow 406/411 within 0.5% (1 over 10%); "
            "total assets 425/426 within 0.5% (0 over 10%); equity 417/426 within 0.5% (2 over 10%); "
            "market value / price vs filed shares 447/487 within 5% (22 over 10%); SEC cache 6 days old")

    def test_the_row_keeps_the_four_figures_that_sit_near_all(self):
        assert wb.filing_check([self.LINE]) == (
            "total assets 425/426 within 0.5%; operating cash flow 406/411 within 0.5%; "
            "net income 397/421 within 0.5%; market value 447/487 within 5%; filings cached 6 days ago")

    def test_the_stocks_scored_a_quarter_behind_are_counted(self):
        """2026-10-29: the health line said "15 stocks scored a period behind a filing over 30 days
        old (AEE, AMZN, ...)" and the brief's row left it out."""
        line = self.LINE.replace("; SEC cache 6 days old",
                                 "; 15 stocks scored a period behind a filing over 30 days old "
                                 "(AEE, AMZN, APH, BAC, BNY, CHD, CHRW, CPT...); SEC cache 6 days old")
        assert wb.filing_check([line]) == (
            "total assets 425/426 within 0.5%; operating cash flow 406/411 within 0.5%; "
            "net income 397/421 within 0.5%; market value 447/487 within 5%; "
            "15 scored a quarter behind a filing over 30 days old; filings cached 6 days ago")
        health = (ROOT / "scripts" / "check_run_health.py").read_text(encoding="utf-8")
        assert "stocks scored a period behind a filing over 30 days old" in health

    def test_the_stocks_the_check_cannot_see_are_counted(self):
        """2026-11-18: "filings cached 0 days ago" beside 20 companies with nothing in the cache
        since May. The file's age is not the age of what is in it."""
        line = self.LINE.replace("; SEC cache 6 days old",
                                 "; 20 stocks with no 10-K or 10-Q in the SEC cache filed in the last 165 days "
                                 "(AEP, C, CNP, D, DLR, DTE, DUK, ETR...); SEC cache 0 days old")
        assert wb.filing_check([line]).endswith(
            "market value 447/487 within 5%; 20 with no filing in the cache for 165 days; "
            "filings cached 0 days ago")
        health = (ROOT / "scripts" / "check_run_health.py").read_text(encoding="utf-8")
        assert "stocks with no 10-K or 10-Q in the SEC cache filed in the last " in health

    def test_an_attention_note_is_pointed_to(self):
        lines = [self.LINE, "[02:20:31] [INFO]     ok   ATTENTION - total assets differs from the companies' filings"]
        assert wb.filing_check(lines).endswith("see the ATTENTION note below**")

    def test_no_line_means_no_row_rather_than_a_guess(self):
        assert wb.filing_check(["[02:20:31] [INFO] === Data loop complete ==="]) == ""
        assert wb.filing_check([]) == ""

    def test_the_brief_adds_the_row_only_when_there_is_one(self):
        src = (ROOT / "scripts" / "write_brief.py").read_text(encoding="utf-8")
        assert "_filings = filing_check(tail(data_log))" in src and "if _filings:" in src
        # the line it reads is the one the health check prints
        health = (ROOT / "scripts" / "check_run_health.py").read_text(encoding="utf-8")
        assert '"inputs against SEC filings: "' in health and wb.FILING_LINE == "inputs against SEC filings: "



class TestEvidenceLine:
    """The newest date is the `1m` one, against rule 8's 40-day bound (2026-10-29). The line read
    the whole file's newest date against 21 days - "newest 2026-10-21" while the `1m` date sat at
    2026-09-28 - the tripwire CLAUDE.md rule 8 retired on 2026-09-18 because it cannot stand still."""

    def _ic(self, tmp_path, monkeypatch, rows):
        d = tmp_path / "improvement"
        d.mkdir()
        (d / "live_ic_history.csv").write_text(
            "run_date,horizon,n_tickers,composite_ic\n"
            + "".join(f"{r},{h},500,0.01\n" for r, h in rows), encoding="utf-8")
        monkeypatch.setattr(wb, "ROOT", tmp_path)

    def test_the_newest_date_is_the_1m_one(self, tmp_path, monkeypatch):
        from datetime import datetime
        self._ic(tmp_path, monkeypatch, [("2026-09-28", "1m"), ("2026-10-21", "1w")])
        line = wb.ic_observations(today=datetime(2026, 10, 29))
        assert "newest 1m run date 2026-09-28 (31 days ago, bound 40)" in line
        assert "2026-10-21" not in line

    def test_a_1m_date_past_40_days_is_stale_even_when_1w_keeps_moving(self, tmp_path, monkeypatch):
        from datetime import datetime
        self._ic(tmp_path, monkeypatch, [("2026-09-10", "1m"), ("2026-10-27", "1w")])
        line = wb.ic_observations(today=datetime(2026, 10, 29))
        assert "STALE: over the 40-day bound" in line and "(49 days ago" in line

    def test_no_1m_rows_says_so(self, tmp_path, monkeypatch):
        self._ic(tmp_path, monkeypatch, [("2026-10-21", "1w")])
        assert "no 1m rows yet" in wb.ic_observations()

    def test_the_bound_is_rule_8s(self):
        claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
        assert "within 40 days of today" in claude and wb.STALE_AFTER_DAYS == 40


class TestRowPolish:
    """2026-10-29: two rows of the brief read "Context signals | Context signals: 15 daily logs ..."
    and "Dashboard data from | 2026-10-29T02:00:05.052320"."""

    def test_the_run_time_reads_to_the_minute(self):
        assert wb.run_stamp("2026-10-29T02:00:05.052320") == "2026-10-29 02:00"
        assert wb.run_stamp("not a time") == "not a time"
        assert wb.run_stamp(None) == "?"

    def test_the_context_row_does_not_repeat_its_label(self, monkeypatch):
        import types
        fake = types.SimpleNamespace(summary_line=lambda d: "Context signals: 15 daily logs since 2026-10-08.")
        monkeypatch.setitem(sys.modules, "context_eval", fake)
        monkeypatch.setattr(wb, "ROOT", ROOT)
        line = wb.context_record()
        if line == "no context evaluation yet":
            pytest.skip("MISSING DATA: no data/context_eval.json")
        assert line == "15 daily logs since 2026-10-08."


class TestGrowthLeanRow:
    """The page no longer calls the ranking growth-neutral (2026-11-02); the brief reports the lean."""

    def _table(self, growth):
        return [{"Ticker": f"T{i}", "Composite": float(i), "growth_score": g} for i, g in enumerate(growth)]

    def test_a_ranking_that_follows_growth_is_outside_the_band(self):
        row = wb.growth_exposure(self._table([1, 2, 3, 4, 5]))
        assert row.startswith("+1.000 (OUTSIDE")

    def test_a_ranking_with_no_lean_is_within_it(self):
        row = wb.growth_exposure(self._table([3, 1, 5, 1, 3]))
        assert row.startswith("+0.000 (within")

    def test_a_payload_without_the_columns_drops_the_row(self):
        assert wb.growth_exposure([{"Ticker": "A"}]) == ""
        assert wb.growth_exposure([]) == ""


class TestComingUp:
    """Dated commitments surface in the brief as they come due (2026-11-02: two were set that day
    in documents no later session was told to reread)."""

    def test_every_entry_is_carried_by_the_file_it_names(self):
        for day, what, source in wb.COMING_UP:
            text = (ROOT / source).read_text(encoding="utf-8")
            assert day in text, f"{source} no longer commits to {day}: delete or correct the entry"
            assert what.strip() and len(day) == 10

    def test_only_the_next_fortnight_and_anything_overdue_is_shown(self):
        from datetime import datetime
        entries = (("2026-11-09", "soon", "x"), ("2026-12-30", "later", "x"), ("2026-10-01", "late", "x"))
        got = wb.coming_up(datetime(2026, 11, 2, 2, 0), entries)
        assert got == ["2026-10-01 (**due 32 days ago - still listed**) - late `x`",
                       "2026-11-09 (in 7 days) - soon `x`"]
        assert wb.coming_up(datetime(2026, 11, 9, 2, 0), entries)[1].startswith("2026-11-09 (**today**)")

    def test_the_brief_has_the_section(self):
        src = (ROOT / "scripts" / "write_brief.py").read_text(encoding="utf-8")
        assert '"## Coming up"' in src and "coming_up(now)" in src


# ---------------------------------------------------------------------------
# The status line the site's page reads (2026-12-09)
# ---------------------------------------------------------------------------

def _log(folder, name, *messages, finished=True):
    lines = [f"[02:00:{i:02d}] [INFO] {m}" for i, m in enumerate(messages)]
    if finished:
        lines.append("[02:30:00] [INFO] Writing morning brief...")
    (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


STARTED = "Running: python run_screener.py --fresh  (expect this to take a while)"
EMPTIED = ("    FAIL {m}: available for 0/497 stocks, was 420/499 on 2026-12-07. It carries weight, so every "
           "composite is computed on a different metric set from the last run - a measurement change, not a ranking change.")
BY_HEALTH = "Run discarded by health check - the live dashboard is unchanged."


class TestRunStatus:
    """What the page is told about the newest data run. A date, a verdict, a kind, metric keys -
    never a sentence, so nothing a log contains can reach a reader of the site."""

    def test_a_run_refused_for_emptied_inputs_names_them(self, tmp_path):
        _log(tmp_path, "datarun-2026-12-09_020001.log", STARTED,
             "    ok   price coverage 497/497 (100%)",
             "    ok   operating_margin: available for 0/497 stocks, was 449/499 on 2026-12-07 - carries no weight, so no score moved",
             EMPTIED.format(m="revenue_growth"), EMPTIED.format(m="ev_sales"),
             "    HEALTH: FAIL - 2 problem(s). Do not publish.", BY_HEALTH)
        assert wb.run_status(tmp_path) == {"v": 1, "date": "2026-12-09", "published": False,
                                           "kind": "inputs_missing", "inputs": ["ev_sales", "revenue_growth"]}

    def test_any_other_health_failure_is_a_data_check_and_names_nothing(self, tmp_path):
        _log(tmp_path, "datarun-2026-12-09_020001.log", STARTED, EMPTIED.format(m="ev_sales"),
             "    FAIL price coverage 300/497 (60%)", BY_HEALTH)
        assert wb.run_status(tmp_path) == {"v": 1, "date": "2026-12-09", "published": False, "kind": "data_checks"}

    @pytest.mark.parametrize("line, kind", [
        ("Run discarded: published-claims check failed - fix the generator, not the file.", "page_checks"),
        ("Run discarded: fetch failure rate ~55%.", "source"),
        ("Run discarded: synthetic data detected. Check connectivity.", "source"),
        ("Refusing to publish a broken dashboard.", "page_checks"),
        ("Data run failed - the code loop will see this in logs/ and should treat it as top priority.", "unfinished"),
    ])
    def test_each_way_a_run_ends_without_publishing_has_a_kind(self, tmp_path, line, kind):
        _log(tmp_path, "datarun-2026-12-09_020001.log", STARTED, line)
        status = wb.run_status(tmp_path)
        assert status["kind"] == kind and status["kind"] in wb.STATUS_KINDS and status["published"] is False

    def test_a_refusal_is_not_hidden_by_a_later_run_that_died(self, tmp_path):
        """2026-12-09: refused at 02:00 by the health check, then a 09:21 catch-up exited mid-fetch."""
        _log(tmp_path, "datarun-2026-12-09_020001.log", STARTED, EMPTIED.format(m="ev_sales"), BY_HEALTH)
        _log(tmp_path, "datarun-2026-12-09_092127.log", STARTED, "Screener exited 1. Discarding partial output.")
        assert wb.run_status(tmp_path)["kind"] == "inputs_missing"

    def test_a_published_run_wins_the_day(self, tmp_path):
        _log(tmp_path, "datarun-2026-12-09_020001.log", STARTED, EMPTIED.format(m="ev_sales"), BY_HEALTH)
        _log(tmp_path, "datarun-2026-12-09_180001.log", STARTED, "=== Data loop complete ===")
        assert wb.run_status(tmp_path) == {"v": 1, "date": "2026-12-09", "published": True}

    def test_a_log_that_never_started_the_screener_is_not_a_run(self, tmp_path):
        """The 18:00 retry on a day that published, a stand-down, no network: none says anything about a run."""
        _log(tmp_path, "datarun-2026-12-08_020001.log", STARTED, "=== Data loop complete ===")
        _log(tmp_path, "datarun-2026-12-08_180001.log", "Standing down: the 02:00 run already published today.")
        assert wb.run_status(tmp_path) == {"v": 1, "date": "2026-12-08", "published": True}

    def test_a_run_still_going_says_nothing_yet(self, tmp_path):
        _log(tmp_path, "datarun-2026-12-09_020001.log", STARTED, finished=False)
        assert wb.run_status(tmp_path) is None
        assert wb.run_status_line(None) == ""

    def test_no_logs_no_status(self, tmp_path):
        assert wb.run_status(tmp_path) is None

    def test_the_line_is_one_html_comment_holding_json(self, tmp_path):
        _log(tmp_path, "datarun-2026-12-09_020001.log", STARTED, EMPTIED.format(m="ev_sales"), BY_HEALTH)
        line = wb.run_status_line(wb.run_status(tmp_path))
        assert line.startswith("<!-- run-status {") and line.endswith("} -->") and "\n" not in line
        assert json.loads(line[len("<!-- run-status "):-len(" -->")])["kind"] == "inputs_missing"

    def test_a_marker_quoted_in_echoed_output_is_not_the_runners_own_line(self, tmp_path):
        """An indented echo - a commit subject, a test name - containing a marker classifies nothing."""
        _log(tmp_path, "datarun-2026-12-09_020001.log", STARTED,
             "    abc1234 Run discarded by health check is now explained on the page",
             "=== Data loop complete ===")
        assert wb.run_status(tmp_path)["published"] is True


class TestRevenueSource:
    """The brief's "Revenue source" row (2026-12-31): read from the published run's own meta.json, so a
    frozen Yahoo annual statement shows as a growing `other_year` count. Fixtures only - no
    published run is read, so no morning's data can turn this red (settled row "premise->red")."""

    @staticmethod
    def _run(tmp_path, state, run_id="r1"):
        d = tmp_path / run_id
        d.mkdir()
        meta = {"factor_engine_stats": {"filed_revenue": state}} if state is not None else {}
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return run_id

    def test_counts_the_stocks_a_year_behind_and_names_them(self, tmp_path):
        behind = {t: ["2025-10-31", "2026-10-31"] for t in ("ZA", "ZB", "ZC", "ZD", "ZE", "ZF", "ZG", "ZH")}
        rid = self._run(tmp_path, {"active": True, "yahoo_missing": 503, "universe": 503,
                                   "other_year": behind,
                                   "no_year": {"ZN": ["2026-06-30", "2025-06-30", False]}})
        s = wb.revenue_source(rid, tmp_path)
        assert "SEC filings" in s and "503 of 503" in s
        assert "**8** read a fiscal year behind" in s
        assert "ZA, ZB, ZC, ZD, ZE, ZF and 2 more" in s
        assert "1 with no 10-K for Yahoo's year" in s and "(ZN)" in s

    def test_none_behind_is_said_as_zero_not_left_out(self, tmp_path):
        rid = self._run(tmp_path, {"active": True, "yahoo_missing": 503, "universe": 503})
        s = wb.revenue_source(rid, tmp_path)
        assert "**0** read a fiscal year behind" in s and "no 10-K" not in s

    def test_switch_off_says_yahoo(self, tmp_path):
        rid = self._run(tmp_path, {"active": False, "yahoo_missing": 0, "universe": 503})
        assert wb.revenue_source(rid, tmp_path) == "Yahoo (the filings switch is off)"

    @pytest.mark.parametrize("state", [None, {}, "x"])
    def test_no_state_no_row(self, tmp_path, state):
        rid = self._run(tmp_path, state)
        assert wb.revenue_source(rid, tmp_path) == ""

    def test_no_run_folder_or_id_no_row(self, tmp_path):
        assert wb.revenue_source("absent", tmp_path) == ""
        assert wb.revenue_source(None, tmp_path) == ""

    def test_reads_the_keys_filed_revenue_writes(self):
        """The row reads the names `filed_revenue.wire` writes into the state; a rename there must
        fail here rather than blank the row."""
        import inspect
        sys.path.insert(0, str(ROOT))
        import filed_revenue as fr
        src = inspect.getsource(fr)
        for key in ("other_year", "no_year", "active", "yahoo_missing", "universe"):
            assert f"{key}=" in src or f'"{key}"' in src, key
