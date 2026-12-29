# OPEN-QUESTIONS: choices only the owner can make

Each question has a default. Build with the default unless the owner has answered. v5 moved the "ask at" milestones to the ten-milestone order (BUILD-ORDER.md) and added Q10-Q13. **v6** updates Q3, Q8, Q9, Q11 and Q12, and adds Q14-Q31 for the paper investor (asked at I9, before genesis, unless marked otherwise). The investor's answers are recorded in `C:\Investor\paper\DECISIONS.md`, not in the screener repo. Ask each question once, at the milestone named, in plain words, with the default stated. Record the answer in `DECISIONS.md` (as a dated paragraph in the second opinion's `##` section from milestone 1; the file has sections, not rows), quoting the owner's words.

---

**Q1. When does the view go on the public site? (ask at M9)**
The site is a public repo on GitHub Pages, so anything published is public and stays in the git history. On Dec 17 the owner chose "show it right away", so the view is meant to go live as soon as it works, not after a long preview.
- **Default:** at M9, show the owner the local preview (`python -m second_opinion preview`) once, then ask whether to publish. On their go-ahead, set `PUBLISH_VIEW = True`, and the first week's cards carry "Early read" until the prompts are frozen as v1 (every vintage is reread then). Until the owner says to publish, `PUBLISH_VIEW` stays False, because merging to `main` makes it public.

---

**Q2. The evening time slot. (ask at M7)**
- **Default:** 21:15, Sunday to Thursday, 3-hour limit. This is after Option Quotes (20:00) and after the latest end of the 18:00 data retry. It finishes before the 02:00 run.
- If the PC is often off or asleep at that hour, the owner may want another slot. A missed night is simply skipped: the page then shows the previous read until it is 36 hours old, and after that "No second opinion tonight".

**Q3. How much of the Claude plan's usage this job may take. (ask at M5, again at M10 and at I9)**

**v6:** one cap of about 150 calls a night is now shared: the second opinion's job takes at most **130** (top-25 reads within 96, followed-name reads within 24, then the evaluation track) and the paper investor at most **20** in its own job (BUILD-SPEC.md 7.3, INVESTOR-SPEC.md 13). Test 1's backlog still has its own count on top. **Default:** keep these numbers. **Flag for the owner:** Test 1's heavy nights (about 345-400 calls while the debate 300 run) make a usage limit more likely; a limit writes `logs/.usage-limited`, after which the investor runs analyst-off nights (code steps only, no new theses) for 24 hours. If that happens more than once in a week, lower `TEST1_FILINGS_PER_NIGHT` or pause Test 1 on review-day eves.

v5 text:
The job shares the owner's Claude usage with the screener's own nightly code sessions. When it hits a usage limit, it writes the shared marker `logs/.usage-limited`. That is correct, because the whole account is limited, but it also makes the 06:00 and 13:00 code sessions stand down for up to 24 hours.
- **Default:**
  - up to 150 calls a night for the top 25 and the evaluation track (v6: 130 for this job, as above; the investor's 20 make up the 150). In v5 a full read is 11 calls, or 12 when the third judge run is needed (v4: 10), so a budget-bound night fits about 10 reads instead of 12; a typical night of about 6 reads uses about 8-9 more calls than in v4;
  - 30 Test 1 filings a night once Test 1 starts: about 400 calls a night while the first 150 debate filings also get the plain x3 arm (about one week), about 345 for the rest of the debate 300, then about 150 (about 7,250 calls in all; v4 about 6,500);
  - lower both if any night hits a limit.
- Report measured calls, time and limit hits weekly, so the owner can raise or lower the share.

**Q4. Test 1 pace versus the January read-out. (ask at M10)**
At the default pace, the hide-rule part of Test 1 (the debate 300) finishes in about two weeks of nights. The full ~1,000 filings take about seven weeks, so the plain-setup results may land after 2027-02-15 and be labelled partial.
- **Default:** keep Sunday-Thursday nights only.
- **Alternative:** let the evening task also run Test 1 work on Friday and Saturday nights, which shortens the run by about 40% and uses more quota.

**Q5. News source. (ask at M5 only if GDELT proves noisy)**
- **Default:** GDELT only (free). Headlines are screened, never shown, never scored, and credited.
- **Alternative:** a paid headline feed (about $20-50 a month). It needs the owner's sign-up and payment, which Claude Code does not do.

**Q6. SEC contact identity. (check at M2)**
SEC requires a declared contact in the User-Agent. The repo already reads it from `SEC_USER_AGENT` or `data/sec/user_agent.txt`, the contact string the insider cache uses.
- **Default:** reuse that existing contact string unchanged.
- If neither is set on the PC, make no SEC request. Ask the owner to put their chosen contact string in `data/sec/user_agent.txt` themselves. Never invent one, and never write it into a tracked file.

**Q7. The morning summary's devil's-advocate check. (ask after M9)**
The owner's morning summary routine currently runs its own news check on the screener's top 10.
- **Default:** no change. The data run's `ATTENTION - SECOND OPINION` lines already reach the morning brief.
- **Alternative:** have that routine read this pipeline's cards and flags instead of searching news itself. Changing that routine is outside this repo and is the owner's call.

**Q8. Filing flags in "The case against". (ask after M9)**
The approved plan also put hard filing flags into the stock sheet's "The case against" for every name. This build keeps flags inside the second-opinion view only, because that change touches a `dashboard_detail_<NN>.js` bucket file and existing tests.
- **Default:** do it later as its own change, if the owner wants it.

**Q9. The Claude Code sign-in on the PC. (no answer needed; tell the owner at M3)**
The repo's morning brief records that the PC's Claude CLI login runs out on **2026-12-30 20:32** local time (v6 check of the 2026-12-29 brief). It affects every scheduled Claude session: the screener's code sessions, this job and the paper investor (which then runs analyst-off nights).
- After that date, every call fails as "not signed in": the job exits with code 3, and the data run prints `ATTENTION - SECOND OPINION: Claude Code is not signed in on this PC`.
- Only the owner can sign in again. Do not run any auth command from a session (CLAUDE.md settled table, the watchdog row, about line 736: the login's end is read from a stored field, "never `claude auth status`, which may rotate the tokens of a live session").

---

**Q10. Five choices about the view. (ask at M9, with the local preview)**
The v5 view follows `research/view-design.md`, which left five choices to the owner. Each is built with its default; change only what the owner picks.
1. **One table or two columns.** **Default:** one table in second-opinion order with a `Published` column, so each name's published place, shift and notes sit on one line (BUILD-SPEC.md 13.3 item 5). Alternative: v4's two columns aligned by position (published on the left, second opinion on the right).
2. **Two column labels.** **Default:** use `Shift` as the column header (the spec avoids `Move` as a label) and `Direction` as the short header for the part "Recent direction". Alternative: other words the owner prefers; they still go through the advice-word check.
3. **Quant numbers beside the agreement words.** **Default:** show the related quant category number next to each agreement word (`Same`, `Opposite`, `Mixed`, `No read`), so the reader can see what the word compares. Alternative: words only.
4. **When the "Past reads" ledger appears.** **Default:** after 10 published nights, 10 rows at most, counts only. No return or hit-rate figure appears until EVALUATION-SPEC.md 6 allows it (at least 12 monthly observations and the owner's agreement). Alternative: a different night count.
5. **The ledger's repository path.** **Default:** printed as plain text, not a link, because the payload's URL rule (BUILD-SPEC.md 3.7) allows only SEC, the credited sources and the official-records prefixes. Alternative: the owner widens the URL rule to allow the repository's own address; that is a change to a registered rule and its test.

**Q11. Consumer product recalls (CPSC). (ask at M6)**
The CPSC recall feed is useful for a few names (for example, product makers in the top 25), but its site-policy page could not be read during research.
- **v6 finding:** no terms of use, licence, key or rate limit were found for the Recall API. Its information page says the data is "publicly available to consumers and businesses as well as software and application developers"; the programmer's guide has no terms (and its own sample uses two parameters that are not on its list, which is why the parameter guard exists); the site Disclaimer covers accuracy and links only. The general site-policies page was not found. No account is needed.
- **Default:** the adapter is built and tested, and stays off (`EVENT_SOURCES["cpsc"] = False`) until the owner has seen these findings at M6 and says yes (a one-word yes is enough).
- Standing rule, no question: the CMS adapter uses the report endpoints only and never accepts a medical-code licence or calls the licensed data endpoints. Accepting such a licence would be the owner's decision, and the view does not need it.

**Q12. The insurer disaster line. (ask at M6, only if an insurer is in the top 25)**
A sector line for insurers from OpenFEMA disaster declarations and NHC storm files.
- **Default:** off (`EVENT_SOURCES["catastrophe"] = False`).
- **v6: both open items are resolved.** OpenFEMA's terms require a fixed credit ("This product uses the Federal Emergency Management Agency's OpenFEMA API, but is not endorsed by FEMA."), the endpoint URL with its version and the access date, and no FEMA or DHS logo; no key, registration or stated rate limit. The NHC file is `https://www.nhc.noaa.gov/CurrentStorms.json` (public domain; M6 confirms it is still there). Turning the line on is now only the owner's choice.

**Q13. The optional insider milestone. (ask after M10)**
Classing insiders as routine or opportunistic needs three years of SEC bulk data (about 150 MB once) and would feed the forward track only. The evidence is strong in the original paper and weaker in a recent unrefereed check, and opportunistic sells are expected to be rare in large caps.
- **Default:** not built unless the owner asks (BUILD-ORDER.md M11). Nothing on the page depends on it.

---

## The paper investor (v6; ask at I9, before genesis, unless marked)

Each default is already written into `RB-0001.yaml` or the investor's settings. A change before genesis is a plain edit; a change after genesis goes through the rule-change process (INVESTOR-SPEC.md 12.1).

**Q14. How many names the paper book holds.**
- **Default:** 20, equal weight (5% each). Range 15-25. Fewer names raise single-name damage and tracking error without adding expected return when no edge is proven (INVESTOR-SPEC.md 7.3).

**Q15. Do "Early read" second-opinion reads count for a new paper buy?**
- **Default:** yes, if the read is current. Excluding them would leave the book idle while the prompts are still "early".

**Q16. Paper starting capital.**
- **Default:** $10,000 notional, fractional shares. Results are in percent, so the figure only affects how the log reads.

**Q17. Keep a `holdings.csv` of the real account?**
- **Default:** optional and off until the owner creates `C:\Investor\inbox\holdings.csv`. With it, the log adds "proposed - not placed" lines for the real account's sleeve (rows marked `include = yes`), and reconciles them. Without it, the log covers the paper book only.

**Q18. Ever connect Robinhood read-only (Phase 2)? (ask no earlier than 4 weeks after genesis)**
- **Default:** no. If yes, only after Phase 1 has run cleanly for at least 4 weeks with every safety test passing, and only as `BROKER-READ-ONLY.md` describes: a small program with no model in it reads seven tools by exact name, and no model session ever holds the Robinhood server. It never places orders. Its only gain is exact positions and cash for proposals the owner places by hand. A yes also means the owner's OK for one extra library (the official MCP Python SDK, installed by the owner as administrator outside the investor's folder), and it holds only if I10's first step confirms the program can sign in and refresh unattended; otherwise the answer becomes no and `holdings.csv` stays.

**Q19. A separate Windows user for Phase 2.**
- **Default:** yes, required, together with an administrator-created folder (`C:\RHReader\`) that the owner's own user cannot change. The lighter option (the same user, or a folder the owner's user owns) leaves the sign-in token, or the program that uses it, open to every program that runs as the owner, including the screener's nightly sessions; it is not offered unless the owner accepts that in writing.

**Q20. Robinhood's agent account kept at $0 with trade approvals on.**
- **Default:** yes, required for Phase 2. Never fund the agent account. Treat any approval request or agent-trade notification as an incident.

**Q21. Read option or crypto positions in Phase 2?**
- **Default:** no. Add `get_option_positions` or `get_crypto_positions` (read-only) only if the owner holds them.

**Q22. The monthly review day.**
- **Default:** the first published, comparable screener run of each calendar month. Alternative: quarterly, as the screener's `config.yaml` describes its own portfolio review (fewer trades, slower response).

**Q23. Rank bands until the repo's own measurement lands.**
- **Default:** enter at meshed rank 20 or better, exit beyond 35, each confirmed on 3 of the last 5 runs; **provisional**. A re-underwrite (D3, D4) keeps a holding eligible while it stays inside the hold band (35), not the entry band. The repo pre-registered that it will not commit a band width before about April 2027 (8 disjoint monthly windows). When its result lands, a rule-change proposal adopts it on the owner's word.

**Q24. Where monthly rule-change proposals reach the owner.**
- **Default:** at the top of the review-day log and as a file in `C:\Investor\data\proposals\`. The program contacts no one. Alternative: the owner's morning summary routine reads the file (a change to that routine, outside this build).

**Q25. Drawdown flags.**
- **Default:** a "process review" line at the top of the log when the paper book is 20% below its peak, or 10 points behind the equal-weight index fund over 12 months. No automatic selling.

**Q26. Where the ledger's hash is anchored.**
- **Default:** local only (a local git repository for the ledger, plus the head hash printed in every log so the owner's phone holds a copy). Alternative: a private remote the owner names; pushing there gives a witness the PC cannot rewrite.

**Q27. Tax treatment.**
- **Default:** off. If the owner gives short- and long-term rates and says whether the real account is taxable, the log adds an after-tax line; no rule optimises for tax.

**Q28. Costs and the dividend date.**
- **Default:** 10 bp per side (25 bp stress line beside it); dividends credited on the ex-date.

**Q29. The factor check.**
- **Default:** off (it needs one more data source). If on, a monthly line shows each book's factor loadings.

**Q30. Genesis date.**
- **Default:** the first review day after I9's five clean rehearsal nights, on the owner's word.

**Q31. The Claude CLI login on the PC. (no answer needed; tell the owner at I6 and I9)**
- The repo's morning brief of 2026-12-29 records that the PC's Claude CLI login runs out on **2026-12-30 20:32** local time. After that every scheduled Claude session fails until the owner signs in again (`claude.cmd auth login` in a terminal). The investor keeps running its code steps (fills, marks, triggers, exits by rule, the log) and makes no analyst call, and says so at the top of the log. No session ever runs an auth command.
