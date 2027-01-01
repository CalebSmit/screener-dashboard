# Rubric-anchor audit, 2026-12-31 (PROMPTS.md 7.1)

All 25 anchors of the five rubric blocks: the text in `second_opinion/prompts/rubric_*.txt` today, the proposed
`v1` text, the defect the rewrite removes and whether the meaning changes.

**Status: proposed, not applied.** `PROMPT_VERSION` is still `v1-draft` and the rubric files are unchanged.
Six anchors change meaning and need the owner's yes. Freezing `v1` makes every stored read stale, so every
name is read again (11 calls a name); that is the owner's call too.
`tests/test_second_opinion_view.py::test_rubric_audit_record_covers_every_anchor` holds the files to the old
text while the version is `v1-draft` and to the new text after it.

Defect classes: `none`, `compound` (several criteria, count unstated), `subjective` (a judgement with no
test), `context` (the sector reference was lost; none found). The head, keys, weights and scale are unchanged.

Meaning changes: business_quality -2, business_quality -1, financial_strength -1, risk_red_flags -1, risk_red_flags 0, fundamental_momentum -2.

## business_quality

### business_quality -2
- defect: compound
- meaning changed: yes
- old: The filings show a shrinking or commoditised core: falling margins, lost customers or share, competitive harm the company itself states.
- new: At least two of these, each stated in the filings: margins fell across the latest comparable periods; customers or market share were lost; the company describes competitive harm to its core business.
- note: The list had no count. Two is a new number.

### business_quality -1
- defect: subjective
- meaning changed: yes
- old: Some erosion or dependence (one customer, one product, one contract) outweighs the evident strengths.
- new: One of the -2 items, or one customer, product or contract that the filings say supplies a large part of revenue, with no +1 strength shown.
- note: "Outweighs" had no test. The rewrite makes any +1 strength lift the part to 0.

### business_quality 0
- defect: subjective
- meaning changed: no
- old: Ordinary or balanced: strengths and weaknesses roughly offset.
- new: No -1 or +1 item is shown, or one of each is shown.
- note: "Roughly offset" had no test.

### business_quality +1
- defect: compound
- meaning changed: no
- old: Clear, specific strengths (stable or rising margins, recurring revenue, retention or backlog figures) with minor offsets.
- new: At least one specific strength with figures (margins stable or rising, recurring revenue, retention or backlog) and no -1 item.
- note: The list had no count.

### business_quality +2
- defect: compound
- meaning changed: no
- old: Strong, specific, audited evidence of durable economics across periods, with no material offsetting point.
- new: At least two +1 strengths, each with audited figures for at least two periods, and no -1 item.
- note: Three criteria in one clause, none counted.

## financial_strength

### financial_strength -2
- defect: compound
- meaning changed: no
- old: Liquidity or solvency stress: going-concern language, covenant pressure, near-term maturities without stated funding, persistently negative operating cash flow (or, for insurers and banks, capital or reserve stress per the sector notes).
- new: Any one of: going-concern language; covenant pressure the filing describes; maturities within 12 months with no stated funding; operating cash flow below zero in each of the latest two years; for insurers and banks, capital or reserve stress as the sector notes define it.
- note: An any-of list with the count unstated.

### financial_strength -1
- defect: subjective
- meaning changed: yes
- old: Leverage or cash use high enough to constrain the business, or cash flow well below reported earnings, beyond what is normal for the sector.
- new: Any one of: the filing says leverage or cash use limits the business; leverage above what the sector notes call normal; operating cash flow below net income over four quarters in the computed facts.
- note: "High enough to constrain" and "well below" had no test. Cash flow under net income is a new line.

### financial_strength 0
- defect: none
- meaning changed: no
- old: Adequate for the sector: no stress, no notable cushion.
- new: Adequate for the sector: no stress, no notable cushion.
- note: One property, or a plain default.

### financial_strength +1
- defect: none
- meaning changed: no
- old: Comfortable for the sector: obligations covered, earnings convert to cash.
- new: Comfortable for the sector: obligations covered, earnings convert to cash.
- note: One property, or a plain default.

### financial_strength +2
- defect: subjective
- meaning changed: no
- old: Very strong for the sector, shown by specific figures across periods.
- new: The +1 conditions shown with specific figures in at least two periods.
- note: "Very strong" had no test. "For the sector" is kept through the +1 line.

## risk_red_flags

### risk_red_flags -2
- defect: compound
- meaning changed: no
- old: Serious: material weakness, restatement, auditor resignation, going-concern doubt, major investigation, or a large unreserved legal exposure.
- new: Any one of: material weakness; restatement; auditor resignation; going-concern doubt; an investigation the filing calls material; a legal exposure the filing quantifies and has not reserved.
- note: An any-of list with the count unstated; "major" and "large" had no test.

### risk_red_flags -1
- defect: subjective
- meaning changed: yes
- old: One specific, quantified, company-specific risk or control issue of real size.
- new: One company-specific risk or control issue that the filing quantifies, and no -2 item.
- note: Not in the first pass. "Of real size" has no test and a size would be a new number, so the clause is dropped.

### risk_red_flags 0
- defect: subjective
- meaning changed: yes
- old: Only routine risk disclosure, or the specific risks found are small or offset.
- new: Only routine risk disclosure, or company-specific risks that the filing does not quantify.
- note: Not in the first pass. "Small or offset" had no test; the line between 0 and -1 becomes whether the filing gives a figure.

### risk_red_flags +1
- defect: compound
- meaning changed: no
- old: No company-specific red flag in the evidence; the risk points are mostly standard disclosure.
- new: No company-specific red flag in the evidence.
- note: Not in the first pass. Two criteria, the second ("mostly standard") uncounted; +2 already asks for every point to be standard.

### risk_red_flags +2
- defect: compound
- meaning changed: no
- old: Clean controls disclosure and no new or changed risk factors in the evidence, and every risk point is standard disclosure.
- new: All of: clean controls disclosure; no new or changed risk factor in the evidence; every risk point is standard disclosure.
- note: Three criteria joined by "and".

## fundamental_momentum

### fundamental_momentum -2
- defect: compound
- meaning changed: yes
- old: Revenue, margins and cash flow all declining in the latest periods, with management describing continued pressure.
- new: Revenue, margins and cash flow each declined in the latest periods.
- note: Drops "with management describing continued pressure", a second criterion.

### fundamental_momentum -1
- defect: subjective
- meaning changed: no
- old: Mostly declining or slowing.
- new: Two of revenue, margins and cash flow declined in the latest periods.
- note: "Mostly" had no count.

### fundamental_momentum 0
- defect: none
- meaning changed: no
- old: Flat or mixed.
- new: Flat or mixed.
- note: One property, or a plain default.

### fundamental_momentum +1
- defect: subjective
- meaning changed: no
- old: Mostly improving.
- new: Two of revenue, margins and cash flow improved in the latest periods.
- note: "Mostly" had no count.

### fundamental_momentum +2
- defect: compound
- meaning changed: no
- old: Broad, consistent improvement across revenue, margins and cash flow in the latest periods.
- new: Revenue, margins and cash flow each improved in the latest periods.
- note: "Broad, consistent" restated as each of the three.

## capital_allocation

### capital_allocation -2
- defect: compound
- meaning changed: no
- old: A value-draining pattern: large dilution, payouts funded by debt beyond cash flow, write-downs of recent acquisitions, related-party dealings.
- new: Any one of: large dilution; payouts funded by debt beyond cash flow; write-downs of recent acquisitions; related-party dealings the filing discloses.
- note: An any-of list with the count unstated.

### capital_allocation -1
- defect: compound
- meaning changed: no
- old: Some questionable uses: rising dilution from share-based pay, acquisitions later written down, payouts above cash flow.
- new: Any one of: rising dilution from share-based pay; an acquisition later written down; payouts above cash flow.
- note: An any-of list with the count unstated.

### capital_allocation 0
- defect: none
- meaning changed: no
- old: Ordinary or unclear.
- new: Ordinary or unclear.
- note: One property, or a plain default.

### capital_allocation +1
- defect: compound
- meaning changed: no
- old: Disciplined: payouts and repurchases funded by cash flow, share count stable or falling, acquisitions without write-downs.
- new: All of: payouts and repurchases funded by operating cash flow; share count stable or falling; no acquisition write-down.
- note: An all-of list with the count unstated.

### capital_allocation +2
- defect: subjective
- meaning changed: no
- old: A specific record across periods of disciplined reinvestment and returns, all funded by operating cash flow.
- new: The +1 conditions shown with specific figures in at least two periods.
- note: Not in the first pass. "Disciplined" had no test; same form as financial_strength +2.
