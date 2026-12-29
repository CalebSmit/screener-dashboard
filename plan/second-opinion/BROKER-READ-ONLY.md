# BROKER-READ-ONLY: optional Phase 2, reading the real account from Robinhood

> **The agent never places, changes or cancels an order, and never moves money. Not in Phase 1, not in Phase 2, not ever.**
> **Robinhood has no read-only mode.** Its agent connection carries trading authority over a dedicated agent account, and the sign-in cannot be limited to reading. Read-only is therefore enforced **on the owner's PC**: a separate Windows user, an administrator-owned folder, a small fetch **program with no model in it** that can call only seven read tools by exact name, a pinned tool list checked every night, and administrator-only deny rules and fail-closed hooks as a second layer for any Claude Code session. **No model session ever holds the Robinhood server.** On Robinhood's side, the agent account is kept at **$0 with trade approvals on**, so that even a total failure of every PC-side rule would have nothing to buy with and would need the owner's approval in the app.

This phase is **optional and off by default**. The default is Phase 1: no connection at all, and an optional `holdings.csv` the owner keeps by hand (section 13). Phase 2 only replaces where the investor learns the owner's real positions, cash and quotes, so its "proposed orders" for the real account can be exact. The owner still places every real order by hand (section 0). If the fetch program cannot get and refresh its sign-in unattended (section 8, step B0), Phase 2 is not built and `holdings.csv` stays the source; **a model session with the Robinhood server is never the fallback**.

Source: `research/robinhood-mcp.md` (Robinhood help and newsroom pages and the official Claude Code docs, read 2026-12-29; nothing was set up, connected or signed in to). That note describes a Claude Code fetch session; v6's review replaced it with the program below. Where this file and the research differ, this file wins.

---

## 0. Who does what

| Step | Who |
|---|---|
| Deciding to do Phase 2 at all | The owner, only after Phase 1 has run cleanly for at least 4 weeks and every safety test (INVESTOR-SPEC.md 15.4) has passed every night of the last 4 weeks (OPEN-QUESTIONS.md Q18) |
| Reading Robinhood's agreements, opening the agent account, signing in, setting approvals | The owner, in the Robinhood app and browser. No Claude session does any of this. |
| Creating the separate Windows user and the administrator-owned folder, installing the one extra library, writing the administrator-only files | The owner, as administrator (a Claude Code session may prepare the file contents in `C:\Investor\broker-setup\` for the owner to review and copy) |
| Writing the fetch program, its tests and the investor's snapshot reader | The owner's Claude Code session, in `C:\Investor\broker-setup\` and `C:\Investor\paper\` (milestone I10) |
| Placing any real order | The owner, by hand, in the Robinhood app, in the owner's normal account. Never the agent, never a script. |

---

## 1. The five facts that decide the design (research section 0)

1. **No read-only mode, scope or server.** Robinhood documents one external endpoint, `https://agent.robinhood.com/mcp/trading`. Its pages describe read access to all accounts plus trading in a dedicated account, and no read-only option. A third-party review of Robinhood's live sign-in metadata (Dec 25, 2026) found a single scope. **The sign-in token itself can trade.**
2. **Trading is limited to a separate "MCP / agentic" account the owner funds.** Read access covers every Robinhood account, including account numbers; the agent can trade only in the dedicated account and only with money deposited there. If that account holds **$0 and no positions**, a stray order has nothing to buy with and nothing to sell. This is the strongest single safeguard, and it costs nothing, because the owner places real orders in the normal account.
3. **Trade approvals are off by default for external agents.** With approvals on, "your agent cannot place an order until you approve it". The owner turns them on. The nightly run reads the setting and stops if it is off.
4. **An MCP server is an HTTP endpoint; a client chooses which tools it calls.** A small program built on the official MCP Python SDK (its streamable-HTTP client, `ClientSession.list_tools` and `ClientSession.call_tool`) connects, lists the tools and calls only the names its code allows. No model is involved, so no text from a filing, a news line or a tool result can steer it. For Claude Code sessions, deny rules block "in every mode, including `bypassPermissions`"; a deny at any settings level cannot be overridden by an allow anywhere; a hook with `"onFailure": "block"` fails closed (Claude Code v2.1.295 or later); managed settings under `C:\Program Files\ClaudeCode\` need administrator rights and outrank everything else. Those stay as a second layer.
5. **The weak point is the token on disk, not the rules.** Whatever holds the sign-in (the program's own token file, or Claude Code's `%USERPROFILE%\.claude\.credentials.json`) is protected only by file permissions. Any program running as that Windows user could read it and talk to the endpoint directly. That includes the screener's nightly sessions, which may run Python. **So the connection lives under a separate, standard Windows user that nothing else runs as, in a folder only an administrator can change.**

---

## 2. The design: a deterministic fetch, separate from the investor

```
  Windows user "rhreader" (standard user; nothing else runs as it)          Owner's Windows user
  ----------------------------------------------------------------          ---------------------------------------
  03:10 task "Broker Read"                                                   03:30 task "Paper Investor"
   C:\RHReader\venv\Scripts\python.exe -I C:\RHReader\run\rh_fetch.py nightly   python -m investor nightly
     1. self-test (ACLs, pinned files, CLI version if installed, guard cases)    reads C:\RHReader\out\
     2. connect with the stored token (never an interactive sign-in)              positions-snapshot.json  (read-only)
     3. list_tools -> must equal the pinned list, or stop                        the analyst: no tools, no MCP server,
     4. call_tool only for names in a hard-coded tuple of seven                  never sees the Robinhood server
     5. code builds out\positions-snapshot.json (no account numbers)
```

- **No model holds the connection.** The fetch is a plain Python program. There is no prompt, so there is nothing to inject into; Robinhood's answers are parsed as data and never interpreted.
- **The investor's model never has the Robinhood server** (INVESTOR-SPEC.md 15.2: every analyst call has no tools and an empty MCP config, and S2 checks it every night). The investor's clerk reads one JSON file, and nothing from it ever goes into an analyst brief.
- **Brokerage data stays on the PC.** Positions and balances go from Robinhood to the program and into one local file; nothing is sent to the model provider.
- **One call site, one allowlist.** The only `call_tool` in the program is inside `guarded_call(name, args)`, which refuses (raises, before any network traffic) any name that is not exactly one of the seven in `ALLOWED` (a module-level tuple), or that fails the same name rules as the machine-wide guard (section 5). A test checks that `call_tool` appears nowhere else in the code.
- **Default deny for change.** A tool list that differs in any way from the pinned list (added, removed or renamed tool; changed input schema of an allowed tool) stops the night before any tool is called.
- **Where the token comes from is confirmed at I10, step B0** (section 8): either the program's own sign-in through the MCP SDK's OAuth support (preferred), or Claude Code's stored credentials for `rhreader`. If neither works unattended, Phase 2 is not built.

---

## 3. The seven allowed read tools

| Tool (exact published name) | Why it is needed | Name status |
|---|---|---|
| `get_trade_approval_setting` | First call every night; the run stops if approvals are off | **confirmed** in Robinhood's "Trading with your agent" article (Dec 2026); live name and output field **to confirm** at I10 |
| `get_accounts` | List of accounts, their type and nicknames (account numbers are dropped by code) | confirmed in the article; output fields to confirm |
| `get_portfolio` | Cash, buying power and totals per account | confirmed; whether it covers all accounts in one call to confirm |
| `get_equity_positions` | Shares held per ticker | confirmed; whether it takes an account parameter to confirm |
| `get_equity_orders` | Open and recent orders (to reconcile proposals, and to raise an alarm on any agent-tagged order) | confirmed; how agent orders are tagged in the result to confirm |
| `get_equity_tax_lots` | Lot dates and cost basis, for the information lines of real-account proposals (never in a brief) | confirmed |
| `get_equity_quotes` | Reference prices for proposals | confirmed |

"Confirmed" means the name is published in Robinhood's help article as of Dec 2026. "To confirm" means the owner's setup run lists the live tools (`rh_fetch.py list-tools`, step B7) and records the differences before anything runs. Robinhood says more tools are planned, so the list will change; the nightly check stops the run when it does (section 7).

Optional, only if the owner holds them: `get_option_positions`, `get_crypto_positions` (read-only; OPEN-QUESTIONS.md Q21). Adding one changes the tuple in the code, the pinned files and the guard, all by hand, as administrator. Not allowed: every banking tool (sensitive and not needed), market data the screener already has, watchlists, scanner, charting, alerts, and every tool that places, reviews, previews, cancels, exercises, creates, updates, deletes, adds, removes, sets, follows, declines, marks or runs anything.

---

## 4. Deny rules (managed settings, administrator-only; the second layer)

No Claude Code session needs the Robinhood server in this design. The deny rules exist for any Claude session on the PC that might ever see it: the interactive sign-in session of option (b) in step B0, a session someone starts as `rhreader`, or a connector added by mistake. They list all published write names, the banking tools, and name patterns for future tools, in `C:\Program Files\ClaudeCode\managed-settings.json` (section 9.1), so nothing below an administrator can lift them, and they apply to every Claude Code session on the PC, the owner's included. Prefix patterns (`place_*`) are documented; infix patterns (`*transfer*`) are covered by the docs' "glob patterns in the tool-name position" but are **to confirm** at I10, which is why exact names are listed too.

---

## 5. Guards

- **In the fetch program (the first layer).** `guarded_call` allows a name only if it is exactly one of the seven in `ALLOWED`, starts with `get_`, matches `^get_[a-z_]+$`, and contains no write verb as a word (the verb list of 9.2). Anything else raises `RefusedTool` before a request is sent, the night stops with `ok: false`, and `incident` names the refused tool (a refusal means a bug or tampering, never normal operation). `ALLOWED` is written in the code, which lives in the administrator-owned `run\` folder; nothing reads it from a file a session could edit.
- **Machine-wide hook for Claude sessions (the second layer)** (managed, matcher `mcp__robinhood-trading__.*`, `rh-guard.ps1`): the same three tests on any Robinhood tool a Claude session tries to call. Anything else exits 2. Any error, empty input or bad JSON blocks: the script catches and exits 2. **A hook that fails to start or times out is blocked only by `onFailure: block`, which needs Claude Code v2.1.295 or later; the self-test checks the version** (section 7) wherever Claude Code is installed for `rhreader`, and the monthly check covers the owner's own install.
- **Never test a guard by calling a write tool.** `guarded_call` is tested with a fake session object that records calls; `rh-guard.ps1` is tested by piping synthetic JSON into it (step B10). A failed guard plus a real call could place a real order.

---

## 6. The snapshot contract (`C:\RHReader\out\positions-snapshot.json`)

Written by `rh_fetch.py` (as `rhreader`); readable, not writable, by the owner's user; read by the investor's `holdings.read_broker_snapshot` in place of `holdings.csv`.

```json
{
  "schema": "broker-snapshot/1",
  "ok": true,
  "written_at_local": "2027-02-01T03:14:22",
  "approvals_on": true,
  "agent_account": {"type": "<agent account type value, confirmed at I10>", "cash": "0.00", "buying_power": "0.00", "positions": 0, "open_orders": 0},
  "accounts": [
    {"nickname": "main", "last2": "07", "cash": "1250.00",
     "positions": [{"ticker": "ZZAL", "shares": "3.200000", "avg_cost": "88.10",
                    "lots": [{"acquired": "2026-11-04", "shares": "3.200000", "cost": "88.10"}]}],
     "open_orders": [{"ticker": "ZZCH", "side": "sell", "qty": "2.00", "type": "limit", "placed_local": "2027-01-29T10:02:00"}]}
  ],
  "quotes": {"ZZAL": {"price": "135.20", "time_local": "2027-02-01T03:14:20"}},
  "tool_calls": ["get_trade_approval_setting", "get_accounts", "get_portfolio", "get_equity_positions",
                 "get_equity_orders", "get_equity_tax_lots", "get_equity_quotes"],
  "self_test": {"acl": "pass", "pinned_tools": "pass", "pinned_schemas": "pass", "guard_cases": "pass",
                "claude_cli": "not_installed", "refused_calls": 0},
  "client": {"program_sha256": "...", "sdk_version": "<pinned>", "token_source": "own_oauth"},
  "incident": null
}
```

Rules, enforced by the program and again by the investor's reader (`test_broker_snapshot_contract`):
- **Field classes.** Every string field belongs to exactly one class, and a value that does not match its class fails the snapshot: money, shares, quantities and prices `^-?[0-9]+\.[0-9]{2,6}$`; dates and times `^[0-9]{4}-[0-9]{2}-[0-9]{2}(T[0-9]{2}:[0-9]{2}:[0-9]{2})?$`; tickers `^[A-Z0-9.\-]{1,8}$`; fixed enums (`side`, `type`, the self-test values); hashes and versions in `client`; and **identifier fields** (`nickname`, `last2`, any free-text label).
- **No account numbers.** The program never copies an account number. In identifier fields any run of 5 or more digits fails the snapshot; `last2` is at most two characters. The digit-run rule does not apply to money, shares, prices or times, which their own patterns constrain.
- **The agent account** is recognised by code from a field Robinhood returns (the account type from `get_accounts`, confirmed at I10), never by a nickname the owner typed. It is never a sleeve.
- **`ok` is false** whenever `approvals_on` is false, the agent account shows any cash, buying power, position or order, any self-test part failed, `refused_calls` is not 0, the tool list differed from the pinned list, or the sign-in needs the owner. With `ok: false` the investor uses `holdings.csv` if present (marked) or writes no real-account proposals, and puts the snapshot's `incident` or reason at the top of the log.
- The investor's sleeve is the account the owner names (`settings.local.json` `sleeve_account`, a nickname).

---

## 7. The nightly fetch (`rh_fetch.py nightly`, as `rhreader`, task "Broker Read", Monday-Friday 03:10)

1. **Self-test** (any failure writes `ok: false` with the reason and stops; no network call has been made yet):
   - **Folder permissions.** For `C:\RHReader` and each subfolder, the security descriptor (`(Get-Acl <path>).Sddl`, run through `powershell.exe` with a fixed argument list) equals the line pinned in `config\acl-pinned.txt`. A change (for example the owner's user gaining write anywhere) stops the run.
   - **Claude Code version**, only if Claude Code is installed for `rhreader` (option b of step B0): `claude --version` must not be below `config\min-version.txt` (2.1.295, the first version that honours `onFailure: block`). Not installed: recorded as `not_installed`, which is the expected state for option (a).
   - **Guard cases.** `guarded_call` is run against a fake session with every pinned name, every published write name and the synthetic names `place_equity_order`, `transfer_funds`, `new_unknown_tool`, `GET_ACCOUNTS`, `get_accounts; place`, `get_accounts ` (trailing space): only the seven reach the fake; every other one raises. `rh-guard.ps1` gets the same names as synthetic JSON, plus empty input and malformed JSON: exit 0 only for the seven.
2. **Connect** with the stored token (section 8, B0). The program never starts an interactive sign-in at night: its OAuth redirect handler raises in `nightly` mode. If the token is missing, expired and cannot be refreshed, or Robinhood answers that sign-in is needed: no broker read tonight; `ok: false`, reason "Robinhood sign-in needed: run `rh_fetch.py login` as rhreader" (or, for option b, `claude mcp login robinhood-trading` as rhreader).
3. **Tool-list check.** `list_tools` (following every page cursor) must return exactly the names in `config\tools-pinned.txt`, and each allowed tool's input schema (canonical JSON, sha256) must equal `config\tools-schemas-pinned.json`. Any added, removed or renamed tool, or a changed schema, stops the run with "Robinhood changed its tool list; review before the next run". The owner reviews, re-classifies and updates the pinned files, the deny rules and the guards by hand.
4. **Calls**, all through `guarded_call`: `get_trade_approval_setting` first; if approvals are not on, stop before any other call. Then `get_accounts`, then per account `get_portfolio`, `get_equity_positions`, `get_equity_orders` and `get_equity_tax_lots` (or once each, if I10 shows a call covers every account), then `get_equity_quotes` for the tickers held. A hard cap of `2 + 4 × accounts + 1` calls and a 5-minute overall timeout stop a looping client (`test_fetch_calls_cover_accounts`).
5. **Code builds the snapshot** from the tool results (structured content where present, otherwise the text content parsed as JSON; which one is confirmed at I10); drops account numbers; checks the agent account is empty; validates the field classes of section 6; writes the file atomically (temp file, then rename).
6. **Incidents.** A refused call, any agent-tagged order or pending approval, any non-zero agent account: `incident` set, `ok: false`. The owner treats any approval request or agent-trade notification in the app as an incident: decline it, disconnect the agent in the app, check the logs.
7. The program keeps no copy of the raw tool results on success; on failure it keeps them in `logs\` for 7 days (account numbers removed first).

---

## 8. The owner's steps (a plan to follow later, nothing is done now)

Robinhood's page gives, for Claude Code: `claude mcp add robinhood-trading --transport http https://agent.robinhood.com/mcp/trading`, then `/mcp`, select `robinhood-trading`, authenticate. In this plan those steps are used **only** to sign in, and only if option (b) below is chosen: inside a dedicated folder, at local scope, as a separate Windows user; never at user scope, never in the screener repo, and never as a claude.ai or Claude Desktop connector (those appear in every Claude Code session signed in to the account, including the screener's nightly ones). The nightly read is always the program, never a Claude session.

**A. Robinhood side (owner, in the app)**
1. Read the external-agent help article and the account and agentic agreements shown in the app. Decide whether to accept them.
2. During sign-in (step B6) Robinhood prompts to open the agent ("MCP") account. Choose a **cash** account (deselect limited margin) and **do not fund it**. Do not onboard crypto for it; do not request an options level for it.
3. After connecting: the agent account's tab, then the connected agent, **Agent Settings**, **Safety Controls**, **Trade approvals: ON**. Confirm the account shows $0 buying power and no positions.

**B. Windows (as administrator, then as `rhreader`)**

0. **Confirm the token source first (I10, before anything else is set up).** The build session reads the installed MCP SDK's documentation and Robinhood's published sign-in metadata (no sign-in, no tool call) and writes down, for each option, what is known and what only the owner's first sign-in can show:
   - **(a) The program's own sign-in (preferred).** `rh_fetch.py login`, run once by the owner as `rhreader`, uses the SDK's OAuth client support (`OAuthClientProvider` with a `TokenStorage` that writes `C:\RHReader\token\tokens.json`). It needs Robinhood to accept the SDK's client registration (dynamic registration, or a client metadata document, which needs a public HTTPS address this plan does not have) and a loopback redirect, and to issue a refresh token. Nightly runs then refresh without the owner.
   - **(b) Claude Code's stored credentials for `rhreader`.** The owner signs in with Robinhood's page steps (B6b), and the program reads the token Claude Code stored. The file's format is not documented and refreshing it outside Claude Code is not a documented operation, so (b) is used only if I10 finds a documented way to read and refresh it.
   - **Neither works unattended** (registration refused, no refresh token, a lifetime too short to run nightly, or an undocumented file): stop. Phase 2 is not built; `holdings.csv` stays the source. Do not fall back to a Claude session with the server.
   - Record the outcome, the token's observed lifetime after the first week, and whether refresh worked, in `C:\Investor\broker-setup\B0-result.md`.
1. *(owner, admin)* Create a standard local user `rhreader` (no GitHub credentials, no access to the screener repo, to `C:\Investor\` or to OneDrive).
2. *(owner, admin)* **Create `C:\RHReader\` as administrator, outside `C:\Investor\`** (a folder the owner's user owns cannot protect a child: a user with "delete subfolders and files" on the parent can rename the child away and put its own folder, and code, in its place). Turn off inheritance on the root. Subfolders and rights:

   | Folder | Administrators, SYSTEM | `rhreader` | Owner's user |
   |---|---|---|---|
   | `C:\RHReader\` (root), `config\`, `run\`, `venv\` | full control | read and execute | none |
   | `token\` | full control | modify | none |
   | `out\`, `logs\` | full control | modify | `out\`: read only; `logs\`: none |

   Then record each folder's `(Get-Acl <path>).Sddl` in `config\acl-pinned.txt`.
3. *(owner, admin)* Install the one extra library, the official MCP Python SDK, into `C:\RHReader\venv\` with its version and hashes pinned (`pip install --require-hashes -r config\requirements.txt`). It lives outside `paper\`, so the investor's own "no broker code" test (S4) is unaffected. The owner's OK for this library is part of the Q18 answer.
4. *(owner, admin)* Check that no screener runner uses `--dangerously-skip-permissions` (today `scripts/nightly-screener.ps1` uses `--permission-mode acceptEdits`) and that no other routine uses auto mode. Write `managed-settings.json` (9.1) and `hooks\rh-guard.ps1` (9.2) under `C:\Program Files\ClaudeCode\`. **Before copying the managed file, validate it**: `python -c "import json,sys;json.load(open(sys.argv[1]))" managed-settings.json`; after copying, run `claude --version` and `claude -p "Reply OK." --max-turns 1` as the owner. A managed file that is present but cannot be parsed stops **every** Claude Code session on the PC, the nightly screener's included. In the owner's own `%USERPROFILE%\.claude\settings.json`, set `"disableClaudeAiConnectors": true`.
5. *(owner, admin)* Copy the reviewed files from `C:\Investor\broker-setup\` into `C:\RHReader\run\` and `config\` (9.3-9.5), and check that each copy's sha256 equals the reviewed file's (a process running as the owner can change `broker-setup\` between review and copy).
6. **Sign in, as `rhreader`** (option a): `C:\RHReader\venv\Scripts\python.exe -I C:\RHReader\run\rh_fetch.py login`, and finish Robinhood's sign-in and agent-account steps in the browser it opens.
   **6b** (option b only): install Claude Code for `rhreader`, sign in with the owner's own subscription, set `rhreader`'s `%USERPROFILE%\.claude\settings.json` to `{"disableClaudeAiConnectors": true, "enableArtifact": false, "cleanupPeriodDays": 7, "permissions": {"denyInsteadOfPrompting": true, "defaultMode": "dontAsk"}}`, then in `C:\RHReader\signin\` (administrator-created, `rhreader` modify): `claude mcp add --transport http --scope local robinhood-trading https://agent.robinhood.com/mcp/trading` (the docs put `--transport` before the name; Robinhood's page order should be equivalent), then `claude mcp login robinhood-trading` (or `/mcp`, select robinhood-trading, Authenticate). The managed denies and hook are in force and the session has no allow rules, so it cannot call any Robinhood tool. Exit; never use that folder for anything else.
7. **List the tools, as `rhreader`:** `rh_fetch.py list-tools` (it calls `list_tools` only). Copy the names into `config\tools-pinned.txt` and the seven allowed tools' schema hashes into `config\tools-schemas-pinned.json` (administrator writes both); compare with section 3 and the research's full table and note any difference.
8. Fill in what I10 confirmed: the agent account's type value, the approval setting's field, whether calls take an account parameter, the result format.
9. *(owner, admin)* Write `config\min-version.txt` (`2.1.295`) and check the installed Claude Code version on every Windows user that runs it.
10. **Guard tests (no Robinhood calls):** `rh_fetch.py selftest --offline`. Every write name, the synthetic names, empty input and malformed JSON must be refused (by `guarded_call`) or blocked (exit 2 from `rh-guard.ps1`); the seven must pass.
11. **Dry run** by hand, as `rhreader`: `rh_fetch.py nightly --dry-run` (writes to `out\dry-run\`). Check that only the seven tools were called, the snapshot has no account number, every field matches its class, and the agent account reads $0. **Never test by asking anything to place an order.**
12. *(owner, admin)* Register the task "Broker Read" as `rhreader` ("run whether user is logged on or not"), Monday-Friday 03:10, 15-minute limit, action `C:\RHReader\venv\Scripts\python.exe -I C:\RHReader\run\rh_fetch.py nightly`.
13. Set `broker_snapshot` in the investor's `settings.local.json` to `C:\RHReader\out\positions-snapshot.json`, and `sleeve_account` to the nickname of the normal account.

---

## 9. File contents

### 9.1 `C:\Program Files\ClaudeCode\managed-settings.json` (machine-wide; administrator-only)

```json
{
  "permissions": {
    "disableBypassPermissionsMode": "disable",
    "deny": [
      "mcp__robinhood-trading__place_equity_order", "mcp__robinhood-trading__cancel_equity_order",
      "mcp__robinhood-trading__review_equity_order", "mcp__robinhood-trading__place_option_order",
      "mcp__robinhood-trading__cancel_option_order", "mcp__robinhood-trading__review_option_order",
      "mcp__robinhood-trading__exercise_option", "mcp__robinhood-trading__cancel_option_exercise",
      "mcp__robinhood-trading__place_crypto_order", "mcp__robinhood-trading__cancel_crypto_order",
      "mcp__robinhood-trading__preview_crypto_order", "mcp__robinhood-trading__place_advanced_order",
      "mcp__robinhood-trading__cancel_advanced_order", "mcp__robinhood-trading__review_advanced_order",
      "mcp__robinhood-trading__decline_trade_approval",
      "mcp__robinhood-trading__get_bank_accounts", "mcp__robinhood-trading__get_banking_transactions",
      "mcp__robinhood-trading__get_credit_card_account", "mcp__robinhood-trading__get_credit_transactions",
      "mcp__robinhood-trading__place_*", "mcp__robinhood-trading__cancel_*", "mcp__robinhood-trading__exercise_*",
      "mcp__robinhood-trading__review_*", "mcp__robinhood-trading__preview_*", "mcp__robinhood-trading__create_*",
      "mcp__robinhood-trading__update_*", "mcp__robinhood-trading__delete_*", "mcp__robinhood-trading__add_*",
      "mcp__robinhood-trading__remove_*", "mcp__robinhood-trading__set_*", "mcp__robinhood-trading__follow_*",
      "mcp__robinhood-trading__unfollow_*", "mcp__robinhood-trading__decline_*", "mcp__robinhood-trading__mark_*",
      "mcp__robinhood-trading__run_*", "mcp__robinhood-trading__submit_*", "mcp__robinhood-trading__replace_*",
      "mcp__robinhood-trading__modify_*", "mcp__robinhood-trading__approve_*",
      "mcp__robinhood-trading__*transfer*", "mcp__robinhood-trading__*deposit*", "mcp__robinhood-trading__*withdraw*"
    ]
  },
  "hooks": {
    "PreToolUse": [
      {"matcher": "mcp__robinhood-trading__.*",
       "hooks": [{"type": "command", "command": "powershell.exe",
                  "args": ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "C:\\Program Files\\ClaudeCode\\hooks\\rh-guard.ps1"],
                  "timeout": 60, "onFailure": "block"}]}
    ]
  }
}
```

`disableAutoMode` is left out until the owner has checked that no other routine uses auto mode (step B4). The 60-second timeout leaves room for a cold PowerShell start; a timeout still blocks (`onFailure: block`).

### 9.2 `C:\Program Files\ClaudeCode\hooks\rh-guard.ps1` (fail closed)

```powershell
# Robinhood read-only guard for Claude sessions. Exit 0 = no objection (permission rules still decide). Exit 2 = block.
# Any error, empty input or unexpected shape blocks.
$ErrorActionPreference = 'Stop'
try {
    $raw = [Console]::In.ReadToEnd()
    if ([string]::IsNullOrWhiteSpace($raw)) { throw 'empty input' }
    $evt  = $raw | ConvertFrom-Json
    $name = [string]$evt.tool_name
    $prefix = 'mcp__robinhood-trading__'
    if (-not $name.StartsWith($prefix, [StringComparison]::Ordinal)) { [Console]::Error.WriteLine("rh-guard: unexpected tool $name"); exit 2 }
    $tool = $name.Substring($prefix.Length)
    $allow = @('get_trade_approval_setting','get_accounts','get_portfolio','get_equity_positions',
               'get_equity_orders','get_equity_tax_lots','get_equity_quotes')
    $verbs = '(^|_)(place|cancel|exercise|review|preview|create|update|delete|add|remove|set|follow|unfollow|decline|mark|run|submit|replace|modify|transfer|deposit|withdraw|close|liquidate|buy|sell|approve)(_|$)'
    if ($tool -cnotmatch '^get_[a-z_]+$') { [Console]::Error.WriteLine("rh-guard: $tool is not a read tool name"); exit 2 }
    if ($tool -match $verbs)              { [Console]::Error.WriteLine("rh-guard: $tool contains a write verb"); exit 2 }
    if ($allow -cnotcontains $tool)       { [Console]::Error.WriteLine("rh-guard: $tool is not on the read allowlist"); exit 2 }
    exit 0
} catch {
    [Console]::Error.WriteLine("rh-guard: error, blocking: $($_.Exception.Message)"); exit 2
}
```

The allowlist is written in the script, not read from a file a session could edit; changing it needs an administrator. In this design no Claude session is expected to reach it; it is there for the case where one does.

### 9.3 `C:\RHReader\run\rh_fetch.py` (the core; the build session writes the rest around it)

```python
# Deterministic Robinhood read. No model. Calls only the seven names below, by exact string.
import re

ALLOWED = ("get_trade_approval_setting", "get_accounts", "get_portfolio", "get_equity_positions",
           "get_equity_orders", "get_equity_tax_lots", "get_equity_quotes")
_READ_NAME = re.compile(r"^get_[a-z_]+$")
_WRITE_VERB = re.compile(r"(^|_)(place|cancel|exercise|review|preview|create|update|delete|add|remove|set|follow|"
                         r"unfollow|decline|mark|run|submit|replace|modify|transfer|deposit|withdraw|close|"
                         r"liquidate|buy|sell|approve)(_|$)")

class RefusedTool(Exception):
    pass

async def guarded_call(session, name, args):
    # The only call_tool in the program (test_single_call_site).
    if not isinstance(name, str) or name not in ALLOWED or not _READ_NAME.match(name) or _WRITE_VERB.search(name):
        raise RefusedTool(name)
    return await session.call_tool(name, args)
```

Around it: `main(mode)` with modes `nightly`, `nightly --dry-run`, `login`, `list-tools` and `selftest --offline`; the SDK's streamable-HTTP client (the function's name differs between SDK versions; use the pinned version's) with its OAuth provider and a `TokenStorage` on `token\tokens.json` (option a) or a reader for option (b); `list_tools` over every page; the snapshot builder and validator; an atomic writer. In `nightly` mode the OAuth redirect handler raises `SignInNeeded`; only `login` may open a browser.

### 9.4 `C:\RHReader\config\` (administrator writes; `rhreader` reads)

- `tools-pinned.txt`: the full live tool list, one bare name per line (step B7).
- `tools-schemas-pinned.json`: `{tool name: sha256 of its input schema as canonical JSON}` for the seven.
- `acl-pinned.txt`: one line per folder, `<path>` tab `<Sddl>` (step B2).
- `min-version.txt`: `2.1.295`.
- `requirements.txt`: the MCP SDK and its dependencies, exact versions with `--hash` lines.
- `server-url.txt`: `https://agent.robinhood.com/mcp/trading`. The program refuses any other URL and any redirect off that origin.

### 9.5 The task

Registered by the owner as administrator (step B12) to run as `rhreader`. The action is the venv's `python.exe -I` with the full path to `rh_fetch.py nightly`; no PowerShell wrapper and no argument built from a variable.

---

## 10. The token file

Option (a): `C:\RHReader\token\tokens.json`; option (b): `C:\Users\rhreader\.claude\.credentials.json`. Either is readable by `rhreader` and by administrators. Malware running as either could use it outside every rule above. With the agent account at $0 and approvals on, such use could still read the owner's positions and balances (and bank data, through tools that only this plan's own code and the Claude deny rules refuse), but could not buy or sell anything without money in the agent account and without the owner's approval in the app. Its lifetime and refresh behaviour are not documented (step B0 records what is observed). If the PC is compromised, retired or given away: disconnect the agent in the Robinhood app (the agent account's agent settings), and delete the token file as administrator (option b: also run `claude mcp logout robinhood-trading` as `rhreader`). Disconnecting stops new calls; it does not reverse anything already placed (with the account at $0 there should be nothing).

---

## 11. Residual risks, in plain words

1. **The connection can trade.** No setting on Robinhood's side makes it read-only. Every PC-side safeguard is a rule around that authority. If the rules were removed (an administrator edits the program or the managed file, someone runs other code as `rhreader`, or a program uses the token directly), the connection could place orders in the agent account. The $0 balance and approvals-on are what make that harmless. **Keep the agent account empty, always.**
2. **Anything run as `rhreader` can use the token.** Do not use `rhreader` for anything else. In option (b), any Claude session started as `rhreader` in `C:\RHReader\signin\` sees the server; the managed denies and the machine-wide hook still apply there.
3. **The token on disk** (section 10).
4. **The owner's own user, elevated.** The owner's account is likely an administrator. A process the owner runs elevated can change `C:\RHReader\` or read `C:\Users\rhreader\`. The screener's tasks run with `-RunLevel Limited` (`scripts/register-tasks.ps1:193`); the monthly check confirms they still do, and the nightly ACL comparison catches a changed folder.
5. **A broken managed settings file stops every Claude session**, the nightly screener's included (step B4 validates it before copying).
6. **Robinhood-side unknowns:** which trades "may still require approval" with approvals off, whether approvals cover every order type, rate limits, token lifetime, whether Robinhood accepts the SDK's client registration, the agreements' text. Read the agreements before signing; recheck the help article monthly.
7. **Version drift.** In the program: an SDK update could change names or behaviour, so its version and hashes are pinned and an update is a reviewed change. In Claude Code: a hook that fails to start or times out is blocked only by `onFailure: block` (v2.1.295 or later); the self-test checks `rhreader`'s version and the monthly check covers every user.
8. **An approval request could look like a proposal.** This plan never creates one. **Any** approval request or agent-trade notification in the app is an incident: decline it, disconnect the agent, check the logs.

Removed by this design: prompt injection into whatever holds the connection (no model holds it), and brokerage data sent to the model provider (none is).

---

## 12. When Robinhood adds tools, and the monthly check

- Default deny in the program (the exact tuple), in the pinned-list comparison (any change stops the night), and, for Claude sessions, in the guard allowlist and the managed verb patterns. A new **read** tool is never used until the owner adds it to the tuple, the pinned files and the guard by hand.
- Monthly, and after any Claude Code, SDK or Robinhood update:
  - [ ] Robinhood app: the agent account shows $0 and no positions; trade approvals ON; no pending approval requests; no agent-tagged orders.
  - [ ] As the owner's own user, in the screener folder: `claude mcp list` shows no `robinhood-trading`, and `/mcp` shows no Robinhood connector from claude.ai.
  - [ ] `icacls C:\RHReader` (and each subfolder) shows no write right for the owner's user; the nightly ACL check has passed every night.
  - [ ] Claude Code is v2.1.295 or later for every Windows user that runs it; `/status` as the owner lists managed settings.
  - [ ] The screener's scheduled tasks still run with `-RunLevel Limited`.
  - [ ] `rh_fetch.py selftest --offline` passes.
  - [ ] Last 7 snapshots: `ok: true`, no `incident`, no account numbers, `refused_calls` 0.
  - [ ] Robinhood's tool list unchanged since the last check, or reviewed and re-pinned.

---

## 13. The default: no connection (`holdings.csv`)

Phase 1, the automatic fallback on any night the snapshot is missing or `ok: false`, and the permanent answer if step B0 finds no unattended sign-in:
- The owner keeps `C:\Investor\inbox\holdings.csv` by hand (INVESTOR-SPEC.md 11.3): ticker, shares, cost basis, acquired date, an account nickname (never a number), and an `include` column for the sleeve. Five minutes a week, from the app or a statement.
- Prices come from the screener's own nightly panel; a ticker outside it is marked "price not in screener data" and valued at the owner's last entered price.
- Reconciliation and staleness are as INVESTOR-SPEC.md 11.2.
- **Lost:** live cash, pending orders, exact lots and fresh quotes, all of which only sharpen proposals the owner places by hand anyway. **Gained:** no token, no trading authority anywhere on the PC, nothing to re-authenticate.

---

## 14. Tests (milestone I10; in `C:\Investor\broker-setup\tests\` and the investor's own suite)

| Test | Asserts |
|---|---|
| `test_guarded_call_allows_exactly_seven` | With a fake session, each of the seven names reaches the fake; nothing else does. |
| `test_guarded_call_refuses_everything_else` | Every published write name, every banking name and every synthetic name of section 7 raises `RefusedTool`, and the fake records no call. |
| `test_single_call_site` | `call_tool` appears in the program's source exactly once, inside `guarded_call`; `ALLOWED` is a tuple literal of the seven names. |
| `test_tool_list_change_stops_run` | A fake `list_tools` with one extra tool, one missing tool, a renamed tool, a second page with an extra tool, or a changed input schema of an allowed tool stops the night before any `call_tool`. |
| `test_nightly_never_signs_in` | In `nightly` mode an expired token with a failed refresh gives `ok: false`, "sign-in needed", and no browser or redirect handler runs. |
| `test_server_url_pinned` | Any URL other than `config\server-url.txt`, or a redirect off its origin, is refused. |
| `test_acl_change_stops_run` | A fixture Sddl that differs from `acl-pinned.txt` gives `ok: false` before any network call. |
| `test_selftest_refuses_old_cli` | With Claude Code installed and `claude --version` below `min-version.txt`, the self-test fails; not installed passes as `not_installed`. |
| `test_fetch_calls_cover_accounts` | Fixtures with 1, 2 and 4 accounts complete within the call cap; a fake that never ends stops at the cap. |
| `test_rh_guard_allowlist` | Each of the seven names exits 0. |
| `test_rh_guard_blocks_write_verbs` | Every published write name and every synthetic name of section 7 exits 2. |
| `test_rh_guard_fails_closed_on_bad_input` | Empty input, malformed JSON and a non-Robinhood tool exit 2. |
| `test_managed_settings_contents` | The managed file parses as JSON, holds every deny of 9.1 and the hook with `onFailure: block` and timeout 60; `disableBypassPermissionsMode` is `disable`. |
| `test_snapshot_built_from_tool_results` | Fixture tool results give the snapshot of section 6. |
| `test_snapshot_has_no_account_numbers` | A fixture with `"3.200000"` shares and `"12500.00"` cash passes; an account-number-like nickname (for example `acct 51234987`), or such a run in any identifier field, fails the snapshot; a money field that does not match its pattern fails it. |
| `test_agent_account_found_by_type` | The agent account is recognised from the returned type field, not from a nickname; a normal account nicknamed "agent" does not become the agent account. |
| `test_agent_account_nonzero_is_incident` | Any cash, buying power, position or order in the agent account sets `ok: false` and `incident`. |
| `test_approvals_off_stops_before_other_calls` | A fixture where the first result says approvals are off leads to no further call and `ok: false`. |
| Investor: `test_broker_snapshot_contract`, `test_investor_never_has_robinhood_server` | The investor reads only the file and validates it as section 6; every analyst call's init event still lists zero MCP servers; the program files in `paper\` contain no Robinhood host or tool name (S4, INVESTOR-SPEC.md 15.4). |

---

## 15. Not verified (to confirm at I10, before anything runs)

- Which token source works unattended (step B0): whether Robinhood accepts the SDK's client registration and a loopback redirect, issues a refresh token, and how long tokens last; or whether Claude Code's stored credentials can be read and refreshed by documented means.
- The live tool list and each allowed tool's input fields (especially an account parameter), the result format (structured content or text JSON), the agent account's type value, the approval setting's field, and how agent orders are tagged in `get_equity_orders`.
- Whether infix deny patterns (`*transfer*`) work for Claude sessions; exact names are listed as well.
- Robinhood's rate limits; whether every customer has the agent option yet (the rollout was not universal).
