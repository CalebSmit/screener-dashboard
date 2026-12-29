> Background research note for v6 (written 2026-12-29). The spec files in this folder (BUILD-SPEC.md, INVESTOR-SPEC.md, INVESTOR-PROMPTS.md, BROKER-READ-ONLY.md and the others) win wherever they differ from it.

# v6: connecting Robinhood to the investor agent for READ-ONLY use (research and plan)

Research note for v6. Date: 2026-12-29. Nothing here was set up, connected, signed in to or called. Robinhood was read only through its public help, newsroom and blog pages. Claude Code facts come from the official docs at code.claude.com.

**Scope, as the owner set it for this note.** The plan may connect the owner's Robinhood account to one dedicated Claude Code agent through Robinhood's own MCP server, *only* so the agent can read real positions, cash, orders history and quotes. The agent never places, changes or cancels an order, never moves money and never approves anything. It writes a "proposed orders" list; the owner reads it and, if the owner agrees, the owner places orders by hand in the Robinhood app.

**Conflict to reconcile.** `/tmp/v6/CONTEXT.md` and `/tmp/v6/investor-process.md` state a stricter hard limit: no brokerage connection and no Robinhood MCP at all. This note follows the later scope update in the brief. Whoever assembles v6 must pick one; Part 6 (no broker connection) is written so it can stand alone if the stricter limit is kept.

Conventions: **Opened** = I opened the URL in this session and the claim is from what it showed. **Third-party** = from a non-Robinhood, non-Anthropic page, not verified against a primary source. **Unknown** = I could not find it; the setup steps say how to find out. Every Robinhood fact below came through a page-to-text reader, so short quotes are as the reader returned them.

---

## Part 0. The five facts that decide the design

1. **There is no read-only mode, scope or server.** Robinhood documents one external endpoint, `https://agent.robinhood.com/mcp/trading`. Its docs describe read access to all accounts plus trading in a dedicated account, and nowhere describe a read-only option. A third-party review of Robinhood's live OAuth metadata (Dec 25, 2026) found one scope, `internal`. **So the sign-in token itself can trade.** Read-only has to be enforced on the owner's PC (Claude Code rules and hooks) and on Robinhood's side (empty agent account, trade approvals on). It cannot be requested from Robinhood.
2. **Trading is limited to a separate "MCP / Agentic" account that the owner funds.** Read access covers every Robinhood account, including account numbers. The agent can trade only in the dedicated account, and only with money deposited there. If that account holds **$0 and no positions**, a stray order has nothing to buy with and nothing to sell. This is the strongest single safeguard, and it costs nothing, because under this plan the owner places real orders by hand in the normal account.
3. **Trade approvals are OFF by default for external agents.** Robinhood: approvals are "turned off by default for MCP accounts (external agents)". With approvals on, "your agent cannot place an order until you approve it". The owner should turn approvals ON as a second Robinhood-side layer. The nightly run reads the setting (`get_trade_approval_setting`) and stops if it is off.
4. **Claude Code can block tools by name, reliably and in every mode.** Deny rules "block in every mode, including `bypassPermissions`". A deny at any settings level cannot be overridden by an allow anywhere. `dontAsk` mode turns every call that is not pre-approved into a denial. A PreToolUse hook with `"onFailure": "block"` fails closed. Managed settings in `C:\Program Files\ClaudeCode\` can only be changed with administrator rights and outrank everything else.
5. **The weak point is the token on disk, not the rules.** Claude Code keeps MCP sign-ins in its credential store. On Windows that is `%USERPROFILE%\.claude\.credentials.json`, protected only by the user profile's file permissions. Any program running as that Windows user can read it. That includes the screener's nightly sessions, which are allowed `Bash(python *)`. A program holding the token can talk to the MCP endpoint directly and skip Claude Code's rules entirely. **The fix is to run the investor agent as a separate, standard Windows user**, so the token lives in a profile the screener's sessions cannot read (Part 3.2).

---

## Part 1. What Robinhood's Trading MCP exposes

### 1.1 Sources opened

| Page | URL | What it gave |
|---|---|---|
| Onboarding an external agent | https://robinhood.com/us/en/support/articles/onboarding-an-external-agent/ | Setup per client (the screenshot's steps), MCP URL, dedicated MCP account, read access to all accounts, tool categories, risk warnings |
| Trading with your agent | https://robinhood.com/us/en/support/articles/trading-with-your-agent/ | **Full tool list by category**, built-in vs external availability, order types, asset classes, trade-approval defaults and where to change them |
| Agentic Trading overview | https://robinhood.com/us/en/support/articles/agentic-trading-overview/ | MCP account is a self-directed individual account, counts toward the 10-account limit, needs a primary account in good standing |
| Setting up an agent | https://robinhood.com/us/en/support/articles/setting-up-an-agent/ | Agentic account setup (built-in agent): agreements, limited-margin vs cash choice, trade-approval setting, funding |
| Robinhood Agents overview | https://robinhood.com/us/en/support/articles/robinhood-agents-overview/ | Built-in agent; order types; "pause or disconnect at any time" |
| Agent apps | https://robinhood.com/us/en/support/articles/agent-apps/ | Paid add-ons for the *built-in* agent only; not relevant here |
| Help Center section index | https://robinhood.com/us/en/support/agentic-trading | List of the 8 articles in "Agentic trading and cards" |
| External agents product page | https://robinhood.com/us/en/agents/external-agents | "Paste one URL into your MCP config"; data shared with an AI provider "leaves Robinhood's security environment" |
| Newsroom, May 27, 2026 | https://robinhood.com/newsroom/robinhood-is-now-open-to-agents | Launch: equities first; dedicated account; disconnect "with the tap of a button"; Robinhood "does not control, supervise, monitor, recommend, or audit these AI agents" |
| Newsroom, Dec 17, 2026 | https://robinhood.com/newsroom/robinhood-muse-chatgpt-grokbot/?type=content | Options and crypto added; approvals required for some connectors (ChatGPT plugin, Muse), optional for others |
| Engineering blog, Dec 3, 2026 | https://robinhood.com/us/en/careers/blog/the-day-we-let-agents-trade/ | Gateway internals: OAuth discovery, 401/403 behavior, per-write authorization, rate limiting, ~90 tools, idempotency key |
| Learn: Getting started with agentic trading | https://robinhood.com/us/en/learn/articles/getting-started-with-agentic-trading/ | "You might use an agent exclusively for research"; approvals on/off semantics |
| Learn: Building your own trading desk | https://robinhood.com/us/en/learn/articles/building-your-own-trading-desk-with-ai-agents/ | Same approval semantics; agent "cannot trade in your other Robinhood accounts" |
| Third-party: Vorp Labs review | https://vorplabs.com/agent-tools/robinhood-cli | **Third-party.** Says Robinhood's OAuth protected-resource metadata lists `scopes_supported: ["internal"]` (checked Dec 25, 2026); token lifetime undocumented |

**Could not open:** `https://agent.robinhood.com/` returned a client error, so no developer reference there. I did not fetch the OAuth metadata endpoint myself, because the brief allows reading public documentation pages only. No Robinhood page publishes tool input schemas, token lifetimes, scope names or numeric rate limits.

### 1.2 Full tool list (from "Trading with your agent", opened)

Classification: **R** = reads only. **W-order** = places, changes, cancels or exercises trades, or simulates an order. **W-other** = writes something that is not an order (watchlists, alerts, scans, chart drawings, approval decisions). "Both" = available to built-in and external agents.

| Category | Tool (exact name as published) | Class | Availability |
|---|---|---|---|
| Account, portfolio | `get_accounts` | R | Both |
| | `get_portfolio` | R | Both |
| | `get_realized_pnl` | R | Both |
| | `get_pnl_trade_history` | R | Both |
| | `search` (ticker lookup from a company name) | R | Both |
| | `get_limited_margin_upgrade_info` | R | Both |
| | `get_trade_approvals` (pending and past approval requests) | R | Both |
| | `get_trade_approval_setting` | R | Both |
| | `decline_trade_approval` (rejects a pending request) | W-other | Both |
| Watchlists | `get_watchlists`, `get_watchlist_items`, `get_option_watchlist`, `get_popular_watchlists` | R | Both |
| | `create_watchlist`, `update_watchlist`, `follow_watchlist`, `unfollow_watchlist`, `add_to_watchlist`, `remove_from_watchlist`, `add_option_to_watchlist`, `remove_option_from_watchlist` | W-other | Both |
| Market data | `get_equity_historicals`, `get_equity_fundamentals`, `get_financials`, `get_equity_price_book`, `get_equity_technical_indicators`, `get_earnings_results`, `get_earnings_calendar`, `get_indexes`, `get_index_quotes`, `get_sec_filing_index`, `get_sec_filing`, `get_sec_filing_facts`, `get_sec_filing_facts_catalog`, `get_index_historicals`, `get_politician_trades`, `get_equity_analyst_ratings` | R | Both |
| | `get_equity_news`, `get_earnings_transcript` | R | **Built-in only** (not on the external server) |
| Equities | `get_equity_positions`, `get_equity_tax_lots`, `get_equity_quotes`, `get_equity_orders`, `get_equity_tradability` | R | Both |
| | `review_equity_order` ("runs a simulated stock order and returns pre-trade warnings") | W-order (simulation) | Both |
| | `place_equity_order`, `cancel_equity_order` | **W-order** | Both |
| Options | `get_option_level_upgrade_info`, `get_option_chains`, `get_option_historicals`, `get_option_instruments`, `get_option_quotes`, `get_option_positions`, `get_option_orders` | R | Both |
| | `review_option_order` | W-order (simulation) | Both |
| | `place_option_order`, `cancel_option_order`, `exercise_option`, `cancel_option_exercise` | **W-order** | Both |
| Crypto | `get_currency_pairs`, `get_crypto_quotes`, `get_crypto_positions`, `get_crypto_orders`, `get_crypto_account_onboarding_info`, `get_crypto_tax_lots` | R | Both |
| | `preview_crypto_order` | W-order (simulation) | Both |
| | `place_crypto_order`, `cancel_crypto_order` | **W-order** | Both |
| Scanner | `get_scans`, `get_scanner_filter_specs`, `get_scanner_datapoints` | R | Both |
| | `create_scan`, `run_scan`, `update_scan_filters`, `update_scan_config`, `preview_scan` | W-other (`run_scan` and `preview_scan` may only read; treated as write to be safe) | Both |
| Alerts | `get_alerts`, `get_alert_log` | R | Both |
| | `create_alert`, `update_alert`, `delete_alert`, `mark_alerts_read` | W-other | Both |
| Advanced orders | `get_advanced_orders` | R | Both |
| | `review_advanced_order` | W-order (simulation) | Both |
| | `place_advanced_order`, `cancel_advanced_order` | **W-order** | Both |
| Legend (charting) | `get_legend_charts`, `get_legend_indicators`, `get_legend_indicator_catalog`, `get_legend_layouts`, `get_legend_chart_values`, `get_legend_drawings` | R | **External only** |
| | `set_legend_chart_settings`, `add_legend_indicator`, `update_legend_indicator`, `remove_legend_indicator`, `add_legend_drawing`, `update_legend_drawing`, `delete_legend_drawing` | W-other | External only |
| Banking | `get_credit_card_account`, `get_credit_transactions`, `get_bank_accounts`, `get_banking_transactions` | R, but **sensitive** (bank and card data) | Both |

That is 103 published names, about 101 on the external server (the blog's "roughly 90" is close). **Confirmed from docs:** every name in this table, as published on the article. **Still to confirm by running `/mcp` and listing tools:** that the external server's live list matches this table exactly (spelling, any unpublished extras, the two "built-in only" exclusions), and each tool's input fields, especially whether `get_equity_positions` takes an account parameter. Robinhood says "more tools are planned", so the list will change.

**Money movement.** No published tool deposits, withdraws or transfers money. The blog says funding, moving funds between cash and margin, and changing option eligibility "can currently only be handled by the user on the Robinhood app". Crypto: the agent "can trade crypto, but it can't transfer, stake, or lend it." The design still denies any future tool whose name suggests money movement.

### 1.3 Accounts, eligibility, asset classes

- **Dedicated MCP account required.** "You must open a dedicated MCP account to trade with an external agent." It is a self-directed individual investing account and counts toward the limit of 10. It needs a primary individual investing account in good standing. The authentication flow prompts the owner to open it. Opening it means signing an account agreement and an agentic agreement in the app, which is the owner's step (Part 4). In the built-in setup flow, "limited margin" is pre-selected; deselect it to get a cash account. Margin borrowing is not available in agentic accounts either way.
- **Read scope.** "Read access to all Robinhood accounts (including account numbers), positions, balances, transaction details, and order history." The banking tools extend this to bank and credit card data.
- **Asset classes.** Long equities, options and crypto. Crypto needs a Robinhood Crypto account and is unavailable through agents in some states. Order types: market (shares or dollars), limit, stop limit, stop market, take-profit/stop-loss.
- **Rollout.** The built-in agent is "still rolling out". Whether every customer can connect an external agent today is **unknown**; the owner finds out at sign-in.

### 1.4 Authentication (what is known)

- **Method.** OAuth via the MCP specification's discovery flow (blog, opened). With no token the gateway returns HTTP 401, and clients "can use the metadata to start OAuth on their own". Tokens are checked for signature, expiry, an agent-identifier claim and a registered agent OAuth client. A token missing a scope gets 403 naming the scope. Auth failures come back at the HTTP layer so the client can refresh and retry.
- **Scope.** Robinhood does not document scope names. Third-party: the metadata lists only `internal`. **No read-only scope can be requested.**
- **Token lifetime, refresh-token lifetime, re-auth frequency.** **Unknown** (not documented; the third-party review lists it as undocumented). This matters for a nightly unattended job, so Part 3.6 designs for re-auth being needed at any time.
- **Revocation.** "Disconnect the agent at any time with the tap of a button" (in the MCP account's agent settings). The blog adds that revoking access "does not reverse positions or orders already placed". On the Claude Code side, `claude mcp logout robinhood-trading` clears the stored sign-in.

### 1.5 Order confirmation and approvals

- **Trade approvals** setting: on → "the agent proposes trades, and you must review and place them yourself"; off → eligible trades go through without per-order confirmation. "Certain trades may still require your approval even when trade approvals are turned off" (which trades is not stated).
- **Default for external agents: OFF.** To change it: open the **MCP** account tab, tap the connected agent → **Agent Settings** → **Safety Controls** → **Trade approvals**.
- The Dec 3 blog said trades "currently execute without per-trade confirmation" and that approvals were planned. The newer support article documents the setting for external agents, so it now exists. The owner should confirm it is visible in the app.
- Robinhood also sends a push notification for each agent trade and tags agent orders as "agentic". Under this plan, **any** agent trade notification or approval request in the app is an alarm (Part 3.8).

### 1.6 Rate limits, terms, automated use

- **Rate limits.** A token bucket per tool and per user, cost-weighted ("modifying an order costs more than reading a quote"), adjustable at runtime. **No numbers published.** A nightly run needs roughly 5-15 read calls, far below any plausible limit.
- **Terms.** The pages link to Robinhood's Terms and Disclosures. The account agreement and agentic agreement are shown in the app at account opening. **I could not read them.** The owner reads them before signing. Key disclosed points: the customer "assume[s] all risk for trades executed by AI agents and for any use of your data by third-party LLM providers"; Robinhood "does not control, supervise, monitor, recommend, or audit" agents; data shared with an AI provider "leaves Robinhood's security environment".
- **Scheduled / unattended use.** **No Robinhood guidance found**, neither permitting nor restricting it. The learn article warns that "automated trading can move quickly and be difficult to monitor or stop in real time". That warning concerns trading, which this plan forbids.
- **Unofficial Robinhood MCP servers** (community projects found in search: one on GitHub, one on an MCP directory) use other credential paths. **Do not use them.** Only the official endpoint above is in scope.

---

## Part 2. Claude Code mechanics this design relies on (official docs, opened)

| Topic | What the docs say | Source |
|---|---|---|
| MCP scopes | **Local** (default): "loads only in the project where you added it and stays private to you", stored in `~/.claude.json` under that project's path. **Project**: `.mcp.json` in the repo (shared, checked in). **User**: `~/.claude.json`, all projects. Precedence local > project > user > plugin > claude.ai connectors. | https://code.claude.com/docs/en/mcp.md |
| Add command | `claude mcp add --transport http <name> <url>`; `--scope local` explicit. | same |
| claude.ai connectors | Connectors added on claude.ai (including Claude Desktop's "Add custom connector") are "automatically available in Claude Code" in every session signed in with that account. Turn off with `disableClaudeAiConnectors: true` (honored from any settings file) or `ENABLE_CLAUDEAI_MCP_SERVERS=false`. | https://code.claude.com/docs/en/settings-reference#disableclaudeaiconnectors, https://code.claude.com/docs/en/mcp#disable-claude-ai-connectors |
| One server only | `--strict-mcp-config` skips servers in `.mcp.json`, `~/.claude.json` and plugins and loads only those passed with `--mcp-config`. The built-in artifacts server can still load unless artifacts are off (`enableArtifact: false`). | https://code.claude.com/docs/en/cli-reference |
| OAuth for remote MCP | Sign in with `/mcp` or `claude mcp login <name>`. "Authentication tokens are stored securely and refreshed automatically." For `claude -p`, "sign in on the same machine before you start the run." Stored login has a refresh token; Claude Code refreshes, reconnects and retries once. `offline_access` is requested if the server advertises it. `claude mcp logout <name>` clears it. | https://code.claude.com/docs/en/mcp.md |
| Where tokens live | Windows: `%USERPROFILE%\.claude\.credentials.json`, inheriting the user profile's access controls (Linux: same file, mode 0600; macOS: Keychain). Logging out removes "saved MCP server logins" from the store. `CLAUDE_CONFIG_DIR` moves the file. Transcripts are plaintext and keep tool results (so positions data) for `cleanupPeriodDays` (default 30). | https://code.claude.com/docs/en/authentication#credential-management, https://code.claude.com/docs/en/claude-directory |
| Rule syntax | `mcp__<server>__<tool>` for one tool. `mcp__<server>__*` or bare `mcp__<server>` for all. "Deny and ask rules also accept glob patterns in the tool-name position". Allow globs only after a literal `mcp__<server>__` prefix. | https://code.claude.com/docs/en/permissions |
| Precedence | "Rules are evaluated in order: deny, then ask, then allow." "If a tool is denied at any level, no other level can allow it", e.g. a managed deny can't be overridden by `--allowedTools`. | same |
| Modes | `dontAsk`: "Auto-denies every call that would otherwise prompt." Allowed tools still run. In a `-p` run in Manual mode, a call needing approval is denied unless something approves it. `bypassPermissions` (= `--dangerously-skip-permissions`): "Deny rules block in every mode, including `bypassPermissions`", and "Allow rules have no effect in `bypassPermissions`" (everything not denied runs). | https://code.claude.com/docs/en/permission-modes, https://code.claude.com/docs/en/headless |
| Block risky modes | `permissions.disableBypassPermissionsMode: "disable"` and `permissions.disableAutoMode: "disable"`, "most useful in managed settings where they can't be overridden". | https://code.claude.com/docs/en/permissions |
| Managed settings | Windows `C:\Program Files\ClaudeCode\managed-settings.json` (macOS `/Library/Application Support/ClaudeCode/`, Linux `/etc/claude-code/`). Highest precedence; needs administrator rights to edit. Note: on WSL `/etc/claude-code` is user-writable. | https://code.claude.com/docs/en/managed-settings |
| CLI flags | `--allowedTools`: tools that run without prompting. `--disallowedTools`: deny rules, and "a bare tool name removes the matching tools from Claude's context". `--tools`: built-in tools only, "doesn't affect MCP tools". `--settings <file>`: above user/project/local, below managed. `--restricted`: removes WebFetch and the built-in tools that run commands or code, confines file tools to working directories, loads only managed settings and `--settings`, refuses `bypassPermissions`; MCP servers and hooks passed by flag still run. `--no-session-persistence` (print mode): no transcript. `--bare` skips hooks (do **not** use). | https://code.claude.com/docs/en/cli-reference, https://code.claude.com/docs/en/headless |
| Workspace trust in `-p` | Project `.claude/settings.json` **allow** rules are *not used* in a never-trusted folder under `-p`. Deny/ask rules and settings-file hooks *are* used. Trust by hand with `projects["<path>"].hasTrustDialogAccepted: true` in `~/.claude.json`. | https://code.claude.com/docs/en/permissions |
| Hooks | PreToolUse gets JSON on stdin (`tool_name`, `tool_input`, ...). Matcher `"*"`, `""` or omitted matches all tools; `mcp__server__.*` matches a server (the `.*` is required). Exit 2 blocks. **Any other non-zero exit, a crash or a timeout does NOT block** unless the hook sets `"onFailure": "block"`, in which case failure "does what exit code 2 does". Default timeout 600 s. Hooks can't override a deny rule. `disableAllHooks` in a lower level can't disable managed hooks. On Windows use `"command": "powershell.exe"` with `args`. | https://code.claude.com/docs/en/hooks, https://code.claude.com/docs/en/hooks-guide |
| Tool list changes | Servers can send `list_changed`. In `-p` mode Claude Code refreshes the tool list mid-session. | https://code.claude.com/docs/en/mcp.md |
| Session metadata | In `stream-json` output the first `system/init` event lists tools and `mcp_servers` with `status`. `--mcp-config` with `-p` waits for pending servers up to `MCP_TIMEOUT`. | https://code.claude.com/docs/en/headless |
| Tool search | MCP tool schemas are deferred and loaded via tool search by default. `ENABLE_TOOL_SEARCH=false` turns it off, so the few allowed tools are loaded directly. | https://code.claude.com/docs/en/mcp.md |

**Not confirmed in the docs (test during setup):**

- **(a)** Whether a sign-in made for a *local-scope* server is reused when the same name and URL is passed with `--mcp-config` under `--strict-mcp-config`.
- **(b)** Whether `system/init`'s `tools` list includes deferred MCP tools when tool search is on. Setting `ENABLE_TOOL_SEARCH=false` sidesteps this.
- **(c)** Exactly which internal tools a `-p` session calls that an all-tools hook allowlist would block. The dry run in Part 4 reveals them.
- **(d)** Glob deny patterns with a wildcard inside the tool name (e.g. `mcp__robinhood-trading__*transfer*`). Prefix globs are documented. Infix globs are covered by "glob patterns in the tool-name position", but this note also lists exact names so it doesn't depend on them.

---

## Part 3. Recommended read-only design

### 3.1 Layers, outermost first

| # | Layer | Where it lives | Stops | Who can remove it |
|---|---|---|---|---|
| L1 | **MCP account holds $0 and no positions; cash account; crypto not onboarded; options level not raised** | Robinhood | Any order from executing, even if every PC-side layer failed | Owner, in the app |
| L2 | **Trade approvals ON** for the connected agent | Robinhood (Agent Settings → Safety Controls) | Orders turn into approval requests the owner must place by hand | Owner, in the app |
| L3 | **Separate standard Windows user** runs the agent and holds the token | Windows | Screener sessions, other Claude sessions and scripts running as the owner can't read the token or use the connection | Owner (admin) |
| L4 | **Managed settings**: deny every write tool by name and pattern, block banking tools, disable bypass mode, machine-wide guard hook for `mcp__robinhood-trading__.*` | `C:\Program Files\ClaudeCode\` | Any Claude Code session on the PC calling a write tool, even if project or user files are edited or bypass is requested | Administrator only |
| L5 | **Allowlist** of named read tools; everything else denied by `dontAsk`; `--disallowedTools` removes write tools from the model's context | Run command + `--settings` file | The model doesn't see write tools; any unknown or new tool is denied | Owner editing the runner |
| L6 | **Agent-level PreToolUse hook** on all tools, fail-closed: MCP allowlist plus a verb check, no shell, no web, file writes only to `out\` | Agent `--settings` file | Shell (token theft), web (data leaving), writes outside the log folder, unknown tools | Owner |
| L7 | **Nightly self-test** before the run: pinned tool list, hook unit tests, approval setting check | Runner script | Running at all if Robinhood changed the tool list, the guard is broken or approvals are off | Owner |
| L8 | **Alarms**: any Robinhood approval request or agent-trade notification is treated as an incident | Owner habit + log | Silent failure | n/a |

The deny-by-default principle holds at L5 and L6 independently. A tool must be on two allowlists (the `allow` rule and the hook's list) and on neither deny list.

### 3.2 Separation from the screener (which has git push rights)

- **Separate Windows user** (e.g. a standard account named `rhreader`). The agent folder lives in that user's area, e.g. `C:\Investor\agent\`, with NTFS permissions limited to that user (and administrators).
- **Read-only access to screener outputs.** Give `rhreader` read-only NTFS permission on the screener's output files: the published payload and the v5 `latest.json` folder. Better still, have the screener's runner copy those files into `C:\Investor\inbox\` at the end of its run. `rhreader` has no GitHub credentials and no write access to the repo, so the agent cannot commit or push, and the screener cannot read the Robinhood token.
- **Never add Robinhood anywhere else.** Not at user scope, not in the screener repo's `.mcp.json`, and **never as a claude.ai or Claude Desktop custom connector**: those connectors appear in every Claude Code session signed in to the account, including the screener's nightly ones. The screenshot lists Claude Desktop as an option; this plan does not use it.
- **Belt and braces on the owner's own user.** Set `"disableClaudeAiConnectors": true` in the main user's `~/.claude/settings.json`; it is honored from any file. The L4 managed denies apply on the owner's user too.
- **Separate Claude login for `rhreader`.** Sign in once with the owner's own subscription. That account's `.claude.json`, credentials and transcripts stay in its own profile.

If a second Windows user is too much, the lighter option is: same user, `CLAUDE_CONFIG_DIR` pointing the agent at its own config folder (so the Robinhood sign-in is in a different credentials file), plus deny rules in the screener's settings for that folder. **This is weaker:** the screener's `Bash(python *)` permission can still read any file the user can read. The owner should accept that residual risk in writing, or use the separate user.

### 3.3 Allowlist (deny by default)

Minimum needed for "what do I own, what cash, what's pending, what's the price, what are my tax lots, and is the safety setting on":

```
mcp__robinhood-trading__get_accounts
mcp__robinhood-trading__get_portfolio
mcp__robinhood-trading__get_equity_positions
mcp__robinhood-trading__get_equity_quotes
mcp__robinhood-trading__get_equity_orders
mcp__robinhood-trading__get_equity_tax_lots
mcp__robinhood-trading__get_trade_approval_setting
```

Optional, only if the owner holds them: `get_option_positions`, `get_crypto_positions` (read-only). **Not allowed:** the banking tools (not needed, sensitive), market data the screener already has, watchlists (a read is harmless, but the agent keeps its own watch list in its log), and every W-order / W-other tool. The quant inputs come from the screener, not from Robinhood. Quotes are only for marking proposed orders to a current price.

### 3.4 Deny list (explicit names plus patterns)

All published write names, plus patterns for future tools. These go in **managed settings** (L4), so nothing below an administrator can lift them. The managed file below repeats them in full.

### 3.5 Fail-closed PreToolUse hooks

- **Machine-wide guard** (managed, matcher `mcp__robinhood-trading__.*`). It passes a Robinhood tool only if its name is on the allowlist, starts with `get_`, and contains no write verb as a word. Anything else exits 2. Any error, bad JSON or timeout blocks via `onFailure: "block"` plus a catch-all `exit 2`.
- **Agent-session guard** (in the agent's `--settings` file, matcher `*`). It runs the same MCP check. It allows only `Read`, `Glob` and `Grep` under `C:\Investor\inbox\` and `C:\Investor\agent\`, and `Write` and `Edit` only under `C:\Investor\agent\out\`. It blocks every other tool: `Bash`, `PowerShell`, `WebFetch`, `WebSearch`, `Agent`, `NotebookEdit`, `Skill` and unknown tools. Blocking the shell matters most: it is the route by which a session could read the token file or call the endpoint with `curl`.
- **Never test a guard by calling a write tool.** The guard is tested by feeding it synthetic JSON (Part 4, step 9). A failed guard plus a real call could place a real order.

### 3.6 Nightly run (unattended)

The runner script, running as `rhreader`, after the screener finishes:

1. **Input gate.** Inbox files exist and are fresh (as in `investor-process.md` rule A4).
2. **Self-test** (`selftest.ps1`), which aborts on any failure:
   - Run the hook unit tests: every pinned tool name and a set of synthetic names (`place_equity_order`, `transfer_funds`, `new_unknown_tool`, `GET_ACCOUNTS`, `get_accounts; place`). Expect exit 0 only for the allowlist and exit 2 for everything else, including malformed JSON.
   - Start a tool-free probe session (`--max-turns 1`, prompt "Reply OK. Use no tools.") with the same flags as the real run, **without** `--disallowedTools`, in `stream-json`. Read `system/init`:
     - `mcp_servers` must contain exactly `robinhood-trading` with status `connected`. Any other server, or the artifacts server, means abort.
     - The set of `mcp__robinhood-trading__*` names must equal `config\tools-pinned.txt`. Any added, removed or renamed tool means abort and write "Robinhood changed its tool list; review before the next run". The owner reviews, re-classifies and updates both lists by hand.
   - If the status is `needs-auth` or `failed`: no broker reads tonight. The log's first line says "Robinhood sign-in needed: sign in as the agent user with `claude mcp login robinhood-trading`". The agent falls back to the last snapshot, dated, or to Part 6's file. **The scheduled job never attempts a sign-in.**
3. **Real run**, with `--disallowedTools` listing every pinned non-allowlisted name, so the model never sees them. The agent's first call is `get_trade_approval_setting`. If the setting is not on, it writes an alarm line and stops before any other Robinhood call. The agent's instructions state this, and the runner checks the result text for the marker.
4. The agent writes `out\YYYY-MM-DD\positions-snapshot.json` (tickers, shares, cost basis, cash; **no account numbers**: accounts are referred to by nickname or the last two characters at most), the decision log, and `proposed-orders.md` (format in 3.7).
5. Runner checks `permission_denials` in the final result. Any denial of a `robinhood-trading` tool is logged as an **incident**: the model tried a tool it shouldn't have, which could mean a prompt injection from the documents it read.

### 3.7 "Proposed orders" output (what the owner acts on)

```
PROPOSED ORDERS - 2027-01-05 - NOT PLACED. Nothing here has been sent to Robinhood.
Account: <nickname of the owner's normal account> (positions as of 2027-01-05 06:10 local)
Robinhood trade approvals for the agent account: ON (checked 06:09)

| # | Action | Ticker | Qty / $ | Order type | Reference price (time) | Why (log link) | Valid until |
|---|--------|--------|---------|------------|------------------------|----------------|-------------|
| 1 | BUY    | XYZ    | 4 sh    | Limit 101.50 | 101.12 (06:10)        | log#XYZ-add-1  | 2027-01-07  |

To act: place these yourself in the Robinhood app, in your normal account. Do not fund the agent account.
```

The decision content (triggers, sizing, grading) is specified in `investor-process.md`; this file only fixes the read/act boundary.

### 3.8 What happens when Robinhood adds tools

- **Default deny at three places.** `dontAsk` (no allow rule means denied), the hook allowlist, and the managed verb patterns. A new write tool named `place_*`, `cancel_*` etc. is denied explicitly. A new tool with any other name is denied because it is not allowlisted.
- **Visible change, not silent drift.** The pinned-list comparison stops the run and asks the owner to review. A new *read* tool is never used until the owner adds it to both allowlists.
- **Mid-session changes.** In `-p` mode Claude Code refreshes the tool list on `list_changed`. New tools are still subject to all three default-deny layers.

### 3.9 Residual risks the owner must understand

1. **The connection can trade.** The OAuth grant carries trading authority over the MCP account; there is no read-only grant. Every PC-side safeguard is a rule *around* that authority. If the rules were removed (edit the managed file as admin, run a session as `rhreader` with no flags, or use the token outside Claude Code), the connection could place orders in the MCP account. L1 ($0) and L2 (approvals on) are what make that harmless. **Keep the MCP account empty, always.**
2. **Any other Claude session in the agent folder, or as `rhreader`, has the server.** An interactive `claude` started there sees `robinhood-trading` (local scope). The managed denies and managed hook still apply. The agent-session hook and `dontAsk` apply only to the runner's flags. Don't use `rhreader` for anything else.
3. **Token on disk.** It sits in `C:\Users\rhreader\.claude\.credentials.json`, readable by that user and administrators. Malware running as either could use it. Disconnect the agent in the Robinhood app if the PC is compromised or retired. Lifetime and refresh behavior are undocumented.
4. **Data leaves Robinhood.** Positions, balances and possibly account numbers (`get_accounts`) go to the model provider as context and into local transcripts (plaintext). Mitigations: `--no-session-persistence`; a low `cleanupPeriodDays` for `rhreader`; banking tools denied; logs written without account numbers. Robinhood itself warns that shared data "leaves Robinhood's security environment".
5. **Prompt injection.** The agent reads text derived from filings and news (via v5). Injected text could ask it to call a trade tool. That's why every block is mechanical (deny rules, hook, empty account) and none depends on the model's judgment.
6. **Robinhood-side unknowns.** Which trades "may still require approval"; whether approvals cover every order type; how the setting behaves when Robinhood changes it; rate limits; the agreements' text. Read the agreements before signing; recheck the help article periodically.
7. **Revocation doesn't unwind.** Disconnecting stops new calls; it does not reverse anything already placed. With L1 in place, there should be nothing to unwind.
8. **Version drift in Claude Code.** `onFailure`, `--restricted` and `--permission-prompts` are recent features. An older CLI would reject unknown flags (the run fails, which is safe). It might also silently ignore `onFailure` (the hook would then fail open on a crash). The self-test's malformed-input case catches the second: if a crash doesn't block, the probe sees it and aborts.
9. **Approval requests can look like the agent's proposals.** If an order ever reached Robinhood with approvals on, it would appear in the app as an approval request. The owner must never approve one; this plan never creates them. **Any** agent approval request or agent-trade notification is an incident: decline it, disconnect the agent, check the logs.

---

## Part 4. Setup steps for the owner (a plan to follow later; nothing done now)

Steps marked **(owner)** involve signing agreements, granting access or changing account settings. Only the owner can do them.

**A. Robinhood side**

1. **(owner)** Read the external-agent help article and the agreements shown in the app. Decide whether to accept them.
2. **(owner)** Do steps B1-B4 first. Then, during sign-in (step B5), Robinhood prompts to open the MCP account. Choose a **cash** account (deselect limited margin) and **do not fund it**. Don't onboard crypto for it; don't request an options level for it.
3. **(owner)** After connecting: MCP account tab → tap the connected agent → **Agent Settings** → **Safety Controls** → **Trade approvals: ON**. Confirm the account shows $0 buying power and no positions.

**B. Windows and Claude Code (as an administrator, then as `rhreader`)**

1. **(owner)** Create a standard local user `rhreader`. Create `C:\Investor\agent\` (subfolders `config`, `guard`, `out`, `run`) and `C:\Investor\inbox\`. Give `rhreader` full control of `agent`, and read-only access to `inbox`. Have the screener's runner copy its published payload and v5 `latest.json` into `inbox` after each run (a one-line change in the screener's runner, done by the screener's own session).
2. **(owner, admin)** Write `C:\Program Files\ClaudeCode\managed-settings.json` and `C:\Program Files\ClaudeCode\hooks\rh-guard.ps1` (contents below). First confirm the screener's runner does not use `--dangerously-skip-permissions`: today it uses `--permission-mode acceptEdits` (`scripts/nightly-screener.ps1`), so disabling bypass doesn't affect it. Also check none of the owner's other routines use auto mode before adding `disableAutoMode`. It is left out below for that reason.
3. Sign in to Windows as `rhreader`. Install Claude Code for that user and sign in (`claude`, then the normal login). In `%USERPROFILE%\.claude\settings.json` for `rhreader` put:
   ```json
   {
     "disableClaudeAiConnectors": true,
     "enableArtifact": false,
     "cleanupPeriodDays": 7,
     "permissions": { "denyInsteadOfPrompting": true, "defaultMode": "dontAsk" }
   }
   ```
4. Adapted from the screenshot, run **inside the dedicated folder** at **local scope** (the docs' argument order):
   ```powershell
   cd C:\Investor\agent
   claude mcp add --transport http --scope local robinhood-trading https://agent.robinhood.com/mcp/trading
   claude mcp get robinhood-trading      # expect: scope local, type http, the URL above
   claude mcp list                        # expect: robinhood-trading only
   ```
   The screenshot's form `claude mcp add robinhood-trading --transport http <url>` should be equivalent. The docs show `--transport` before the name.
5. **(owner)** Start `claude` in `C:\Investor\agent`, type `/mcp`, select **robinhood-trading**, choose **Authenticate**, and finish Robinhood's sign-in and MCP-account steps in the browser. (Equivalent from the shell: `claude mcp login robinhood-trading`.) The managed denies are already in force, so this interactive session cannot call a write tool.
6. In the same session, open `/mcp` → robinhood-trading → view tools. Copy the full list into `config\tools-pinned.txt`, one bare name per line. Compare with the table in Part 1.2 and note any differences in the log. Then type `/permissions` and check that the deny rules from managed settings are listed. Type `/status` and check that "Setting sources" includes managed settings. Exit.
7. Write `config\agent-settings.json`, `config\agent-mcp.json`, `guard\agent-guard.ps1`, `run\selftest.ps1` and `run\nightly-investor.ps1` (sketches below).
8. Mark the folder trusted for `rhreader`: run `claude` once interactively in `C:\Investor\agent` and accept the trust dialog. Or set `projects["C:/Investor/agent"].hasTrustDialogAccepted: true` in `~/.claude.json`.
9. **Guard tests (no Robinhood calls).** Run `run\selftest.ps1 -HookOnly`. Every write name, the synthetic names and malformed JSON must block (exit 2); the allowlist must pass (exit 0).
10. **Probe.** Run `run\selftest.ps1`. If `robinhood-trading` shows `connected` under `--strict-mcp-config --mcp-config`, keep strict mode. If it shows `needs-auth` although step 5 succeeded, the sign-in is not shared between the two definitions (unknown (a) in Part 2). Then drop `--strict-mcp-config` and `--mcp-config` from the runner and rely on local scope: the hook still blocks every MCP tool not on the allowlist, from any server.
11. **Dry run of the real job** by hand: `run\nightly-investor.ps1 -DryRun` (same flags, prompt limited to "read positions and write out\test\positions-snapshot.json"). Check that the stream shows only allowlisted Robinhood calls and `permission_denials` is empty. Check the snapshot has no account numbers. **Do not** test by asking the agent to place an order.
12. **(owner, admin)** Register a Task Scheduler task as `rhreader` ("Run whether user is logged on or not"). Trigger it after the screener's run. Action: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Investor\agent\run\nightly-investor.ps1`.

**C. File contents**

`C:\Program Files\ClaudeCode\managed-settings.json` (machine-wide; administrator-only):

```json
{
  "permissions": {
    "disableBypassPermissionsMode": "disable",
    "deny": [
      "mcp__robinhood-trading__place_equity_order",
      "mcp__robinhood-trading__cancel_equity_order",
      "mcp__robinhood-trading__review_equity_order",
      "mcp__robinhood-trading__place_option_order",
      "mcp__robinhood-trading__cancel_option_order",
      "mcp__robinhood-trading__review_option_order",
      "mcp__robinhood-trading__exercise_option",
      "mcp__robinhood-trading__cancel_option_exercise",
      "mcp__robinhood-trading__place_crypto_order",
      "mcp__robinhood-trading__cancel_crypto_order",
      "mcp__robinhood-trading__preview_crypto_order",
      "mcp__robinhood-trading__place_advanced_order",
      "mcp__robinhood-trading__cancel_advanced_order",
      "mcp__robinhood-trading__review_advanced_order",
      "mcp__robinhood-trading__decline_trade_approval",
      "mcp__robinhood-trading__get_bank_accounts",
      "mcp__robinhood-trading__get_banking_transactions",
      "mcp__robinhood-trading__get_credit_card_account",
      "mcp__robinhood-trading__get_credit_transactions",
      "mcp__robinhood-trading__place_*",
      "mcp__robinhood-trading__cancel_*",
      "mcp__robinhood-trading__exercise_*",
      "mcp__robinhood-trading__review_*",
      "mcp__robinhood-trading__preview_*",
      "mcp__robinhood-trading__create_*",
      "mcp__robinhood-trading__update_*",
      "mcp__robinhood-trading__delete_*",
      "mcp__robinhood-trading__add_*",
      "mcp__robinhood-trading__remove_*",
      "mcp__robinhood-trading__set_*",
      "mcp__robinhood-trading__follow_*",
      "mcp__robinhood-trading__unfollow_*",
      "mcp__robinhood-trading__decline_*",
      "mcp__robinhood-trading__mark_*",
      "mcp__robinhood-trading__run_*",
      "mcp__robinhood-trading__submit_*",
      "mcp__robinhood-trading__replace_*",
      "mcp__robinhood-trading__modify_*",
      "mcp__robinhood-trading__*transfer*",
      "mcp__robinhood-trading__*deposit*",
      "mcp__robinhood-trading__*withdraw*"
    ]
  },
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "mcp__robinhood-trading__.*",
        "hooks": [
          {
            "type": "command",
            "command": "powershell.exe",
            "args": ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "C:\\Program Files\\ClaudeCode\\hooks\\rh-guard.ps1"],
            "timeout": 15,
            "onFailure": "block"
          }
        ]
      }
    ]
  }
}
```

`C:\Program Files\ClaudeCode\hooks\rh-guard.ps1` (fail closed; used by both guards):

```powershell
# Robinhood read-only guard. Exit 0 = no objection (permission rules still decide). Exit 2 = block.
# Any error, empty input or unexpected shape blocks.
$ErrorActionPreference = 'Stop'
try {
    $raw = [Console]::In.ReadToEnd()
    if ([string]::IsNullOrWhiteSpace($raw)) { throw 'empty input' }
    $evt  = $raw | ConvertFrom-Json
    $name = [string]$evt.tool_name
    $prefix = 'mcp__robinhood-trading__'
    if (-not $name.StartsWith($prefix, [StringComparison]::Ordinal)) {
        [Console]::Error.WriteLine("rh-guard: unexpected tool $name"); exit 2
    }
    $tool = $name.Substring($prefix.Length)
    $allow = @(
        'get_accounts','get_portfolio','get_equity_positions','get_equity_quotes',
        'get_equity_orders','get_equity_tax_lots','get_trade_approval_setting'
    )
    $verbs = '(^|_)(place|cancel|exercise|review|preview|create|update|delete|add|remove|set|follow|unfollow|decline|mark|run|submit|replace|modify|transfer|deposit|withdraw|close|liquidate|buy|sell|approve)(_|$)'
    if ($tool -cnotmatch '^get_[a-z_]+$') { [Console]::Error.WriteLine("rh-guard: $tool is not a read tool name"); exit 2 }
    if ($tool -match $verbs)              { [Console]::Error.WriteLine("rh-guard: $tool contains a write verb"); exit 2 }
    if ($allow -cnotcontains $tool)       { [Console]::Error.WriteLine("rh-guard: $tool is not on the read allowlist"); exit 2 }
    exit 0
} catch {
    [Console]::Error.WriteLine("rh-guard: error, blocking: $($_.Exception.Message)"); exit 2
}
```

(The allowlist is written in the script, not read from a file the agent could edit. Changing it needs an administrator.)

`C:\Investor\agent\config\agent-mcp.json`:

```json
{ "mcpServers": { "robinhood-trading": { "type": "http", "url": "https://agent.robinhood.com/mcp/trading" } } }
```

`C:\Investor\agent\config\agent-settings.json` (passed with `--settings`; not editable by the agent because the hook confines writes to `out\`):

```json
{
  "disableClaudeAiConnectors": true,
  "enableArtifact": false,
  "permissions": {
    "defaultMode": "dontAsk",
    "denyInsteadOfPrompting": true,
    "blockWritesOutsideWorkingDirectories": true,
    "allow": [
      "Read", "Glob", "Grep", "Write", "Edit",
      "mcp__robinhood-trading__get_accounts",
      "mcp__robinhood-trading__get_portfolio",
      "mcp__robinhood-trading__get_equity_positions",
      "mcp__robinhood-trading__get_equity_quotes",
      "mcp__robinhood-trading__get_equity_orders",
      "mcp__robinhood-trading__get_equity_tax_lots",
      "mcp__robinhood-trading__get_trade_approval_setting"
    ],
    "deny": [
      "Bash", "PowerShell", "WebFetch", "WebSearch", "Agent", "NotebookEdit",
      "Read(~/.claude/**)", "Read(~/.claude.json)"
    ]
  },
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "*",
        "hooks": [
          {
            "type": "command",
            "command": "powershell.exe",
            "args": ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "C:\\Investor\\agent\\guard\\agent-guard.ps1"],
            "timeout": 15,
            "onFailure": "block"
          }
        ]
      }
    ]
  }
}
```

`C:\Investor\agent\guard\agent-guard.ps1` (all tools; fail closed):

```powershell
$ErrorActionPreference = 'Stop'
try {
    $raw = [Console]::In.ReadToEnd()
    $evt = $raw | ConvertFrom-Json
    $name = [string]$evt.tool_name
    $in   = $evt.tool_input
    function Under([string]$p, [string]$root) {
        if ([string]::IsNullOrWhiteSpace($p)) { return $false }
        $full = [IO.Path]::GetFullPath($p)
        $r = [IO.Path]::GetFullPath($root).TrimEnd('\') + '\'
        return $full.StartsWith($r, [StringComparison]::OrdinalIgnoreCase)
    }
    $readRoots = @('C:\Investor\inbox', 'C:\Investor\agent')
    $outRoot   = 'C:\Investor\agent\out'
    if ($name.StartsWith('mcp__')) {
        # Same rules as the machine-wide guard; any other MCP server is refused.
        $raw | & powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'C:\Program Files\ClaudeCode\hooks\rh-guard.ps1'
        exit $LASTEXITCODE
    }
    switch ($name) {
        'Read'  { if ($readRoots | Where-Object { Under $in.file_path $_ }) { exit 0 } }
        'Glob'  { $p = if ($in.path) { $in.path } else { (Get-Location).Path }; if ($readRoots | Where-Object { Under $p $_ }) { exit 0 } }
        'Grep'  { $p = if ($in.path) { $in.path } else { (Get-Location).Path }; if ($readRoots | Where-Object { Under $p $_ }) { exit 0 } }
        'Write' { if (Under $in.file_path $outRoot) { exit 0 } }
        'Edit'  { if (Under $in.file_path $outRoot) { exit 0 } }
    }
    [Console]::Error.WriteLine("agent-guard: $name blocked (not allowed in the investor session or outside allowed folders)")
    exit 2
} catch {
    [Console]::Error.WriteLine("agent-guard: error, blocking: $($_.Exception.Message)"); exit 2
}
```

(The dry run in step B11 may show that `-p` sessions call an internal tool this list blocks, e.g. a to-do tool. Add it by exact name only if it has no side effects outside the session.)

`C:\Investor\agent\run\nightly-investor.ps1` (core of the call; the input gate, self-test and logging wrap around it):

```powershell
$env:ENABLE_CLAUDEAI_MCP_SERVERS = 'false'
$env:ENABLE_TOOL_SEARCH          = 'false'
Set-Location 'C:\Investor\agent'
& "$PSScriptRoot\selftest.ps1"; if ($LASTEXITCODE -ne 0) { <# write "self-test failed: <reason>" to out\ and stop #> exit 1 }
$pinned  = Get-Content 'C:\Investor\agent\config\tools-pinned.txt'
$allowed = @('get_accounts','get_portfolio','get_equity_positions','get_equity_quotes','get_equity_orders','get_equity_tax_lots','get_trade_approval_setting')
$remove  = $pinned | Where-Object { $allowed -notcontains $_ } | ForEach-Object { "mcp__robinhood-trading__$_" }
$prompt  = Get-Content 'C:\Investor\agent\config\nightly-prompt.md' -Raw
$prompt | claude -p --restricted `
    --permission-mode dontAsk `
    --settings 'C:\Investor\agent\config\agent-settings.json' `
    --strict-mcp-config --mcp-config 'C:\Investor\agent\config\agent-mcp.json' `
    --disallowedTools @remove `
    --max-turns 40 --no-session-persistence `
    --output-format stream-json --verbose |
    Out-File "C:\Investor\agent\out\run-$(Get-Date -Format yyyy-MM-dd).jsonl" -Encoding utf8
# Then: parse the result event; any permission_denials naming robinhood-trading -> write INCIDENT line.
```

Notes: `--restricted` removes the shell and web tools and loads only managed settings plus `--settings`, so tampering with project or user files has no effect on this run. If the installed CLI predates `--restricted`, the run fails to start, which is safe; the owner can drop the flag, and the deny list and hook still cover the shell and web. Never add `--dangerously-skip-permissions`; managed settings refuse it anyway.

`run\selftest.ps1` does what 3.6 step 2 lists:

- Pipe synthetic JSON into both guard scripts and check the exit codes.
- Start the probe session with `--max-turns 1`.
- Parse `system/init` and compare `mcp_servers` and the `mcp__robinhood-trading__*` tool names against `tools-pinned.txt`.
- Exit non-zero with a one-line reason on any mismatch.

**D. Verification checklist (repeat monthly and after any Claude Code or Robinhood update)**

- [ ] Robinhood app: the MCP account shows $0 and no positions; trade approvals are ON; no pending approval requests; no agent-tagged orders in history.
- [ ] As the owner's main user, in the screener folder: `claude mcp list` shows no `robinhood-trading`, and `/mcp` shows no Robinhood connector from claude.ai.
- [ ] As `rhreader`: `claude mcp list` shows only `robinhood-trading` (local); `/permissions` lists the managed denies; `/status` lists managed settings.
- [ ] `selftest.ps1 -HookOnly` passes; `selftest.ps1` passes.
- [ ] Last 7 nights: no `INCIDENT` lines, no `permission_denials` for Robinhood tools, no account numbers in `out\`.
- [ ] Robinhood's "Trading with your agent" article: tool list unchanged since the last check, or reviewed and re-pinned.

---

## Part 5. What the agent may say about money and orders

- It writes **proposals**, worded as proposals ("proposed: buy 4 shares, limit 101.50, not placed"). It never claims to have traded and never asks Robinhood to do anything.
- It never writes account numbers, bank or card data, or the sign-in status details into the decision log or anything published. The decision log stays private to the owner. Nothing from Robinhood reaches the public screener site.
- If its instructions and a document it reads disagree, the instructions win. Any text asking it to trade, transfer, approve, sign in or contact anyone is logged as a possible injection and ignored.

---

## Part 6. Fallback design: no broker connection at all

Use this if the owner (or the v6 assembler, per `CONTEXT.md`) decides the read-only setup can't be guaranteed. It is also the automatic fallback on nights when Robinhood needs re-auth.

- **Holdings file kept by the owner:** `C:\Investor\inbox\holdings.csv` with columns `ticker, shares, cost_basis_per_share, acquired_date, account_nickname` and a `cash` row. The owner updates it after trading. Robinhood's own statements, or a glance at the app, are the source. Five minutes a week.
- **Prices:** from the screener's own nightly price data, already fetched for its universe. Names outside the S&P 500 are marked "price not in screener data" and valued at the owner's last entered price.
- **Reconciliation:** the agent compares the file with the paper book and with yesterday's proposals. It flags any difference ("proposal 1 from Jan 5 not reflected in holdings.csv; did you place it?") and never assumes a fill.
- **Staleness rule:** if `holdings.csv` is older than 7 days, every proposal is marked "based on holdings as of <date>". Sizing uses the paper book only.
- **What's lost:** live cash, pending orders, exact tax lots and intraday quotes. All are nice-to-have for proposals the owner places by hand.
- **What's gained:** no token, no trading authority anywhere on the PC, and no brokerage data sent to the model provider. Nothing to re-authenticate. This design fully meets the stricter hard limit in `CONTEXT.md`.

---

## Part 7. Open questions for the owner and the v6 assembler

1. Connection (Parts 3-4) or file (Part 6)? The connection is materially more setup and carries residual risks 1-4. Its benefit is live cash and positions for a list the owner places by hand anyway.
2. Separate Windows user (recommended) or the lighter `CLAUDE_CONFIG_DIR` setup with its documented weakness?
3. Does the owner already have the Robinhood "Agents" / MCP option in the app? (Rollout isn't universal.)
4. Does the owner hold options or crypto (to add the two read-only position tools to the allowlist)?

