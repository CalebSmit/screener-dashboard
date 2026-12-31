<#
.SYNOPSIS
    Data loop: run the screener live, refresh the dashboard, feed the
    improvement engine. Mon/Wed/Fri, 2:00 AM.

.DESCRIPTION
    This is the loop that makes the methodology able to learn. Each run records
    an improvement-engine snapshot; as forward returns mature, those snapshots
    become live information coefficients, which is the evidence
    improvement_engine.py needs before it may adjust any factor weight.

    Without this running, the screener's self-improvement is inert - which is
    exactly the state it was in from 2026-02 to 2026-08 (3 IC observations,
    8 required).

    It runs at 2:00 AM so the 6:00 AM code loop starts from a clean tree with
    fresh evidence already committed.

    NOTE: keep this file ASCII-only and saved as UTF-8 with BOM.

.PARAMETER SkipPush
    Run and commit locally, but do not push to main.

.PARAMETER Tickers
    Comma-separated ticker subset, for testing (e.g. AAPL,MSFT,GOOGL).
#>
[CmdletBinding()]
param(
    [switch]$SkipPush,
    [string]$Tickers,
    [switch]$Force,
    # Pass --refresh to the screener: clear every cache tier and re-fetch.
    # The scheduled 02:00 run must NOT set this - a warm start is the normal
    # and cheap path, and check_run_health refuses to publish one anyway.
    # It exists for the case where a new field was added to the fetch and the
    # cache predates it, so a warm start would publish a schema that is
    # silently missing the new column.
    [switch]$Refresh,
    # The same-day retry (2026-11-10; task "Screener Data Retry", 18:00 Mon-Fri). The success marker
    # below already makes it a no-op on a day that published. On a day that did not, it is a full
    # run - so, unlike the 02:00 run, it must never touch a folder someone is working in: it stands
    # down on an owner session, a dirty tree or a branch other than main, where the 02:00 run would
    # stash and switch. The 02:00 behaviour is unchanged.
    [switch]$Retry
)

$ErrorActionPreference = 'Continue'

$RepoPath = Split-Path -Parent $PSScriptRoot
$LogDir   = Join-Path $RepoPath 'logs'
$LockFile = Join-Path $LogDir '.datarun.lock'
$Date     = Get-Date -Format 'yyyy-MM-dd'
$Stamp    = Get-Date -Format 'yyyy-MM-dd_HHmmss'
$LogFile  = Join-Path $LogDir "datarun-$Stamp.log"

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -ErrorAction Stop | Out-Null }

function Write-Log {
    param([string]$Message, [string]$Level = 'INFO')
    $line = "[{0}] [{1}] {2}" -f (Get-Date -Format 'HH:mm:ss'), $Level, $Message
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

function Invoke-Native {
    param([Parameter(Mandatory)][string]$Exe, [string[]]$Arguments = @())
    $out = & $Exe @Arguments 2>&1 | ForEach-Object { [string]$_ }
    return [pscustomobject]@{
        Output   = @($out)
        ExitCode = $LASTEXITCODE
        Text     = (@($out) -join "`n")
    }
}

function Write-NativeOutput {
    param([object]$Result, [string]$Level = 'INFO')
    foreach ($line in $Result.Output) {
        if ($line -and $line.Trim()) { Write-Log "    $($line.Trim())" $Level }
    }
}

function Stop-Run {
    param([string]$Message, [int]$Code = 1)
    Write-Log $Message 'ERROR'
    if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
    exit $Code
}

# A refused run leaves the tree as it found it: the tracked artifacts restored AND
# the files the run created removed. Until 2026-10-28 every discard restored the
# tracked files and cleaned only improvement/snapshots, so the run's new context
# log and price-cache files stayed behind untracked - and the 06:00 code session,
# finding a dirty tree, stood down. One refused run cost two sessions. The tree
# was clean (or stashed) when this run began, so every untracked file under these
# folders is this run's; ignored files are never touched.
function Undo-RunArtifacts {
    Invoke-Native 'git' @('checkout', '--', '.') | Out-Null
    Invoke-Native 'git' @('clean', '-fd', '--', 'improvement', 'validation', 'data/context_log', 'data/second_opinion_log', 'dashboard_detail_*.js') | Out-Null
}

# Writes MORNING_BRIEF.md and publishes it. Called from `finally`, so a summary
# appears whether the run published, was discarded by the health check, or
# crashed - a discarded run is the one you most want to be told about.
function Publish-Brief {
    param([string]$Label)
    try {
        Write-Log "Writing morning brief..."
        $b = Invoke-Native 'python' @('scripts/write_brief.py')
        Write-NativeOutput $b
        if ($b.ExitCode -ne 0) { return }

        # Publish onto origin/main as a single-file commit built there, never by
        # pushing local HEAD - see scripts/publish-brief.ps1. This loop normally
        # sits on main, so the old `push HEAD:main` was usually harmless here;
        # the two runners share one primitive so the safe one cannot drift back.
        Publish-BriefToMain -RepoPath $RepoPath -Label $Label -Logger ${function:Write-Log} | Out-Null
    } catch {
        Write-Log "Brief step failed (non-fatal): $($_.Exception.Message)" 'WARN'
    }
}

# Mutual exclusion against the code loop. Both tasks carry an at-logon
# catch-up trigger, so on the first logon of the day they start together and
# race for .git/index.lock - which cost the whole 2026-08-29 data run. See
# scripts/repo-lock.ps1.
. (Join-Path $PSScriptRoot 'repo-lock.ps1')

# Publishing the brief must never push anything but the brief. See
# scripts/publish-brief.ps1 and NIGHTLY_LOG.md 2026-09-04.
. (Join-Path $PSScriptRoot 'publish-brief.ps1')
$RepoLock = $null

$env:Path = "$([Environment]::GetEnvironmentVariable('Path','Machine'));$([Environment]::GetEnvironmentVariable('Path','User'))"

if (Test-Path $LockFile) {
    $age = (Get-Date) - (Get-Item $LockFile).LastWriteTime
    if ($age.TotalHours -lt 6) { Write-Log "Data run already in progress ($([int]$age.TotalMinutes)m). Exiting." 'WARN'; exit 0 }
    Write-Log "Stale lock. Reclaiming." 'WARN'; Remove-Item $LockFile -Force
}
Set-Content -Path $LockFile -Value $PID -Encoding utf8

# --- Run-once-per-day guard --------------------------------------------------
# These tasks use InteractiveToken, so they only fire while a user is logged on.
# On 2026-08-12 the machine rebooted at 00:47 (Windows Update) and sat at the
# login screen; both the 02:00 and 06:00 runs were simply lost. A catch-up
# logon trigger fixes that, but then needs this guard so logging in three times
# does not run the loop three times.
$SuccessMarker = Join-Path $LogDir '.datarun-last-success'
if ((Test-Path $SuccessMarker) -and -not $Force) {
    # Strip a UTF-8 BOM: Set-Content -Encoding utf8 writes one in PS 5.1 and
    # .Trim() does not remove it, so this comparison silently never matched.
    $last = (Get-Content $SuccessMarker -TotalCount 1).TrimStart([char]0xFEFF).Trim()
    if ($last -eq $Date) {
        Write-Log "Data loop already completed successfully today ($Date). Nothing to do."
        if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
        exit 0
    }
}

# The same-day retry's first stand-down, before anything else: an owner session marked in
# progress (a marker older than 8 hours is treated as forgotten, as the code slots do). The git
# half of the check waits for the repo lock below - git runs only under it.
$SkipBrief = $false
if ($Retry -and -not $Force) {
    $owner = Join-Path $LogDir '.owner-session'
    if ((Test-Path $owner) -and (((Get-Date) - (Get-Item $owner).LastWriteTime).TotalHours -lt 8)) {
        Write-Log "Same-day retry standing down: an owner session is marked in progress (logs/.owner-session). Nothing was touched; the next 02:00 run will publish." 'WARN'
        if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
        exit 0
    }
    Write-Log "Same-day retry: today's 02:00 run did not publish, so running again on today's close."
}

try {
    Set-Location $RepoPath
    Write-Log "=== Data loop $Date ==="

    foreach ($tool in @('git', 'python')) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Stop-Run "'$tool' not on PATH." }
    }

    # --- Wait for the network -----------------------------------------------
    # The machine may have just woken from sleep for this task, in which case
    # the network stack often is not up yet. Without this, the screener runs
    # with no connectivity and silently substitutes synthetic data.
    $netOk = $false
    for ($attempt = 1; $attempt -le 10; $attempt++) {
        try {
            $r = Invoke-WebRequest -Uri 'https://query1.finance.yahoo.com' -UseBasicParsing `
                    -TimeoutSec 15 -ErrorAction Stop
            if ($r.StatusCode -ge 200) { $netOk = $true; break }
        } catch {
            # Any HTTP response at all means DNS and routing work.
            if ($_.Exception.Response) { $netOk = $true; break }
        }
        Write-Log "Network not ready (attempt $attempt/10). Waiting 30s..." 'WARN'
        Start-Sleep -Seconds 30
    }
    if (-not $netOk) {
        Stop-Run "No network connectivity after 5 minutes. Skipping today's run rather than publishing synthetic data." 2
    }
    Write-Log "Network is up."

    # --- Is the code loop's CLI logged in? (a note, never a gate) ------------
    # This loop does not use the CLI, but it runs before the day's first code
    # session, so it is the one place that can warn before that session fails.
    # 2026-11-01..02: the login lapsed and four sessions died in two seconds each
    # with nobody told. It lasts about 30 days, so this warns a week ahead. Reads
    # one expiry timestamp, always exits 0 - see scripts/check_cli_login.py.
    try {
        $login = Invoke-Native 'python' @('scripts/check_cli_login.py')
        $loginLevel = if ($login.Text -match 'CLI LOGGED OUT|CLI LOGIN EXPIRES') { 'WARN' } else { 'INFO' }
        Write-NativeOutput $login $loginLevel
    } catch {
        Write-Log "CLI login check skipped (non-fatal): $($_.Exception.Message)" 'WARN'
    }

    # --- Take the repo, then touch git ---------------------------------------
    # Acquired here rather than at the top of the script so the 5-minute
    # network wait above does not hold the code loop off the repo for work
    # that never touches it.
    $RepoLock = Enter-RepoLock -LogDir $LogDir -Holder 'data loop' `
                    -Logger { param($m, $l) Write-Log $m $l }
    if (-not $RepoLock) {
        # The brief is written and published from `finally`, which runs git checkout and a
        # fast-forward of main - in a tree another loop holds. No lock, no brief (2026-11-19).
        $SkipBrief = $true
        Stop-Run "Could not get exclusive use of the repo. Not running git alongside another loop." 2
    }

    # The same-day retry's second stand-down, under the lock and before the stash below: at 18:00 a
    # dirty tree or a branch off main is someone's work, not a crashed session's leftovers, so the
    # retry leaves it exactly as it is - no stash, no checkout, no brief written into the tree. The
    # 02:00 run keeps its rescue (it stashes and switches), unchanged.
    if ($Retry -and -not $Force) {
        $here = (Invoke-Native 'git' @('branch', '--show-current')).Text.Trim()
        $wip  = (Invoke-Native 'git' @('status', '--porcelain')).Text.Trim()
        if ($here -ne 'main' -or $wip) {
            $SkipBrief = $true
            Write-Log "Same-day retry standing down: $(if ($here -ne 'main') { "the folder is on '$here', not main" } else { 'the working tree has uncommitted changes' }). Nothing was touched; the next 02:00 run will publish." 'WARN'
            exit 0
        }
    }

    # Retry rather than abandon the day. The repo lock excludes the other loop,
    # but any other git process - an editor, a stray gh, OneDrive - can still
    # hold .git/index.lock for a moment, and `git checkout` exits 128 when it
    # does. Reproduced 2026-08-29: with the lock file present, `git checkout
    # main` on an otherwise clean repo exits 128, "Unable to create
    # '.git/index.lock': File exists".
    # 2026-10-06: this loop regenerates the live dashboard from whatever
    # generate_dashboard.py is in the tree and publishes it, and it used to start
    # with no look at the tree at all. A code session cut off by a usage limit
    # left a half-finished redesign uncommitted in the working tree, and the next
    # 02:00 run would have carried it across git checkout main and published it
    # unreviewed. Stash anything dirty first - the same rescue the code loop has
    # always done, and nothing is lost: git stash list shows it.
    $dirty = Invoke-Native 'git' @('status', '--porcelain')
    if ($dirty.Text.Trim()) {
        Write-Log "Working tree is dirty before the run, so it is being stashed and not published:" 'WARN'
        Write-NativeOutput $dirty 'WARN'
        # git can save the stash and still exit non-zero, when it cannot remove a
        # folder it emptied ("failed to remove output/: Permission denied",
        # 2026-10-28). What decides is whether the tree is clean afterwards.
        $stash = Invoke-Native 'git' @('stash', 'push', '-u', '-m', "auto-rescue data-run $Date")
        Write-NativeOutput $stash 'WARN'
        if ($stash.ExitCode -ne 0) {
            if ((Invoke-Native 'git' @('status', '--porcelain')).Text.Trim()) {
                Stop-Run "Could not stash a dirty tree. Not publishing from it." 2
            }
            Write-Log "git stash exited $($stash.ExitCode) but the tree is clean; carrying on." 'WARN'
        }
    }

    $co = $null
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        $co = Invoke-Native 'git' @('checkout', 'main')
        if ($co.ExitCode -eq 0) { break }
        Write-NativeOutput $co 'WARN'
        Write-Log "git checkout main failed (attempt $attempt/5). Retrying in 10s..." 'WARN'
        Start-Sleep -Seconds 10
    }
    if ($co.ExitCode -ne 0) {
        # Report git's own words. The original of this line said only "Could
        # not check out main", which is why diagnosing 2026-08-29 needed a
        # reproduction rather than a read of the log.
        Write-NativeOutput $co 'ERROR'
        Stop-Run "Could not check out main."
    }
    # Fail closed (2026-10-22, screener-bot ROADMAP 1.9). This line used to discard the pull's
    # result, so a pull that failed - a diverged main, a network blip after the probe, an index
    # lock - left the run going on whatever local main held, and the push below then published
    # it. A trading bot now acts on what this loop pushes; a run built on a main nobody can
    # vouch for must not reach it.
    $pull = Invoke-Native 'git' @('pull', '--ff-only')
    if ($pull.ExitCode -ne 0) {
        Write-NativeOutput $pull 'ERROR'
        Stop-Run "git pull --ff-only failed - local main cannot be brought level with origin/main. Not running on it." 2
    }
    # A pull that succeeds can still leave local main AHEAD of origin/main (a commit made here
    # and never pushed). Publishing on top of it would publish that commit too, ungated by this
    # loop. Stop rather than carry it: the code loop's runner says "resolve by hand" in the same
    # state, and the watchdog reports a stalled loop.
    $ahead = Invoke-Native 'git' @('rev-list', '--count', 'origin/main..HEAD')
    if ($ahead.ExitCode -ne 0 -or $ahead.Text.Trim() -ne '0') {
        Write-NativeOutput $ahead 'ERROR'
        Stop-Run "Local main has commits origin/main does not ($($ahead.Text.Trim())). Not publishing on top of unpublished work - resolve by hand." 2
    }

    # --- Run the screener ---------------------------------------------------
    # --fresh (2026-11-06): never reuse the day's scored cache. A run that loads it fetched nothing
    # and carries none of the internal columns the page rebuilds its scores from, so it can never
    # publish - and its prices are the earlier run's. That is how the owner-approved 16:00 catch-up
    # run that day was discarded. tests/test_same_day_rerun.py.
    $args = @('run_screener.py', '--fresh')
    if ($Tickers) { $args += @('--tickers', $Tickers) }
    if ($Refresh) { $args += '--refresh' }
    Write-Log "Running: python $($args -join ' ')  (expect this to take a while)"

    $run = Invoke-Native 'python' $args
    # The whole output, beside this log (2026-11-04). The log keeps only the last 25 lines, so the
    # fetch's batch-by-batch account - where Yahoo's rate limit first hit, how far the adaptive
    # throttle backed off - was thrown away every morning while the brief reported 39-51 tickers
    # rate-limited on every 02:00 run since 2026-10-27. A crash's traceback above line 25 went the
    # same way. Pruned with this log (scripts/prune_artifacts.py); never fatal.
    $screenerOut = $LogFile -replace '\.log$', '.screener.txt'
    try { Set-Content -Path $screenerOut -Value $run.Text -Encoding utf8 -ErrorAction Stop
          Write-Log "Screener output saved: $screenerOut" }
    catch { Write-Log "Could not save the screener output to $screenerOut ($($_.Exception.Message))" 'WARN' }
    foreach ($line in ($run.Output | Select-Object -Last 25)) {
        if ($line -and $line.Trim()) { Write-Log "    $($line.Trim())" }
    }

    if ($run.ExitCode -ne 0) {
        Write-Log "Screener exited $($run.ExitCode). Discarding partial output." 'ERROR'
        Undo-RunArtifacts
        Stop-Run "Data run failed - the code loop will see this in logs/ and should treat it as top priority." 2
    }

    # Every gate from here down records its verdict, and the record is written
    # into signals.json after the last of them (2026-10-24, OWNER_FOCUS
    # 2026-10-21 item 5). Two of the gates below publish on a documented
    # fallback when the tool they need is absent - node, pytest - and a
    # consumer is entitled to know that a check did not run, so 'warn' is a
    # verdict rather than silence. There is no 'fail': a failing gate calls
    # Stop-Run and signals.json is never reached.
    $GateVerdicts = [ordered]@{}

    # --- Data quality gate ---------------------------------------------------
    # The screener falls back to "sector-realistic sample values" when a fetch
    # fails. That is fine for one or two tickers; it is fabricated data if it
    # happens to most of them. Publishing that to a public dashboard would be
    # the single worst thing this system could do, so check before believing
    # the output. File size is NOT a sufficient check - a fully synthetic run
    # produces a perfectly normal-looking 2.6 MB payload.
    $dqLog = Join-Path $RepoPath 'validation\data_quality_log.csv'
    if (Test-Path $dqLog) {
        $rows = @(Import-Csv $dqLog)
        $todayRows = @($rows | Where-Object { $_.Timestamp -like "$Date*" })
        $synthetic = @($todayRows | Where-Object {
            $_.Description -match 'synthetic' -or $_.Action_Taken -match 'sample values'
        })
        # Every ticker left out of the ranking for missing data, not only fetch errors
        # (2026-10-22). A record that arrives empty or thin is dropped by the coverage filter and
        # logged as missing_metric / "Excluded from scoring" - on 2026-10-22 two were, while this
        # line read "0 fetch failure(s)". Counted once per ticker.
        $fetchFail = @($todayRows | Where-Object {
            $_.Issue_Type -eq 'fetch_failure' -or $_.Action_Taken -eq 'Excluded from scoring'
        } | Select-Object -ExpandProperty Ticker -Unique)
        $fetchErr = @($todayRows | Where-Object { $_.Issue_Type -eq 'fetch_failure' })

        Write-Log "Data quality: $($fetchFail.Count) ticker(s) unscored ($($fetchErr.Count) fetch failure(s), the rest empty or thin records), $($synthetic.Count) synthetic substitution(s) today."

        if ($synthetic.Count -gt 0) {
            Write-Log "Screener substituted SYNTHETIC data for $($synthetic.Count) ticker(s)." 'ERROR'
            Write-Log "Refusing to publish fabricated values. Discarding this run." 'ERROR'
            Undo-RunArtifacts
            Stop-Run "Run discarded: synthetic data detected. Check connectivity." 2
        }

        # Yahoo rate-limits routinely; a modest failure rate is normal and the
        # affected tickers are excluded rather than faked. A large one is not.
        $maxFailPct = 40
        $universe = 500
        $failPct = [math]::Round(100.0 * $fetchFail.Count / $universe, 1)
        if ($fetchFail.Count -gt ($universe * $maxFailPct / 100)) {
            Write-Log "Fetch failure rate ~$failPct% exceeds $maxFailPct%. Data too thin to publish." 'ERROR'
            Undo-RunArtifacts
            Stop-Run "Run discarded: fetch failure rate ~$failPct%." 2
        }
        $GateVerdicts['synthetic_data'] = 'pass'
        $GateVerdicts['fetch_failure_rate'] = 'pass'
    } else {
        Write-Log "No data quality log found - cannot verify the run was real. Not publishing." 'ERROR'
        Undo-RunArtifacts
        Stop-Run "Run discarded: no data quality log." 2
    }

    # --- Run health check ----------------------------------------------------
    # Catches the failures the screener itself reports as success: a cached
    # warm-start that never fetched, missing prices/analyst targets, and a
    # collapse in category dispersion. See scripts/check_run_health.py - every
    # case it guards against actually happened between 08-06 and 08-10.
    Write-Log "Checking run health..."
    $health = Invoke-Native 'python' @('scripts/check_run_health.py')
    Write-NativeOutput $health

    if ($health.ExitCode -eq 1) {
        Write-Log "Run is DEGRADED. Refusing to publish." 'ERROR'
        Undo-RunArtifacts
        Stop-Run "Run discarded by health check - the live dashboard is unchanged." 2
    }
    elseif ($health.ExitCode -ne 0) {
        Write-Log "Health check could not evaluate this run (exit $($health.ExitCode))." 'ERROR'
        Undo-RunArtifacts
        Stop-Run "Run discarded - could not verify it was healthy." 2
    }
    $GateVerdicts['run_health'] = 'pass'

    # --- Regenerate the dashboard -------------------------------------------
    Write-Log "Regenerating dashboard..."
    $gd = Invoke-Native 'python' @('generate_dashboard.py')
    if ($gd.ExitCode -ne 0) {
        Write-Log "generate_dashboard.py failed - not publishing." 'ERROR'
        Undo-RunArtifacts
        Stop-Run "Dashboard generation failed." 2
    }
    $GateVerdicts['dashboard_generated'] = 'pass'

    # index.html is what GitHub Pages serves; keep it in step with dashboard.html
    $dash = Join-Path $RepoPath 'dashboard.html'
    $idx  = Join-Path $RepoPath 'index.html'
    if (Test-Path $dash) { Copy-Item $dash $idx -Force; Write-Log "Copied dashboard.html -> index.html" }

    # --- Sanity-check before publishing --------------------------------------
    # Both payload files, since 2026-10-16. dashboard_context.js has been in
    # $DataArtifacts - i.e. published to the live site every weekday - since the
    # 2026-10-08 split, and until now not one of these three checks looked at it:
    # no size floor, no parse, no header. It carries the whole context layer
    # (trend, options, insiders, macro, track record) for every stock; broken, it
    # leaves window.SCREENER_CONTEXT unset and every context panel silently empty.
    # Exactly the 2026-09-18 asymmetry, on the file that did not exist then.
    # The third payload file, 2026-11-08: dashboard_detail.js carries the sheet-only company
    # prose, split out of dashboard_data.js so first paint does not carry it. Named here in the
    # same commit that created it - dashboard_context.js was published unguarded for eight days
    # because adding a payload file meant remembering to widen two PowerShell scripts, which
    # tests/test_payload_parse_gate.py now refuses to let happen again.
    $dataPath = Join-Path $RepoPath 'dashboard_data.js'
    $ctxPath  = Join-Path $RepoPath 'dashboard_context.js'
    $soPath   = Join-Path $RepoPath 'dashboard_second_opinion.js'
    # file, size floor, expected opening assignment as a regex ('' = not a payload)
    $OutputChecks = @(
        @($idx,      50000,  ''),
        @($dataPath, 100000, '^window\.SCREENER_DATA='),
        @($ctxPath,  100000, '^window\.SCREENER_CONTEXT='),
        @($soPath,   200,    '^window\.SCREENER_SECOND_OPINION=')
    )
    # The detail shards, 2026-12-24: 'dashboard_detail.js' (the one-file form) and one
    # 'dashboard_detail_*.js' per bucket (plan/universe-expansion.md phase 1, step 3). Every one
    # present is parsed and header-checked like the other payloads; the 100,000-byte floor
    # applies to their sum, because one bucket of 19 stocks is legitimately small.
    $detFiles = @(Get-ChildItem -Path $RepoPath -Filter 'dashboard_detail*' -File |
        Where-Object { $_.Name -eq 'dashboard_detail.js' -or ($_.Name -like 'dashboard_detail_*.js' -and $_.Name -match '^dashboard_detail_\d+\.js$') } |
        ForEach-Object { $_.FullName })
    $detTotal = 0
    foreach ($f in $detFiles) { $detTotal += (Get-Item $f).Length }
    if ($detFiles.Count -eq 0 -or $detTotal -lt 100000) {
        Write-Log "Detail shards look wrong ($($detFiles.Count) file(s), $detTotal bytes; expected >100000). Not publishing." 'ERROR'
        Undo-RunArtifacts
        Stop-Run "Refusing to publish a broken dashboard." 2
    }
    foreach ($f in $detFiles) { $OutputChecks += ,@($f, 1000, '^window\.SCREENER_DETAIL=') }
    foreach ($spec in $OutputChecks) {
        $p = $spec[0]; $min = $spec[1]
        if (-not (Test-Path $p) -or (Get-Item $p).Length -lt $min) {
            Write-Log "Output $p looks wrong (missing or under $min bytes). Not publishing." 'ERROR'
            Undo-RunArtifacts
            Stop-Run "Refusing to publish a broken dashboard." 2
        }
    }
    $GateVerdicts['payload_size'] = 'pass'

    # This loop is what puts dashboard_data.js on the public site, five days a
    # week. Until 2026-09-18 the size floor above was the *only* thing standing
    # between a malformed 5 MB payload and GitHub Pages - strictly weaker than
    # the code loop's gate 3, on the path that publishes far more often.
    # Measured that day: a payload truncated to 50% is 2.5 MB, still starts with
    # the expected assignment, and passes every check both loops had. It is also
    # a blank dashboard, because the browser cannot parse it.
    #
    # `node --check` is a real parse and refuses it in 0.14s on the full file.
    # Where node is absent the run continues on the size floor alone and says
    # so: this loop publishing nothing would cost a day of evidence, and the
    # check is strictly additional to what was here before, never a replacement.
    if (Get-Command node -ErrorAction SilentlyContinue) {
        foreach ($spec in $OutputChecks) {
            $p = $spec[0]
            if (-not $spec[2]) { continue }
            $leaf = Split-Path $p -Leaf
            $parse = Invoke-Native 'node' @('--check', $p)
            if ($parse.ExitCode -ne 0) {
                Write-Log "$leaf does not parse as JavaScript. Not publishing." 'ERROR'
                Write-NativeOutput $parse 'ERROR'
                Undo-RunArtifacts
                Stop-Run "Refusing to publish a dashboard payload the browser cannot read." 2
            }
            Write-Log "$leaf parses ($([int]((Get-Item $p).Length / 1024)) KB)."
        }
        $GateVerdicts['payload_parse'] = 'pass'
    } else {
        Write-Log "node not found - published on the size check alone, without a parse." 'WARN'
        $GateVerdicts['payload_parse'] = 'warn'
    }

    # The code loop's gate 3 has always also checked that the payload is the
    # payload - a correctly-sized, validly-parsing file that is not
    # window.SCREENER_DATA is still a blank dashboard. This loop did not, for no
    # reason beyond nobody having compared the two. Added 2026-10-02.
    foreach ($spec in $OutputChecks) {
        $p = $spec[0]; $expect = $spec[2]
        if (-not $expect) { continue }
        $firstChars = (Get-Content $p -TotalCount 1) -replace '\s', ''
        if ($firstChars -notmatch $expect) {
            Write-Log "$(Split-Path $p -Leaf) no longer starts with the expected assignment ($expect). Not publishing." 'ERROR'
            Undo-RunArtifacts
            Stop-Run "Refusing to publish a payload the dashboard will not recognise." 2
        }
    }
    $GateVerdicts['payload_header'] = 'pass'

    # --- Published-claims gate ------------------------------------------------
    # Ship gate 1 (the full test suite) had no counterpart here, on the path
    # that publishes to the public site five mornings a week. Found by the
    # 2026-10-02 retrospective; demonstrated by 2026-09-28, when this loop
    # regenerated SCREENER_OVERVIEW.md, reverted four corrections shipped three
    # days earlier, and pushed them live - while the tests that say those claims
    # are false sat in the repository, unread, failing in 0.36s.
    #
    # It is not narrow any more (~87 modules, ~2,400 tests, 2026-11-19), so since 2026-11-19 a
    # failure confined to named layout checks publishes with an ATTENTION line instead of
    # discarding the run (exit 6 below). Running everything would mean
    # one unrelated red test stops the evidence loop as well as the code loop.
    # See scripts/check_published_claims.py for the membership rule.
    #
    # A failure discards the run exactly like every other gate above: the live
    # site keeps the last good version, which is the whole point. Where pytest
    # cannot run at all (exit 3) the run continues with a WARN - the node
    # fallback precedent from 2026-09-18, so this cannot jam an unattended loop.
    Write-Log "Checking the claims in the regenerated artifacts..."
    $claims = Invoke-Native 'python' @('scripts/check_published_claims.py')
    Write-NativeOutput $claims
    if ($claims.ExitCode -eq 3) {
        Write-Log "Published claims NOT verified (pytest unavailable) - publishing on the earlier checks alone." 'WARN'
        $GateVerdicts['published_claims'] = 'warn'
    }
    elseif ($claims.ExitCode -eq 6) {
        # Exit 6: every number, payload and sentence check passed and only named layout checks
        # (check_published_claims.PRESENTATION) failed. Publish, and say so in the brief - a page that
        # looks wrong on a phone is not a reason to discard a day of evidence (owner, 2026-11-19).
        Write-Log "ATTENTION - PAGE LAYOUT: only presentation checks failed (see above); the numbers and sentences passed, so publishing." 'WARN'
        $GateVerdicts['published_claims'] = 'warn'
    }
    elseif ($claims.ExitCode -ne 0) {
        Write-Log "The regenerated artifacts contradict claims this project asserts about them." 'ERROR'
        Write-Log "Refusing to publish. The live site keeps the last good version." 'ERROR'
        Undo-RunArtifacts
        Stop-Run "Run discarded: published-claims check failed - fix the generator, not the file." 2
    }
    if (-not $GateVerdicts.Contains('published_claims')) { $GateVerdicts['published_claims'] = 'pass' }

    # --- The tradable ranking ------------------------------------------------
    # Everything above has accepted the run, so this is the last point at which
    # "gated" is still true and the first at which it can be written down.
    # signals.json is what screener-bot trades (OWNER_FOCUS 2026-10-21 item 5,
    # bot ROADMAP 1.2): dashboard_data.js is published by this loop *and* by any
    # code session that runs the full screener, and none of the gates above
    # stand in front of that second path. The page keeps being published by
    # both; only this file says a gate stack accepted it.
    #
    # scripts/nightly-screener.ps1 must never stage it - that is the whole
    # mechanism, and tests/test_tradable_signals.py fails if it ever does.
    #
    # NOT a gate. A failure here leaves the previous signals.json in place,
    # which is the safe state: it carries an older run_timestamp and the bot's
    # own freshness rule declines to trade on it. Discarding a good run over a
    # ~10 KB side file would cost a day of evidence for nothing.
    $signalArgs = @('scripts/write_signals.py', '--date', $Date)
    foreach ($g in $GateVerdicts.GetEnumerator()) { $signalArgs += @('--gate', "$($g.Key)=$($g.Value)") }
    $signals = Invoke-Native 'python' $signalArgs
    Write-NativeOutput $signals
    if ($signals.ExitCode -ne 0) {
        Write-Log "signals.json was not written - the previous one stands and the bot will see it as stale." 'WARN'
    }

    # --- Commit --------------------------------------------------------------
    $changed = Invoke-Native 'git' @('status', '--porcelain')
    if (-not $changed.Text.Trim()) {
        Write-Log "Run produced no changes. Nothing to publish."
        Write-Log "=== Data loop complete ==="
        exit 0
    }

    # Stage ONLY the artifacts this loop owns.
    #
    # This used to be `git add -A`, which on 2026-08-10 swept up a code
    # session's uncommitted work - CLAUDE.md, NIGHTLY_LOG.md, a research note,
    # ACTION_REQUIRED.md - and published it straight to main inside a "data:"
    # commit. That work had failed its clean-tree ship gate minutes earlier and
    # was deliberately left on a branch. The data loop must never be a back
    # door around the code loop's gates.
    $DataArtifacts = @(
        'dashboard.html',
        'index.html',
        'dashboard_data.js',
        'dashboard_context.js',
        'dashboard_detail.js',
        # One detail shard per bucket since 2026-12-24 - a git pathspec glob, since the count
        # follows the universe. Staged even when no file matches, so a swept file's deletion
        # is committed - see the staging loop below.
        'dashboard_detail_*.js',
        # The second opinion payload, 2026-12-31: display only, loaded when its view opens.
        'dashboard_second_opinion.js',
        # The one ranking a downstream consumer may trade. Only this loop
        # writes it, and only after every gate above accepted the run.
        'signals.json',
        'factor_output.xlsx',
        'factor_vol_history.csv',
        'sp500_tickers.json',
        'SCREENER_OVERVIEW.md',
        'README.md',
        'improvement',
        'validation',
        'data/market_context.json',
        'data/track_record.json',
        'data/context_eval.json',
        'data/context_log',
        'data/second_opinion_log'
    )
    foreach ($a in $DataArtifacts) {
        # A tracked artifact the run removed (the generator sweeps a detail shard it no longer
        # writes, 2026-12-24) is staged too, so its deletion is published rather than left
        # dirty in the tree and stale on the site. `git add -- <path>` stages a removal.
        $tracked = (Invoke-Native 'git' @('ls-files', '--', $a)).Text.Trim()
        if ((Test-Path (Join-Path $RepoPath $a)) -or $tracked) {
            Invoke-Native 'git' @('add', '--', $a) | Out-Null
        }
    }

    # Every detail file the staged payload names must be in the commit, or the live page asks
    # for a file Pages does not have and every sheet in that bucket says its figures failed to
    # load (2026-12-24). Checked against the index, which is what is about to be committed.
    $detStaged = Invoke-Native 'python' @('scripts/check_detail_files.py', '--index')
    Write-NativeOutput $detStaged
    if ($detStaged.ExitCode -ne 0) {
        Write-Log "The staged payload names detail files the commit would not carry. Not publishing." 'ERROR'
        Invoke-Native 'git' @('reset', '-q') | Out-Null
        Undo-RunArtifacts
        Stop-Run "Refusing to publish a payload whose detail files are not all staged." 2
    }

    $staged = Invoke-Native 'git' @('diff', '--cached', '--name-only')
    if (-not $staged.Text.Trim()) {
        Write-Log "Run produced no changes to data artifacts. Nothing to publish."
        Write-Log "=== Data loop complete ==="
        exit 0
    }
    Write-Log "Staging $(@($staged.Output | Where-Object { $_.Trim() }).Count) data artifact(s)."

    # Anything still unstaged belongs to someone else - report it, leave it.
    $unstaged = Invoke-Native 'git' @('status', '--porcelain')
    $foreign = @($unstaged.Output | Where-Object { $_ -and $_ -notmatch '^[AMD] ' -and $_.Trim() })
    if ($foreign.Count -gt 0) {
        Write-Log "Leaving $($foreign.Count) non-data file(s) untouched - not for this loop to publish:" 'WARN'
        foreach ($f in $foreign) { Write-Log "    $($f.Trim())" 'WARN' }
    }

    # A descriptive commit subject means the GitHub notification email is
    # actually informative, rather than just "data: screener run".
    # Built by scripts/commit_subject.py, which reads table_data and sorts by
    # Rank. This was a regex over the raw payload until 2026-08-26; it matched
    # the lowercase "ticker" key that belonged to the model-portfolio holdings,
    # and when that surface was removed the same regex silently started
    # matching the first stock's sector PEERS. The 19:38 run committed
    # "top: MAA DOC KIM REG UDR" when the real top five were HST EXPE APA EIX
    # CF. Do not go back to scraping.
    $headline = "data: screener run $Date"
    $subj = Invoke-Native 'python' @('scripts/commit_subject.py', $Date)
    if ($subj.ExitCode -eq 0) {
        # Invoke-Native merges stderr, so an element can be an ErrorRecord
        # rather than a string. ToString() first - calling .Trim() straight on
        # an ErrorRecord throws, and this runs unattended.
        $line = ($subj.Output |
                 ForEach-Object { if ($null -ne $_) { $_.ToString() } } |
                 Where-Object { $_.Trim() } |
                 Select-Object -Last 1)
        if ($line -and $line.Trim().StartsWith('data:')) { $headline = $line.Trim() }
    }

    $commit = Invoke-Native 'git' @('commit', '-m', $headline)
    if ($commit.ExitCode -ne 0) { Stop-Run "Commit failed." 2 }
    Write-Log "Committed run output: $headline"

    if ($SkipPush) { Write-Log "-SkipPush set; stopping before push."; exit 0 }

    # Push the data commit and nothing else (2026-10-22, screener-bot ROADMAP 1.9). This was a
    # push of local main, which publishes every commit it holds. The refspec now names the commit
    # object, and it goes only if it is the one commit between origin/main and here - the same
    # structural guarantee Publish-BriefToMain gives the brief.
    $dataCommit = (Invoke-Native 'git' @('rev-parse', 'HEAD')).Text.Trim()
    $between = Invoke-Native 'git' @('rev-list', '--count', 'origin/main..HEAD')
    if ($between.ExitCode -ne 0 -or $between.Text.Trim() -ne '1') {
        Stop-Run "Expected exactly the data commit ahead of origin/main, found $($between.Text.Trim()). Not pushing." 2
    }
    # A push that fails is tried again, and one that never lands takes its commit back off local
    # main (2026-11-23). That morning the push died on an HTTP 408 with every gate passed; the
    # brief went out 17 s later, so the network was back - and because the brief is a commit on
    # origin/main, local main (one data commit ahead) had now diverged. The 06:00 and 13:00 code
    # sessions and the 18:00 retry each stopped on "cannot fast-forward": one dropped connection
    # cost the day's page and three sessions. So: several tries; then ask origin whether the
    # commit arrived after all (a timeout can come back after the ref has moved); and if it did
    # not, discard the run the way every gate above does, leaving main level with origin/main
    # and no success marker, so the 18:00 retry runs again on the day's close.
    $PushTries = 5
    $PushWaitSeconds = 60
    $push = $null
    foreach ($try in 1..$PushTries) {
        $push = Invoke-Native 'git' @('push', 'origin', "${dataCommit}:refs/heads/main")
        Write-NativeOutput $push
        if ($push.ExitCode -eq 0) { break }
        if ($try -lt $PushTries) {
            Write-Log "Push attempt $try of $PushTries failed; trying again in $PushWaitSeconds s." 'WARN'
            Start-Sleep -Seconds $PushWaitSeconds
        }
    }
    if ($push.ExitCode -ne 0) {
        Invoke-Native 'git' @('fetch', 'origin', 'main') | Out-Null
        $remoteHead = (Invoke-Native 'git' @('rev-parse', 'origin/main')).Text.Trim()
        if ($remoteHead -eq $dataCommit) {
            Write-Log "The push reported a failure but origin/main is the data commit - it arrived." 'WARN'
        } else {
            $localHead = (Invoke-Native 'git' @('rev-parse', 'HEAD')).Text.Trim()
            if ($localHead -eq $dataCommit) {
                # Only ever this run's own, unpushed commit: HEAD was checked to be it, and to be
                # the single commit ahead of origin/main, a few lines up.
                Invoke-Native 'git' @('reset', '-q', 'HEAD~1') | Out-Null
                Undo-RunArtifacts
            }
            Stop-Run "Push to main failed $PushTries times. The run is discarded and local main left level with origin/main; the 18:00 retry runs again." 2
        }
    }
    Write-Log "Published to main - GitHub Pages deploys it from here."

    # --- Did the live site actually pick it up? (2026-11-17) ------------------
    # A push is not a published page: Pages builds and deploys afterwards, and until this check
    # the loop said "live dashboard refreshed" on the strength of git exiting 0. This reads the
    # first bytes of the live payload and compares its run_timestamp with the one just pushed,
    # for up to 20 minutes. One line, always exits 0 - a slow or failed deploy is said in the
    # brief ("ATTENTION - LIVE SITE"), never a reason to discard the run. scripts/check_live_site.py.
    $live = Invoke-Native 'python' @('scripts/check_live_site.py')
    # One line, or two (2026-12-13): "serving this run", then an ATTENTION line when the site sends
    # a browser nothing for a file it serves whole uncompressed. Each line is logged on its own.
    foreach ($liveLine in ($live.Text -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })) {
        if ($liveLine -match 'ATTENTION - LIVE SITE') { Write-Log $liveLine 'WARN' }
        else { Write-Log $liveLine }
    }

    # Keep the object store packed. This loop commits a ~5 MB payload every
    # weekday, and a loose object carries no delta - measured 2026-09-18, the
    # repo held 99.5 MiB of loose objects plus 4 packs against 34.6 MiB of
    # actual content. Git's own gc.auto threshold is 6700 loose objects, which
    # at ~30 per run is most of a year away, so it had never fired. Packed, the
    # same payload costs 0.36 MB per version rather than 3.8 MB.
    #
    # Non-fatal by construction: repacking is housekeeping, it runs after the
    # publish that matters, and a failure here must never cost a day of
    # evidence. `--auto` no-ops cheaply on the runs where there is nothing to do.
    $gc = Invoke-Native 'git' @('-c', 'gc.auto=200', 'gc', '--auto', '--quiet')
    if ($gc.ExitCode -ne 0) { Write-Log "git gc --auto returned $($gc.ExitCode) - housekeeping only, continuing." 'WARN' }

    # --- Report evidence accumulation ---------------------------------------
    # Report EFFECTIVE (non-overlapping) observations at the optimization
    # horizon - the number the engine's gate actually reads. The raw row count
    # is much larger and would misreport the gate as nearly cleared: after the
    # 2026-08-24 repair the file holds 23 rows but 2 effective 1-month
    # observations. Overlapping 30-day windows are one measurement repeated.
    # This was an inline `python -c` here-string until 2026-09-02. It failed
    # silently and the fallback printed the RAW row count - the number rule 8
    # names as "how this went wrong the first time" - as the loop's daily
    # evidence readout. A multi-line quoted argument is fragile to pass to a
    # native exe, and worse, logic inside a here-string cannot be unit-tested,
    # so nothing caught it. It is now a script file with tests.
    $icPath = Join-Path $RepoPath 'improvement\live_ic_history.csv'
    if (Test-Path $icPath) {
        $icScript = Join-Path $RepoPath 'scripts\report_evidence.py'
        $icReport = Invoke-Native 'python' @($icScript)
        if ($icReport.ExitCode -eq 0 -and $icReport.Text.Trim()) {
            Write-Log ("Improvement engine evidence: " + $icReport.Text.Trim())
        } else {
            # Never substitute the raw row count here. A wrong number that
            # looks authoritative is worse than admitting the gap.
            Write-Log ("Improvement engine: effective observation count could not be " +
                       "computed - NOT reporting a raw row count in its place. " +
                       $icReport.Text.Trim()) 'WARN'
        }
    }

    # Only a run that actually published counts as today's run. A discarded or
    # failed run leaves no marker, so a catch-up trigger will retry it.
    [System.IO.File]::WriteAllText($SuccessMarker, $Date)

    # --- Archive the run's evidence outside the pruned tree ------------------
    # OWNER_FOCUS 2026-10-21 item 6. kpis.raw_sha256 names the fetched record
    # this ranking was computed from; the file itself lives in runs/, which the
    # prune below empties after twenty runs - about four weeks. A trade
    # questioned later than that cannot be checked against its inputs at all.
    #
    # Only a run that actually reached the live site is archived, so this sits
    # after the push and before the prune. Outside OneDrive and outside the
    # repo by default (%LOCALAPPDATA%\ScreenerArchive) and never pruned - see
    # scripts/archive_run.py for why each of those is deliberate.
    #
    # Non-fatal: the publish that matters has already happened, and a failure
    # to archive must not look like a failed run.
    $arch = Invoke-Native 'python' @('scripts/archive_run.py')
    Write-NativeOutput $arch
    if ($arch.ExitCode -ne 0) { Write-Log "Run evidence was NOT archived - the published page stands." 'WARN' }

    # --- Prune local scratch -------------------------------------------------
    # runs/ and logs/ are gitignored working directories that every run appends
    # to and nothing ever removed. Measured 2026-08-25, three weeks in: runs/
    # held 44 directories and 62 MB, growing ~1.4 MB per run. improvement/,
    # cache/ and validation/ are never touched - see scripts/prune_artifacts.py.
    # Runs only after a successful publish, so an already-abnormal run never
    # triggers deletions.
    $prune = Invoke-Native 'python' @('scripts/prune_artifacts.py')
    Write-NativeOutput $prune

    Write-Log "=== Data loop complete ==="
    exit 0
}
catch {
    Write-Log "Unhandled error: $($_.Exception.Message)" 'ERROR'
    Write-Log "$($_.ScriptStackTrace)" 'ERROR'
    exit 1
}
finally {
    # Publish-Brief runs git, so the repo lock is released after it, not before.
    if (-not $SkipBrief) { Publish-Brief "data run $Date" }
    Exit-RepoLock $RepoLock
    if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
}
