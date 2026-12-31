<#
.SYNOPSIS
    Morning Screener improvement run (the "code loop"). Mon-Fri, 6:00 AM.

.DESCRIPTION
    Cuts a branch, hands Claude Code the day's focus prompt, then independently
    verifies the result before allowing it onto main.

    The session pushes a branch and stops (changed 2026-09-04). This script
    does not trust it to have checked correctly: it re-runs every ship gate
    itself and merges only if all four pass. On success it tags good/<date>,
    which is the rollback point.

    NOTE: keep this file ASCII-only and saved as UTF-8 with BOM. Windows
    PowerShell 5.1 reads a BOM-less script as cp1252, and any multi-byte
    character then decodes into bytes the parser mistakes for quotes.

.PARAMETER Focus
    Override the day's focus.

.PARAMETER DryRun
    Do everything except invoke Claude Code.

.PARAMETER NoMerge
    Run the session but never merge to main, whatever the gates say.

.PARAMETER Slot
    Which of the day's sessions this is (owner direction 2026-10-14: "I want you to be doing
    more, scheduling more runs ... speed up the development"). Empty is the classic 06:00
    weekday session. 'midday' (13:00, every day) and 'weekend' (06:00 Sat/Sun) are the extra
    sessions. Each slot keeps its own once-a-day success marker, so the morning's success does
    not cancel the afternoon. The extra slots are deliberately more timid than the morning one:
    they never stash a dirty tree (that is someone's work in progress, not a failed session's
    leftovers), and they stand down while an owner session is marked in progress or a usage
    limit was hit in the last 24 hours, so the 06:00 session keeps first call on the quota.
#>
[CmdletBinding()]
param(
    [string]$Focus,
    [switch]$DryRun,
    [switch]$NoMerge,
    [switch]$Force,
    [string]$Slot = ''
)

# git/gh/claude write progress to stderr routinely. Under 'Stop', PowerShell
# 5.1 promotes that to a terminating error even on exit code 0, so we check
# $LASTEXITCODE explicitly instead.
$ErrorActionPreference = 'Continue'

# --- Configuration ---------------------------------------------------------
$RepoPath = Split-Path -Parent $PSScriptRoot
$LogDir   = Join-Path $RepoPath 'logs'
$LockFile = Join-Path $LogDir '.nightly.lock'
$Date     = Get-Date -Format 'yyyy-MM-dd'
$Stamp    = Get-Date -Format 'yyyy-MM-dd_HHmmss'

# The session's time budget, stated to it as a clock time ({{DEADLINE}} in the prompt). Every code
# slot is registered with a 4-hour ExecutionTimeLimit (scripts/register-tasks.ps1), and Task
# Scheduler stops the WHOLE run at that limit - the gates, the salvage commit and the brief
# included - so the session must be finished well inside it. Counted from the task's start, not
# from when Claude is invoked, because a wait on the repo lock spends the same four hours.
# 180 min for the session, a continuation only if it can still start by 190, then ~6 min of gates
# (the suite took 279 s on 2026-10-19): 190 + a turn-capped continuation + gates stays under 240.
# tests/test_session_ends_clean.py holds these against register-tasks.ps1.
$RunStart                  = Get-Date
$SessionBudgetMinutes      = 180
$ContinuationCutoffMinutes = 190
$ContinuationMaxTurns      = 60
$DeadlineText              = $RunStart.AddMinutes($SessionBudgetMinutes).ToString('HH:mm')

# The day's sessions. '' is the 06:00 weekday rotation; the others are extra sessions.
$Slots = @('', 'midday', 'weekend')
if ($Slots -notcontains $Slot) { Write-Host "Unknown -Slot '$Slot'. Use one of: midday, weekend."; exit 1 }
$SlotTag  = if ($Slot) { "-$Slot" } else { '' }
$IsExtra  = [bool]$Slot
$LogFile  = Join-Path $LogDir "nightly-$Stamp$SlotTag.log"

# An owner session in progress (created and removed by the owner's own sessions - see
# CLAUDE.md "The two loops"), and the trace a usage limit leaves. Both are read before any git
# command, so standing down costs nothing.
$OwnerSessionFile = Join-Path $LogDir '.owner-session'
$UsageLimitFile   = Join-Path $LogDir '.usage-limited'
$SkipBrief = $false

$FocusBySlot = @{
    'midday' = 'QUEUE. A second session today - more of the work, not a different kind. Read today''s earlier NIGHTLY_LOG.md entry first and carry on from its Next; if it finished, take the next open item in OWNER_FOCUS.md, then the top of CLAUDE.md "Current priorities", then the queues in plan/factor-lab.md, plan/context-layer.md and plan/backtest-v2.md. Finish one item end to end, to the same evidence standard as any other session. Do not repeat or reverse a decision an earlier session made today without new evidence, and write down why if you do.'
}

$FocusByDay = @{
    'Monday'    = 'RESEARCH. Take one specific thing - a factor, a metric, a threshold, a construction rule - and learn it properly, from the literature AND from documented practice, in this one session. Real citations, effect sizes, the conditions the effect held under, and how quant shops and institutional screens actually handle it. Where academia and practice disagree, say so and say why. A dated note in research/, complete today. No production code.'
    'Tuesday'   = 'PRODUCT, THROUGH THE NUMBERS. Open the live dashboard as a user would and ask whether it answers what should I look at / should I buy this / should I sell what I hold / how much. The visual design is finished (owner, 2026-10-07), so presentation is not this session''s job. When the page cannot answer something the gap is almost always data or methodology: a number the run does not keep, a question no metric answers. Fix that. Check two or three drilldowns still reproduce the engine. A broken or false surface is a defect; one that merely could look different is not.'
    'Wednesday' = 'SYNTHESIS. Take whatever has changed the methodology since the last synthesis session - read METHODOLOGY_CHANGELOG.md back to it, not only Monday''s note. How does it fit the rest of the screener? What does it overlap with, what does it make redundant, what does it imply for the other seven categories? Design the coherent whole, not the isolated tweak. Record any methodology change in METHODOLOGY_CHANGELOG.md with its sources.'
    'Thursday'  = 'BUILD. Implement what the week''s research justified. Write tests alongside the code.'
    'Friday'    = 'THE FACTOR LAB. One finished experiment: a paper the methodology cites, rerun on public data, tolerances written into factor_lab.py BEFORE the comparison runs, a failed replication published as one. plan/factor-lab.md governs; move EXPERIMENTS, TAKEAWAYS, CATEGORY_MAP, the methodology paragraph and ASSET_VERSION together. If the lab has nothing ready, harden and teach instead - tests, docs, error handling, the investment-club experience - and say which you chose.'
    'Saturday'  = 'WEEKEND. Work the single highest-value open item: OWNER_FOCUS.md first, then the top of CLAUDE.md "Current priorities", then the queues in plan/. Finish it end to end.'
    'Sunday'    = 'WEEKEND. Work the single highest-value open item: OWNER_FOCUS.md first, then the top of CLAUDE.md "Current priorities", then the queues in plan/. Finish it end to end.'
}

# Published artifacts the test suite historically rewrote. conftest.py now
# guards these, but the check is kept as defence in depth.
$Artifacts = @(
    'validation/data_quality_log.csv',
    'factor_output.xlsx',
    'sp500_tickers.json'
)

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -ErrorAction Stop | Out-Null }

# --- Helpers ---------------------------------------------------------------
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

# A failed gate's whole output, beside the log it belongs to (logs/ is gitignored), so the next
# reader can see which test failed and why without re-running anything (2026-11-04). Never fatal:
# a gate's verdict must not depend on whether its transcript could be written.
#
# $Level exists because the gate-1 baseline uses this too (2026-11-05) and the baseline is not a
# gate - it decides nothing, so its lines are WARN. The default keeps gates 1 and 5 logging at
# ERROR exactly as they did.
function Save-GateOutput {
    param([object]$Result, [string]$Name, [string]$Level = 'ERROR')
    $path = $LogFile -replace '\.log$', ".$Name.txt"
    try {
        Set-Content -Path $path -Value $Result.Text -Encoding utf8 -ErrorAction Stop
        Write-Log "    full output: $path" $Level
    } catch {
        Write-Log "    could not save the full output to $path ($($_.Exception.Message))" 'WARN'
    }
}

function Stop-Run {
    param([string]$Message, [int]$Code = 1)
    Write-Log $Message 'ERROR'
    if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
    exit $Code
}

# Writes MORNING_BRIEF.md and publishes it. Called from `finally`, so the owner
# gets a summary whether the run succeeded, was stopped by a gate, or crashed -
# a failed run is the one you most want to be told about.
function Publish-Brief {
    param([string]$Label)
    try {
        Write-Log "Writing morning brief..."
        $b = Invoke-Native 'python' @('scripts/write_brief.py')
        Write-NativeOutput $b
        if ($b.ExitCode -ne 0) { return }

        # Nothing is staged here on purpose. The tree may legitimately be dirty
        # after a failed run, and the publisher below compares the brief against
        # origin/main's own tree rather than against this machine's index.
        #
        # Publish onto origin/main by building a single-file commit there - see
        # scripts/publish-brief.ps1. This used to be `git push origin HEAD:main`,
        # which on a gate failure pushes the whole refused branch to the public
        # site from inside `finally`.
        Publish-BriefToMain -RepoPath $RepoPath -Label $Label -Logger ${function:Write-Log} | Out-Null
    } catch {
        Write-Log "Brief step failed (non-fatal): $($_.Exception.Message)" 'WARN'
    }
}

# Reads the CLI's own JSON transcript and decides whether a session actually
# ran. A session that never started is indistinguishable from one that found
# nothing to do: no commits, clean tree, and all four gates pass trivially.
# On 2026-08-14 the CLI exited 1 after one second on an API weekly-limit 429
# (`"api_error_status": 429`, `num_turns: 1`). This script logged
# "Run complete (no changes)", wrote the success marker, and published a normal
# morning brief - so the owner's only status channel said the morning was fine
# when in fact nothing had happened. Failure must never report as success.
function Get-SessionOutcome {
    param([string]$TranscriptPath, [int]$ExitCode)

    $ok     = $true
    $reason = ''

    if ($ExitCode -ne 0) { $ok = $false; $reason = "Claude Code exited $ExitCode" }

    $len = if (Test-Path $TranscriptPath) { (Get-Item $TranscriptPath).Length } else { -1 }
    if ($len -lt 2) {
        $ok = $false
        if (-not $reason) { $reason = "transcript is empty or missing ($len bytes)" }
    } else {
        try {
            $tr = Get-Content $TranscriptPath -Raw | ConvertFrom-Json
            if ($tr.is_error) {
                $ok = $false
                $detail = if ($tr.api_error_status) { "API error $($tr.api_error_status)" } else { 'session reported an error' }
                $msg = ([string]$tr.result) -replace '\s+', ' '
                if ($msg.Length -gt 160) { $msg = $msg.Substring(0, 160) }
                $reason = ("$detail - $msg").Trim()
            }
            # A healthy session is many turns. One turn means it died on the
            # first request, whatever it claimed in its exit code.
            if ($null -ne $tr.num_turns -and [int]$tr.num_turns -le 1) {
                $ok = $false
                if (-not $reason) { $reason = "session made only $($tr.num_turns) turn(s) - it never started work" }
            }
        } catch {
            $ok = $false
            if (-not $reason) { $reason = "transcript is not valid JSON: $($_.Exception.Message)" }
        }
    }

    return [pscustomobject]@{ Ok = $ok; Reason = $reason }
}

# The session id the CLI printed in its JSON result, for --resume. Only a well-formed UUID is
# returned: it goes on a command line, so anything else is treated as absent.
function Get-SessionId {
    param([string]$TranscriptPath)
    try {
        if (-not (Test-Path $TranscriptPath)) { return '' }
        $tr = Get-Content $TranscriptPath -Raw | ConvertFrom-Json
        $sid = [string]$tr.session_id
        if ($sid -match '^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$') { return $sid }
    } catch {
        return ''
    }
    return ''
}

function Restore-Artifacts {
    param([string]$Context)
    $restored = @()
    foreach ($f in $Artifacts) {
        if ((Invoke-Native 'git' @('status', '--porcelain', '--', $f)).Text.Trim()) {
            Invoke-Native 'git' @('checkout', '--', $f) | Out-Null
            $restored += $f
        }
    }
    if ($restored.Count -gt 0) {
        Write-Log "Reverted uncommitted changes to published artifact(s) ($Context): $($restored -join ', ')"
    }
}

# Mutual exclusion against the data loop. Both tasks carry an at-logon
# catch-up trigger, so on the first logon of the day they start together and
# race for .git/index.lock. On 2026-08-29 this script's Restore-Artifacts was
# holding the index when the data loop tried to check out main, and the data
# run died. See scripts/repo-lock.ps1.
. (Join-Path $PSScriptRoot 'repo-lock.ps1')
$RepoLock = $null

# The brief is published from `finally`, so it runs after a gate failure too.
# It must therefore never be able to carry the refused work with it.
. (Join-Path $PSScriptRoot 'publish-brief.ps1')

# --- PATH repair -----------------------------------------------------------
$env:Path = "$([Environment]::GetEnvironmentVariable('Path','Machine'));$([Environment]::GetEnvironmentVariable('Path','User'))"

# --- Single-instance lock --------------------------------------------------
if (Test-Path $LockFile) {
    $lockAge = (Get-Date) - (Get-Item $LockFile).LastWriteTime
    if ($lockAge.TotalHours -lt 8) {
        Write-Log "A run started $([int]$lockAge.TotalMinutes) minutes ago still holds the lock. Exiting." 'WARN'
        exit 0
    }
    Write-Log "Stale lock ($([int]$lockAge.TotalHours)h). Reclaiming." 'WARN'
    Remove-Item $LockFile -Force
}
Set-Content -Path $LockFile -Value $PID -Encoding utf8

# Set once the session has been invoked and its transcript judged. Declared
# here so `finally` can read them however the run ends.
$SessionFailed = $false
$SessionError  = ''
# Whether Claude was invoked at all. A run that stops before it - a missing CLI, no network, an
# unhandled error in setup - still publishes a brief, and until 2026-11-20 that brief carried the
# label of a session that ran: eleven sessions aborted on 'claude is not on PATH' (11-11..11-16)
# and the watchdog, which reads that label from outside the machine, counted every one as ran.
$SessionInvoked = $false

# --- Run-once-per-day guard --------------------------------------------------
# These tasks use InteractiveToken, so they only fire while a user is logged on.
# On 2026-08-12 the machine rebooted at 00:47 (Windows Update) and sat at the
# login screen; both the 02:00 and 06:00 runs were simply lost. A catch-up
# logon trigger fixes that, but then needs this guard so logging in three times
# does not run a session three times.
$SuccessMarker = Join-Path $LogDir ".nightly-last-success$SlotTag"
if ((Test-Path $SuccessMarker) -and -not $Force -and -not $DryRun) {
    # Strip a UTF-8 BOM: Set-Content -Encoding utf8 writes one in PS 5.1 and
    # .Trim() does not remove it, so this comparison silently never matched.
    $last = (Get-Content $SuccessMarker -TotalCount 1).TrimStart([char]0xFEFF).Trim()
    if ($last -eq $Date) {
        Write-Log "Code loop already completed today ($Date). Nothing to do."
        if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
        exit 0
    }
}

# --- Stand down: an owner session, or a recent usage limit -------------------
# The owner's own sessions work in this same folder. A scheduled session that started under
# one would switch branches beneath it, and the morning slot would even stash its edits as
# "leftovers". So any slot stands down while an owner session is marked in progress (a marker
# older than 8 hours is treated as forgotten). The extra slots also stand down for 24 hours
# after a usage limit, so the 06:00 session keeps first call on the weekly quota.
function Get-MarkerAgeHours {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $null }
    return ((Get-Date) - (Get-Item $Path).LastWriteTime).TotalHours
}
$ownerAge = Get-MarkerAgeHours $OwnerSessionFile
$limitAge = Get-MarkerAgeHours $UsageLimitFile
$standDown = ''
if ($null -ne $ownerAge -and $ownerAge -lt 8 -and -not $Force) {
    $standDown = "an owner session is marked in progress (logs/.owner-session, $([int]($ownerAge * 60)) min old)"
} elseif ($IsExtra -and $null -ne $limitAge -and $limitAge -lt 24 -and -not $Force) {
    $standDown = "a usage limit was hit $([int]$limitAge)h ago (logs/.usage-limited); the 06:00 session keeps first call on the quota"
}
if ($standDown) {
    Write-Log "Standing down$(if ($Slot) { " ($Slot slot)" }): $standDown. Nothing was touched." 'WARN'
    if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
    exit 0
}

try {
    Set-Location $RepoPath

    # --- Retrospective every other Friday -----------------------------------
    # The routine periodically evaluates whether it is actually producing value
    # and rewrites its own process. Uses a different prompt template.
    # A retrospective that did not run is owed at the next Friday, not two weeks later (2026-11-19:
    # the 2026-11-13 one aborted on a missing CLI and nobody noticed; the last to run was 10-30).
    # One rule since 2026-11-27, keyed to the last retrospective that actually ran instead of to the
    # ISO week number: a Friday is one when the newest logged RETROSPECTIVE is 13 or more days old,
    # or none is logged. The week-number rule and the owed rule collided - the owed 11-20 one (odd
    # week) was followed by an even-week one on 11-27, seven days later, and the Factor Lab lost its
    # Friday. Every other Friday still, and a missed one is still owed the next Friday.
    $IsRetro = $false
    $lastRetroLine = 0
    $logForRetro = Join-Path $RepoPath 'NIGHTLY_LOG.md'
    if (((Get-Date).DayOfWeek -eq [System.DayOfWeek]::Friday) -and (Test-Path $logForRetro)) {
        $retroHits = @(Select-String -Path $logForRetro -Pattern '^## (\d{4}-\d{2}-\d{2}) - RETROSPECTIVE')
        if ($retroHits.Count -eq 0) {
            $IsRetro = $true
        } else {
            $newest = $retroHits | Sort-Object { $_.Matches[0].Groups[1].Value } | Select-Object -Last 1
            $lastRetroLine = $newest.LineNumber
            $lastRetroDate = $newest.Matches[0].Groups[1].Value
            $lastRetro = [datetime]::ParseExact($lastRetroDate, 'yyyy-MM-dd', $null)
            $retroAge = ((Get-Date).Date - $lastRetro).TotalDays
            if ($retroAge -ge 13) {
                Write-Log "The last retrospective ran $lastRetroDate, $retroAge days ago - this Friday is one."
                $IsRetro = $true
            } else {
                Write-Log "The last retrospective ran $lastRetroDate, $retroAge days ago - not due this Friday."
            }
        }
    }

    # A retrospective with nothing to review is just churn: require entries logged since the last one
    # (until 2026-11-27 this counted every entry in the file, so it could never fire).
    $MinSessionsForRetro = 6
    if ($IsRetro) {
        $entries = 0
        if (Test-Path $logForRetro) {
            $entries = @(Select-String -Path $logForRetro -Pattern '^## \d{4}-\d{2}-\d{2}' |
                Where-Object { $_.LineNumber -gt $lastRetroLine }).Count
        }
        if ($entries -lt $MinSessionsForRetro) {
            Write-Log "Retrospective due, but only $entries session(s) logged (need $MinSessionsForRetro). Doing normal Friday work instead."
            $IsRetro = $false
        }
    }

    # Retrospectives belong to the 06:00 slot only; an extra session on a retro Friday works.
    if ($IsExtra) { $IsRetro = $false }

    if (-not $Focus) {
        if ($FocusBySlot.ContainsKey($Slot)) {
            $Focus = $FocusBySlot[$Slot]
        } elseif ($IsRetro) {
            $Focus = 'RETROSPECTIVE. Evaluate whether this routine is actually producing value, and change the process where it is not.'
        } else {
            $Focus = $FocusByDay[(Get-Date).DayOfWeek.ToString()]
        }
    }

    Write-Log "=== Code loop $Date$(if ($Slot) { " - $Slot session" }) ==="
    if ($IsRetro) { Write-Log "RETROSPECTIVE SESSION - self-evaluation, not normal work" }
    Write-Log "Focus: $Focus"

    # A missing CLI is reinstalled once before giving up (2026-11-16). From 11-11 to 11-16 eleven sessions
    # in a row aborted here: an owner-run session had updated the CLI from inside the Claude desktop app,
    # whose sandbox keeps its own copy of AppData\Roaming, so the update landed where only that app could
    # see it and the real npm folder was left with no `claude` at all. This runner is outside any sandbox,
    # so an install here is the one the scheduled tasks use. tests/test_data_retry.py.
    if (-not (Get-Command 'claude' -ErrorAction SilentlyContinue)) {
        Write-Log "The Claude CLI is not on PATH. Reinstalling it from npm before giving up." 'WARN'
        $reinst = Invoke-Native 'npm' @('install', '-g', '@anthropic-ai/claude-code@latest')
        Write-Log "    npm exited $($reinst.ExitCode)"
    }
    foreach ($tool in @('git', 'claude', 'python')) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            Stop-Run "Required tool '$tool' is not on PATH. Aborting."
        }
    }

    # --- Take the repo before the first git command -------------------------
    # Restore-Artifacts, immediately below, runs `git status` - which takes
    # .git/index.lock to refresh the index. That is the exact command that
    # killed the 2026-08-29 data run.
    #
    # A code session is the scarce resource (it draws on a weekly Claude usage
    # ceiling; the data loop is pure Python and git), so it waits for the data
    # loop rather than giving up the day. The wait costs at most one data run,
    # measured at 11.8-13.6 minutes, out of a 4-hour execution limit.
    $RepoLock = Enter-RepoLock -LogDir $LogDir -Holder 'code loop' `
                    -Logger { param($m, $l) Write-Log $m $l }
    if (-not $RepoLock) {
        # The brief is written and published from `finally`, which runs git checkout and a
        # fast-forward of main - in a tree another loop holds. No lock, no brief (2026-11-19).
        $SkipBrief = $true
        Stop-Run "Could not get exclusive use of the repo. Not running git alongside another loop."
    }

    # An extra slot never stashes. At 13:00 or on a weekend a dirty tree, or a tree that is not
    # on main, is far more likely to be someone's work in progress than a failed session's
    # leftovers - and the 06:00 session, which is the one that recovers leftovers, comes round
    # every weekday. Stand down and leave everything exactly as it was.
    if ($IsExtra) {
        $here  = (Invoke-Native 'git' @('rev-parse', '--abbrev-ref', 'HEAD')).Text.Trim()
        $dirty = (Invoke-Native 'git' @('status', '--porcelain')).Text.Trim()
        if ($dirty -or $here -ne 'main') {
            Write-Log "Standing down ($Slot slot): the tree is $(if ($dirty) { 'dirty' } else { 'clean' }) on '$here' - work in progress, not leftovers. Nothing was stashed or switched." 'WARN'
            $SkipBrief = $true
            Exit-RepoLock $RepoLock
            $RepoLock = $null
            if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
            exit 0
        }
    }

    Restore-Artifacts 'pre-existing'

    # --- Preflight: can we actually reach the remote? -----------------------
    # Deliberately NOT 'gh auth status'. gh keeps its token in the Windows
    # keyring, which a scheduled task cannot reliably read - so gh reports
    # "not authenticated" at 06:00 even though it works fine interactively.
    # That aborted the first real run for no good reason.
    #
    # This loop merges with plain git and pushes via the 'manager' credential
    # helper, so gh is not needed at all. What matters is whether the remote
    # is reachable, which is what this checks.
    #
    # It waits for the network first, as data-run.ps1 always has. The task may
    # have just woken the machine, and the network stack is often not up yet:
    # on 2026-11-03 the 06:00 session got "Could not resolve host: github.com"
    # one second after it started and skipped the day, while the identical
    # wait in the data loop would have ridden it out. Same budget: 10 tries,
    # 30 s apart. A credentials failure costs those five minutes, then stops
    # exactly as before.
    $RemoteTries = 10
    for ($try = 1; $try -le $RemoteTries; $try++) {
        $ls = Invoke-Native 'git' @('ls-remote', '--heads', 'origin', 'main')
        if ($ls.ExitCode -eq 0 -or $try -eq $RemoteTries) { break }
        Write-Log "Remote not reachable yet (attempt $try/$RemoteTries). Waiting 30s..." 'WARN'
        Start-Sleep -Seconds 30
    }
    if ($ls.ExitCode -ne 0) {
        Write-NativeOutput $ls 'ERROR'
        Stop-Run "Cannot reach the git remote after $RemoteTries attempts over about 5 minutes (offline, or credentials unavailable). Skipping today's run."
    }
    Write-Log "Remote reachable$(if ($try -gt 1) { " on attempt $try" })."

    # --- Preflight: is this folder trusted by the CLI? ----------------------
    # Claude Code keys folder trust by path in %USERPROFILE%\.claude.json. The
    # desktop app writes backslashes; the CLI reads forward slashes. If the
    # CLI's key is not trusted, the session starts but every permission in
    # .claude/settings.json is ignored - python, pytest and git are all denied
    # at runtime. On 2026-08-10 that burned a full session: it researched for
    # 12 minutes, could not commit, and failed the clean-tree gate.
    #
    # Checked here so a jammed run costs seconds instead of a whole session.
    # NOTE: patching this flag from a script does NOT persist - Claude Code
    # rewrites the file from its own state. Trust must be granted through the
    # CLI's own dialog, in an interactive session started inside this folder.
    $cfgPath = Join-Path $env:USERPROFILE '.claude.json'
    if (Test-Path $cfgPath) {
        try {
            $cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json
            $fwdKey = $RepoPath.Replace('\', '/')
            $entry = $cfg.projects.PSObject.Properties | Where-Object { $_.Name -eq $fwdKey }
            if ($entry -and -not $entry.Value.hasTrustDialogAccepted) {
                Write-Log "This folder is NOT trusted by the Claude Code CLI." 'ERROR'
                Write-Log "The session would run but be denied python, pytest and git." 'ERROR'
                Write-Log "Fix (interactively, with no other Claude session open):" 'ERROR'
                Write-Log "    cd `"$RepoPath`"" 'ERROR'
                Write-Log "    & `"`$env:APPDATA\npm\claude.cmd`"" 'ERROR'
                Write-Log "  then answer YES to the trust prompt and /exit." 'ERROR'
                Stop-Run "Skipping today's run rather than burning a session on a jammed workspace."
            }
        } catch {
            Write-Log "Could not read .claude.json to verify trust: $($_.Exception.Message)" 'WARN'
        }
    }
    Write-Log "Workspace trust OK."

    # --- Preflight: recover a dirty tree ------------------------------------
    # A session that cannot commit leaves the tree dirty. Refusing to run on a
    # dirty tree is right, but refusing *forever* turns one bad night into a
    # permanently jammed loop - which is exactly what happened after
    # 2026-08-10. Stash the leftovers instead: nothing is lost, and tomorrow
    # starts clean.
    $status = Invoke-Native 'git' @('status', '--porcelain')
    if ($status.Text.Trim()) {
        Write-Log "Working tree is dirty - probably leftovers from a failed session:" 'WARN'
        Write-NativeOutput $status 'WARN'
        $stash = Invoke-Native 'git' @('stash', 'push', '-u', '-m', "auto-rescue $Stamp")
        Write-NativeOutput $stash 'WARN'
        # 2026-10-28: git saved the stash, then exited non-zero because it could
        # not remove an emptied folder ("failed to remove output/: Permission
        # denied"), and this stood the session down on a tree that was already
        # clean. The check below decides: a stash that failed outright leaves the
        # tree dirty and still stops the run.
        if ($stash.ExitCode -ne 0) {
            Write-Log "git stash exited $($stash.ExitCode); checking whether the tree is clean anyway." 'WARN'
        }
        Write-Log "Stashed as 'auto-rescue $Stamp'. Recover with: git stash list / git stash pop" 'WARN'
    }

    $status = Invoke-Native 'git' @('status', '--porcelain')
    if ($status.Text.Trim()) {
        Write-Log "Working tree still not clean after stashing. Refusing to run." 'ERROR'
        Write-NativeOutput $status 'ERROR'
        Stop-Run "Resolve by hand; the next scheduled run will proceed."
    }

    # --- Sync main ----------------------------------------------------------
    $co = Invoke-Native 'git' @('checkout', 'main'); Write-NativeOutput $co
    if ($co.ExitCode -ne 0) { Stop-Run "git checkout main failed." }

    $pull = Invoke-Native 'git' @('pull', '--ff-only'); Write-NativeOutput $pull
    if ($pull.ExitCode -ne 0) { Stop-Run "git pull --ff-only failed - main diverged locally. Resolve by hand." }

    $BaseSha = (Invoke-Native 'git' @('rev-parse', 'HEAD')).Text.Trim()
    Write-Log "main is at $($BaseSha.Substring(0,8))"

    # --- Sweep stray merged nightly/* branches -------------------------------
    # The branch this run creates below is deleted on success (see the tag
    # step). The exit code of that delete was never checked, so a rare failure -
    # a transient git lock, an interrupted run - left debris with no log line
    # and no visibility; nightly/2026-08-10 and nightly/2026-08-27 were found
    # this way on 2026-09-01, both fully merged, neither cleaned up. Sweeping
    # here makes that self-healing instead of something an interactive session
    # has to notice: any local nightly/* branch already merged into main is
    # stale by definition and safe to remove with 'git branch -d' (the safe
    # form - it refuses anything not actually merged).
    $stray = (Invoke-Native 'git' @('branch', '--merged', 'main')).Output |
              ForEach-Object { $_.ToString().Trim(' *') } |
              Where-Object { $_ -like 'nightly/*' }
    foreach ($b in $stray) {
        $del = Invoke-Native 'git' @('branch', '-d', $b)
        if ($del.ExitCode -eq 0) { Write-Log "Swept stale merged branch: $b" }
    }

    # --- Push held work that exists only on this machine (2026-12-28) --------
    # A merge whose push never lands is taken back (see "Merge to main"), and with no network the
    # branch holding that work could not be pushed either. The health line finds held work by
    # reading origin/nightly/*, so a branch that is only here is work no session is told about.
    # A branch push changes nothing a reader sees; a failure is a WARN, never fatal.
    $onlyHere = (Invoke-Native 'git' @('branch', '--no-merged', 'main')).Output |
                 ForEach-Object { $_.ToString().Trim(' *+') } |
                 Where-Object { $_ -like 'nightly/*' }
    foreach ($b in $onlyHere) {
        if ((Invoke-Native 'git' @('rev-parse', '--verify', '--quiet', "refs/remotes/origin/$b")).ExitCode -ne 0) {
            $up = Invoke-Native 'git' @('push', '-u', 'origin', $b)
            if ($up.ExitCode -eq 0) { Write-Log "Pushed held work that was only on this machine: $b" 'WARN' }
            else { Write-Log "Could not push held branch $b; the next run tries again." 'WARN' }
        }
    }

    # --- Branch -------------------------------------------------------------
    $Branch = "nightly/$Date"
    $suffix = 2
    while ((Invoke-Native 'git' @('rev-parse', '--verify', '--quiet', "refs/heads/$Branch")).ExitCode -eq 0) {
        $Branch = "nightly/$Date-$suffix"; $suffix++
    }
    $br = Invoke-Native 'git' @('checkout', '-b', $Branch); Write-NativeOutput $br
    if ($br.ExitCode -ne 0) { Stop-Run "Failed to create branch $Branch." }
    Write-Log "Working on $Branch"

    # --- Sweep stray merged nightly/* branches on the REMOTE -----------------
    # The local sweep above only cleans this machine. Each session pushes its
    # working branch to origin before merging, and nothing ever deleted it
    # there, so origin accumulated one dead branch per session indefinitely -
    # 11 of them (nightly/2026-08-10 .. nightly/2026-09-02) by 2026-09-03, all
    # fully merged. Noticed by the 2026-09-02 evening session and left as
    # something to do by hand, which is exactly the pattern rule 11 exists to
    # stop; sweeping here makes it self-healing.
    #
    # Safety: '--merged origin/main' means every commit on the branch is
    # already reachable from main, so deleting the ref discards no history and
    # is not a rewrite (rule 2). $Branch is skipped - an earlier same-day run
    # may have pushed a merged branch of that name, and this run is about to
    # push its own. A failed delete is a WARN, never fatal: dead refs on origin
    # are untidy, not dangerous, and are swept again next run.
    $fetchPrune = Invoke-Native 'git' @('fetch', '--prune', 'origin')
    if ($fetchPrune.ExitCode -ne 0) {
        Write-Log "WARN: git fetch --prune failed; skipping remote branch sweep."
    } else {
        $strayRemote = (Invoke-Native 'git' @('branch', '-r', '--merged', 'origin/main')).Output |
                        ForEach-Object { $_.ToString().Trim(' *') } |
                        Where-Object { $_ -like 'origin/nightly/*' } |
                        ForEach-Object { $_.Substring('origin/'.Length) } |
                        Where-Object { $_ -ne $Branch }
        foreach ($rb in $strayRemote) {
            $rdel = Invoke-Native 'git' @('push', 'origin', '--delete', $rb)
            if ($rdel.ExitCode -eq 0) {
                Write-Log "Swept stale merged remote branch: origin/$rb"
            } else {
                Write-Log "WARN: could not delete remote branch origin/$rb - will retry next run."
            }
        }
    }

    # --- Baseline: was main already red when this session started? ----------
    # Added 2026-10-30 by the retrospective. CLAUDE.md's gate 1 is "no NEW failures vs the
    # baseline you took at session start", but the runner - which has been the real gate since
    # 2026-09-04 - never took one, so it could not tell a failure the session caused from one it
    # inherited. It still refuses to merge either way, and that is deliberate: nothing should
    # land on a red main. What was missing is the *label*, and the cost of its absence is a whole
    # session.
    #
    # The case, measured this morning: at 02:21 the data run published a correct payload in which
    # the source had served HONA again, and two tests in tests/test_unscored_members.py - shipped
    # the previous evening naming HONA and VYLR, the two stocks one morning's fetch had failed -
    # went red. No commit touched any code. main was red from 02:21, the brief said the run was
    # healthy, and the 06:00 session would have had its gate 1 fail at 08:00 on a defect it did
    # not cause, stranding the day's work on a branch with the log reading like its fault.
    #
    # Non-fatal in every direction: it publishes nothing, it decides nothing, and a baseline that
    # cannot be taken is reported as unknown. Restore-Artifacts afterwards is the same cleanup
    # gate 2 does, so the suite cannot hand the session a dirty tree.
    # The same command gate 1 runs, resolved once so the baseline and the gate cannot drift
    # apart - a baseline taken with different flags would label the gate wrongly, which is worse
    # than not labelling it. In parallel since 2026-10-26: scripts/run_tests.py adds `-n auto`
    # when pytest-xdist is importable and runs the exact serial command when it is not (or when
    # xdist itself could not run the suite - pytest exit 3/4), so a missing plugin can never
    # fail this gate. The verdict is still pytest's exit code alone. If the helper itself is
    # missing, the serial command here is the one gate 1 always ran.
    $gate1Args = @('-m', 'pytest', 'tests/', 'test_screener.py', '-q')
    if (Test-Path (Join-Path $RepoPath 'scripts\run_tests.py')) {
        $gate1Args = @('scripts/run_tests.py', 'tests/', 'test_screener.py', '-q')
    }

    $BaselineFailures = @()
    $BaselineKnown = $false
    $b = Invoke-Native 'python' $gate1Args
    if ($b.ExitCode -eq 0) {
        $BaselineKnown = $true
        $bCount = $b.Output | Where-Object { "$_" -match '\b\d+ (passed|failed|errors?)\b.* in [\d.]+s' } |
            Select-Object -Last 1
        Write-Log "BASELINE main is GREEN on arrival ($("$bCount".Trim().Trim('=').Trim()))."
    } else {
        $BaselineFailures = @($b.Output | Where-Object { "$_" -match '^FAILED ' } |
            ForEach-Object { ("$_" -split '\s+')[1] })
        if ($BaselineFailures.Count -gt 0) {
            $BaselineKnown = $true
            Write-Log "BASELINE main was RED on arrival: $($BaselineFailures.Count) pre-existing failure(s). The session did not cause these:" 'WARN'
            foreach ($f in $BaselineFailures) { Write-Log "    $f" 'WARN' }
            Write-Log "BASELINE fixing a red main outranks the day's focus - gate 1 below will refuse the merge until it is green." 'WARN'
        } else {
            Write-Log "BASELINE could not be taken (python/pytest exited $($b.ExitCode) with no FAILED lines) - gate 1 is unlabelled today." 'WARN'
        }
        # The transcript, for the same reason gates 1 and 5 keep theirs (2026-11-04) - and the
        # reason is sharper here, because the prompt makes a red baseline the session's first job
        # ahead of its focus. Measured 2026-11-05: the 13:00 session was handed one test name,
        # `tests/test_context_layer_claims.py::test_the_page_says_when_each_kind_of_quote_was_taken`,
        # with no assertion and no traceback; the same command on the same commit reported 3,976
        # passed seven minutes later and the failure never reproduced in 8 further runs of that
        # module, including two whole-suite parallel runs. The session spent about 40 minutes
        # establishing that main was in fact green - time the saved output would have cost a
        # minute. Saved on both red branches, including "could not be taken", which is the most
        # opaque state of the three. Logging only, at WARN: the baseline decides nothing.
        Save-GateOutput $b 'baseline' 'WARN'
    }
    Restore-Artifacts 'left by the baseline test run'

    # --- Prompt -------------------------------------------------------------
    $TemplateName = if ($IsRetro) { 'retrospective.md' } else { 'nightly.md' }
    $TemplatePath = Join-Path $RepoPath "prompts\$TemplateName"
    if (-not (Test-Path $TemplatePath)) { Stop-Run "Prompt template missing at $TemplatePath." }
    Write-Log "Using prompt template: $TemplateName"
    # Rule 8's five numbers, computed once here and handed to the session (2026-11-02), so every
    # session starts with them rather than spending its first tool calls re-deriving them by hand -
    # the hand-made versions are the ones that went stale. Read-only and never fatal: a session
    # told "not computed" runs the script itself. This session's own log has no end line yet, so
    # "the last code session" is correctly the previous one.
    $hn = Invoke-Native 'python' @('scripts/health_numbers.py')
    $HealthText = if ($hn.ExitCode -eq 0 -and $hn.Text.Trim()) { $hn.Text.Trim() } `
                  else { '(not computed by the runner - run `python scripts/health_numbers.py`)' }
    Write-Log "Health: $HealthText"
    $Prompt = (Get-Content $TemplatePath -Raw).
        Replace('{{FOCUS}}', $Focus).Replace('{{DATE}}', $Date).Replace('{{BRANCH}}', $Branch).
        Replace('{{DEADLINE}}', $DeadlineText).Replace('{{HEALTH}}', $HealthText)

    if ($DryRun) {
        # A dry run publishes nothing, the brief included: it is not a session, and the brief
        # reading its log as one reported the day's code session as failed (2026-10-14).
        $SkipBrief = $true
        Write-Log "DryRun: prompt resolved to $($Prompt.Length) chars. Reverting branch."
        Invoke-Native 'git' @('checkout', 'main') | Out-Null
        Invoke-Native 'git' @('branch', '-D', $Branch) | Out-Null
        Write-Log "=== Dry run complete ==="
        if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
        exit 0
    }

    # --- Run the session ----------------------------------------------------
    Write-Log "Invoking Claude Code..."
    $SessionInvoked = $true
    $JsonLog = Join-Path $LogDir "nightly-$Stamp$SlotTag.json"
    $Prompt | claude --print --permission-mode acceptEdits --output-format json |
        Out-File -FilePath $JsonLog -Encoding utf8
    $claudeExit = $LASTEXITCODE
    Write-Log "Claude Code exited $claudeExit. Transcript: $JsonLog"

    $session = Get-SessionOutcome -TranscriptPath $JsonLog -ExitCode $claudeExit
    # 2026-11-10 13:00: the session died on "Claude Code 2.1.229 does not support this model; version
    # 2.1.290 or newer is required" - the CLI had not updated itself, and the next morning's session
    # would have died the same way. The fix is mechanical and the API names it, so the runner applies
    # it: update the CLI from its own npm package and run the session once more. Once, never a loop;
    # any other failure falls through untouched. tests/test_cli_self_update.py.
    if (-not $session.Ok -and $session.Reason -match 'does not support this model|or newer is required') {
        Write-Log "The Claude CLI is too old for the configured model. Updating it and retrying the session once." 'WARN'
        $upd = Invoke-Native 'npm' @('install', '-g', '@anthropic-ai/claude-code@latest')
        $ver = Invoke-Native 'claude' @('--version')
        Write-Log "    npm exited $($upd.ExitCode); claude --version: $($ver.Text.Trim())"
        if ($upd.ExitCode -eq 0) {
            $Prompt | claude --print --permission-mode acceptEdits --output-format json |
                Out-File -FilePath $JsonLog -Encoding utf8
            $claudeExit = $LASTEXITCODE
            Write-Log "Claude Code (after the update) exited $claudeExit. Transcript: $JsonLog"
            $session = Get-SessionOutcome -TranscriptPath $JsonLog -ExitCode $claudeExit
        }
    }
    $SessionFailed = -not $session.Ok
    $SessionError  = $session.Reason
    if ($SessionFailed) {
        Write-Log "SESSION DID NOT RUN: $SessionError" 'ERROR'
        # A usage limit is the one failure where trying again in the afternoon makes it worse:
        # record it so the extra slots stand down for a day (see the stand-down check above).
        if ($SessionError -match '429|rate.?limit|usage limit') {
            [System.IO.File]::WriteAllText($UsageLimitFile, (Get-Date -Format 's'))
            Write-Log "Recorded a usage limit in logs/.usage-limited - the extra sessions will stand down for 24h." 'WARN'
        }
        # 2026-11-01..02: four sessions in a row died here on a lapsed login. Say who can fix it.
        if ($SessionError -match 'Failed to authenticate|OAuth|not logged in|Invalid API key') {
            Write-Log "The Claude CLI on this PC is logged out. Only the owner can fix it: run 'claude.cmd auth login' in a terminal and sign in." 'ERROR'
        }
        # One line, so the brief's attention list does not print it as two fragments.
        Write-Log "Treating this as a failure, not as 'nothing to do': no success marker will be written, so the catch-up trigger will retry rather than skipping the day." 'ERROR'
    }

    Restore-Artifacts 'left by session test runs'

    # --- One continuation for a session that ended with work in the tree ---
    # 2026-10-18 (06:00) and 2026-10-19 (06:00): under --print a session ends the moment the model
    # writes a reply with no tool call. Both sessions started the research engine's 29-experiment
    # rerun in the background, wrote that it "will notify me when it finishes", and ended - so the
    # notification never came, the CLI's exit killed the rerun (1 of 29 rows, then 14 of 29; the
    # last row 07:02:56, the CLI out at 07:03:46), and the gates found a dirty tree: gates 1 and 4
    # failed and the day went to the salvage path. research/2026-10-19-session-ended-on-a-background-job.md.
    #
    # prompts/nightly.md now forbids ending a reply that way. This is the net under that rule: if
    # the session ran and still left uncommitted work, resume the SAME session once (it keeps its
    # context) with prompts/continuation.md, turn-capped, and only while there is time before the
    # task's 4-hour limit. It changes nothing downstream: the gates below run exactly as before,
    # on whatever the continuation leaves, and the salvage and revert paths are untouched. A failed
    # or skipped continuation is a WARN, never fatal.
    if (-not $SessionFailed) {
        $pending = Invoke-Native 'git' @('status', '--porcelain')
        if ($pending.Text.Trim()) {
            $ContinuationPath = Join-Path $RepoPath 'prompts\continuation.md'
            $sid = Get-SessionId -TranscriptPath $JsonLog
            if (-not $sid) {
                Write-Log "Session left uncommitted work, but its transcript names no session id - no continuation." 'WARN'
            } elseif ((Get-Date) -gt $RunStart.AddMinutes($ContinuationCutoffMinutes)) {
                Write-Log "Session left uncommitted work, but it is past the continuation cutoff ($ContinuationCutoffMinutes min) - no continuation." 'WARN'
            } elseif (-not (Test-Path $ContinuationPath)) {
                Write-Log "Session left uncommitted work, but prompts/continuation.md is missing - no continuation." 'WARN'
            } else {
                Write-Log "CONTINUATION: the session ended with uncommitted work - resuming it once to finish:" 'WARN'
                Write-NativeOutput $pending 'WARN'
                $statusText = ($pending.Output | Where-Object { $_ -and $_.Trim() } | ForEach-Object { "    $_" }) -join "`n"
                $contPrompt = (Get-Content $ContinuationPath -Raw).
                    Replace('{{STATUS}}', $statusText).Replace('{{DEADLINE}}', $DeadlineText).Replace('{{BRANCH}}', $Branch)
                $ContJson = Join-Path $LogDir "nightly-$Stamp$SlotTag-continuation.json"
                $contPrompt | claude --print --resume $sid --max-turns $ContinuationMaxTurns --permission-mode acceptEdits --output-format json |
                    Out-File -FilePath $ContJson -Encoding utf8
                $contExit = $LASTEXITCODE
                $cont = Get-SessionOutcome -TranscriptPath $ContJson -ExitCode $contExit
                if ($cont.Ok) {
                    Write-Log "CONTINUATION exited $contExit. Transcript: $ContJson"
                } else {
                    Write-Log "CONTINUATION did not finish cleanly ($($cont.Reason)). The gates decide as usual." 'WARN'
                    if ($cont.Reason -match '429|rate.?limit|usage limit') {
                        [System.IO.File]::WriteAllText($UsageLimitFile, (Get-Date -Format 's'))
                        Write-Log "Recorded a usage limit in logs/.usage-limited - the extra sessions will stand down for 24h." 'WARN'
                    }
                }
                Restore-Artifacts 'left by the continuation'
            }
        }
    }

    # =======================================================================
    #  SHIP GATES - re-verified here, independently of what the session
    #  believed. Nothing reaches main unless all of these pass.
    # =======================================================================
    Write-Log "--- Ship gates ---"
    $gateFailures = @()

    # The session may have merged to main itself. Verify whichever branch
    # actually holds the work.
    $head = (Invoke-Native 'git' @('rev-parse', '--abbrev-ref', 'HEAD')).Text.Trim()
    Write-Log "HEAD is on '$head'"

    # Gate 1: tests. $gate1Args is resolved before the session, where the baseline uses it too.
    $t = Invoke-Native 'python' $gate1Args
    $tail = ($t.Output | Select-Object -Last 3) -join ' '
    # A pass logs pytest's own count line. The last three lines carried the warnings footer's
    # docs URL in front of it ("PASS ( -- Docs: https://... 3523 passed, ...)", 2026-10-29) -
    # the same fault scripts/check_published_claims.py had. A failure keeps the last three,
    # which hold the FAILED lines. Logging only: the verdict is the exit code below.
    $count = $t.Output | Where-Object { "$_" -match '\b\d+ (passed|failed|errors?)\b.* in [\d.]+s' } |
        Select-Object -Last 1
    if ($count) { $passLine = "$count".Trim().Trim('=').Trim() } else { $passLine = $tail }
    if ($t.ExitCode -eq 0) { Write-Log "GATE 1 tests: PASS ($passLine)" }
    else {
        Write-Log "GATE 1 tests: FAIL ($tail)" 'ERROR'
        Save-GateOutput $t 'gate1'
        $gateFailures += 'tests'
        # Say which of these the session inherited. The gate's verdict does not change - nothing
        # merges onto a red main - but "the session broke 1 test" and "the session fixed none of
        # the 2 it inherited" are different days, and until 2026-10-30 the log could not tell
        # them apart. Reporting only; no branch of this can let a failure through.
        if ($BaselineKnown) {
            $now = @($t.Output | Where-Object { "$_" -match '^FAILED ' } | ForEach-Object { ("$_" -split '\s+')[1] })
            $new = @($now | Where-Object { $BaselineFailures -notcontains $_ })
            $inherited = @($now | Where-Object { $BaselineFailures -contains $_ })
            Write-Log "GATE 1 attribution: $($new.Count) new, $($inherited.Count) inherited from a main that was already red." 'ERROR'
            foreach ($f in $new) { Write-Log "    new: $f" 'ERROR' }
            foreach ($f in $inherited) { Write-Log "    inherited: $f" 'ERROR' }
        } else {
            Write-Log "GATE 1 attribution: unknown - no baseline was taken this run." 'WARN'
        }
    }

    # Gate 2: pipeline wiring
    $d = Invoke-Native 'python' @('run_screener.py', '--dry-run')
    if ($d.ExitCode -eq 0) { Write-Log "GATE 2 dry-run: PASS" }
    else { Write-Log "GATE 2 dry-run: FAIL" 'ERROR'; Write-NativeOutput $d 'ERROR'; $gateFailures += 'dry-run' }

    # A dry-run refreshes the ticker cache; that is production behaviour, not a change to ship.
    Restore-Artifacts 'refreshed by gate 2'

    # Gate 3: dashboard artifacts still intact
    #
    # dashboard_context.js joined this gate on 2026-10-16. The context layer was
    # split out of dashboard_data.js on 2026-10-08 into a second published payload
    # file (CLAUDE.md, "Both publish paths carry two data files") and NOTHING that
    # guards a published payload was widened for it: no size floor, no parse and no
    # header check on either runner, for eight days. It is 1.7 MB of every stock's
    # trend, options, insider, macro and track-record context; a truncated or
    # unparseable copy leaves window.SCREENER_CONTEXT unset and every context panel
    # silently empty - which a 2026-10-12 session already lost time diagnosing as
    # "the context layer publishes nothing". Same shape as the 2026-09-18 hole, on
    # the newer file.
    # dashboard_detail.js joined on 2026-11-08, in the commit that created it: the sheet-only
    # company prose, ~0.3 MB gzipped taken off first paint. Published by the data loop every
    # weekday, so it is parsed and header-checked here like the other two.
    $indexPath = Join-Path $RepoPath 'index.html'
    $dataPath  = Join-Path $RepoPath 'dashboard_data.js'
    $ctxPath   = Join-Path $RepoPath 'dashboard_context.js'
    $soPath    = Join-Path $RepoPath 'dashboard_second_opinion.js'
    # file, size floor, expected opening assignment as a regex ('' = not a payload)
    $g3Files = @(
        @($indexPath, 50000,  ''),
        @($dataPath,  100000, '^window\.SCREENER_DATA='),
        @($ctxPath,   100000, '^window\.SCREENER_CONTEXT='),
        @($soPath,    200,    '^window\.SCREENER_SECOND_OPINION=')
    )
    $g3 = $true
    # The detail shards, 2026-12-24: 'dashboard_detail.js' and one 'dashboard_detail_*.js' per
    # bucket, as data-run.ps1 checks them - each parsed and header-checked, the 100,000-byte
    # floor on their sum. scripts/check_detail_files.py then asks whether every file the payload
    # names is there and no stale bucket file is.
    $detFiles = @(Get-ChildItem -Path $RepoPath -Filter 'dashboard_detail*' -File |
        Where-Object { $_.Name -eq 'dashboard_detail.js' -or ($_.Name -like 'dashboard_detail_*.js' -and $_.Name -match '^dashboard_detail_\d+\.js$') } |
        ForEach-Object { $_.FullName })
    $detTotal = 0
    foreach ($f in $detFiles) { $detTotal += (Get-Item $f).Length }
    if ($detFiles.Count -eq 0 -or $detTotal -lt 100000) {
        Write-Log "GATE 3: detail shards look wrong ($($detFiles.Count) file(s), $detTotal bytes; expected >100000)" 'ERROR'
        $g3 = $false
    }
    foreach ($f in $detFiles) { $g3Files += ,@($f, 1000, '^window\.SCREENER_DETAIL=') }
    $detCheck = Invoke-Native 'python' @('scripts/check_detail_files.py')
    if ($detCheck.ExitCode -ne 0) {
        Write-Log "GATE 3: the payload's detail files do not match the files present" 'ERROR'
        Write-NativeOutput $detCheck 'ERROR'
        $g3 = $false
    }
    foreach ($spec in $g3Files) {
        $p = $spec[0]; $min = $spec[1]
        if (-not (Test-Path $p)) { Write-Log "GATE 3: $p missing" 'ERROR'; $g3 = $false; continue }
        $len = (Get-Item $p).Length
        if ($len -lt $min) { Write-Log "GATE 3: $p is only $len bytes (expected >$min)" 'ERROR'; $g3 = $false }
    }
    foreach ($spec in $g3Files) {
        $p = $spec[0]; $expect = $spec[2]
        if (-not $g3 -or -not $expect -or -not (Test-Path $p)) { continue }
        $firstChars = (Get-Content $p -TotalCount 1) -replace '\s', ''
        if ($firstChars -notmatch $expect) {
            Write-Log "GATE 3: $(Split-Path $p -Leaf) no longer starts with the expected assignment ($expect)" 'ERROR'
            $g3 = $false
        }
    }
    # The parse the gate has always claimed to do. CLAUDE.md and the nightly
    # prompt both describe gate 3 as "dashboard_data.js parses"; until
    # 2026-09-18 it only regex-matched the first line, so a truncated payload
    # sailed through. The 08-21 retrospective wrote a node check and correctly
    # declined to ship it unverified - neither PowerShell nor node could be run
    # in that session, and a gate that can only fail closed jams the loop.
    #
    # Both are runnable now (node v24.19.0), so it is verified instead of
    # deferred. Demonstrated before writing this: a payload truncated to 50% is
    # 2.5 MB, still opens with the expected assignment, passes the size floor
    # and the regex - and `node --check` refuses it, in 0.14s on the full 5 MB
    # file. Where node is absent the gate falls back to the checks above and
    # warns, so it is strictly stricter than it was and still cannot jam.
    if ($g3) {
        if (Get-Command node -ErrorAction SilentlyContinue) {
            foreach ($spec in $g3Files) {
                $p = $spec[0]
                if (-not $spec[2] -or -not (Test-Path $p)) { continue }
                $parse = Invoke-Native 'node' @('--check', $p)
                if ($parse.ExitCode -ne 0) {
                    Write-Log "GATE 3: $(Split-Path $p -Leaf) does not parse as JavaScript" 'ERROR'
                    Write-NativeOutput $parse 'ERROR'
                    $g3 = $false
                }
            }
        } else {
            Write-Log "GATE 3: node not found - checked size and header only, not parsed." 'WARN'
        }
    }
    if ($g3) { Write-Log "GATE 3 dashboard artifacts: PASS" } else { $gateFailures += 'dashboard' }

    # Gate 5: the publish rehearsal, whenever the branch changed more than prose (2026-11-02).
    # Gates 1 and 3 read the *committed* page and payload, which only a full run rewrites, so a
    # change to a generator, claims.py or a publish-gate test passes them and changes what the
    # 02:00 loop publishes next. CLAUDE.md has asked sessions to run this by hand since 2026-10-12;
    # here it no longer depends on one remembering. It restores the published files byte for byte,
    # and runs before gate 4 so a failed restore is caught there as a dirty tree. Exit 3 means no
    # full run exists to rehearse from - a warning, never a failure (the node precedent above).
    $r5 = Invoke-Native 'python' @('scripts/rehearse_publish.py', '--changed-since', $BaseSha)
    $r5tail = ($r5.Output | Where-Object { "$_".Trim() } | Select-Object -Last 1)
    # The rehearsal cannot see a scoring change (it regenerates from a run scored before it); say so
    # whatever the verdict. 2026-11-20: the missing-category rule passed here and was refused at 02:00.
    foreach ($ln in ($r5.Output | Where-Object { "$_" -match '^ENGINE CHANGED' } | Select-Object -First 1)) {
        Write-Log "GATE 5 note: $("$ln".Trim())" 'WARN'
    }
    if ($r5.ExitCode -eq 0) { Write-Log "GATE 5 publish rehearsal: PASS ($r5tail)" }
    elseif ($r5.ExitCode -eq 3) { Write-Log "GATE 5 publish rehearsal: SKIPPED ($r5tail)" 'WARN' }
    else {
        Write-Log "GATE 5 publish rehearsal: FAIL ($r5tail)" 'ERROR'
        # Which test, and why. On 2026-11-04 this logged only "FAIL  check_published_claims": the
        # filter kept FAIL/FAILED lines and dropped the claims gate's own verdict line and the
        # ERROR lines a collection or teardown failure prints, the full output went nowhere, and
        # the failure did not reproduce on two reruns - so nobody could say what had failed. Keep
        # every line that names a failure, and the whole output beside the log. Logging only: the
        # verdict is the exit code above.
        foreach ($ln in ($r5.Output | Where-Object { "$_" -match '^\s*(FAIL|FAILED|ERROR|PUBLISHED CLAIMS:)' } | Select-Object -First 25)) {
            Write-Log "    $("$ln".Trim())" 'ERROR'
        }
        Save-GateOutput $r5 'gate5'
        $gateFailures += 'publish-rehearsal'
    }

    # Gate 4: nothing stray left behind
    $leftover = Invoke-Native 'git' @('status', '--porcelain')
    if ($leftover.Text.Trim()) {
        Write-Log "GATE 4 clean tree: FAIL - uncommitted changes remain" 'ERROR'
        Write-NativeOutput $leftover 'ERROR'
        $gateFailures += 'clean-tree'
    } else { Write-Log "GATE 4 clean tree: PASS" }

    # --- Decide -------------------------------------------------------------
    $workBranch = if ($head -eq 'main') { 'main' } else { $head }
    $commits = Invoke-Native 'git' @('log', '--oneline', "$BaseSha..HEAD")
    $commitCount = @($commits.Output | Where-Object { $_.Trim() }).Count
    Write-Log "$commitCount new commit(s) since main was at $($BaseSha.Substring(0,8))"
    if ($commitCount -gt 0) { Write-NativeOutput $commits }

    if ($gateFailures.Count -gt 0) {
        Write-Log "SHIP GATES FAILED: $($gateFailures -join ', '). Not merging." 'ERROR'
        if ($workBranch -eq 'main') {
            Write-Log "Session had already committed onto local main. Resetting local main back to $($BaseSha.Substring(0,8)); work preserved on $Branch." 'WARN'
            Invoke-Native 'git' @('branch', '-f', $Branch, 'HEAD') | Out-Null
            Invoke-Native 'git' @('reset', '--hard', $BaseSha) | Out-Null
        }

        # 2026-10-06: a session cut off by a usage limit has work in the tree and
        # no commits. Gate 4 then fails, and this block pushed an EMPTY branch and
        # left the work uncommitted on it - where the 02:00 data loop, which does
        # git checkout main and then regenerates the live dashboard from
        # generate_dashboard.py, would have published a half-finished redesign
        # unreviewed. Commit whatever is there onto the branch so it is pushed
        # and safe, then go back to main so nothing downstream runs from it.
        # Branch only: this never merges, and the gates still decide that.
        if ($workBranch -ne 'main') {
            $dirty = Invoke-Native 'git' @('status', '--porcelain')
            if ($dirty.Text.Trim()) {
                Invoke-Native 'git' @('add', '-A') | Out-Null
                $salvage = Invoke-Native 'git' @('commit', '-q', '-m',
                    "wip: salvaged from an interrupted session $Date - uncommitted when the gates ran")
                Write-NativeOutput $salvage 'WARN'
                if ($salvage.ExitCode -eq 0) {
                    Write-Log "Committed the uncommitted work onto $Branch so it is not lost. Recover it from there." 'WARN'
                } else {
                    Write-Log "Could not commit the leftover work. It stays in the working tree." 'ERROR'
                }
            }
        }

        $push = Invoke-Native 'git' @('push', '-u', 'origin', $Branch)
        Write-NativeOutput $push

        # 2026-09-02: prompts/nightly.md has the session push main itself as
        # its own last step, on the happy path, before this independent
        # re-check ever runs. A local reset cannot undo a push the session
        # already made - "main is untouched" used to be printed unconditionally
        # here, which was simply false the one time it mattered. Check what is
        # actually live on origin and, if the session already pushed before
        # this gate failure was caught, revert it there - a new commit, never
        # a rewrite (rule 2). scripts/revert-bad-merge.ps1 is deliberately
        # conservative: it only pushes if the reverted tree verifies as
        # byte-identical to $BaseSha, and does nothing (safely) if origin/main
        # was never touched, which is the common case this whole block exists
        # for.
        $revertScript = Join-Path $RepoPath 'scripts\revert-bad-merge.ps1'
        $rv = Invoke-Native 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $revertScript,
                                            '-BaseSha', $BaseSha, '-RepoPath', $RepoPath)
        Write-NativeOutput $rv
        if ($rv.ExitCode -eq 0) {
            Write-Log "Work pushed to $Branch for inspection. origin/main verified clean (reverted if the earlier push had reached it)." 'WARN'
        } else {
            Write-Log "origin/main may still carry the failing commits and the automatic revert could not verify a clean fix - this needs a human right now." 'ERROR'
        }

        # Leave the folder on main with a clean tree, never on the failed branch.
        $left = Invoke-Native 'git' @('status', '--porcelain')
        if (-not $left.Text.Trim()) {
            $back = Invoke-Native 'git' @('checkout', 'main')
            if ($back.ExitCode -ne 0) { Write-Log "Could not return to main after the failed run." 'WARN' }
        } else {
            Write-Log "Tree is still dirty, so not switching branches. The data loop will stash it." 'WARN'
        }
        Stop-Run "Run finished with failing gates - see above." 2
    }

    if ($commitCount -eq 0) {
        Invoke-Native 'git' @('checkout', 'main') | Out-Null
        Invoke-Native 'git' @('branch', '-D', $Branch) | Out-Null
        if ($SessionFailed) {
            Write-Log "No commits, because the session never ran. This is a lost day, not a quiet one." 'ERROR'
            Stop-Run "=== Run FAILED: $SessionError ===" 2
        }
        Write-Log "No commits produced. Nothing to ship." 'WARN'
        [System.IO.File]::WriteAllText($SuccessMarker, $Date)
        Write-Log "=== Run complete (no changes) ==="
        exit 0
    }

    if ($NoMerge) {
        Invoke-Native 'git' @('push', '-u', 'origin', $Branch) | Out-Null
        Write-Log "-NoMerge set: pushed $Branch, leaving main alone."
        exit 0
    }

    # --- Merge to main ------------------------------------------------------
    Write-Log "All gates passed. Merging to main."
    $preMerge = ''
    if ($workBranch -ne 'main') {
        Invoke-Native 'git' @('checkout', 'main') | Out-Null
        $preMerge = (Invoke-Native 'git' @('rev-parse', 'HEAD')).Text.Trim()
        $merge = Invoke-Native 'git' @('merge', '--no-ff', $Branch, '-m', "nightly $Date - $($Focus.Split('.')[0])")
        Write-NativeOutput $merge
        if ($merge.ExitCode -ne 0) {
            Invoke-Native 'git' @('merge', '--abort') | Out-Null
            Invoke-Native 'git' @('push', '-u', 'origin', $Branch) | Out-Null
            Stop-Run "Merge conflict. Left on $Branch; main untouched." 2
        }
    }

    # A push that fails is tried again, and one that never lands takes the merge back off local
    # main (2026-12-28) - the rule data-run.ps1 has had since 2026-11-23 and this runner lacked.
    # On 2026-12-27 the 13:00 session passed every gate and merged, the push met "Could not
    # resolve host", and the runner stopped with local main ahead. The next brief, a commit on
    # origin/main, turned that into a divergence: both data runs and both code sessions of
    # 2026-12-28 stopped on "cannot fast-forward". So: several tries; then ask origin whether the
    # merge arrived after all; and if it did not, put local main back where it stood - never with
    # --hard, and only when what comes off is this run's own unpushed work, which stays on its
    # branch. The next run pushes that branch if this one could not, the health line names it,
    # and that session brings it in through the gates again.
    $PushTries = 5
    $PushWaitSeconds = 60
    $push = $null
    foreach ($try in 1..$PushTries) {
        $push = Invoke-Native 'git' @('push', 'origin', 'main')
        Write-NativeOutput $push
        if ($push.ExitCode -eq 0) { break }
        if ($try -lt $PushTries) {
            Write-Log "Push attempt $try of $PushTries failed; trying again in $PushWaitSeconds s." 'WARN'
            Start-Sleep -Seconds $PushWaitSeconds
        }
    }
    if ($push.ExitCode -ne 0) {
        $shipped = (Invoke-Native 'git' @('rev-parse', 'HEAD')).Text.Trim()
        Invoke-Native 'git' @('fetch', 'origin', 'main') | Out-Null
        $remoteHead = (Invoke-Native 'git' @('rev-parse', 'origin/main')).Text.Trim()
        if ($remoteHead -eq $shipped) {
            Write-Log "The push reported a failure but origin/main is this merge - it arrived." 'WARN'
        } else {
            $takenBack = $false
            if ($workBranch -ne 'main') {
                # Only the merge made a few lines up: its first parent is where main stood.
                $parent = (Invoke-Native 'git' @('rev-parse', 'HEAD~1')).Text.Trim()
                if ($preMerge -and $parent -eq $preMerge) {
                    $takenBack = ((Invoke-Native 'git' @('reset', '-q', '--keep', $preMerge)).ExitCode -eq 0)
                }
            } else {
                # The session committed onto main itself: keep that work on the branch first.
                $kept = Invoke-Native 'git' @('branch', '-f', $Branch, 'HEAD')
                if ($kept.ExitCode -eq 0) {
                    $takenBack = ((Invoke-Native 'git' @('reset', '-q', '--keep', $BaseSha)).ExitCode -eq 0)
                }
            }
            if ($takenBack) {
                Invoke-Native 'git' @('push', '-u', 'origin', $Branch) | Out-Null
                Stop-Run "Push to main failed $PushTries times. The merge is taken back: local main is level with origin/main, and the work, which passed every gate, stays on $Branch for the next session to bring in." 2
            }
            Stop-Run "Push to main failed $PushTries times and the merge could not be taken back. Local main holds unpushed commits; resolve by hand." 2
        }
    }

    # --- Tag the rollback point ---------------------------------------------
    $tag = "good/$Date"
    if ((Invoke-Native 'git' @('rev-parse', '--verify', '--quiet', "refs/tags/$tag")).ExitCode -eq 0) {
        $tag = "good/$Date-$([DateTime]::Now.ToString('HHmm'))"
    }
    Invoke-Native 'git' @('tag', '-a', $tag, '-m', "All ship gates passed $Stamp") | Out-Null
    Invoke-Native 'git' @('push', 'origin', $tag) | Out-Null
    Write-Log "Tagged $tag - roll back with: git reset --hard $tag"

    $delBranch = Invoke-Native 'git' @('branch', '-d', $Branch)
    if ($delBranch.ExitCode -ne 0) {
        # Not fatal - the sweep at the top of the next run picks it up - but
        # this used to fail silently into Out-Null, which is exactly how
        # nightly/2026-08-10 and nightly/2026-08-27 went unnoticed for weeks.
        Write-Log "Could not delete $Branch after merge (the next run sweep picks it up)." 'WARN'
    }
    if (-not $SessionFailed) { [System.IO.File]::WriteAllText($SuccessMarker, $Date) }
    Write-Log "=== Run complete: shipped to main ==="
    exit 0
}
catch {
    Write-Log "Unhandled error: $($_.Exception.Message)" 'ERROR'
    Write-Log "$($_.ScriptStackTrace)" 'ERROR'
    exit 1
}
finally {
    $briefLabel = if ($SessionFailed -or -not $SessionInvoked) { "code session $Date$SlotTag - SESSION DID NOT RUN" } else { "code session $Date$SlotTag" }
    # Publish-Brief runs git, so the repo lock is released after it, not before. A slot that
    # stood down touched nothing and has nothing to report.
    if (-not $SkipBrief) { Publish-Brief $briefLabel }
    if ($RepoLock) { Exit-RepoLock $RepoLock }
    if (Test-Path $LockFile) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
}
