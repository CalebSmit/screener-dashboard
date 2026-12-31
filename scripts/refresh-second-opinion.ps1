<#
.SYNOPSIS
    Run the second opinion's night: read the published top names' filings and write the
    display-only result where the 02:00 run can read it.

.DESCRIPTION
    The same shape as refresh-option-quotes.ps1, for the same reasons:

      * It runs no git command and writes only under data/second_opinion/, which is
        gitignored. So it needs no repo lock and cannot collide with either loop or with an
        owner session editing the tree. tests/test_second_opinion_task.py pins that.
      * A night that stands down (a usage limit in the last 24h, another night still
        running, nothing new to read) is a correct no-op. The exit code stays 0 so that a
        real fault is not lost among expected red runs; the code the night returned is in
        the log.
      * Nothing it writes can reach a score.

    Unlike the quote refresh it uses Claude quota. second_opinion.nightly keeps its own
    call cap and time budget and records a usage limit for the code sessions to see.

    In a linked git worktree the published page and the shared markers belong to the main
    checkout, so SO_SHARED_ROOT is pointed there unless it is already set.

.PARAMETER MaxCalls
    Cap the night's model calls - for a smoke run. 0 keeps the night's own cap.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\refresh-second-opinion.ps1 -MaxCalls 12

.NOTES
    Registered by scripts/register-tasks.ps1 as "Screener Second Opinion", Sunday to
    Thursday 9:15 PM local. Keep this file ASCII-only and saved as UTF-8 with BOM.
#>
[CmdletBinding()]
param(
    [int]$MaxCalls = 0
)

$ErrorActionPreference = 'Continue'

$RepoPath = Split-Path -Parent $PSScriptRoot
$LogDir   = Join-Path $RepoPath 'logs'
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }
$LogFile  = Join-Path $LogDir ("second-opinion-" + (Get-Date -Format 'yyyy-MM-dd_HHmmss') + ".log")

function Write-Log {
    param([string]$Message, [string]$Level = 'INFO')
    $line = "[{0}] [{1}] {2}" -f (Get-Date -Format 'HH:mm:ss'), $Level, $Message
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

Write-Log "=== Second opinion night ==="
Write-Log "repo: $RepoPath"

Set-Location $RepoPath

# A linked worktree has a .git file, not a folder: "gitdir: <main>/.git/worktrees/<name>".
$gitPath = Join-Path $RepoPath '.git'
if ((-not $env:SO_SHARED_ROOT) -and (Test-Path $gitPath -PathType Leaf)) {
    $gitDir = ("" + (Get-Content $gitPath -TotalCount 1)) -replace '^gitdir:\s*', ''
    $main = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $gitDir.Trim()))
    if ($main -and (Test-Path (Join-Path $main 'dashboard_data.js'))) {
        $env:SO_SHARED_ROOT = $main
        Write-Log "linked worktree: the published page is read from $main"
    }
}

$extra = @()
if ($MaxCalls -gt 0) { $extra = @('--max-calls', $MaxCalls) }

try {
    $output = & python -m second_opinion nightly @extra 2>&1
    $code = $LASTEXITCODE
} catch {
    Write-Log "python could not be run: $($_.Exception.Message)" 'ERROR'
    Write-Log "=== Night ended without reading ==="
    exit 0
}

foreach ($line in $output) {
    if ($line -and "$line".Trim()) { Write-Log ("    " + "$line".Trim()) }
}

if ($code -ne 0) {
    Write-Log "second_opinion nightly exited $code. What was read before that is kept." 'WARN'
} else {
    Write-Log "Night complete."
}

# The repo must be exactly as it was found: this task publishes nothing.
$dirty = & git status --porcelain 2>$null
if ($dirty) {
    Write-Log "Working tree is dirty after the night - it should not be. Left untouched:" 'WARN'
    foreach ($d in $dirty) { Write-Log "    $d" 'WARN' }
}

Write-Log "=== Done ==="
exit 0
