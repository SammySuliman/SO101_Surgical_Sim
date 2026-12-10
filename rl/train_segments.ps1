<#
Runs one PPO stage as a chain of short training processes, each continuing from the previous one's last checkpoint
(train_v3_realistic.ps1 -From). Same result as one long run (actor, critic, normalizers, optimizer state and the
iteration counter are restored from the checkpoint), but faster:

In one long Isaac Lab training process the time to collect an iteration keeps growing (stage A: 0.72 s at the
start, 0.93 s after 1,000 iterations, 2.85 s after 3,500), while a new process continuing from the same policy is
back at ~0.6 s. Nothing in the task code accumulates; the cause is in the simulator stack and was not isolated.

The stage's target-lowering curriculum counts env steps in the process (common_step_counter restarts at 0), so each
segment gets STAGE_CURRICULUM_OFFSET = (iterations already done in this stage) x 24 steps.

    .\rl\train_segments.ps1 -Stage B -Until 8200 -StageStart 3500
    .\rl\train_segments.ps1 -Stage Band -Iterations 5000     # from B's last checkpoint, 5000 more iterations
    .\rl\train_segments.ps1 -Stage Deep -Iterations 5000 -Deadline 2026-12-10T06:40

Stopping early, always at a segment boundary (the last checkpoint is the stage's result): -Deadline skips a
segment that would end after that time (judged by the previous segment's duration), and creating the file
<IsaacLab>\..\train_logs\stop_<Stage> stops before the next segment.

Segment logs: <IsaacLab>\..\train_logs\train_<Stage>_<first iteration>.log. Every segment adds a row to
results/ppo_training/chain.csv (written by train_v3_realistic.ps1).
#>
param(
    [Parameter(Mandatory = $true)][ValidateSet("B", "Band", "Deep")][string]$Stage,
    [int]$Until = 0,                            # stop once the last checkpoint reaches this cumulative iteration
    [int]$Iterations = 0,                       # or: this many iterations after the stage's start
    [string]$Deadline = "",                     # do not start a segment that would end after this time
    [int]$Segment = 500,
    [int]$StageStart = -1,                      # cumulative iteration this stage started from (default: see below)
    [string]$Affinity = "0xFFFF",               # CPUs for training (inherited by the child processes)
    [string]$IsaacLab = "C:\so101\IsaacLab"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$logRoot = Join-Path $IsaacLab "logs\rsl_rl\so101_incision_v3_realistic"
$logDir = Join-Path $IsaacLab "..\train_logs"
$previous = @{ B = "A"; Band = "B"; Deep = "Band" }
$tasks = @{ B = "StageB-SO101"; Band = "StageB-Band-SO101"; Deep = "StageB-Deep-SO101" }

function Get-Last([string]$run) {
    # highest model_*.pt in the newest <timestamp>_<run> folder (or $null)
    $dir = Get-ChildItem $logRoot -Directory | Where-Object Name -like "*_$run" | Sort-Object Name | Select-Object -Last 1
    if (-not $dir) { return $null }
    $ckpt = Get-ChildItem $dir.FullName -Filter "model_*.pt" |
        Sort-Object { [int]($_.BaseName -replace "model_", "") } | Select-Object -Last 1
    if ($ckpt) { return $ckpt.FullName } else { return $null }
}
function Get-Iter([string]$path) { return [int]([IO.Path]::GetFileNameWithoutExtension($path) -replace "model_", "") }

[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr][Convert]::ToInt64($Affinity, 16)

if ($StageStart -lt 0) {
    # the first row of this stage in chain.csv that started from the previous stage's checkpoint
    $csv = Join-Path $repo "results\ppo_training\chain.csv"
    if (Test-Path $csv) {
        $row = Import-Csv $csv | Where-Object { $_.stage -eq $Stage -and $_.started_from -like "*_$($previous[$Stage])\model_*" } |
            Select-Object -First 1
        if ($row) { $StageStart = Get-Iter $row.started_from }
    }
}

if ($Until -le 0 -and $Iterations -le 0) { throw "give -Until or -Iterations" }
$stopFile = Join-Path $logDir "stop_$Stage"
$lastDur = [TimeSpan]::Zero
while ($true) {
    $from = Get-Last $Stage
    if (-not $from) {
        $from = Get-Last $previous[$Stage]
        if (-not $from) { throw "no checkpoint of stage $($previous[$Stage])" }
        if ($StageStart -lt 0) { $StageStart = Get-Iter $from }
    }
    if ($StageStart -lt 0) { throw "cannot tell where stage $Stage started: pass -StageStart" }
    if ($Until -le 0) { $Until = $StageStart + $Iterations }
    $it = Get-Iter $from
    # a process asked for n iterations trains start..start+n-1 and saves model_<start+n-1>, so the counter
    # advances by n - 1 per segment and can end one short of $Until
    if ($Until - $it -le 1) { break }
    if (Test-Path $stopFile) { "[$((Get-Date).ToString('s'))] stop file $stopFile found at $it"; break }
    if ($Deadline -and ((Get-Date) + $lastDur) -gt [datetime]$Deadline) {
        "[$((Get-Date).ToString('s'))] deadline ${Deadline}: stopping at $it (a segment takes ~$([int]$lastDur.TotalMinutes) min)"; break
    }
    $segStart = Get-Date
    $n = [Math]::Min($Segment, $Until - $it)
    $env:STAGE_CURRICULUM_OFFSET = "$(($it - $StageStart) * 24)"
    "[$((Get-Date).ToString('s'))] $Stage segment: iterations $it -> $($it + $n) from $from (curriculum offset $env:STAGE_CURRICULUM_OFFSET steps)"
    # raise the training process above the evaluation workers once it is up (priority is not inherited)
    $pin = Start-Job -ArgumentList $tasks[$Stage] -ScriptBlock {
        param($task)
        for ($i = 0; $i -lt 120; $i++) {
            $p = Get-CimInstance Win32_Process | Where-Object { $_.Name -like "python*" -and $_.CommandLine -like "*$task *" }
            if ($p) { Start-Sleep 5; foreach ($x in $p) { (Get-Process -Id $x.ProcessId).PriorityClass = "AboveNormal" }; return }
            Start-Sleep 2
        }
    }
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "train_v3_realistic.ps1") -Stage $Stage -Iterations $n -From $from
    Remove-Job $pin -Force -ErrorAction SilentlyContinue
    $seglog = Join-Path $logDir "train_$Stage.log"
    if (Test-Path $seglog) { Move-Item $seglog (Join-Path $logDir "train_${Stage}_$it.log") -Force }
    $after = Get-Last $Stage
    if (-not $after -or (Get-Iter $after) -le $it) { throw "segment from $it produced no new checkpoint" }
    $lastDur = (Get-Date) - $segStart
}
Remove-Item Env:STAGE_CURRICULUM_OFFSET -ErrorAction SilentlyContinue
"[$((Get-Date).ToString('s'))] stage $Stage done at $(Get-Iter (Get-Last $Stage)) (target $Until)"
