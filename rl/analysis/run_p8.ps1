<#
P8 + P9 for one final PPO model: the Isaac Lab check-evaluation (training simulator, deterministic replay from the
planned start, as in the preliminary report's Table II) on the training contour and on the held-out mix_c, each
with and without the depth safety filter; the first run also exports the policy (TorchScript + ONNX) and the
checkpoint is copied next to it:

    .\rl\analysis\run_p8.ps1 -Stage Band                 # newest *_Band run folder, its last model
    .\rl\analysis\run_p8.ps1 -Stage Deep -Checkpoint <model_N.pt>

Writes results/p8_isaaclab/<stage>_<contour>[_filter].csv (+ _episodes.csv), rl/checkpoints/v3_realistic/<stage>/
{policy.pt, policy.onnx, model_N.pt}, and then results/ppo_training/p8_<stage>.csv (rl/analysis/p8_summary.py).
#>
param(
    [Parameter(Mandatory = $true)][ValidateSet("A", "B", "Band", "Deep")][string]$Stage,
    [string]$Checkpoint = "",
    [int]$NumEnvs = 16,
    [int]$Steps = 3000,
    [string]$IsaacLab = "C:\so101\IsaacLab"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$logRoot = Join-Path $IsaacLab "logs\rsl_rl\so101_incision_v3_realistic"
if (-not $Checkpoint) {
    $dir = Get-ChildItem $logRoot -Directory | Where-Object Name -like "*_$Stage" | Sort-Object Name | Select-Object -Last 1
    $Checkpoint = (Get-ChildItem $dir.FullName -Filter "model_*.pt" |
        Sort-Object { [int]($_.BaseName -replace "model_", "") } | Select-Object -Last 1).FullName
}
$Checkpoint = (Resolve-Path $Checkpoint).Path
$py = Join-Path $IsaacLab ".venv\Scripts\python.exe"
$out = Join-Path $repo "results\p8_isaaclab"
$ckDir = Join-Path $repo "rl\checkpoints\v3_realistic\$($Stage.ToLower())"
New-Item -ItemType Directory -Force $out, $ckDir | Out-Null
Copy-Item $Checkpoint $ckDir -Force
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:STAGE_A2_ROBOT = "realistic"
$env:STAGE_A2_ACTION = "target"
Remove-Item Env:STAGE_CURRICULUM_OFFSET -ErrorAction SilentlyContinue
$runs = @(
    @{ name = "training"; path = "rl\stage_a_path.npz"; safety = $false; export = $true },
    @{ name = "training_filter"; path = "rl\stage_a_path.npz"; safety = $true; export = $false },
    @{ name = "unseen"; path = "rl\paths\test\mix_c.npz"; safety = $false; export = $false },
    @{ name = "unseen_filter"; path = "rl\paths\test\mix_c.npz"; safety = $true; export = $false }
)
Push-Location $repo
$ErrorActionPreference = "Continue"
try {
    foreach ($r in $runs) {
        $csv = Join-Path $out "$($Stage.ToLower())_$($r.name).csv"
        $a = @("rl\analysis\eval_isaaclab.py", "--task", $Stage, "--checkpoint", $Checkpoint, "--num_envs", "$NumEnvs",
               "--steps", "$Steps", "--start-noise", "0", "--path", $r.path, "--csv", $csv)
        if ($r.safety) { $a += "--safety" }
        if ($r.export) { $a += @("--export", $ckDir) }
        $a += "physics=isaacsim_physx"
        "[p8] $Stage $($r.name): $csv"
        & $py @a *> (Join-Path $out "$($Stage.ToLower())_$($r.name).log")
        if ($LASTEXITCODE -ne 0) { "[p8] $($r.name) failed with exit $LASTEXITCODE (see the .log)" }
    }
} finally { Pop-Location; $ErrorActionPreference = "Stop" }
& C:\so101\tools-venv\Scripts\python.exe (Join-Path $PSScriptRoot "p8_summary.py") --stage $Stage --checkpoint $Checkpoint
