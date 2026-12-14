<#
PPO v3 retraining on the realistic SO-101 (prompt P2-P6). One stage per call, so the gates can be checked between
stages:

    .\rl\train_v3_realistic.ps1 -Stage A                       # 8000 it, 16 shapes, from scratch
    .\rl\train_v3_realistic.ps1 -Stage B                       # 8000 it, 16 shapes, from A's last model
    .\rl\train_v3_realistic.ps1 -Stage Band                    # 5000 it, 41 shapes, from B's last model
    .\rl\train_v3_realistic.ps1 -Stage Deep                    # 5000 it, 41 shapes, from Band's last model
    .\rl\train_v3_realistic.ps1 -Stage BandTissue              # stage C: 3000 it, 41 shapes, tissue force, from
                                                               #   rl\checkpoints\v3_realistic\band\model_13198.pt
    .\rl\train_v3_realistic.ps1 -Stage DeepTissue              # stage C: 3000 it, from ...\deep\model_18197.pt

Run hygiene (P2): Isaac Lab 3.0's `isaaclab train` has no --resume / --load_run; a stage continues from the
explicit checkpoint file given with --checkpoint (actor, critic, observation normalizers, iteration counter
and optimizer state are restored). Every stage writes its own run folder
<IsaacLab>/logs/rsl_rl/so101_incision_v3_realistic/<timestamp>_<Stage> (the old idealized runs used
so101_incision_stage_a_two_stroke), and the checkpoint each stage started from is recorded in
results/ppo_training/chain.csv. -Iterations overrides the stage's iteration count (P7: add iterations first);
-From starts from another checkpoint file.
#>
param(
    [Parameter(Mandatory = $true)][ValidateSet("A", "B", "Band", "Deep", "BandTissue", "DeepTissue")][string]$Stage,
    [int]$Iterations = 0,
    [string]$From = "",
    [int]$Seed = 42,
    [int]$NumEnvs = 2048,
    [string]$IsaacLab = "C:\so101\IsaacLab"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$experiment = "so101_incision_v3_realistic"
$logRoot = Join-Path $IsaacLab "logs\rsl_rl\$experiment"

$tasks = @{ A = "IsaacContrib-Incision-StageA-TwoStroke-SO101"; B = "IsaacContrib-Incision-StageB-SO101";
            Band = "IsaacContrib-Incision-StageB-Band-SO101"; Deep = "IsaacContrib-Incision-StageB-Deep-SO101";
            BandTissue = "IsaacContrib-Incision-StageB-Band-Tissue-SO101";
            DeepTissue = "IsaacContrib-Incision-StageB-Deep-Tissue-SO101" }
$defaultIterations = @{ A = 8000; B = 8000; Band = 5000; Deep = 5000; BandTissue = 3000; DeepTissue = 3000 }
# stage C starts from the committed v3 models (the tissue fades in over the first ~1250 iterations)
$committed = @{ BandTissue = "rl\checkpoints\v3_realistic\band\model_13198.pt";
                DeepTissue = "rl\checkpoints\v3_realistic\deep\model_18197.pt" }
$previous = @{ B = "A"; Band = "B"; Deep = "Band" }

# P3/P4: 16 shapes (the training contour + 15 hand-made variants); P5/P6: all 41 (+ the 25 random r*.npz).
# mix_c stays held out in rl/paths/test/.
$sixteen = "mix_a", "mix_b", "mix_d", "mix_e", "mix_f", "mix_g", "mix_h", "rot_m10", "scale110", "scale70",
           "scale90", "scaled", "shifted", "sx_p3", "sy_m4"
if ($Stage -in "A", "B") {
    $paths = @((Join-Path $repo "rl\stage_a_path.npz")) + ($sixteen | ForEach-Object { Join-Path $repo "rl\paths\$_.npz" })
} else {
    $paths = @((Join-Path $repo "rl\stage_a_path.npz")) + (Get-ChildItem (Join-Path $repo "rl\paths\*.npz") | Sort-Object Name | ForEach-Object FullName)
}
foreach ($p in $paths) { if (-not (Test-Path $p)) { throw "missing path file $p" } }

function Get-LastCheckpoint([string]$run) {
    $dir = Get-ChildItem $logRoot -Directory | Where-Object Name -like "*_$run" | Sort-Object Name | Select-Object -Last 1
    if (-not $dir) { throw "no run folder *_$run under $logRoot" }
    $ckpt = Get-ChildItem $dir.FullName -Filter "model_*.pt" |
        Sort-Object { [int]($_.BaseName -replace "model_", "") } | Select-Object -Last 1
    if (-not $ckpt) { throw "no model_*.pt in $($dir.FullName)" }
    return $ckpt.FullName
}

$args_ = @("train", "--rl_library", "rsl_rl", "--task", $tasks[$Stage], "--num_envs", "$NumEnvs",
           "--max_iterations", "$(if ($Iterations -gt 0) { $Iterations } else { $defaultIterations[$Stage] })",
           "--experiment_name", $experiment, "--run_name", $Stage, "--seed", "$Seed")
$start = ""
if ($From) { $start = (Resolve-Path $From).Path }
elseif ($committed.ContainsKey($Stage)) { $start = (Resolve-Path (Join-Path $repo $committed[$Stage])).Path }
elseif ($previous.ContainsKey($Stage)) { $start = Get-LastCheckpoint $previous[$Stage] }
if ($start) { $args_ += @("--checkpoint", $start) }
$args_ += "physics=isaacsim_physx"

$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:STAGE_A2_PATH = $paths -join ","
$env:STAGE_A2_ROBOT = "realistic"
$env:STAGE_A2_ACTION = "target"
foreach ($v in "STAGE_A2_ACTION_SCALE", "STAGE_A2_DEBUG", "STAGE_A2_CSV", "STAGE_A2_EVAL", "STAGE_A2_SAFETY",
               "STAGE_A2_START_NOISE", "STAGE_A2_TISSUE_PARAMS", "STAGE_A2_TISSUE_FACTOR") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }

$out = Join-Path $repo "results\ppo_training"
New-Item -ItemType Directory -Force $out | Out-Null
# the console log (~40 lines per iteration) stays outside the repo; TensorBoard events and chain.csv go in it
New-Item -ItemType Directory -Force (Join-Path $IsaacLab "..\train_logs") | Out-Null
$log = Join-Path $IsaacLab "..\train_logs\train_$Stage.log"
$t0 = Get-Date
"[$($t0.ToString('s'))] stage $Stage : isaaclab $($args_ -join ' ')" | Tee-Object -FilePath $log
"[paths] $($paths.Count) files" | Tee-Object -FilePath $log -Append
Push-Location $IsaacLab
$ErrorActionPreference = "Continue"  # PowerShell 5.1 turns native stderr lines into errors
try {
    & .\.venv\Scripts\isaaclab.exe @args_ *>> $log
    $code = $LASTEXITCODE
} finally { Pop-Location; $ErrorActionPreference = "Stop" }
$t1 = Get-Date
$final = Get-LastCheckpoint $Stage
$row = "{0},{1},{2},{3},{4},{5:F0},{6}" -f $Stage, $tasks[$Stage], $args_[8], $start, $final, ($t1 - $t0).TotalSeconds, $code
$csv = Join-Path $out "chain.csv"
if (-not (Test-Path $csv)) { "stage,task,iterations,started_from,final_checkpoint,wall_s,exit_code" | Set-Content $csv }
$row | Add-Content $csv
"[$($t1.ToString('s'))] stage $Stage done: exit $code, $([int]($t1 - $t0).TotalMinutes) min, final $final" | Tee-Object -FilePath $log -Append
