# Handoff: RL stage A (continue on another computer)

For Claude Code (or a person) picking this up. Reader prefers ADHD mode: next action first, small steps, pass/fail checks, run commands yourself.

## Status 2026-12-04 (Linux lab PC)

- Task 1 done: playback video works. Clip: `report_figures/videos/so101_incision_stage_a_play.mp4` (`STAGE_A_CAM=close`, 500 frames). The `close` camera is a medium shot centred on the robot base (the first close-up, aimed at the hand position, cut the arm off).
- Task 2 done: 16.83 and 16.63 laps per 10 s episode (~158 mm/s). `report/skeleton.md` updated.
- Lab PC: Isaac Lab 3.1 at `~/IsaacLab` (renamed `isaaclab_physx` to `isaaclab_isaacsim`; the task imports both). Main disk is full, so before `uv run` set
  `export UV_CACHE_DIR=/media/weisslab1/dr1/caleb/uv-cache UV_PROJECT_ENVIRONMENT=/media/weisslab1/dr1/caleb/isaaclab-venv XDG_CACHE_HOME=/media/weisslab1/dr1/caleb/cache`
- Task 3 in progress: stage B (`IsaacContrib-Incision-StageB-SO101`, see `rl/README.md`). First 3,000-iteration run: safe and in band but ~0.47x the target speed; reward changed (speed smoothing, penalty above 1.5x); retrain. Depth band is still the RL plan's 0.5-1.5 mm (`DEPTH_BAND` in `stage_b_env_cfg.py`); agree it with the OC pair.

## Where things are

- Repo: https://github.com/SammySuliman/SO101_Surgical_Sim, branch **`rl-report-figures`**, PR #1 (open). Keep all RL work on this branch. Don't push to `main`, and don't change existing repo code.
- Report due: Preliminary Report 2. Skeleton with all results so far: `report/skeleton.md`.
- Stage-A task code: `rl/so101_incision/` (Isaac Lab package). Path data: `rl/stage_a_path.npz`. Design notes: `rl/README.md`.
- Trained policy (overnight run, iteration 14,999): `rl/checkpoints/stage_a_model_14999.pt`.

## Done

1. Figures: `report_figures/incision_path.png`, `rl_loop.png`, `so101_keyboard_typing_reward.png`, `reach_franka_reward.png`, `so101_incision_stage_a_reward.png`, video `videos/reach_franka_play.mp4`.
2. Stage-A overnight run: 2,048 envs, 15,000 iterations, 2 h 41 min on an RTX 3080 12 GB.
   - Reward −0.2 → 135, still rising (not converged).
   - 0 % off-path / below-skin terminations after ~100 iterations; mean path distance ≈ 0.4 mm.
   - Progress reward implies ≥ 14 laps per 10 s episode (≥ 130 mm/s). **Not checked in playback yet.**
   - Actions became large and jerky (action-rate penalty −0.007 → −1.56). Progress reward is unbounded → policy learns to go as fast as possible.

## Open task 1: stage-A playback video is blank

**Fix applied (untested, 2026-12-04):** `play_mode` now uses 1 env, adds a ground plane (play only, training unchanged), and records from a headless Kit visualizer with `origin_type="env"`, so the camera is placed relative to env 0 instead of the world origin. Default camera is far (`eye=(1.5, -1.5, 1.2)`). After the far view shows the robot, set `$env:STAGE_A_CAM = 'close'` and record again for the close-up of the hand.
Likely cause of the blank video: the camera used world coordinates, but env 0 is not at the world origin with 4 envs, so it looked at empty space.

The play run finished (exit 0) and wrote `logs/rsl_rl/so101_incision_stage_a/<run>/videos/play/clip_model_14999_0000.mp4`, but **all 500 frames are one flat light-blue colour (RGB 175, 209, 225)**. The camera sees nothing.

Facts:
- `stage_a_env_cfg.py` sets `self.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.25, -0.45, 0.30), lookat=(0.0, -0.20, 0.05))`. These are **world** coordinates.
- The scene has only the robot and a dome light: no ground plane, no table, no hand mesh.
- Play mode uses 4 envs, `env_spacing=1.0`, so env 0 is probably not at the world origin.
- The flat colour is not the visualizer's default background (0.30, 0.55, 0.82).
- `Isaac-Reach-Franka` recorded fine with the same command (it has a ground plane and a far camera).

Suggested steps (each one: record, then check a frame):
1. Add a ground plane to `StageASceneCfg` (like the reach task) and a far camera, e.g. `eye=(1.5, -1.5, 1.2), lookat=(0, 0, 0)`. Record with `--num_envs 1`.
   Pass: a frame shows the robot.
2. Then move the camera close to the hand: HandFrame is at (0, −0.21, 0.03) in the robot base frame.
3. Copy the good clip to `report_figures/videos/so101_incision_stage_a_play.mp4`.

Frame check (prints per-frame std; std ≈ 0 for every frame = blank):
```
uv run --no-project --with imageio --with av python -c "import imageio.v3 as iio,sys,numpy as np; f=iio.imread(sys.argv[1],plugin='pyav').astype(np.float32); s=f.reshape(len(f),-1).std(1); print(s.min(), s.max()); iio.imwrite('frame.png', f[len(f)//2].astype(np.uint8))" PATH_TO_CLIP.mp4
```

## Open task 2: confirm the lap count

**Helper applied (untested):** set `$env:STAGE_A_LAPS = '1'` before the play command. At each episode end it prints `[STAGE_A_LAPS] laps N = X mm (~Y mm/s ...)`. Use a `--video_length` of at least 1000 steps so a full 10 s episode (500 control steps) ends during playback.

Laps are logged with weight 0, so they show as 0 in the training log. During playback, print `env.unwrapped._stage_a.laps` at the end of an episode (or give `laps` a tiny weight like 1e-6 and read the log).
Pass: the number matches the ≥ 14 laps estimate, or update `report/skeleton.md` with the real number.

## Open task 3 (next design step, stage B)

- Cap speed: reward progress only up to a target tip speed (e.g. 5–10 mm/s; one lap = 91.6 mm).
- Clip actions (e.g. to [−1, 1]) and raise the action-rate penalty.
- Agree the depth band with the OC pair: repo cap 0.0944 mm vs RL plan 0.5–1.5 mm.

## Setup on a new computer

1. Clone and switch branch:
   ```
   git clone https://github.com/SammySuliman/SO101_Surgical_Sim
   cd SO101_Surgical_Sim
   git checkout rl-report-figures
   ```
   On Windows the clone fails on a file in `References/` with a colon in its name. Fix: `git config core.protectNTFS false` and a sparse checkout that excludes `References/`.
2. Isaac Lab 3.0 (branch `release/3.0.0`), installed with uv. We used `C:\dev\IsaacLab`.
3. Copy `rl/so101_incision/` to `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/`.
4. Set `STAGE_A_PATH` to the full path of `rl/stage_a_path.npz` (the default in `mdp.py` is a path on the old computer).
5. Accept the Isaac Sim EULA for the shell: PowerShell `$env:OMNI_KIT_ACCEPT_EULA = 'YES'`.

## Commands (run from the IsaacLab folder)

Train (no `--headless` flag; runs are already headless):
```
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task IsaacContrib-Incision-StageA-SO101 --num_envs 2048 physics=isaacsim_physx
```

Play and record video with the committed checkpoint:
```
uv run --extra isaacsim --extra video isaaclab play --rl_library rsl_rl --task IsaacContrib-Incision-StageA-SO101 --num_envs 1 --video --video_length 500 --checkpoint FULL_PATH\rl\checkpoints\stage_a_model_14999.pt physics=isaacsim_physx
```

Reward figure from the latest run (from the repo folder; reads `C:\dev\IsaacLab\logs\rsl_rl\<experiment>`, edit `LOGS` in the script if IsaacLab is elsewhere):
```
uv run --no-project --with tensorboard --with matplotlib python report/make_reward_figure.py so101_incision_stage_a
```

## Gotchas

- PhysX on a 12 GB GPU: 2,048 stage-A envs run at ~0.6 s/iteration. The keyboard task ran out of memory at 4,096 envs.
- The system `python` lacks scipy; run helper scripts with `uv run --no-project --with ...`.
- Commit messages: end with a `Co-Authored-By:` line for the AI used. If the repo gets an `AI_LOG.md`, log the session there.
