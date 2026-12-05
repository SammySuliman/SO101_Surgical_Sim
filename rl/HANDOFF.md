# Handoff: RL work (continue on another computer or Claude account)

For Claude Code (or a person) picking this up. Reader prefers ADHD mode: next action first, small steps, pass/fail checks, exact commands with no placeholders, one terminal tab per job.

**Read next:** `rl/SESSION_NOTES_2026-12-04.md` has the full context of the last session: setup, stage-B debugging, and the blade-direction analysis with every number and decision.

## Status (2026-12-05)

- **Stage A: done.** Traces the loop 2 mm above the skin, but too fast (16.8 laps per 10 s, ~158 mm/s) and jerky. Video and checkpoint committed.
- **Stage B: done and working.** Traces 1 mm below the skin (band 0.5–1.5 mm) at ~9.2 mm/s (target 7.5, penalty above 11). Smooth, ~0.04 mm from the path, 0 % failures. Video: `report_figures/videos/so101_incision_stage_b_play.mp4`. Checkpoint: `rl/checkpoints/stage_b_model_2999.pt`.
- **Next requirement: PINNED, no decision yet.** The blade must lead the cut: it only moves along its cutting direction, across the gripper fingers, with the gripper rotating as it traces, in two strokes with a blade flip. The analysis shows this is not reachable on ~half the loop with the current tool and hand position. See section 4 of the session notes and `report_figures/blade_reach_diagram.png`.

## Next actions (when un-pinned)

1. **Decide with the team:** shorten the tool, move or rotate the hand (the OC pair must agree; it's their scene too), or use a soft constraint in RL.
2. **Search for a setup:** tool lengths 10–15 cm × hand positions/rotations, using `rl/analysis/blade_reach/reach.py` (runs on any computer with numpy and scipy, no GPU). Find a setup where both strokes are fully reachable with the blade facing the cut.
3. **Prepare the path:** smooth the incision outline (the hand-drawn version is jittery), choose the blade side and the two-stroke split points P and Q, and compute new warm-start joints.
4. **Build the next RL stage:** blade-direction reward, a penalty for sideways slip, two strokes.
5. **Still open from stage B:** agree the depth band with the OC pair (RL plan 0.5–1.5 mm vs the repo's MPCC cap 0.0944 mm; `DEPTH_BAND` in `stage_b_env_cfg.py`).

## Where things are

- Repo: https://github.com/SammySuliman/SO101_Surgical_Sim, branch **`rl-report-figures`**, PR #1 (open). Keep all RL work on this branch. Don't push to `main`, and don't change existing repo code outside `rl/`, `report/` and `report_figures/`.
- Report draft with all results: `report/skeleton.md` (Preliminary Report 2).
- Isaac Lab task package: `rl/so101_incision/`
  - `IsaacContrib-Incision-StageA-SO101` (`stage_a_env_cfg.py`)
  - `IsaacContrib-Incision-StageB-SO101` (`stage_b_env_cfg.py`)
  - shared terms in `mdp.py`
- Design notes: `rl/README.md`. Path data: `rl/stage_a_path.npz`.
- Checkpoints: `rl/checkpoints/`. Generated files (`exported/`, `videos/`, `__pycache__`) are git-ignored.
- Blade-direction analysis: `rl/analysis/blade_reach/` (forward kinematics, reachability solver, diagram).

## Lab PC setup (Linux, already done)

- Isaac Lab 3.1 at `~/IsaacLab`. The main disk is full, so every new terminal first needs:
  ```
  source ~/caleb_isaac_env.sh
  ```
  (It points uv, the Python environment and caches at `/media/weisslab1/dr1/caleb/`, and sets `STAGE_A_PATH` and `OMNI_KIT_ACCEPT_EULA`. Contents are in the session notes.)
- After changing `rl/so101_incision/`, copy it into Isaac Lab:
  ```
  cp -r ~/SO101_Surgical_Sim/rl/so101_incision ~/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/
  ```

## Setup on a new computer

1. Clone the repo and switch to the branch:
   ```
   git clone https://github.com/SammySuliman/SO101_Surgical_Sim
   cd SO101_Surgical_Sim
   git checkout rl-report-figures
   ```
   On Windows the clone fails on a file in `References/` with a colon in its name. Fix: `git config core.protectNTFS false` and a sparse checkout that excludes `References/`.
2. Install Isaac Lab 3.0 or 3.1 with uv. The task supports both.
3. Copy `rl/so101_incision/` to `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/`.
4. Set `STAGE_A_PATH` to the full path of `rl/stage_a_path.npz`, and set `OMNI_KIT_ACCEPT_EULA=YES`.

## Commands (from the IsaacLab folder, after `source ~/caleb_isaac_env.sh` on the lab PC)

**Train stage B** (no `--headless` flag needed; about 20–40 min on the RTX 5090):
```
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task IsaacContrib-Incision-StageB-SO101 --num_envs 2048 --max_iterations 3000 physics=isaacsim_physx 2>&1 | tee /tmp/stage_b.log
```

**Read the final scores:**
```
tail -40 /tmp/stage_b.log | grep -E "Learning iteration|Mean reward|Mean episode length|Episode_"
```

**Play stage B and record a video with a lap count** (uses the committed checkpoint):
```
STAGE_A_LAPS=1 STAGE_A_CAM=close uv run --extra isaacsim --extra video isaaclab play --rl_library rsl_rl --task IsaacContrib-Incision-StageB-SO101 --num_envs 1 --video --video_length 1500 --checkpoint ~/SO101_Surgical_Sim/rl/checkpoints/stage_b_model_2999.pt physics=isaacsim_physx
```
The clip is written next to the checkpoint, in `rl/checkpoints/videos/`. It's git-ignored; copy it to `report_figures/videos/` to keep it. Open it with `firefox <path>`, since no video player is installed.

**Training environment variables:**
- `STAGE_VIEW=1`: a live training viewer that follows env 0 (slow; short runs only).
- `STAGE_A_DEBUG=1`: prints frame checks during the first steps.

**TensorBoard** (in its own tab):
```
uv run --no-project --with tensorboard tensorboard --logdir ~/IsaacLab/logs/rsl_rl/so101_incision_stage_b
```
Then open http://localhost:6006.

**Reward figure** (from the repo folder; edit `LOGS` in the script to point at `~/IsaacLab/logs/rsl_rl`):
```
uv run --no-project --with tensorboard --with matplotlib python report/make_reward_figure.py so101_incision_stage_b
```

## Gotchas

- Isaac Lab logs `Episode_Reward/<term>` as the per-second average of the weighted term over an episode. Terms with weight 0 (e.g. `laps`) always show 0; use `STAGE_A_LAPS=1` in playback instead.
- The progress reward is capped at 1 (= target speed), so the training log can't show speeds above the target. Measure speed in playback.
- Joint speed is capped by clip (±1) × action scale × kp/kd (= 5 /s). Stage A's scale 0.005 limited the tip to ~4 mm/s once actions were clipped; stage B uses 0.025.
- The system `python` lacks scipy; run helper scripts with `uv run --no-project --with ...`.
- Commit messages: end with a `Co-Authored-By:` line for the AI used.
