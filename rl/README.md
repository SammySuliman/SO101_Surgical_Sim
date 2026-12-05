# RL stages A and B (Isaac Lab)

Stage A of the RL curriculum: the SO-101 scalpel tip traces the incision contour **2 mm above the skin**, with no contact. Training uses PPO (RSL-RL) with Isaac Lab 3.0 and PhysX.

## Files

- `make_stage_a_path.py` writes `stage_a_path.npz`, which holds the 500-point contour in the world (robot base) frame, the surface normals, the target path lifted 2 mm along the normal, and the warm-start joint angles.
- `so101_incision/` is the Isaac Lab task package. It registers the task `IsaacContrib-Incision-StageA-SO101`.

## Run

1. Copy `so101_incision/` to `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/`.
2. If this repo isn't at the default path in `so101_incision/mdp.py`, set the environment variable `STAGE_A_PATH` to the full path of `rl/stage_a_path.npz`.
3. From the IsaacLab folder, train (the EULA variable has to be set first; in PowerShell, `$env:OMNI_KIT_ACCEPT_EULA = 'YES'`):

   ```
   uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task IsaacContrib-Incision-StageA-SO101 --num_envs 2048 physics=isaacsim_physx
   ```

To check the frames, set `STAGE_A_DEBUG=1`. The first steps then print the tip's distance to the path and its height above the skin.

## Design (minimal version)

- **Action:** small changes to the 5 arm joint positions (scale 0.005 rad), with the gripper locked. The robot is `SO101_HIGH_PD_CFG`, which has no gravity and stiff PD control.
- **Observation:** joint positions and velocities, the last action, vectors from the tip to 5 path points ahead (0.9 to 7 mm), the tip's error from the current target, the surface normal, the height above the skin, and the progress phase.
- **Reward:**
  - progress along the path (counted in path indices, scaled down when the tip is far from the path)
  - tracking, exp(−distance / 2 mm)
  - a squared penalty when the tip is less than 1 mm above the skin
  - small penalties on action rate and joint velocity
  - −20 when an episode fails
- **Termination:** the tip is more than 15 mm off the path, the tip is more than 1 mm below the skin, or the 10 s episode ends.
- **Reset:** joint angles from `contour_drag_clearance_seed.csv` at a random point on the contour. These angles put the tip **on** the skin: in Isaac Lab the measured height was −0.03 mm on average and the distance to the 2 mm path was 2.03 mm. So the frames match the repo, and the policy has to lift to 2 mm first.
- **Not yet included:** the hand mesh in the scene, and stages C–E.

## Stage B

Task `IsaacContrib-Incision-StageB-SO101` (`so101_incision/stage_b_env_cfg.py`) reuses stage A and changes:

- **Target path:** the middle of `DEPTH_BAND` below the skin (default 0.5–1.5 mm, so 1 mm deep), instead of 2 mm above it. Depth is still geometric: the distance to the skin along its normal, with no hand collision.
- **Speed cap:** progress is measured continuously along the path, smoothed over ~0.1 s, and rewarded as a fraction of `TARGET_SPEED` (7.5 mm/s), capped at 1. Going faster than 1.5× the target costs −0.5 × (speed / target − 1.5)². The policy also observes its smoothed speed / target.
- **Actions:** clipped to [−1, 1] (`clip_actions` in the agent config), action scale **0.025 rad** (stage A: 0.005), action-rate penalty −0.05 (stage A: −0.01). The joint speed limit is clip × scale × kp/kd (400/80 = 5 /s). At 0.005 that's 0.025 rad/s, about 4 mm/s at the tip, which is why the first two runs plateaued at ~0.47× the target speed.
- **Results (3 runs of 3,000 iterations, 2,048 envs):**
  - Run 1 (scale 0.005, penalty from 1× target): 0.47× target, 0.6 laps per 15 s (~3.6 mm/s).
  - Run 2 (speed smoothing, penalty above 1.5×): 0.49× target. The penalty wasn't the cause; kept anyway.
  - Run 3 (scale 0.025): progress 0.98, tracking 0.98 (~0.04 mm), inside the depth band, action rate −0.002, 0 % failures. Playback: 1.53 laps per 15 s, about 9.2 mm/s (allowed: the penalty starts at 11 mm/s). Video `report_figures/videos/so101_incision_stage_b_play.mp4`, checkpoint `checkpoints/stage_b_model_2999.pt`.
- **Depth:** −0.5 × (mm outside the band)². Deeper than the band + 1 mm ends the episode (−20).
- **Episode:** 15 s, so one 91.6 mm lap fits at the target speed (~12 s).

Train (from the IsaacLab folder, after copying `so101_incision/` again):

```
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task IsaacContrib-Incision-StageB-SO101 --num_envs 2048 --max_iterations 3000 physics=isaacsim_physx
```

Open question: the depth band. The RL plan says 0.5–1.5 mm; the repo's MPCC cap is 0.0944 mm (one epidermis layer). Change `DEPTH_BAND` once it is agreed with the OC pair.

## Next: the blade leads the cut (pinned)

Planned requirement: the blade's edge faces across the gripper fingers (gripper ±y), and the tool tip may only move in that direction, so the gripper rotates while tracing, in two strokes with a blade flip. With the current tool and hand position this is not reachable on ~half the loop: the SO-101 wrist can't tilt sideways, so facing the blade forces a forward/back tilt that the wrist-flex limit blocks. Analysis: `analysis/blade_reach/` and `../report_figures/blade_reach_diagram.png`. Full context: `SESSION_NOTES_2026-12-04.md`, section 4.
