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
- **First run (3,000 iterations, penalty starting at 1× the target, no smoothing):** no failures, tip ~0.07 mm from the path, inside the depth band, but steady at ~0.47× the target speed (0.6 laps per 15 s, ~3.6 mm/s). Noisy per-step speed made the penalty fire at the target, so the slack and smoothing were added.
- **Depth:** −0.5 × (mm outside the band)². Deeper than the band + 1 mm ends the episode (−20).
- **Actions:** clipped to [−1, 1] (`clip_actions` in the agent config); action-rate penalty −0.05 (stage A: −0.01).
- **Episode:** 15 s, so one 91.6 mm lap fits at the target speed (~12 s).

Train (from the IsaacLab folder, after copying `so101_incision/` again):

```
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task IsaacContrib-Incision-StageB-SO101 --num_envs 2048 physics=isaacsim_physx
```

Open question: the depth band. The RL plan says 0.5–1.5 mm; the repo's MPCC cap is 0.0944 mm (one epidermis layer). Change `DEPTH_BAND` once it is agreed with the OC pair.
