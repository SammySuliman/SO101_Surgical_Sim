# RL stage A (Isaac Lab)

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
- **Not yet included:** depth control, the hand mesh in the scene, and stages B–E.
