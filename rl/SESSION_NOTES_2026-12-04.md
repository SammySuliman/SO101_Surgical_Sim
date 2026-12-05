# Session notes, 2026-12-04/05 (Linux lab PC + Claude Code cloud session)

The context of one long working session, so it can be continued from another computer or Claude account. Start with `rl/HANDOFF.md` for the current status and next steps; this file is the background and the reasoning.

## 1. Setup and workflow

- **Lab PC:** Ubuntu 24.04, RTX 5090 (32 GB), user `weisslab1`. Isaac Lab **3.1.0** (branch `main`) at `~/IsaacLab`, installed with the uv method. The old Windows PC had Isaac Lab 3.0.
- **3.0 → 3.1 change:** `isaaclab_physx` was renamed `isaaclab_isaacsim`. `stage_a_env_cfg.py` tries both imports.
- **Disk:** the main disk (`/`) is full (1–2 GB free). Isaac Sim, the uv cache and the Python environment live on the second drive, `/media/weisslab1/dr1/caleb/`. Every new terminal needs `source ~/caleb_isaac_env.sh` (this file is on the lab PC, not in the repo). It contains:
  ```
  export UV_CACHE_DIR=/media/weisslab1/dr1/caleb/uv-cache UV_PROJECT_ENVIRONMENT=/media/weisslab1/dr1/caleb/isaaclab-venv XDG_CACHE_HOME=/media/weisslab1/dr1/caleb/cache
  export STAGE_A_PATH=~/SO101_Surgical_Sim/rl/stage_a_path.npz OMNI_KIT_ACCEPT_EULA=YES
  ```
- **After any change to `rl/so101_incision/`,** copy it into Isaac Lab again before running:
  `cp -r ~/SO101_Surgical_Sim/rl/so101_incision ~/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/`
- **Claude Code cloud session:** it could read the public repo but not push (linking GitHub to Claude failed; possibly blocked by the NYU organization). Changes went to the lab PC as patch files, applied with `git am`, and were pushed from the lab PC. Isaac Sim can't run in the cloud session (no GPU), so all training and playback ran on the lab PC.
- **Terminal tip:** use one tab per job (training, git, TensorBoard). Commands typed into a tab where a program is running (e.g. TensorBoard) do nothing. Ctrl+D at an empty prompt closes the tab.

## 2. Stage A follow-ups (done)

- **Blank playback video, fixed.** The video camera used world coordinates, while env 0 was not at the world origin (4 play envs, 1 m spacing), so it looked at empty space. `play_mode` now uses 1 env, adds a ground plane (play only), and records from a headless Kit visualizer with `origin_type="env"`. `STAGE_A_CAM=close` gives a medium shot centred on the robot base.
- **Lap count:** `STAGE_A_LAPS=1` prints laps per finished episode. Stage-A final policy: 16.83 and 16.63 laps per 10 s (~158 mm/s).
- Video: `report_figures/videos/so101_incision_stage_a_play.mp4`.
- **Training viewer:** `STAGE_VIEW=1` opens a Kit window during training that follows env 0 (slower; don't use for long runs). For long runs use TensorBoard: `uv run --no-project --with tensorboard tensorboard --logdir ~/IsaacLab/logs/rsl_rl/<experiment>`.

## 3. Stage B (done, working)

Task `IsaacContrib-Incision-StageB-SO101`. Design: `rl/README.md`, section Stage B. Three 3,000-iteration runs with 2,048 envs:

| Run | Change | Progress (fraction of 7.5 mm/s) | Playback speed |
|---|---|---|---|
| 1 | first version (action scale 0.005, overspeed penalty from 1x target) | 0.47 | 0.58–0.64 laps / 15 s, ~3.6 mm/s |
| 2 | speed smoothed over ~0.1 s, penalty only above 1.5x | 0.49 | (not measured) |
| 3 | **action scale 0.025** | **0.98** | **1.53 laps / 15 s, ~9.2 mm/s** |

- **Why runs 1–2 were slow:** a physical speed cap, not the reward. Clipped action (±1) × scale 0.005 rad × PD gains (kp/kd = 400/80 = 5 /s) caps each joint at 0.025 rad/s, about 4 mm/s at the tip. The reward fix in run 2 was based on a wrong guess (noisy speed readings triggering the penalty); the overspeed penalty was already ~0 and progress didn't change. Kept anyway (harmless).
- **Run 3 final metrics:** progress 0.98, tracking 0.98 (~0.04 mm from the 1 mm-deep target path), depth band penalty ~0 (inside 0.5–1.5 mm), action rate −0.002 (stage A ended at −1.56), 0 % failures (every episode runs the full 15 s).
- **Playback 9.2 mm/s vs target 7.5:** allowed by design (penalty starts at 1.5x = 11 mm/s; progress reward is capped at 1, so the training log can't show speeds above the target). The team said this speed is fine for now. To get closer to 7.5, lower the `slack` in `StageBRewardsCfg.overspeed` (e.g. 1.2) and retrain.
- Video: `report_figures/videos/so101_incision_stage_b_play.mp4`. Checkpoint: `rl/checkpoints/stage_b_model_2999.pt`.
- **Still open:** the depth band. RL plan 0.5–1.5 mm vs the repo's MPCC cap 0.0944 mm; agree with the OC pair (`DEPTH_BAND` in `stage_b_env_cfg.py`).

## 4. Next requirement: the blade must lead the cut (analysis done, design PINNED)

### The requirement (from the team)

- A scalpel only cuts when moved in the direction of its sharp edge, unlike a pen.
- The gripper squeezes the blade, so the blade lies parallel to the jaw faces. Its edge is on **one side only**: pick one of the two directions across the fingers.
- Keep the **existing tool tip** (`TIP_OFFSET = (-0.0022, -0.0007, -0.1498)` m in the gripper link frame, the end of the old scalpel handle).
- The tool tip may only move along the blade direction. So the gripper must rotate while tracing, so that the blade side always leads.
- The wrist can't spin a full turn, so: **cut one half of the loop, reset, flip the blade, and cut the other half.** In practice: two strokes from the same start point P to the far point Q, going opposite ways around (like an elliptical excision). Each stroke then needs only ~180° of wrist rotation.

### Robot facts (from the Isaac Sim 6.2 SO-101 USD)

- **Joint limits (deg):** shoulder_pan ±110, shoulder_lift ±100, elbow_flex ±96.8, wrist_flex ±95, wrist_roll −157.2 to +162.8 (320° total), gripper −10 to +100.
- **Gripper frame:** the fingers point along −z. The moving jaw pivots about the gripper's −y axis and closes along x, so the jaws close at about −9° to −10° (near the lower limit).
- **The blade direction across the fingers** (parallel to the jaw faces) is **±y of the gripper link**.
- **Blade centred between the jaw tips:** about (−0.0078, −0.0002, −0.104) m. The USD's `gripperframe` marker is at (−0.0079, −0.0002, −0.0981), 6 mm above the tips.

### Findings (`rl/analysis/blade_reach/`, figure `report_figures/blade_reach_diagram.png`)

1. **Tip on the path + blade facing the cut = 5 constraints for 5 joints.** The pose is fully determined; nothing is left to keep the blade upright on the skin.
2. **The SO-101 wrist can't tilt sideways.** The fingers only tilt forward/back in the arm's vertical plane, plus spin about their own axis (wrist_roll). So facing the blade along the cut **forces** a forward/back tool tilt that depends on the cut direction.
3. **At the current hand position,** the arm can only do forced tilts between about **−4° (leaning back toward the robot) and +42° (leaning away)**. Leaning back fails because wrist_flex is already near its 95° limit just to reach the hand.
4. **Existing scalpel tip: 54 of 100 sampled points are unreachable** with the blade facing the cut (either side). Flipping the blade (wrist +180°) doesn't help: wherever one side works, so does the other.
5. **Blade at the jaw tips (10.4 cm instead of 15 cm from the wrist): about 84% reachable** (42 of 50 sampled points). A shorter tool helps a lot.
6. **Where reachable,** the blade often leans sideways 20–45° from upright on the skin.
7. **The earlier sims never needed these tilts.** With tool orientation free, the arm kept one comfortable tilt (30–36° leaning out) and slid the tip around like a pen.
8. **The surface is curved 3D,** not flat: the loop varies ~8 mm in height, and surface normals tilt up to 45°.
9. **The drawn outline (a heart shape) is jittery:** the direction changes up to 90° within 0.2 mm in places, and it has two sharp corners. It should be smoothed before blade-direction work. The corners need a lift and re-orient, which fits the two-stroke plan.
10. **A full loop needs 360° of blade rotation,** but wrist_roll has 320°. The two-stroke plan handles this.

### Options discussed (no decision yet; pinned on 2026-12-05)

- **Shorter tool,** e.g. 10–15 cm instead of 15 cm.
- **Move or rotate the hand.** Many unreachable points miss the allowed tilt by only a few degrees (the long run near 0 to −5° in panel 3 of the figure). Moving or rotating the hand changes both the allowed band and the forced tilts. This changes the scene the OC pair uses, so they need to agree.
- **Soft constraint in RL:** reward "blade faces the cut" and penalize sideways slip, instead of requiring it exactly.

**Proposed next step:** search tool lengths (10–15 cm) × hand positions/rotations for a combination where the whole loop (two strokes) is reachable with the blade facing the cut. Then smooth the outline, compute new warm-start joints for the chosen setup, and build the next RL stage: two strokes, blade-direction reward, no sideways slip.
