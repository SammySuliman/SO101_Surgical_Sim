# RL stage A (Isaac Lab)

Stage A of the RL curriculum: the SO-101 scalpel tip traces the incision contour **2 mm above the skin**, with no contact. Training uses PPO (RSL-RL) with Isaac Lab 3.0 and PhysX.

There are two registered tasks:

| Task | Data file | What it is |
|---|---|---|
| `IsaacContrib-Incision-StageA-TwoStroke-SO101` (**current**) | `rl/stage_a_path.npz` (env `STAGE_A2_PATH`) | Two strokes from apex A to apex B on the planned hand placement. The blade has to stay square to the skin with its edge leading. |
| `IsaacContrib-Incision-StageA-SO101` (legacy, unchanged) | `rl/legacy/stage_a_path_v1.npz` (env `STAGE_A_PATH`) | The original one-lap task on the old hand pose, kept so earlier runs can be reproduced. |

## Files

- `make_stage_a_path.py` reads a hand placement (`util/mpcc_data/placement_current.json`) and writes `stage_a_path.npz`. Every key holds two strokes, A→B on each side of the contour:
  - `surface`, `normal`, `heading` and `target` (the target is the surface plus 2 mm along the normal), each shaped (2, N, 3);
  - the planner's joint angles, `joints`, shaped (2, N, 5);
  - the blade mounting angle and the hand transform.

  It prints the reset state the env will see.
- `make_hand_asset.py` writes `assets/hand_placed.usda`, the hand at the planned pose. It is used only for the visual hand in play mode.
- `so101_incision/` is the Isaac Lab task package. `mdp_two_stroke.py` and `stage_a_two_stroke_env_cfg.py` are the new task. `mdp.py` and `stage_a_env_cfg.py` are the legacy task.
- `legacy/` holds the v1 data and the script that made it.

To regenerate everything after a new contour or placement, run this from the repo root (no Isaac needed):

```
python util/prepare_contour.py util/mpcc_data/surface_path_drag_refit.json
```

## Run (two-stroke task)

1. **Check the placement in Isaac Sim** from the repo root. Both strokes must print `PASS`, and the tip must match the planner's FK and apex A to under 1 mm:
   ```
   python util/check_placement_in_isaac.py
   ```
2. **Install the task.** Copy (or re-copy) `rl/so101_incision/` to `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/`.
3. **Point the task at the data** if this repo isn't at `C:\Users\kepte\Documents\PlatformIO\SO101_Surgical_Sim`. Set `STAGE_A2_PATH` to the full path of `rl/stage_a_path.npz`, for example `$env:STAGE_A2_PATH = 'D:\...\rl\stage_a_path.npz'` in PowerShell, or `export STAGE_A2_PATH=...` in bash.
4. **Smoke test the reset** with a few envs and debug output. Set `STAGE_A2_DEBUG=1`, then from the IsaacLab folder:
   ```
   uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task IsaacContrib-Incision-StageA-TwoStroke-SO101 --num_envs 16 --max_iterations 2 physics=isaacsim_physx
   ```
   On step 0 you should see:
   - `path dist ≈ 2.0 mm`: the tip is on the skin and the target is 2 mm above it;
   - `height ≈ 0`;
   - `bevel ≈ 0`;
   - `edge yaw ≈ 0`;
   - `lean` within a few degrees.

   If the distance is tens of mm instead, the data file and the scene disagree. Check `STAGE_A2_PATH`.
5. **Train.** The EULA variable has to be set first; in PowerShell, `$env:OMNI_KIT_ACCEPT_EULA = 'YES'`.
   ```
   uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task IsaacContrib-Incision-StageA-TwoStroke-SO101 --num_envs 2048 physics=isaacsim_physx
   ```
   Logs go to `logs/rsl_rl/so101_incision_stage_a_two_stroke/`. Watch these in TensorBoard:
   - `Curriculum/episode_stats/stroke_fraction`: the fraction of the stroke covered per episode;
   - `Curriculum/episode_stats/stroke_complete`: the share of episodes that finish the stroke;
   - `Curriculum/episode_stats/mean_abs_bevel_deg` and `max_abs_bevel_deg`;
   - `Curriculum/episode_stats/max_lag_mm`: how far the tip falls behind the moving reference;
   - `Curriculum/episode_stats/max_path_dist_mm`: the farthest the tip got from the path in each episode;
   - `Episode_Termination/*`: why episodes end.

   The `Curriculum/` group is only a logging hook; the task has no curriculum.
6. **Play** with the placed hand visible:
   ```
   uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task IsaacContrib-Incision-StageA-TwoStroke-SO101 --num_envs 4 physics=isaacsim_physx
   ```
   Play mode also draws visual markers. They are drawing only, with no physics, and they change nothing in the task (`so101_incision/visuals_two_stroke.py`):
   - a stand-in scalpel: a grey handle and a silver blade whose red cutting edge ends at the task's tool tip;
   - the tip, as a red dot;
   - the current stroke, as green dots on the skin, and the other stroke in grey;
   - the moving reference, as a yellow dot.

   Speed and evaluation:
   - `STAGE_A2_SLOWMO=3` plays at one third of real time, and `STAGE_A2_SLOWMO=0` plays as fast as possible.
   - Every `STAGE_A2_EVAL_EVERY` simulated seconds (10 by default), play prints an `[EVAL]` line: the share of episodes that completed the stroke, why the others ended, the mean and worst |bevel|, and the worst distance from the path.

   The hand asset follows the path file: `rl/assets/hand_placed_<name>.usda` for `rl/paths/<name>.npz`, otherwise `rl/assets/hand_placed.usda`. Override it with `STAGE_A2_HAND_USD`.

## Test a new trajectory / train on several

Test trajectories never touch the scene or the training data.

1. **Make the files** from the repo root, with any contour JSON in HandFrame (planning takes about 2 minutes):
   ```
   python util/prepare_contour.py my_contour.json --name my_contour
   ```
   This writes three files:
   - `util/mpcc_data/placement_my_contour.json`;
   - `rl/paths/my_contour.npz`;
   - `rl/assets/hand_placed_my_contour.usda`.

   It stops and changes nothing if the planner finds no feasible placement. `--placement existing.json` skips planning.

   Add `--held-out` to put the path in `rl/paths/test/`, which keeps it out of training (see step 3).

   Ready-made shapes are variants of the training contour, made with `util/make_contour_variant.py`. Their contours are in `util/mpcc_data/contours/`. All of them passed the planner, each with its own hand placement:
   - **training** (`rl/paths/`):
     - `scaled` (×0.8);
     - `scale70`, `scale90`, `scale110`;
     - `shifted` (−8, +10 mm);
     - `rot_m10` (−10°);
     - `sx_p3` (+3 mm), `sy_m4` (−4 mm);
     - `mix_a`, `mix_b`, `mix_d`, `mix_e`, `mix_f`, `mix_g`, `mix_h` (scale, shift and rotation combined);
   - **held out** (`rl/paths/test/`): `mix_c` (×0.95, −6°). The policy never sees it in training, so it tests unseen shapes.

   These variants failed the planner (joint path not continuous, or bevel over 10°) and were left out:
   - shifts of 3–8 mm along a single axis (except `sx_p3` and `sy_m4`);
   - rotations of ±5°, ±20° and +10°.

2. **Play a trained policy on it.** Point `STAGE_A2_PATH` at the file, then play as usual (step 6). The matching hand is picked automatically:
   ```
   STAGE_A2_PATH=~/SO101_Surgical_Sim/rl/paths/scaled.npz STAGE_A2_SLOWMO=0 uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task IsaacContrib-Incision-StageA-TwoStroke-SO101 --num_envs 4 physics=isaacsim_physx --viz kit
   ```
   Read the `[EVAL]` lines. A policy trained on one contour may not generalize to others.
3. **Train on several paths.** Give `STAGE_A2_PATH` a comma-separated list; an entry with `*` is a wildcard. Each episode starts on a random stroke of a random file. To train on the training contour plus every shape in `rl/paths/` (not `rl/paths/test/`):
   ```
   export STAGE_A2_PATH="$HOME/SO101_Surgical_Sim/rl/stage_a_path.npz,$HOME/SO101_Surgical_Sim/rl/paths/*.npz"
   ```
   The training scene shows no hand (it has no physics), so the paths can come from different hand placements. In play mode with several files, the hand of the first file is shown. Give every file a full path; `~` works in each entry.

   The observation is unchanged, so a checkpoint trained on one path can be fine-tuned on several with `--resume`. Keep strokes under about 55 mm: the 20 s episode at 3 mm/s has to fit the stroke.
4. **Test on the held-out shape:**
   ```
   STAGE_A2_PATH=~/SO101_Surgical_Sim/rl/paths/test/mix_c.npz STAGE_A2_SLOWMO=0 uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task IsaacContrib-Incision-StageA-TwoStroke-SO101 --num_envs 4 physics=isaacsim_physx --viz kit
   ```

## Stage B: on the skin, with a depth cap (`IsaacContrib-Incision-StageB-SO101`)

Stage B is the two-stroke task with three changes:
- **Target height:** the target is lowered from 2 mm above the skin onto the skin during training. The curriculum term `lower_target` does this over the first 100k steps (about 4,200 PPO iterations), then holds the target on the skin. TensorBoard logs it as `Curriculum/lower_target/target_height_mm`.
- **Depth cap:** the tip may go at most **0.0944 mm** into the skin, the cap agreed with the MPC team (`mdp_two_stroke.DEPTH_CAP`). Depth is geometric: how far the tip is below the skin along the path normal. There is no tissue model.
- **Rewards and limits:**
  - −5 per mm deeper than the cap (`depth`);
  - a fine tracking term, exp(−d/0.3 mm) (`tracking_fine`), on top of the 3 mm one;
  - no `too_low` term;
  - training ends an episode 0.5 mm into the skin.

Observations and actions are the same as stage A, so training can continue from the latest stage-A model. Both tasks log to the same experiment folder, and `--resume` loads the newest model there:
```
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task IsaacContrib-Incision-StageB-SO101 --num_envs 2048 physics=isaacsim_physx --max_iterations 8000 --resume
```
Each episode starts from one of the path file's perturbed start poses:
- the tip up to 1 mm along and across the path;
- 0–1 mm above the skin, never in it;
- bevel and edge yaw up to 3° off.

Watch `Curriculum/episode_stats/max_depth_mm`, `pct_steps_within_cap` and `rms_path_err_mm`.

## Stage B band: actually cutting, 0 to 0.0944 mm deep (`IsaacContrib-Incision-StageB-Band-SO101`)

Fine-tunes the stage-B model (`--resume`, same experiment folder). The target is lowered from the skin
to the middle of the band, 0.0472 mm into the skin, over the first 30k steps (~1250 iterations). A
`band` reward (weight 1) is 1 while the tip is 0 to 0.0944 mm into the skin and falls off as
exp(-gap / 0.05 mm) outside it; the stage-B depth penalty (above the cap) stays. The band and target
are written to the eval CSVs (`in_band`, `band_low_mm`, `band_high_mm`, `pct_steps_in_band`), and
`summarize_eval.py` uses them. The safety filter (`STAGE_A2_SAFETY=1`) keeps the predicted depth
halfway between the target depth and the cap (0.0708 mm here; 0.0472 mm with the target on the skin).

## Stage B deep: the 0.5-1.5 mm band (`IsaacContrib-Incision-StageB-Deep-SO101`)

The band of the original project plan. Fine-tunes the band model (`--resume`, same folder); the target goes
from 0.047 mm to 1.0 mm into the skin over the first 30k steps. Band reward 0.5-1.5 mm (fall-off 0.25 mm),
-5 per mm beyond the 1.5 mm cap, episodes end in training at 2.5 mm deep. With `STAGE_A2_SAFETY=1` the
filter keeps the predicted depth under 1.25 mm.

## Stage C: tissue force and the shared scalpel (`IsaacContrib-Incision-StageB-Band-Tissue-SO101`, `-StageB-Deep-Tissue-`)

The band and deep tasks, with the same tissue resistance and scalpel the MPCC evaluation uses (see
`docs/EVALUATION.md`, "Shared scalpel and tissue force"; the model is in `scalpel_tissue.py` and
`tissue_params.json`). In every physics substep the action adds the tissue force at the tip to the gripper
(`tissue_two_stroke.py`, via Isaac Lab's instantaneous wrench composer). A reset event draws a tissue factor
in [0.5, 1.5] for each episode. A curriculum term fades the force in over the first 30k steps. The depth
penalty now applies to the deepest point of the whole scalpel (`body_depth_over_cap`), not just the tip, as
in the MPCC metrics. Episode stats add `tissue_force_mean_N`, `tissue_force_max_N` and `max_body_depth_mm`.

```powershell
# re-copy the package first (new files: scalpel_tissue.py, tissue_two_stroke.py, tissue_params.json)
.\rl\train_v3_realistic.ps1 -Stage BandTissue   # 3000 it, from rl\checkpoints\v3_realistic\band\model_13198.pt
.\rl\train_v3_realistic.ps1 -Stage DeepTissue   # 3000 it, from rl\checkpoints\v3_realistic\deep\model_18197.pt
```

During play the tissue factor is fixed (`STAGE_A2_TISSUE_FACTOR`, default 1.0) and fully on from the first step.
The observation is unchanged (53 numbers), so the exported policy runs in `eval/sim_runner.py` as before.

## Generalization tasks (`IsaacContrib-Incision-StageA-Gen-SO101`, `-StageB-Gen-`, `-StageB-Band-Gen-`)

The same tasks with a longer view of the path: lookahead points up to 85 indices (~15 mm) ahead instead
of 40 (~7 mm), plus the travel heading 20, 40 and 85 indices ahead (how the path turns). The observation
grows from 53 to 71 numbers, so these train from scratch (stage A, then stage B, then the band, each
`--resume`) in their own folder `logs/rsl_rl/so101_incision_gen`. Trained on 41 shapes: the original, 15
hand-made variants and 25 random ones (`r00`-`r31` that the planner could place; scale 0.75-1.08, shift
+-3 mm, rotation +-8 deg). `mix_c` stays held out.

They also penalise running past the end of a stroke (`past_end`, -2 per mm): on `mix_c` the band model ran
2.6-4 mm past the end of stroke 1, which produced every deep reading in that evaluation.

Depth statistics (episode `max_depth_mm`, the play `[EVAL]` max) only count steps within 3 mm of the path,
where the depth is measured against the right patch of skin; `summarize_eval.py` reports the off-path steps.

## Evaluation data (for the comparison with the MPC)

Play mode writes the shared metrics when these variables are set:

| Variable | Effect |
|---|---|
| `STAGE_A2_CSV=~/eval/name.csv` | One row per env per step in `name.csv`: progress, tracking error, signed tip distance (mm, + above the skin), depth, depth verdict (within 0.0944 mm), bevel, edge yaw, lag, and wall time per step. One row per episode in `name_episodes.csv`: completed, end reason, RMS and max tracking error, max depth, % of steps within the cap, and bevel. |
| `STAGE_A2_EVAL=1` | Only stroke completion or the 20 s time-out ends an episode. Leaving the path, going too deep and the rest are recorded, not cut short. |
| `STAGE_A2_SAFETY=1` | Stage E safety filter (`so101_incision/safety_two_stroke.py`). Before each action, it predicts the tip depth with the planner's kinematics and removes only the part of the joint motion that would take the tip past half the cap. It is the closed-form solution of a one-constraint QP. The policy is unchanged; the `[EVAL]` line reports how often the filter acted and its cost in ms per step. |
| `STAGE_A2_START_NOISE=0` | Start exactly on the path, the same start every time, for comparability with the MPC. |
| `STAGE_A2_SLOWMO=0` | Run as fast as possible. |
| `STAGE_B_TARGET_MM=0.5` | Play stage B with the target at that height instead of on the skin. |

The `[EVAL]` line also reports:
- RMS and worst tracking error;
- maximum depth;
- the share of steps within the cap.

`python rl/summarize_eval.py` reads every run in `~/eval` and prints one Markdown table. **Success** there is strict: the stroke completed, the tip stayed within 3 mm of the path the whole time, and it never went past the cap. In `STAGE_A2_EVAL=1` runs, "completed" alone can count strokes that drifted far off the path and came back. The table also reports the share of steps **in the band**, with the tip 0–0.0944 mm into the skin, actually cutting. Depth is measured against the skin at the nearest path point, so it is only meaningful near the path: max depth uses steps within 3 mm of it.

The safety filter only acts within 3 mm of the path, for the same reason. On an unseen shape, filtering against the wrong skin plane far from the path made the policy worse.

`python rl/time_policy.py` times one policy step (batch 1, CPU and GPU), the counterpart of the MPC's solve time. It uses the policy that play exports to `<run>/exported/policy.pt`.

The legacy task runs as before, with `--task IsaacContrib-Incision-StageA-SO101`. `STAGE_A_PATH` defaults to `rl/legacy/stage_a_path_v1.npz`.

## Design (two-stroke task)

- **Episode:** one stroke, stroke 1 or 2 at random, from apex A to apex B. The arm starts near apex A, not exactly on it, because in real use the arm won't arrive at the start point perfectly. Each path file holds 256 exact start poses per stroke from `rl/make_stage_a_path.py`. Each one puts the tip up to about 2 mm off the start target (up to 1 mm along the normal) and tilts the blade up to 3° in bevel and edge yaw. The policy learns to recover from this offset. Play mode uses the same offsets; `STAGE_A2_START_NOISE=0` starts exactly on the path. The episode lasts 20 s; at the 3 mm/s target speed a 46 mm stroke takes about 15 s.
- **Reset:** the planner's starting joints for that stroke. The tip is **on** the contour at apex A (0.000 mm in the offline FK), with bevel 0°, edge yaw 0° and the edge leading. The policy has to lift to the 2 mm path first. `reset_at_stroke_start(start_fraction_max=…)` can start episodes partway along a stroke, as a curriculum option; it is off by default.
- **Action:** small changes to the 5 arm joint positions (scale 0.06 rad per step), with the gripper locked. At 3 mm/s the training shapes need up to 3.5°/step (0.061 rad) at their fastest point. With 0.03 rad the policy had to run ahead to pre-rotate the wrist; once running ahead was limited, it sank into the skin on the held-out shape where the wrist swings fastest. The robot is `SO101_HIGH_PD_CFG`, which has no gravity and stiff PD control.
- **Observation:** joint positions and velocities, the last action, then:
  - vectors from the tip to 5 path points ahead (0.9–7 mm) and the current error;
  - the skin normal and the blade heading;
  - the vector to the moving reference and the lag behind it;
  - the height above the skin, the progress, and a one-hot stroke id;
  - sin(bevel), sin(lean), and sin and cos of the edge yaw.
- **Blade model:** the same as `util/blade_frame.py`. The handle is h = gripper −z. The edge is e = gripper·(cos c, sin c, 0), where c is the mounting angle from the placement. With b = n × t:
  - bevel = asin(h·b);
  - lean = asin(h·t);
  - edge yaw = the angle of e in the skin plane from the heading t.
- **Reward:** Isaac Lab multiplies every term by the step time (0.02 s). The one-off terms are scaled up so they pay their stated amount.

  | Term | Weight / value |
  |---|---|
  | Tracking of the **moving reference**, exp(−d/3 mm) | 1 |
  | Progress (capped at 3 mm/s, gated by distance; nothing once more than 0.5 mm ahead of the moving reference) | 3 |
  | Squared penalty below 1 mm height | −0.5 |
  | (bevel/10°)² | −1.5 |
  | (edge yaw/10°)² | −0.5 |
  | Action rate | −0.01 |
  | Joint velocity | −0.001 |
  | Stroke completed (once) | +20 |
  | Failure (once) | −5 |

  The moving reference starts at apex A and advances along the stroke at 3 mm/s. The policy observes the vector to it and how far it lags behind. Tracking is measured against this reference, not against the nearest path point. The first version measured against the nearest point, and the policy learned to hover at apex A for the whole episode.
- **Termination:** the episode ends on any of these:
  - stroke complete: the tip is at the end of the stroke and the moving reference is within about 0.5 mm of the end (with 3 mm, the policy finished about 2.7 mm ahead, right at the `ran_ahead` limit). Finishing early does not end the episode sooner. With 3 mm allowed ahead and no such rule, the policy ran about 5 mm ahead over the last quarter of each stroke and drifted up to 1.8 mm off the path;
  - time out;
  - the tip is more than 3 mm off the path (it was 15 mm, and on an unseen shape the policy cut across up to 11 mm off the path and still "completed" the stroke);
  - the tip is more than 1 mm below the skin;
  - |bevel| > 15°;
  - |edge yaw| > 45°;
  - the tip is more than about 10 mm (55 path indices) behind the moving reference;
  - the tip is more than about 3 mm (17 path indices) ahead of it. Without this rule the policy raced through each stroke in about 2 s to collect the completion bonus.
- **Lean** (≤30° agreed) is observed but not penalised. Along the planned strokes it stays under 12°.
- **Not yet included:** depth control and contact (stage B onward), and hand collision.
