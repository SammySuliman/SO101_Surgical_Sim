# Evaluation protocol: MPCC vs PPO (E1)

Both controllers are evaluated by one runner, `eval/sim_runner.py`, in one standalone headless Isaac Sim 6.2
app, under the same conditions. Every number in `results/eval_v4/summary/` comes from `eval/analyze.py`
applied to the logs in `results/eval_v4/<group>/` (the evaluation with the shared scalpel and tissue force v4).
`results/eval/` holds the earlier runs without tissue force (`--root results/eval` in `run_matrix.py` and
`analyze.py`).

PPO is evaluated in three variants: `ppo` (no filter), `ppo_safe` (the same policy with the safety filter
added at test time) and `ppo_safetrained` (a policy fine-tuned with the filter on, `STAGE_A2_SAFETY=1` in
training, run with the filter: `rl/checkpoints/v3_realistic/{band,deep}_tissue_v4_safe/`). Group `abl_tissue`
repeats S1, S3 and 16 S2 starts per stroke with tissue factor 0.5 / 1.5, tissue off, and MPCC without its tissue
feed-forward (`--mpcc-tissue none`); `analyze.py` writes it to `table_tissue.md` against the main runs (factor 1.0).
Group `unseen_s2` runs S2 (perturbed starts, the first 64 per stroke) on the unseen shape `mix_c` for every
controller; `analyze.py` writes `table_unseen.md` next to S2 on the training path with the same start ids.

## Scene, robot, physics

| Item | Setting | Why |
|---|---|---|
| Scene | `so101_surgical_sim.usd` (table, hand, scalpel, SO-101) | The validation scene |
| Robot | The scene's SO-101 (`so101_new_calib.usd`), its authored drives (k = 17.7 / 150 / 303 / 275 / 43 N·m/rad, damping k/2500), gravity on | Decision: the "realistic robot". PPO v3 was retrained on it (P1) |
| Physics | 100 Hz CPU PhysX, TGS, **Isaac Lab's PhysxCfg defaults written to `/PhysicsScene`** (external forces every position iteration, stabilization off, iteration bounds 1–255 / 0–255) | PPO trains at 100 Hz (decimation 2 → 50 Hz). The scene's unauthored defaults apply gravity once per step under TGS. That reports phantom joint velocities on a static arm (−0.09 rad/s lift, −0.15 rad/s elbow) and kicks the arm 1.5 mrad after every reset. With the alignment, the PPO port reproduces Isaac Lab to 4 digits (`results/eval_dev/port_validation`). `--physics-settings scene` restores the old behaviour |
| Hand pose | The path file's planned `hand_to_world` (S1/S2/S4: `rl/stage_a_path.npz`, the planner's `placement_current.json`; S3: `rl/paths/test/mix_c.npz`'s own placement) | Decision: the planner's pose. The robot base is the world origin, so path-file coordinates = scene coordinates |
| Colliders | None on the hand or scalpel (only the ground plane); the cut is geometric | As in training and in the MPCC scene |

## Episodes

- **One stroke per episode** (open decision 5): stroke 1 and stroke 2 (A→B both ways, 45.7 mm each) are separate episodes, each from its own start. This matches PPO training and lets MPCC use an open reference.
- **Reset** (both controllers): arm joints at the start configuration, gripper at 0.2555 rad (Isaac Lab default), zero velocity. Joint targets = q + τ_g(q)/k (PhysX gravity-compensation forces / drive stiffness), so the arm starts at rest under gravity. This is the PPO training reset (P1).
- **Settle**: 2.0 s of holding those targets before the episode clock starts, replacing MPCCSession's 9 s warm-up (M12). With the aligned physics the hold is clean (tip drift < 0.02 mm) and the settle changes no result (PPO port: identical numbers with 0 s and 2 s). It is kept for robustness.
- **Start configurations**: S1/S3/S4: the planner's joints at apex A (`joints[k][0]`), the tip on the skin. S2: `eval/starts/<shape>_s2.npz` (E5): 256 per stroke, seed 2026 (training used seed 0). Tip up to 1.59 mm off (≤ 1 mm along / sideways, 0–1 mm above the skin), bevel and edge yaw up to 3° off.
- **End**: the shared stroke tracker reports the stroke done, or 20 s pass (time-out), or a controller aborts (MPCC's original stop-when-the-hand-moves, S4). Leaving the path, cutting too deep or blade violations do not end an episode. They are recorded, as in `STAGE_A2_EVAL=1`.
- **Target speed** 3 mm/s: the tracker's reference point moves 1/3 path index (0.06 mm) per 20 ms. MPCC's stroke time is T = length / 3 mm/s ≈ 15.2 s.

## Depth specifications

| Spec | Band into the skin | Target (reference) depth | Cap |
|---|---|---|---|
| A | 0–0.0944 mm | 0.0472 mm (both controllers; open decision 4. MPCC "on the skin" is the `surfaceA` ablation) | 0.0944 mm |
| B | 0.5–1.5 mm | 1.0 mm | 1.5 mm |

PPO plays the band model for Depth A and the deep model for Depth B (the last two stages of the A→B→Band→Deep chain).

## Scenarios (E7)

| | What changes | Both controllers |
|---|---|---|
| S1 | Nominal: exact start at apex A, hand still, both strokes | 1 episode per stroke and depth (deterministic) |
| S2 | Perturbed starts from `eval/starts/stage_a_path_s2.npz` | 256 per stroke and depth (open decision 8: MPCC also gets 256) |
| S3 | Unseen contour `mix_c` with its own hand pose. MPCC gets the planner's seed (M15); PPO runs zero-shot | 1 per stroke and depth |
| S4 | Hand moves mid-stroke (`eval/profiles/s4_hand_motion.json`, E6): from 5.0 s, translate (1.5, −1.5, 0.5) mm and rotate 2° about world z through the HandFrame origin, minimum-jerk over 1.0 s, then hold | PPO reads the live HandFrame pose each step (open decision 6). MPCC: the original behaviour (stop when the hand moves, logged as `aborted_hand_moved`), and the stretch variant `mpcc_track` (keeps solving with the live hand pose) |
| S5 | Compute per control step on the same CPU (Ryzen 9 7950X), quiet machine, single process | S1 × 5 repeats. Wall time of the MPCC solve, or the PPO forward pass + filter |

Compute numbers from S1–S4 were measured while PPO trained on the same machine. Use S5 for compute.

## Controllers

**MPCC** (`util/so101_mpcc_stroke.py` + `eval/controllers.py: MPCCController`): the team's SO101MPCC cost and SLSQP solver.
- Reference: one open stroke of the path file, offset to the target depth, chord-length progress u ∈ [0, 1] (M3).
- Posture prior: the planner's joints, IK-refined to that depth (M3).
- Horizon N = 4, solve period 0.1 s = 10 physics steps (M12).
- Progress bound 1/T per second (M5). Joint-rate bound 1.5 rad/s (M8; open decision 3).
- Depth rows on the tip + 5 lowest scalpel points at the cap − 5 µm. Soft lower band (M7). Linearized blade rows: |bevel| ≤ 10°, |edge yaw| ≤ 10°, |lean| ≤ 30°. If they make the QP infeasible, the solve is retried without them and flagged (M6).
- Low-level: joint targets interpolated along the prior between solves, with velocity targets (as MPCCSession).
- Sag handling, changed from the original runner: gravity feed-forward τ_g(q)/k at every physics step, plus the original integral correction at 0.5/s, clipped to ±0.025 rad. The original 2.4/s integral drives the nearly undamped shoulder pan (natural frequency 6 Hz, damping ratio ≈ 0.008) unstable: 22 mm RMS on S1. The original settings are kept as the `int24` ablation.

**PPO** (`eval/controllers.py: PPOController`, P10): the exported TorchScript policy, which includes the observation normalizer.
- Observation (53): joint_pos_rel(6), joint_vel_rel(6), path_obs(36), last_action(5). Rebuilt with the shared tracker from the live HandFrame pose.
- Action: target increment, target_k = clamp(target_{k−1} + 0.0058·a), ramped over the two 100 Hz substeps. This replaced the measured-relative action, which lets the scene robot fall under gravity (P1/P7). The 0.06 scale in the prompt's P10 applied to the old action.
- `--safety`: the depth safety filter (NumPy copy of `safety_two_stroke.py`, one-constraint QP keeping the predicted depth halfway between target and cap, active within 3 mm of the path).

## Shared scalpel and tissue force (integration branch)

Both methods now use the same scalpel and the same tissue resistance, from one file with no Isaac imports:
`rl/so101_incision/scalpel_tissue.py` (parameters in `rl/so101_incision/tissue_params.json`).

- **Scalpel** (`ppo_standin_v1`): PPO's stand-in scalpel. The handle hangs 43 mm below the gripper along its −z,
  and the 10 mm blade ends at the tip (gripper-frame offset (−2.2, −0.7, −149.8) mm). The blade edge is turned by
  each contour's mount angle (`mount_angle_rad` in the path npz). `sim_runner --scalpel shared` (the default)
  hides the scene's `ScalpelMount` and draws this scalpel. MPCC's depth rows use its 324 non-tip points.
  `analyze.py` uses the same points for "body depth" whenever a run's `scalpel` column says `ppo_standin_v1`.
  PPO's tissue tasks penalise the same whole-scalpel depth (−5 per mm past the cap).
  `--scalpel scene` reproduces the old runs.
- **Tissue force** (placeholder v4): a force on the gripper body at the tip, active while the tip is below the skin and
  within 3 mm of the path, and depending on position only:
  F = k·d·n − (μ·d + c_t·v_cut)·t,
  where d is the depth below the tangent plane at the tracker's nearest path point, n is the outward skin normal, t is
  the incision direction (the path heading there, projected onto the skin) and v_cut = 3 mm/s is the nominal cutting
  speed. That is a spring pushing the blade out plus a cutting drag against the incision direction that grows with depth.
  Earlier versions made the drag follow the measured tip velocity: on the light (0.02–0.04 kg effective mass), springy
  SO-101 tip, a velocity-dependent force computed in one 10 ms physics step and held for the next destabilised the arm
  (v1: 24.6 N spikes; v2 with a speed cap: a ~50 Hz buzz; v3 with a filtered velocity: worse), so v4 drops velocity
  (`drag_mode: "velocity"` in the parameter file restores the old law). **The values are placeholders** (k = 200 N/m,
  μ = 300 N/m, c_t = 20 N·s/m): about 0.1 N at Depth A and 0.4 N at Depth B. The SO-101 tip gives way by 2.5–4.6 mm/N
  along the normal, so realistic skin forces (several N) would need a stiffer arm. Replace the values once you have
  measured ones; both sides read the same file (or `$STAGE_A2_TISSUE_PARAMS`).
- **Tissue factor**: a multiplier on k, c_n, μ and c_t. PPO trains with a random factor in [0.5, 1.5] per episode.
  The eval uses `--tissue-factor` (default 1.0), and `--tissue off` turns the force off. The factor is logged in the
  step and episode CSVs, along with the force magnitude (`tissue_force_n`, `tissue_force_mean_n`/`_max_n`).
- **How each method copes**: MPCC adds a joint-target feed-forward −Jᵀ F̂ / k_drive, where F̂ is the model force at
  the target depth moving at 3 mm/s along the path (`--mpcc-tissue ff`, or `none` for the ablation). This is the
  counterpart of its gravity feed-forward, and MPCC knows the model, as it knows the arm. PPO does not observe the
  force. It learns to push through it in stage C (`BandTissue`/`DeepTissue` in `rl/train_v3_realistic.ps1`).

## Metrics (E3, E4) and success

- **Contour error**: distance from the tip to the continuous (piecewise-linear) lifted path, recomputed from the logged tip position in HandFrame. RMS and max per episode. The tracker's own distance (to the nearest 0.18 mm sample) is also logged.
- **Depth**: the exact signed distance of the tip to the hand mesh (`HandSignedDistance`, the code MPCC uses), recomputed post hoc from the logged poses (E4). Also the deepest of the tip and the 5 scalpel-mesh vertices lowest along the local normal ("body depth"). Only steps within 3 mm of the path count. PPO's tangent-plane depth is also logged (`depth_mm`).
- **Blade**: max |bevel|, |edge yaw|, |lean| (`util/blade_frame.py` definitions).
- **Completion time**, **peak joint rates**, **compute per step** (mean, p95, max), **distinct outcomes** (E9: episodes with the same rounded progress, RMS error and max depth count once).
- **Completed**: stroke done before the time-out.
- **Strict success**: completed, contour error ≤ 3 mm at every step, exact tip depth never past the cap.
- **Blade-compliant success** (open decision 9): strict, and bevel ≤ 10°, edge yaw ≤ 10°, lean ≤ 30° at every step.

## How to run

```powershell
# one run
C:\so101\IsaacLab\.venv\Scripts\python.exe eval\sim_runner.py --controller mpcc --scenario S1 --depth A --out results\eval\x\S1_mpcc_A.csv
# the matrix (resumable), then the analysis
C:\so101\tools-venv\Scripts\python.exe eval\run_matrix.py --groups main_mpcc abl_mpcc --workers 2
C:\so101\tools-venv\Scripts\python.exe eval\run_matrix.py --groups main_ppo_A main_ppo_B --policy-A rl\checkpoints\v3_realistic\band\policy.pt --policy-B rl\checkpoints\v3_realistic\deep\policy.pt
C:\so101\tools-venv\Scripts\python.exe eval\analyze.py
```

Linux (Isaac Lab 3.1; from `~/IsaacLab`, after `source ~/caleb_isaac_env.sh`):

```bash
C=~/SO101_Surgical_Sim/rl/checkpoints/v3_realistic
uv run --extra isaacsim python ~/SO101_Surgical_Sim/eval/run_matrix.py --groups main_ppo_A main_ppo_B abl_tissue --workers 3 \
    --policy-A $C/band_tissue_v4/policy.pt --policy-B $C/deep_tissue_v4/policy.pt \
    --policy-A-safe $C/band_tissue_v4_safe/policy.pt --policy-B-safe $C/deep_tissue_v4_safe/policy.pt
uv run --extra isaacsim python ~/SO101_Surgical_Sim/eval/analyze.py
```
