# PPO v3 retraining on the realistic SO-101 (P2–P6)

Run with `rl/train_v3_realistic.ps1 -Stage A|B|Band|Deep` (one stage per call; each stage starts from the
previous stage's last checkpoint, passed explicitly with `--checkpoint`). `chain.csv` records, per stage,
the task, the iteration count, the checkpoint it started from, its final checkpoint, wall time and exit code.

## Setup (identical to v3 except the robot and the action interface)

- Robot: the Isaac Sim scene's SO-101 (`rl/so101_incision/robot_cfg.py`, P1): asset-server
  `so101_new_calib.usd`, authored drives (stiffness 17.7–302.9 N·m/rad, damping 0.0007–0.12 N·m·s/rad,
  10 N·m, 10 rad/s), gravity on, 32/1 solver iterations, self-collisions on.
- Action: target increment, 0.0058 rad per control step per unit action (`actions_two_stroke.py`, P7).
  Evidence: `results/p7_action/` (probe and pilot curves).
- Reset: start joints (with the path file's perturbed starts, as v3), joint targets offset by τ_g/k so
  the arm starts at rest under gravity.
- PPO, network, rewards, terminations, curricula, 2,048 envs, 24 steps/env, seed 42: unchanged from v3.

## Time estimate (given before the retraining started)

Measured on this machine (RTX 4090, Ryzen 9 7950X) in the 400-iteration stage-A pilot
(`pilot_realistic/…_A_realistic_target0058`): 49,152 env steps per iteration at 67,150 steps/s over its last
50 iterations = **0.732 s per iteration** (mean over all 400 iterations 0.744 s, partly overlapping another
GPU job; collection 0.65 s + learning 0.10 s). Start-up and shutdown about 30 s per stage.
For comparison, the idealized v3 robot runs 0.459 s per iteration (107,000 steps/s): the scene robot's
32 solver iterations and self-collisions cost ~60 % more per iteration.

| Stage | Task | Iterations | Shapes | Estimate |
|---|---|---|---|---|
| A | `IsaacContrib-Incision-StageA-TwoStroke-SO101` | 8,000 | 16 | 1 h 38 min |
| B | `IsaacContrib-Incision-StageB-SO101` | 8,000 | 16 | 1 h 38 min |
| Band (Depth A) | `IsaacContrib-Incision-StageB-Band-SO101` | 5,000 | 41 | 1 h 01 min |
| Deep (Depth B) | `IsaacContrib-Incision-StageB-Deep-SO101` | 5,000 | 41 | 1 h 01 min |
| **Total** | | **26,000** | | **≈ 5 h 20 min** (5 h 12 min – 5 h 30 min for 0.72–0.76 s/it) |

Not included: iterations added if a gate fails (P7: 0.73 s each), the Isaac Lab check-evaluation (P8) and
export (P9). The prompt's "about 1–2 h" does not match the measured rate: even the idealized robot
would need 26,000 × 0.459 s = 3 h 19 min.

## What actually ran (2026-12-10)

**The estimate did not hold.** Within one training process the collection time per iteration kept growing:
stage A ran at 0.72 s per iteration at the start, 0.93 s after 1,000 iterations, 2.09 s after 2,000 and 2.85 s
after 3,500 (`curves_A.csv`, column `collection_s`). A new process continuing from the same policy is back at
≈ 0.6 s. Nothing in the task code accumulates state; the cause is in the simulator stack and was not isolated.

**Deadline.** The final presentation was at 14:00 on 2026-12-10, with all data due by 11:30. So:

- **Stage A** was stopped by hand at iteration 3,506 (checkpoint `model_3500.pt`, planned 8,000). The gates were
  met at iteration 3,300: stroke completion 0.955 (gate ≈ 0.88), RMS path error 1.0 mm; max bevel 8.96°
  (gate ≈ 7°, not quite met).
- From stage B on, every stage runs as a **chain of short processes** (`rl/train_segments.ps1`, 500 iterations
  each): each continues from the previous one's last checkpoint (actor, critic, normalizer, optimizer state and
  the iteration counter are restored), so the result is the same as one long run, at ≈ 0.8–1.0 s per iteration
  including the restart. The target-lowering curriculum counts env steps within a process, so each segment is
  given `STAGE_CURRICULUM_OFFSET` = (iterations already done in the stage) × 24 (`mdp_two_stroke.lower_target`).
  At the start of a resumed process every environment is reset, so for its first ~25 iterations no episode has
  finished; `export_curves.py` drops the first 30 iterations of every resumed run folder.
- **Stage B**: from A's model_3500 to iteration 8,200 (the target reaches the skin at 7,667 = 3,500 + 100,000/24,
  then ~530 iterations on the skin). The first B process was stopped at 4,100 to switch to segments (its row in
  `chain.csv`); an earlier attempt (`*_B_aborted_restart8000`, 3,500–3,834) was discarded.
- **Band and Deep**: 5,000 iterations each as planned, but with a deadline (Band 05:00, Deep 06:45): the driver
  stops at a segment boundary rather than start a segment that would end after it. The iterations actually
  trained are in `chain.csv` (one row per process) and in the deck's / report's stage table.
- The aborted/stopped processes cost about 6 min (the discarded B attempt) of wasted training.

Files: `chain.csv` (every process), `curves_<stage>.csv` (`rl/analysis/export_curves.py`: TensorBoard gate
metrics per iteration, segments joined), `p8_<stage>.csv` (`rl/analysis/run_p8.ps1` + `p8_summary.py`: Isaac Lab
check-evaluation, P8), checkpoints and exported policies in `rl/checkpoints/v3_realistic/<stage>/` (P9).

### Outcome

| Stage | Iterations | Processes | Last 250 iterations (training metrics) |
|---|---|---|---|
| B | 3,500 → 8,199 | 11 | completion 0.901, within cap 96.0% of steps, max depth 0.211 mm |
| Band | 8,199 → 13,198 | 11 | completion 0.988, in band 84.8%, within cap 93.9% |
| Deep | 13,198 → 18,197 | 11 | completion 0.984, in band 98.1%, within cap 99.91% |

Band and Deep both finished all 5,000 iterations before their deadlines (Band 03:12–04:17, Deep 04:17–05:45).
Segments ran at ≈ 6.5 min each, except while the Isaac Sim evaluation shared the GPU: the Deep segment
15,194 → 15,693 took 1,569 s (26 min) during the PPO Depth A runs.

Isaac Lab check-evaluation (P8, `p8_Band.csv` / `p8_Deep.csv`, nominal starts, 16 envs):
- Band, training contour: 0% success, RMS 0.48 mm, 95.6% in band, max depth 0.108 mm; with the filter: 100% success, RMS 0.48 mm, 95.6% in band, max depth 0.074 mm.
- Band, mix_c: 48% success, RMS 0.39 mm, 95.4% in band, max depth 0.118 mm; with the filter: 0% success, RMS 0.88 mm, 74.4% in band, max depth 1.530 mm.
- Deep, training contour: 100% success, RMS 0.43 mm, 99.9% in band, max depth 1.373 mm; mix_c: 100% success, RMS 0.31 mm, 99.8% in band, max depth 1.353 mm.

Safety-filter cross-check with the training set's perturbed starts (`results/p8_isaaclab/band_training_noise*.csv`,
not part of run_p8): the filter makes the Band policy go deeper (see the work report, finding 9).

The completion curves dip at the first logged iteration of almost every segment (all 2,048 environments start in step
after a restart); the following iterations are back at the segment's level.
