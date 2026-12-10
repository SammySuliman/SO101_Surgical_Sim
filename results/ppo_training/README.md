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
