# Report handoff: SO-101 incision, MPCC vs PPO (final report)

Written 2026-12-18 for the teammate writing the report (and their Claude agents). This file is self-contained:
every number the report needs is below. The longer sources are listed where they apply.

- Repository: `github.com/SammySuliman/SO101_Surgical_Sim`, **branch `integration`** (head 390f8a2 when this was
  written). All the work below is there.
- Results come from the "tissue v4" evaluation, `results/eval_v4/`. The older `results/eval/` folder is from
  **before** the shared scalpel and tissue force. Do not mix the two.

## 1. What the grader asked for (Preliminary Report 2 feedback, 100/100)

> "MPPC was given a reference joint trajectory pre-computed by IK, while PPO was not. That has pros and cons: my
> guess is that MPPC will be very precise if the simulation is exactly as planned, while PPO will be more robust to
> disturbances. Therefore, the evaluation scenarios will be very important, please focus more on it and make sure
> you run scenarios in closed loop."

How the work answers it. Use this as the spine of the Results section.

| Point | Answer |
|---|---|
| Closed loop | **Yes, every run.** Each control step, both controllers act on the measured simulator state. MPCC re-solves every 100 ms from the measured joints; PPO observes joint positions and velocities and the path relative to the measured tip at 50 Hz. **State this explicitly in Methods.** |
| IK reference asymmetry | Kept as a deliberate design difference, and stated openly. MPCC tracks a joint reference pre-computed by IK for each planned path; PPO sees only the path ahead. |
| "MPCC precise if as planned" | **Confirmed.** Nominal S1: MPCC 0.04 mm RMS contour error vs PPO 0.4-0.5 mm (about 10x). |
| "PPO more robust to disturbances" | **Confirmed for the filter-trained PPO, with nuance (sections 4-5).** It wins on perturbed starts, tissue-strength mismatch and hand motion. Plain PPO is not robust on the unseen shape at Depth A, and MPCC is not hurt by a new shape because it gets a plan for it. |
| Focus on evaluation scenarios | S1-S5, an unseen shape with perturbed starts, tissue ablation, MPCC ablations, 3 PPO variants. |

## 2. Setup changes since Preliminary Report 2 (Methods)

**Shared environment.** PPO and MPCC now run in one evaluation runner (`eval/sim_runner.py`, headless Isaac Sim 6.2)
with:
- the **same scalpel model** (PPO's stand-in, blade mounted per stroke);
- the **same tissue force**;
- the **same depth rule**: the depth is checked on the whole scalpel (tip, blade and handle), not just the tip.

**Tissue force, v4 (position only).** Applied at the tool tip every physics substep:

    F = k * d * n  -  (mu * d + c_t * v_cut) * t

- d = depth below the skin; n = skin normal; t = the path heading projected onto the skin.
- v_cut = 3 mm/s, the nominal cutting speed (a constant, not the measured speed).
- Placeholder parameters: k = 200 N/m, mu = 300 N/m, c_t = 20 N*s/m. That gives about 0.1 N at Depth A and 0.4 N
  at Depth B.
- The force only acts within 3 mm of the path and while the scalpel is below the skin.
- **PPO training:** the tissue strength is randomized per episode between 0.5x and 1.5x, and fades in over the
  first ~1250 iterations.
- **Evaluation:** factor 1.0 unless stated.
- **MPCC** gets a fixed tissue **feed-forward** for nominal tissue (-J^T F_expected / k, evaluated at the target
  depth and 3 mm/s). It does not sense the force.

**Why "v4": the "what didn't work" story** (`docs/TISSUE_VERSIONS.md`, one short paragraph in the report):
- **v1:** velocity-dependent damping and drag. Unstable: force spikes up to 24.6 N.
- **v2:** the speed terms capped at 5 mm/s. Fine in Isaac Lab, but a ~50 Hz buzz in the evaluation runner (MPCC
  tip speed 42 mm/s instead of 3.8 mm/s).
- **v3:** v2 plus a 0.1 s velocity filter. Worse.

Cause: the SO-101 tip is very light (0.02-0.04 kg effective mass along the path and normal) and compliant
(2.5-4.6 mm/N along the normal). A velocity-dependent force computed once per 10 ms step and held for the next one
destabilizes it. v4 depends on position only, and it is stable.

**PPO variants evaluated** (labels as in the result tables):

| Label | What it is | Files |
|---|---|---|
| `ppo` | fine-tuned on tissue v4, no filter | `rl/checkpoints/v3_realistic/{band,deep}_tissue_v4/` |
| `ppo_safe` | the same policy, depth safety filter added **at test time only** | same |
| `ppo_safetrained` | fine-tuned again **with the filter on during training**, run with the filter | `rl/checkpoints/v3_realistic/{band,deep}_tissue_v4_safe/` |

- Band = Depth A policy; deep = Depth B policy.
- **v4 fine-tuning:** 3000 iterations from `band/model_13198.pt` and `deep/model_18197.pt` (2048 envs, about
  21 min each on an RTX 5090).
- **Filter-trained:** another 3000 iterations from the v4 models (about 28 min each).
- **Safety filter:** a one-constraint QP on the joint step. It keeps the predicted depth halfway between the target
  depth and the cap, using a kinematic prediction, and acts only within 3 mm of the path.

**Depth specs:**
- Depth A: 0 to 0.0944 mm (cap 0.0944 mm). PPO targets 0.047 mm.
- Depth B: band 0.5-1.5 mm, target 1.0 mm.

**Scenarios:**

| Scenario | What it is |
|---|---|
| S1 | Nominal start; 1 episode per stroke. |
| S2 | 256 perturbed starts per stroke: tip up to 1.6 mm off, bevel and yaw up to 3 deg off. |
| S3 | Unseen contour `mix_c` (zero-shot for PPO; MPCC gets its plan); 1 episode per stroke. |
| S4 | The hand moves mid-stroke: 1.5/-1.5/0.5 mm and 2 deg over 1 s. Plain MPCC aborts by design; `mpcc_track` follows the hand. |
| S5 | Compute timing on a quiet machine. |
| unseen_s2 | S2 on `mix_c`, first 64 starts per stroke. |

**Success definitions:**
- **Strict:** completed, contour error <= 3 mm at every step, and the exact tip depth never past the cap.
- **Strict after 0.5 s:** the same, but ignoring the start-up transient.
- **Blade-compliant:** strict, plus bevel <= 10 deg, edge yaw <= 10 deg, lean <= 30 deg.

## 3. Main comparison, S2 (512 episodes per row, tissue 1.0x)

| Controller | Depth | Strict % | Strict after 0.5 s % | RMS contour mm | Max tip depth mm (median) | Max bevel deg |
|---|---|---|---|---|---|---|
| mpcc | A | 11.7 | 35.4 | 0.094 | 0.316 (0.142) | 8.8 |
| ppo | A | 46.9 | 100 | 0.414 | 0.190 (0.097) | 9.7 |
| ppo_safe | A | 0.8 | 1.0 | 7.92 | 2.317 (0.376) | 71.9 |
| ppo_safetrained | A | **85.4** | **100** | 0.499 | 0.178 (0.080) | 9.5 |
| mpcc | B | 96.3 | 96.3 | 0.318 | 1.386 (1.204) | 9.2 |
| ppo | B | 100 | 100 | 0.501 | 1.365 (1.329) | 9.9 |
| ppo_safe | B | 100 | 100 | 0.492 | 1.316 (1.261) | 9.9 |
| ppo_safetrained | B | 100 | 100 | 0.472 | 1.279 (1.268) | 9.0 |

- For comparison, MPCC before the tissue force (`results/eval/`): S2 Depth A 45.9 % strict, 99.4 % after 0.5 s,
  at 0.078 mm RMS. So the force mainly costs MPCC depth safety at Depth A.
- **S1 (nominal):** every controller 100 % strict except ppo_safe at Depth A (0 %). RMS contour error: MPCC
  0.042 mm (A) and 0.215 mm (B); PPO 0.41-0.50 mm.
- **S3 (unseen shape, nominal start, Depth A):** MPCC 50 %, ppo 0 %, ppo_safe 0 %, ppo_safetrained 100 % strict.
- **S4 (hand motion):** plain MPCC aborts (0 % completed), as designed. `mpcc_track` completes it (A 50 %,
  B 100 % strict). All PPO variants complete it; ppo and ppo_safetrained are 100 % strict, ppo_safe at Depth A 0 %.

## 4. Unseen shape with perturbed starts (unseen_s2; 128 episodes per row)

Strict %, training path -> `mix_c`, same 64 starts per stroke:

| Controller | Depth A | Depth B |
|---|---|---|
| mpcc | 10.9 -> 18.8 | 95.3 -> 100 |
| ppo | 42.2 -> **3.1** | 100 -> 100 |
| ppo_safe | 0 -> 0 | 100 -> 50.0 |
| ppo_safetrained | 91.4 -> **82.0** | 100 -> 100 |

- **Plain PPO, Depth A:** goes past the cap on stroke 2 in every episode.
- **Filter-trained PPO:** 95 % strict on stroke 1, 69 % on stroke 2.
- **ppo_safe, Depth B:** fails every stroke-2 episode on the 3 mm contour limit (worst error 3.8 mm).
- **Bevel:** on `mix_c`, PPO's worst bevel reaches 11.7-13.4 deg on stroke 2, above the 10 deg limit. MPCC stays
  under 8 deg.

## 5. Tissue ablation (S1, S3 and 16 S2 starts per stroke = 36 episodes per cell; strict %)

| Controller | Depth | off | 0.5x | 1.0x | 1.5x | 1.0x, no feed-forward |
|---|---|---|---|---|---|---|
| mpcc | A | 22.2 | 16.7 | 16.7 | **0.0** | 5.6 |
| mpcc | B | 100 | 100 | 94.4 | **16.7** | 47.2 |
| ppo | A | 50.0 | 52.8 | 50.0 | 44.4 | |
| ppo | B | 100 | 100 | 100 | 100 | |
| ppo_safe | A | 22.2 | 2.8 | 0.0 | 2.8 | |
| ppo_safe | B | 97.2 | 97.2 | 97.2 | 97.2 | |
| ppo_safetrained | A | 94.4 | 94.4 | 94.4 | 52.8 | |
| ppo_safetrained | B | 100 | 100 | 100 | 100 | |

- **MPCC, Depth B, RMS contour error / tip jitter (mm):** off 0.094 / 0.070; 0.5x 0.164 / 0.180; 1.0x 0.309 /
  0.351; 1.5x 1.023 / 1.244; no feed-forward 1.175 / 1.324.
- **PPO:** 0.40-0.50 mm RMS and 0.02-0.04 mm jitter at every factor.
- **Takeaway:** PPO, trained on random tissue strengths, barely notices them. MPCC's feed-forward assumes nominal
  tissue, so MPCC degrades with stronger tissue and starts to oscillate at 1.5x. The feed-forward itself matters:
  without it, MPCC Depth B drops from 94 % to 47 %.

## 6. Compute (S5, quiet machine; ms per control step, mean / p95 / max)

| Controller | Depth A | Depth B |
|---|---|---|
| mpcc (100 ms period) | 26.4 / 40.7 / 52.2 | 27.9 / 41.9 / 49.9 |
| ppo | 0.13 / 0.14 / 15.6 | 0.13 / 0.14 / 15.2 |
| ppo_safe and ppo_safetrained | 0.21 / 0.23-0.24 / 15.4-15.7 | 0.21 / 0.23 / 15.4-15.7 |

- MPCC runs in real time: its worst step, 52 ms, is about half its 100 ms period.
- PPO is about 200x cheaper per step. The filter adds about 0.08 ms. PPO's ~15 ms maximum is a rare outlier,
  probably the first (warm-up) call; this hasn't been confirmed.
- The runs are deterministic: 5 repeats gave identical outcomes.
- **Do not quote compute from the main or ablation tables.** Those runs shared the CPU 3 ways, which shows MPCC at
  108-170 ms, falsely above real time.

## 7. Safety filter: training with it vs adding it at test time

Isaac Lab check: 64 episodes, tissue 1.0x, training path (`docs/TISSUE_VERSIONS.md`).

| Depth A | Success | RMS | Within cap | Max depth |
|---|---|---|---|---|
| v4, no filter | 42 % | 0.41 mm | 99.6 % | 0.106 mm |
| v4, filter at test time only | 42 % | 0.81 mm | 94 % | **1.83 mm** (bevel 18 deg) |
| **v4, trained with filter** | **100 %** | 0.50 mm | **100 %** | **0.078 mm** |

- Depth B: all three variants 100 % success; the filter-trained one has the lowest RMS, 0.46 mm.
- **Finding:** a filter added only at test time shifts the policy into states it never saw in training, and makes
  it worse. Training with the filter fixes this.
- `report/ppo_ablation.tex` (Table III) still has the **old** filter row: idealized robot, no tissue force, filter
  at test time. Either label that table as the earlier setup, or add the rows above as the tissue-v4 update.

## 8. Paste-ready LaTeX

**Methods: closed loop and the asymmetry**
```latex
All scenarios are run in closed loop: at every control step both controllers act on the measured
simulator state (joint positions and velocities, and the tool tip relative to the path), MPCC
re-solving every 100~ms from the measured joints and PPO at 50~Hz. The two methods differ in
what they are given: MPCC tracks a joint-space reference pre-computed by inverse kinematics for
each planned path, while PPO observes only the upcoming path relative to the measured tip.
Neither controller measures the tissue force; MPCC compensates it with a fixed feed-forward for
the nominal tissue, and PPO was trained on tissue strengths of 0.5--1.5$\times$ nominal.
```

**Results: precision vs robustness**
```latex
The results support the expected trade-off. Under nominal conditions MPCC is about ten times more
precise (0.04~mm vs.\ 0.4--0.5~mm RMS contour error on S1). Under disturbances its plan does not
anticipate, the filter-trained PPO is more robust: from 256 perturbed starts per stroke at
Depth~A it succeeds in 85\,\% of episodes against 12\,\% for MPCC; with 1.5$\times$ stronger
tissue MPCC drops to 0\,\% (A) and 17\,\% (B) strict success while PPO keeps 53\,\% and 100\,\%;
and when the hand moves (S4) PPO completes the cut while MPCC without hand tracking aborts.
Robustness is not automatic for PPO, however: on the held-out shape at Depth~A, plain PPO falls to
3\,\% while the filter-trained policy keeps 82\,\%. MPCC is unaffected by the new shape because it
receives a planned reference for it. Adding the safety filter only at test time degraded the
policy (0--1\,\% at Depth~A); training with the filter was necessary for it to help.
MPCC needs 26--28~ms per 100~ms control step on a quiet machine, PPO 0.13--0.21~ms.
```

**Limitations**
```latex
The tissue parameters are placeholders, not identified from real tissue, and all results are in
simulation, without sensor noise, latency or mid-stroke external disturbances. The hand-motion
scenario (S4) uses a single motion profile and two episodes per controller, so it is indicative
only. The safety filter predicts depth from kinematics alone, ignoring arm compliance and momentum,
and the filter-trained policies were fine-tuned from the earlier models rather than trained from
scratch. Blade-compliant success is near 0\,\% at Depth~B for all controllers because of the
10$^\circ$ edge-yaw limit, which every controller exceeds at some step (24--31$^\circ$).
```

## 9. Caveats for the writer

- **Episode counts.** S1, S3 and S4 have 2 episodes per controller and depth (one per stroke): indicative only.
  The statistics are S2 (512), unseen_s2 (128) and the ablations (36 per cell).
- **"PPO is more robust" needs a qualifier.** Say "the filter-trained PPO". Plain PPO fails the unseen shape at
  Depth A, and the test-time-only filter is the worst variant almost everywhere.
- **"Unseen shape" only applies to PPO.** MPCC gets a plan for every shape.
- **Blade compliance.** Edge yaw breaks the 10 deg limit for every controller (24-31 deg), so blade-compliant
  success is near 0 % at Depth B. This is a property of the metric or the path, not a new failure.
- **Not tested:** a mid-stroke push, sensor noise or latency, a real robot.
- **More detail:**
  - `docs/RESULTS_V4.md`: all tables, plus the MPCC ablations (e.g. turning off the integral sag correction or a
    0.2 s period helps under force; horizon N2 is about 7x cheaper with similar results).
  - `docs/EVALUATION.md`: the protocol.
  - `docs/TISSUE_VERSIONS.md`: the tissue history.
  - `results/eval_v4/summary/`: `table_main.md`, `table_unseen.md`, `table_tissue.md`, `table_ablation.md`,
    `table_s5.md`, and `figures/` (S1 traces per depth, S2 box plots, compute histogram).
