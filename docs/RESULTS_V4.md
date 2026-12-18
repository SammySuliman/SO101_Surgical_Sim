# Results: shared scalpel + tissue force v4 (integration branch)

All numbers are from `eval/analyze.py` on `results/eval_v4/` (219 runs on the RTX 5090 PC, 3 runs at a time,
tissue force v4 at factor 1.0 unless stated). Full tables: `results/eval_v4/summary/table_main.md`,
`table_ablation.md`, `table_tissue.md`; figures in `results/eval_v4/summary/figures/`. Success definitions:
`docs/EVALUATION.md`. Tissue model and its history: `docs/TISSUE_VERSIONS.md`.

PPO variants: `ppo` = band_tissue_v4 / deep_tissue_v4, no filter; `ppo_safe` = the same policies with the safety
filter added at test time; `ppo_safetrained` = band_tissue_v4_safe / deep_tissue_v4_safe (fine-tuned with the
filter on), run with the filter.

Compute times in the main and ablation tables were measured with 3 runs sharing the machine; use the S5 numbers
below (quiet machine) for compute.

## S5 compute (quiet machine, S1 repeated 5x, one run at a time)

| Controller | Depth A: mean / p95 / max ms per control step | Depth B: mean / p95 / max ms |
|---|---|---|
| mpcc (period 100 ms) | 26.4 / 40.7 / 52.2 | 27.9 / 41.9 / 49.9 |
| ppo | 0.13 / 0.14 / 15.6 | 0.13 / 0.14 / 15.2 |
| ppo_safe | 0.21 / 0.24 / 15.6 | 0.21 / 0.23 / 15.7 |
| ppo_safetrained | 0.21 / 0.23 / 15.6 | 0.21 / 0.23 / 15.4 |

- MPCC stays within its 100 ms control period on a quiet machine (worst step 52 ms); the 108-170 ms in the main
  runs came from 3 runs sharing the CPU.
- PPO is ~200x cheaper per step (the ~15 ms maximum is a rare outlier (p95 0.14-0.24 ms), most likely the first, warm-up call); the safety filter adds ~0.08 ms.
- Repeats are deterministic: 5 repeats x 2 strokes give 2 distinct outcomes for every controller.

## Main comparison, S2 (256 perturbed starts x 2 strokes = 512 episodes per row)

| Controller | Depth | Strict % | Strict after 0.5 s % | RMS contour mm | Max tip depth mm (median) | Over cap % steps | Max bevel deg |
|---|---|---|---|---|---|---|---|
| mpcc | A | 11.7 | 35.4 | 0.094 | 0.316 (0.142) | 2.46 | 8.8 |
| ppo | A | 46.9 | 100 | 0.414 | 0.190 (0.097) | 0.10 | 9.7 |
| ppo_safe | A | 0.8 | 1.0 | 7.92 | 2.317 (0.376) | 10.9 | 71.9 |
| ppo_safetrained | A | **85.4** | **100** | 0.499 | 0.178 (0.080) | 0.02 | 9.5 |
| mpcc | B | 96.3 | 96.3 | 0.318 | 1.386 (1.204) | 0 | 9.2 |
| ppo | B | 100 | 100 | 0.501 | 1.365 (1.329) | 0 | 9.9 |
| ppo_safe | B | 100 | 100 | 0.492 | 1.316 (1.261) | 0 | 9.9 |
| ppo_safetrained | B | 100 | 100 | 0.472 | 1.279 (1.268) | 0 | 9.0 |

Depth A cap 0.0944 mm; Depth B band 0.5-1.5 mm. Without tissue force (`results/eval/`, earlier policies),
MPCC S2 Depth A was 45.9 % strict / 99.4 % after 0.5 s at 0.078 mm RMS, and MPCC S2 Depth B 100 % at 0.094 mm.

- Depth A: the filter-trained PPO has the highest strict success; MPCC tracks ~5x more precisely but, with the
  tissue force, goes past the cap more often (also after the start transient).
- Adding the filter only at test time breaks the Depth A policy (it was never trained with it); training with the
  filter fixes this (Isaac Lab check: 42 % -> 100 % success, `docs/TISSUE_VERSIONS.md`).
- Depth B: all controllers 96-100 % strict.
- S1 / S3 / S4 (2 episodes each, see `table_main.md`): plain MPCC aborts S4 (hand motion) by design; MPCC with
  hand tracking and all PPO variants complete it. S3 (unseen shape `mix_c`) Depth A: MPCC 50 %, ppo 0 %,
  ppo_safe 0 %, ppo_safetrained 100 % strict.
- Blade-compliant success is near 0 % at Depth B for every controller: the limit is edge yaw (|yaw| <= 10 deg);
  every controller reaches 24-31 deg at some step. Bevel (<= 10 deg) and lean (<= 30 deg) are met except by
  ppo_safe at Depth A.
- Compute per control step: see S5 (MPCC 26-28 ms mean, PPO 0.13-0.21 ms on a quiet machine).

## Unseen shape with perturbed starts (group `unseen_s2`; 64 starts x 2 strokes = 128 episodes per row)

S2 on the held-out shape `mix_c` (never seen in PPO training), next to S2 on the training path with the same 64
start ids per stroke (`results/eval_v4/summary/table_unseen.md`).

| Controller | Depth | Strict %: training path -> mix_c | After 0.5 s % | RMS contour mm | Max tip depth mm |
|---|---|---|---|---|---|
| mpcc | A | 10.9 -> 18.8 | 39.8 -> 43.0 | 0.093 -> 0.077 | 0.316 -> 0.281 |
| ppo | A | 42.2 -> **3.1** | 100 -> **5.5** | 0.414 -> 0.389 | 0.174 -> 0.232 |
| ppo_safe | A | 0 -> 0 | 0 -> 0 | 8.89 -> 2.83 | 2.197 -> 0.863 |
| ppo_safetrained | A | 91.4 -> **82.0** | 100 -> 85.2 | 0.499 -> 0.405 | 0.117 -> 0.138 |
| mpcc | B | 95.3 -> 100 | 95.3 -> 100 | 0.320 -> 0.170 | 1.364 -> 1.302 |
| ppo | B | 100 -> 100 | 100 -> 100 | 0.501 -> 0.468 | 1.365 -> 1.352 |
| ppo_safe | B | 100 -> 50.0 | 100 -> 50.0 | 0.492 -> 0.517 | 1.302 -> 1.281 |
| ppo_safetrained | B | 100 -> 100 | 100 -> 100 | 0.472 -> 0.380 | 1.278 -> 1.222 |

- "Unseen" applies to PPO only: MPCC gets the planner's reference for every shape, `mix_c` included, so for MPCC
  this is S2 on another planned path (it does as well or slightly better there).
- Depth A on the unseen shape: the filter-trained PPO keeps 82 % strict (stroke 1: 95 %, stroke 2: 69 %); plain PPO
  drops to 3 % (it goes past the 0.094 mm cap on stroke 2 in every episode); MPCC 19 % (stroke 1: 38 %, stroke 2: 0 %).
- Depth B: MPCC, ppo and ppo_safetrained 100 %. ppo_safe fails every stroke-2 episode on the contour limit
  (max contour error 3.8 mm > 3 mm), so the test-time-only filter is again the weak variant.
- On `mix_c`, PPO's worst |bevel| rises to 11.7-13.4 deg (above the 10 deg limit) on stroke 2; MPCC stays under 8 deg.

## Tissue ablation (S1, S3 and 16 S2 starts per stroke = 36 episodes per cell; strict %)

f10 = the main runs on the same episodes. `noff` = MPCC without its tissue feed-forward.

| Controller | Depth | off | 0.5x | 1.0x | 1.5x | 1.0x, no feed-forward |
|---|---|---|---|---|---|---|
| mpcc | A | 22.2 | 16.7 | 16.7 | 0.0 | 5.6 |
| mpcc | B | 100 | 100 | 94.4 | 16.7 | 47.2 |
| ppo | A | 50.0 | 52.8 | 50.0 | 44.4 | |
| ppo | B | 100 | 100 | 100 | 100 | |
| ppo_safe | A | 22.2 | 2.8 | 0.0 | 2.8 | |
| ppo_safe | B | 97.2 | 97.2 | 97.2 | 97.2 | |
| ppo_safetrained | A | 94.4 | 94.4 | 94.4 | 52.8 | |
| ppo_safetrained | B | 100 | 100 | 100 | 100 | |

RMS contour error / tip jitter (mm), MPCC Depth B: off 0.094 / 0.070, 0.5x 0.164 / 0.180, 1.0x 0.309 / 0.351,
1.5x 1.023 / 1.244, no feed-forward 1.175 / 1.324. PPO (all variants except ppo_safe at A) stays within
0.40-0.50 mm RMS and 0.02-0.04 mm jitter at every factor.

- PPO, trained on random tissue factors 0.5-1.5, is nearly insensitive to the tissue strength. MPCC, whose
  feed-forward assumes factor 1.0, degrades with stronger tissue and starts to oscillate at 1.5x.
- The MPCC tissue feed-forward matters (Depth B 94 % with it, 47 % without).
- The filter-trained PPO keeps 94-100 % except Depth A at 1.5x (53 %).

## MPCC ablations with tissue force (36 episodes per cell; strict % A / B)

| Ablation | Strict % A / B | After 0.5 s % A / B | RMS mm A / B | Compute ms |
|---|---|---|---|---|
| base | 16.7 / 94.4 | 38.9 / 94.4 | 0.089 / 0.309 | 116 / 122 |
| N2 / N8 | 13.9 / 94.4, 11.1 / 94.4 | 30.6 / 94.4, 33.3 / 94.4 | ~0.09 / 0.31 | 16, 196-203 |
| T005 / T02 | 5.6 / 100, 41.7 / 100 | 5.6 / 100, 41.7 / 100 | 0.080 / 0.208, 0.091 / 0.195 | 58-65, 153-160 |
| ff0 (`--mpcc-ki 0`) | 16.7 / 100 | 41.7 / 100 | 0.062 / 0.201 | 95-115 |
| int05 / int24 | 2.8 / 94.4, 0 / 0 | 2.8 / 94.4, 0 / 0 | 0.170 / 0.314, 29.6 / 35.8 | 104-139 |
| rate05 | 0 / 2.8 | 0 / 2.8 | 4.1 / 7.3 | 208-225 |
| nodepth / noblade | 19.4 / 94.4, 16.7 / 94.4 | 44.4 / 94.4, 38.9 / 94.4 | same as base | 87-106 |
| wl01, wl2, wq005, wq1, prog15, surfaceA | 5.6-19.4 / 94.4-100 | | | |

- With the tissue force, switching off the integral sag correction (ff0) or a longer MPC period (T02) helps;
  the original sag correction (int24) and the lower joint-rate limit (rate05) fail.
- Horizon N2 is ~7x cheaper than the base (N4) with similar results.
