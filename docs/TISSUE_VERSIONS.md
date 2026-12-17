# Tissue force versions: what was tried and how each one did

Every version is kept as a parameter file in `rl/so101_incision/tissue_versions/`. The current default is
`rl/so101_incision/tissue_params.json`. To go back to any version without changing code:

- Isaac Lab (training, `rl/analysis/eval_isaaclab.py`): `STAGE_A2_TISSUE_PARAMS=~/SO101_Surgical_Sim/rl/so101_incision/tissue_versions/v2.json`
- Evaluation runner: `eval/sim_runner.py ... --tissue-params rl/so101_incision/tissue_versions/v2.json`
- Or make it the default: copy the file over `rl/so101_incision/tissue_params.json` (then re-copy the package to Isaac Lab).

All versions share the strengths (placeholders): push-out 200 N/m, drag 300 N/m of depth + 20 N·s/m, about 0.1 N at
Depth A and 0.4 N at Depth B. The PPO models below are only valid for the version they were trained on.

| Version | Force law | Commit | Result |
|---|---|---|---|
| v1 | drag follows the raw tip velocity, speed terms unbounded | 521d171 | **Broken.** Isaac Lab, old band model: 24.6 N spikes, RMS error 53.6 mm. |
| v2 | v1 + speed terms capped at 5 mm/s | aa137bb | **Good for PPO in Isaac Lab, but buzzes in the eval runner.** Isaac Lab check (64 eps, factor 1): band_tissue 0.32 mm RMS, 99.6 % within cap, 96.8 % in band; deep_tissue 0.41 mm, 100 % within cap, 99.1 % in band. But in the eval runner the tip buzzes (~50 Hz): MPCC median tip speed 42 mm/s vs 3.8 mm/s without force, RMS 0.86 mm vs 0.09 mm; PPO deep_tissue 0.49 mm (7 mm/s). Models: `rl/checkpoints/v3_realistic/band_tissue`, `deep_tissue` (trained on v2). |
| v3 | v2 + tip velocity low-pass filtered over 0.1 s | 6eb1152 | **Worse.** Eval runner: MPCC 2.36 mm RMS, median tip speed 156 mm/s; deep_tissue (v2-trained) fails (78 mm). |
| v4 | position only: drag against the path heading at the nominal 3 mm/s, no velocity | 7a87988 | **Best for the shared evaluation (current default).** Eval runner, S1 Depth B, stroke 1: MPCC with its tissue feed-forward 0.235 mm RMS, max depth 1.130 mm, bevel 9.1 deg, median tip speed 10.5 mm/s (p95 54; no force: 0.093 mm, 3.8 mm/s); MPCC without feed-forward 2.27 mm (the feed-forward now matters); old deep PPO model (never trained with force) 0.436 mm, but max depth 2.53 mm past the 1.5 mm cap. PPO retrained on v4 (3000 it each from band/model_13198 and deep/model_18197, ~21 min each on the RTX 5090; end-of-training stats, all 41 shapes, random tissue factor 0.5-1.5): band_tissue_v4 96.3 % strokes completed, RMS 0.42 mm, 95.2 % within cap, 90.6 % in band (1.7 % bevel_exceeded); deep_tissue_v4 99.2 % completed, RMS 0.51 mm, 99.9 % within cap, 98.6 % in band. Models: rl/checkpoints/v3_realistic/band_tissue_v4, deep_tissue_v4. Checks of these models with force on (factor 1), policy.pt/onnx exported next to the checkpoints: Isaac Lab, 64 eps on stage_a_path: band_tissue_v4 0.41 mm RMS, 99.6 % within cap, 98.2 % in band, max depth 0.106 mm (v2 band_tissue on v2: 0.32 mm, 97.1 %, 0.147 mm); deep_tissue_v4 0.50 mm RMS, 100 % within cap, 99.9 % in band, max depth 1.36 mm. Eval runner, S1 stroke 1: PPO Depth A (band_tissue_v4) 0.452 mm RMS, max depth 0.0815 mm, 96.0 % in band, bevel 6.1 deg; PPO Depth B (deep_tissue_v4) 0.521 mm, max depth 1.356 mm, 99.9 % in band, bevel 6.3 deg; MPCC Depth A 0.076 mm, max depth 0.0883 mm, 99.7 % in band, bevel 7.9 deg. Results: results/tissue_check/*_v4_f1*, results/eval_smoke/*_v4*. Filter-trained variants (STAGE_A2_SAFETY=1 in training, 3000 it from band_tissue_v4 / deep_tissue_v4, ~28 min each; rl/checkpoints/v3_realistic/{band,deep}_tissue_v4_safe), Isaac Lab check with the filter on, 64 eps: Depth A trained-with-filter 100 % success, 0.50 mm RMS, 100 % within cap, max depth 0.078 mm, vs no filter 42 % / 0.41 mm / 0.106 mm and filter at test time only 42 % / 0.81 mm / 94 % within cap / 1.83 mm (bevel 18 deg); Depth B all three 100 % success, trained-with-filter 0.46 mm RMS, max depth 1.26 mm. Eval runner S1 stroke 1 with the filter: A 0.538 mm, max depth 0.0772 mm; B 0.525 mm, 1.255 mm. |

Reference without force (eval runner, S1 Depth B, stroke 1): MPCC 0.093 mm RMS, tip speed 3.8 mm/s; PPO old deep
model fine in Isaac Lab (0.42 mm, 100 % within cap).

Update this table whenever a version is tested.
