# MPCC baseline reproduction (E11, M11) and planner-pose test (M2)

`eval/mpcc_baseline_headless.py` runs the team's **unmodified** `util/run_mpcc_in_isaac.py`
(`MPCCSession` + `SO101MPCC`, closed lap of `surface_path_drag_refit.json`, seed
`contour_drag_clearance_seed.csv`, 60 Hz physics, 9 s settle/integration warm-up, a solve every
6 physics steps = 0.1 s, horizon 4, 30 s lap) in a headless standalone Isaac Sim 6.2 app, instead
of the Script Editor. The only differences are the HandFrame pose it sets and the output folder.

```
python eval/mpcc_baseline_headless.py --pose old       # HandFrame = translate(0, -0.21, 0.0299), main @ 9a006cc
python eval/mpcc_baseline_headless.py --pose planner   # HandFrame = util/mpcc_data/placement_current.json
```

| Pose | Status | Contour error RMS / mean / max (mm) | Peak depth (mm, cap 0.0944) | Solve ms mean / median / p95 / max |
|---|---|---|---|---|
| old (the pose the seed was made for) | completed one lap (30 s, 1801 logged steps) | 0.0053 / 0.0047 / 0.0275 | 0.0139 | 17.6 / 15.0 / 26.4 / 60.8 (300 solves) |
| planner (`placement_current.json`) | **stopped** at s = 0.0889 by its own depth check | 0.4172 / 0.3227 / 1.1964 | 0.0742 at the stop (check limit uses the full scalpel mesh) | 18.3 / 15.3 / 29.4 / 45.2 (27 solves) |

- **E11:** the old-pose run reproduces the reported baseline: peak depth 0.0138 mm in the
  preliminary report (`Report/main.tex`, line 395), 0.0139 mm here, and the lap completes.
- **M2:** at the planner's hand pose the seed is 161 mm off, so the runner relocates it
  (`regenerate_seed`, 71 s). Branch 13 is the only one that passes, and the lap then stops at
  8.9 % progress: the measured depth check (tip + scalpel mesh vs. the cap) rejects the state. The
  closed-lap design does not carry over to the planner pose. This is why the per-stroke MPCC
  (`util/so101_mpcc_stroke.py`, M3–M8) was written.
- `mpcc_run_*.csv` are the runner's own history columns: time_s, progress, tip_error_mm,
  tip_signed_distance_mm, body_cap_pass, solver_time_ms.
- Machine: Windows 11, RTX 4090 host, CPU PhysX. PPO training was running on the same machine.
