# Development runs behind the evaluation settings

These are the runs that set the evaluation defaults in `docs/EVALUATION.md`. All of them are S1, Depth A,
stroke 1 (`rl/stage_a_path.npz`), run with `eval/sim_runner.py`. Each run's `.json` holds its arguments.
Runs made before an option existed have no entry for it; the earlier behaviour then applies:

- physics: the scene's own `/PhysicsScene`, with no PhysX attributes authored;
- MPCC sag correction: integral, 2.4/s;
- settle: none.

## 1. Physics settings (`hold/`, `port_validation/`)

| Run | Physics | Settle | What it shows |
|---|---|---|---|
| `hold/hold` | scene | 0 s | Holding the reset targets, the tip moves 0.96 mm in the first 40 ms (peak depth 0.26 mm), then stays still. The joint velocities never settle: −0.088 rad/s shoulder lift on an arm that does not move |
| `hold/hold2` | scene | 2 s | Once settled, the hold is steady (depth −0.052 mm), but the velocity readings stay wrong |
| `hold/hold_il` | Isaac Lab PhysxCfg | 0 s | No kick (RMS 0.039 mm, depth ≤ 0.018 mm). Velocities ~0.004 rad/s, decaying to 0 |
| `port_validation/ppoA_settle0`, `ppoA_settle2` | scene | 0 / 2 s | The PPO port (stage-A checkpoint 1600) diverges from Isaac Lab: stroke 1 progress 0.439, RMS 5.48 mm. Isaac Lab gives 0.647 and 2.27 mm |
| `port_validation/ppoA_il0`, `ppoA_il2` | Isaac Lab PhysxCfg | 0 / 2 s | **Exact match with Isaac Lab:** stroke 1 0.647 / 2.270 mm / 8.64°, stroke 2 0.749 / 1.982 mm / 17.95° |
| `port_validation/dump_*.txt` | | | Observation and action dumps: identical at step 0, apart at step 1 in the joint velocities only (phantom velocities) |

The cause: the scene authors no PhysX scene attributes, so `enableExternalForcesEveryIteration` is off.
Under TGS, gravity is then applied once per step instead of every position iteration. Isaac Lab writes it
on, along with stabilization off and the other `PhysxCfg` defaults. The runner now writes those defaults
(`align_physics_scene`, `--physics-settings isaaclab`, default). The kick was the same on CPU and GPU, with or
without self-collisions, and with any write order. Probe scripts were not kept.

## 2. MPCC sag correction (`mpcc_inner_loop/`)

| Run | Physics | Sag handling | Settle | RMS contour | Max depth | In band | Max bevel |
|---|---|---|---|---|---|---|---|
| `int24` | scene | integral 2.4/s (original runner) | 2 s | 20.13 mm | 0.588 mm | 35.4 % | 31.7° |
| `nom` | scene | integral 2.4/s, solves from the nominal state | 0 | 19.87 mm | | | |
| `damp` | scene | integral 2.4/s + joint damping ζ = 0.7 | 0 | 3.75 mm (diverged at 4 s) | | | |
| `nomdamp` | scene | nominal + damping | 0 | 3.78 mm | | | |
| `ki05` | scene | integral 0.5/s | 0 | 0.12 mm | 0.28 mm (start kick) | | |
| `int05` | scene | integral 0.5/s | 2 s | 0.111 mm | 0.068 mm | 59.9 % | 7.96° |
| `ff0` | scene | gravity feed-forward τ_g/k, no integral | 2 s | 0.137 mm | 0.059 mm | 44.3 % | 7.95° |
| `ff05` | scene | feed-forward + integral 0.5/s | 2 s | 0.089 mm | 0.073 mm | 74.3 % | 7.96° |
| `il_int24` | Isaac Lab | integral 2.4/s | 2 s | 21.96 mm | | | |
| `il_int05` | Isaac Lab | integral 0.5/s | 2 s | 0.104 mm | 0.089 mm | 65.5 % | |
| `il_ff05` | Isaac Lab | **feed-forward + integral 0.5/s (default)** | 2 s | **0.082 mm** | **0.072 mm** | **75.9 %** | 7.96° |

These numbers come from the runner's own summary (tracker contour error and tangent-plane depth).
`eval/analyze.py` recomputes the final results with the continuous contour error and the exact SDF.

Why 2.4/s fails: the shoulder pan has stiffness 17.7 N·m/rad, damping 0.007 N·m·s/rad and inertia
0.0122 kg·m², so its natural frequency is 6 Hz with damping ratio ≈ 0.008. A correction that integrates the
tracking error at 2.4/s, updated every 0.1 s solve and interpolated in between, puts energy into that
nearly undamped mode. The pan error grows to 0.09 rad, joint speed peaks at 10 rad/s, and the error
reaches 20 mm. The same correction completed the original MPCC test at the old hand pose
(`results/mpcc_baseline`); that run logs no joint angles, so why the mode stayed quiet there was not checked.
At the planner pose the pan travels 0.08 rad per stroke (`il_ff05`). Feed-forward of the gravity torque divided by the stiffness removes most of the sag
before any feedback acts; a slow integral (0.5/s) removes the rest.
