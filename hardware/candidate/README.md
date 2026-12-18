# Historical SO-101 slower simulation candidate

This archived overlay predates the current [Script Editor runner](../../README.md#sim-to-real-workflow). Use it with its pinned source snapshot.

This bundle is a simulation experiment, not a motor runner. It preserves the
benchmark source and installs changed files into a separate copy. Its base is
integration commit `29055f30dd73e782cba95f5fd1202b0e61993f50`.

## Changes

Only `--hardware-candidate` enables the following behavior:

- Reference progression is 0.25 times the baseline rate (0.75 mm/s versus 3 mm/s).
- Tracker progression and the episode timeout scale with the slower reference.
- Proposed joint command speed is 0.25 rad/s; proposed acceleration is 0.5 rad/s².
  These are starting values for simulation, not verified SO-101 hardware ratings.
- Optimizer intervals include acceleration constraints. Every returned optimizer
  result is checked against its bounds and linear constraints, including maxiter.
- Invalid plans abort instead of relaxing blade constraints or falling back.
- Final position commands, after interpolation and compensation, are checked for
  finite values, position limits, velocity and acceleration. Violations abort;
  the candidate does not clip commands into a different drawing path.
- Feed-forward velocity targets use the finite difference of the final command.

Without the flag, the original benchmark timing and constraint behavior remain.
The extra speed limits and guard do not prove continuous-time collision or depth
safety. The candidate must be rerun in Isaac Sim and its tracking/depth results
reviewed. Measured velocities and per-tick targets should be inspected too.

## On the simulation computer

Use a complete integration checkout with the original scene, assets and path
NPZ files. The exact `surface_path` path file that generated the supplied CSV
must be present; a CSV alone cannot reproduce the controller's reference.
The installer verifies the four changed source files by hash and refuses a
mismatch. It does not switch branches, fetch Git data or change the source.

From an environment with Python, NumPy and SciPy:

```bash
python /path/to/candidate/test_candidate.py -v
python /path/to/candidate/install_candidate.py \
  /path/to/SO101_Surgical_Sim \
  /path/to/SO101_Surgical_Sim_hardware_candidate
```

Activate the existing Isaac Sim environment, then from the new candidate folder:

```bash
python eval/sim_runner.py \
  --controller mpcc --scenario S1 --depth A --shape surface_path \
  --hardware-candidate --hardware-speed-scale 0.25 \
  --hardware-qdot 0.25 --hardware-qdd 0.5 \
  --out results/hardware_candidate/mpcc_slow.csv
```

Match any other original run flags, path file, placement and tissue configuration
before comparing results. Do not rerun with another path silently if surface_path
is missing. Optional `--viewer --realtime` enables the existing viewing mode.
A rate/acceleration rejection is useful diagnostic output, not a successful lap.
Send the log and per-episode CSV along with the target CSV for the next review.

## Offline timing audit (Jetson or simulation computer)

```bash
python /path/to/candidate/audit_csv.py /path/to/mpcc.csv
```

For the supplied CSV and the proposed limits, uniformly slowing the sampled
commands would require at least about 88.27 times duration for stroke 1 and
11.05 times for stroke 2. These estimates preserve existing discontinuities;
replanning with bounded motion is preferable. Neither estimate fixes the two
wrist encoder wrap crossings identified previously.

## Remaining physical deployment work

This bundle does not change motor calibration, encoder origin, or wrist wrapping.
It does not generate a physical approach or pen-lift transition: the evaluation
runner still resets each simulated episode. These resets cannot be replayed on
hardware. The measured pen tip and physical drawing surface are also still
missing. Resolve wrist continuity, approach/transition geometry, tracking and
contact before any physical execution. No physical movement is authorized by
running this simulation bundle.
