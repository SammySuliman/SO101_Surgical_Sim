# Physical-arm inspection and pen-up experiments

## Wrist reference and local calibration

The Jetson test arm was recentered before the latest pen-up replay. Keep the
arm's alignment and calibration in their local locations. Build a fresh
preview after any reference change, since older previews are tied to a
different calibration. Resolve encoder range and continuity for each arm.

## Read-only inspection

Run on the Jetson from the project root:

```bash
source ~/venvs/lerobot/bin/activate
python hardware/read_arm.py --offline-check
python -m unittest discover -s hardware -p 'test_read_arm.py' -v
python hardware/read_arm.py
```

The default serial port is `/dev/ttyACM0`. Use `--port` to override it.
Use `--robot-id` to select the matching local calibration.
The default model is `hardware/so101_jetson/so101_model.json`.

The tool takes one snapshot and closes serial. It opens the motor bus directly;
it does not call the follower configuration or calibration routines. It sends
no configuration, torque, or position writes. Disconnect preserves the existing
torque state. Only one program may use the arm serial port at a time.

The Model rad column applies the operator-verified zero references and manual
joint-direction checks. Local values are stored in ignored `local_arm.json`.
The file is tied to the robot ID and the SHA-256 of its
saved calibration; a changed calibration stops the tool before opening serial.
The pen grip candidate is recorded separately and has not passed powered testing.

The predicted XYZ uses mapped model angles and the exported simulated scalpel
handle. It is not a measured physical pen position and must not command movement.

Check the operator-supplied first MPCC target against model limits and saved
encoder ranges without opening serial:

```bash
python hardware/read_arm.py --check-start
```

The report also appears after each live snapshot. It checks the wrist-roll
target against the saved encoder interval and rejects targets with no equivalent
angle inside that interval. The original MPCC model joint limits also apply.

Live reports compare the wrapped wrist target against the measured coordinate.
A difference of at least 180 degrees flags APPROACH BLOCKED. This conservative
seam check does not establish safe velocity, collisions, cable clearance, or
trajectory continuity. Offline reports leave approach status unchecked. The tool
remains read-only and cannot execute movement. Incoming measured model angles
remain unwrapped so coordinate-branch differences stay visible.

The offline check compares forward kinematics against eight recorded PhysX
poses. This verifies the export, not physical-arm accuracy. The export records
`so101_asset.usd` as a payload override; verify that it matches the working
simulation asset. Keep device calibration outside the repository in LeRobot's
local cache. Do not rerun calibration to align the model; measure an adapter
mapping separately.

## Slower simulation candidate

See the [project README](../README.md#sim-to-real-workflow) for the current
Script Editor simulation. The [older candidate](candidate/README.md) documents
the earlier pinned proposal.

## Pen-up stroke-2 replay with a wrist unwind

`dry_run.py` replays sampled position targets from the reviewed handoff ZIP;
it does not run the MPCC optimizer on hardware. The checked-in ZIP holds only
stroke-2 simulation times and joint targets. Default mode reads the current
pose, builds a retimed preview and closes the bus without writing motors.
The gripper keeps its existing holding target; it does not apply a new squeeze.
All targets are validated before execution. Calibration and mapping hashes must
match; a changed arm position or torque state invalidates the preview.

On the Jetson, from this repository root:

```bash
source ~/venvs/lerobot/bin/activate
python hardware/dry_run.py \
  --source hardware/data/stroke2_simulation_targets.zip \
  --output hardware/runtime/stroke2_preview
```

Use a fresh output directory for a new preview. Inspect `preview.json` and
`preview.csv`. The approach uses a slow rest-to-rest quintic time law. If an encoder crossing is present, each
stroke chunk slows to rest before that crossing; other joints then hold
while wrist roll traverses the long way to its equivalent angle. The stroke
resumes only after that segment. Proposed command limits are 5 degrees/s and
10 degrees/s² at 20 Hz; encoder quantization and actual tracking remain relevant.
There is no instantaneous wrapped position jump.

This full-turn unwind changes tool orientation and sweeps the mounted marker.
This tool does not establish collision clearance, cable clearance or paper
contact. Ensure the complete approach, stroke and unwind are in clear free
space, secure the base and have motor power immediately accessible. No contact
with a surface is permitted. The unmeasured marker geometry prevents a certified
physical tip clearance calculation. Do not use this program to draw on paper.

Only after reviewing the preview and confirming those conditions, execute it:

```bash
python hardware/dry_run.py \
  --source hardware/data/stroke2_simulation_targets.zip \
  --output hardware/runtime/stroke2_preview \
  --execute --confirm-clear-workspace
```

The runtime log records commanded and measured joint angles. Tracking error
above 5 degrees, a large measured jump, communication failure or excessive
scheduling delay stops progression and attempts to hold measured positions.
Ctrl+C invokes that same hold attempt. Torque remains enabled after completion
or a recoverable interruption. A hold attempt cannot guarantee stopping after a
communications fault: use the physical power disconnect if unsafe and support
the arm before removing power. Never manually force energized joints.

The complete approach and unwind have offline target validation only. A short
coordinated hardware test was smooth by operator observation but shoulder and
elbow remained about 3 degrees short of commanded targets. Encoder tracking evidence comes from the later recentered replay described below. Run tests with:

```bash
python -m unittest discover -s hardware -p 'test_*.py' -v
```

### Slower unwind and slightly tighter pen grip

Preview a repeat with only the unwind duration doubled and an additional 0.5
point of gripper closure on its 0–100 scale:

```bash
python hardware/dry_run.py \
  --source hardware/data/stroke2_simulation_targets.zip \
  --output hardware/runtime/stroke2_slow_unwind_02 \
  --unwind-time-scale 2 --gripper-close-by 0.5
```

The approach and stroke targets are unchanged; only the wrist unwind is retimed.
The actual approach starts from the newly measured pose. Gripper closure ramps
smoothly over two seconds and its target is preserved during the run and final
hold, including a recoverable interruption. The log includes commanded and
measured gripper percentages. This is a position target, not regulated grip force.
The 5-degree tracking-error stop remains unchanged. Slower unwinding is an
experiment and is not guaranteed to remove the prior tracking error.

As before, execute the validated preview only with `--execute
--confirm-clear-workspace`. The saved preview, rather than new timing/grip CLI
options, determines the executed sequence. Preserve existing preview directories.

With the current recentered reference, the supplied stroke has no crossing, so
no unwind or reversal is generated. The older unwind tests above describe the
previous encoder reference; their archived logs remain diagnostic history.

### Observed recentered pen-up completion

On 2026-12-17, the recentered stroke-2 pen-up replay completed every preview
sample without a tracking/fault stop or an unwind. An earlier preview was rejected before motion because the arm moved after the snapshot. The replay establishes
completion of the sampled joint command sequence only. Physical tool-path
accuracy, paper clearance/contact, and force control were not measured.
Holding torque remained enabled at completion. Preserve the runtime log for
tracking analysis; do not treat this as validation for paper-contact operation.

### Interpreting the replay video

The operator subsequently confirmed visible wrist rotation, but could not clearly
distinguish the stroke tracing. In the supplied stroke-2 simulation CSV, the tool
position spans 18.52 mm in X, 19.44 mm in Y, and 21.62 mm in Z. Its sampled path
length is approximately 56.85 mm. The logged hardware stroke phase lasted
287.09 seconds, giving an average simulated-tool travel speed of about 0.20 mm/s.
Such small, slow tip movement can be hard to notice in a wide video view even
when joint rotation is visible. These figures use the simulated tool coordinates;
they do not measure the actual marker tip or establish its contact with paper.

This is a plausible explanation for the video, not independent verification of
physical tracing accuracy. The runner replays exported MPCC joint targets rather
than planning a new path online. A fixed-camera close-up or measured marker trace
would provide stronger evidence of the physical path.
