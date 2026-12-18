# SO101 Surgical Sim: Robotic-Assisted Hand Incision in Simulation

An SO-101 arm in Isaac Sim 6.2 follows a contour drawn with the mouse on a simulated hand. The current prototype fits the stroke in the hand's coordinate frame and uses a moving-reference Model Predictive Contouring Control (MR-MPCC) variant to guide the scalpel. It monitors simulated penetration depth at the tool tip and across the scalpel mesh. Cutting, tissue removal, and the planned Isaac Lab / PPO comparison remain future work.

![Scene layout](docs/figures/scene_layout.png)

---

## Repository structure

```
SO101_Surgical_Sim/
├── so101_surgical_sim.usd        # The scene: robot, table, hand, scalpel, floor, light
├── surface_path.npy              # Legacy ellipse in an older world frame
├── surface_path.json             # Latest editor export with raw drag samples
├── assets/
│   ├── hand/
│   │   ├── hand_base_mesh.usd    # Hand model used in the scene
│   │   ├── hand_base_mesh.obj    # Source mesh the .usd was converted from (not loaded by the scene)
│   │   ├── hand_base_mesh.mtl    # Material for the .obj
│   │   ├── scalpel.usd           # Scalpel model used in the scene
│   │   ├── scalpel.obj           # Source mesh (not loaded by the scene)
│   │   └── scalpel.mtl           # Material for the .obj
│   ├── Hand.usd                  # Second, low-poly hand model (not used in the scene)
│   └── Hand.obj                  # Its source mesh
├── util/
│   ├── surface_path_editor.py    # Drag, preview, simplify, and export a contour
│   ├── run_mpcc_in_isaac.py       # Script Editor entry point for the controller
│   ├── mpcc_data/                # Validated reference and matching joint warm start
│   ├── plan_placement.py         # Hand placement planner (contour -> HandFrame pose + strokes)
│   ├── prepare_contour.py        # plan -> apply -> RL data, in one command
│   └── …                         # Controller, geometry, kinematics, and validation utilities
├── rl/                           # Isaac Lab PPO tasks (stage A); see rl/README.md
├── References/                   # MR-MPCC paper and related literature
└── docs/
    ├── SIMULATION.md             # Detailed description of the scene, assets and coordinate frames
    └── figures/                  # Figures used in the docs
```

The **robot** (SO-101) and the **table** are not stored in this repo. The scene loads them from NVIDIA's Isaac Sim asset server when you open it, so you need an internet connection.

For what each asset is, how it is placed and which coordinate frames exist, see **[docs/SIMULATION.md](docs/SIMULATION.md)**.

---

## Requirements

| | Minimum listed by NVIDIA for Isaac Sim 6.2 |
|---|---|
| OS | Ubuntu 22.04 / 24.04, or Windows 11 |
| GPU | NVIDIA RTX GPU (GeForce RTX 4080 or better), 16 GB VRAM |
| Driver | Linux 595.58.03 or newer · Windows 595.97 or newer |
| CPU / RAM / disk | Intel Core i7 (7th gen) or AMD Ryzen 5, 4 cores · 32 GB RAM · 50 GB SSD |
| Python | 3.12 (pip installation) |
| Network | Internet access to `omniverse-content-production.s3-us-west-2.amazonaws.com` (robot and table assets) |

The Linux setup below has been tested on Ubuntu 26.04.1 with a GeForce RTX 3080 Laptop GPU (8 GB) and driver 615.71.09. Isaac Sim 6.2 loads the scene on this setup, even though it is below NVIDIA's listed minimum and not an officially supported OS. Expect to need a stronger GPU for PPO training with many parallel environments.

Source: [Isaac Sim 6.2 requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html).

---

## Setup: Linux (Ubuntu)

### 1. Check your system

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv   # GPU, VRAM, driver
lsb_release -ds                                                         # Ubuntu version
ldd --version | head -1                                                 # glibc: must be 2.35 or newer
```

If the driver is older than 595.58.03, update it before continuing.

### 2. Create a Python 3.12 environment

These commands use [uv](https://docs.astral.sh/uv/), which can install Python 3.12 even if your system Python is a different version.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# open a new terminal so that `uv` is on your PATH

uv venv --python 3.12 --seed ~/env_isaacsim
source ~/env_isaacsim/bin/activate
pip install --upgrade pip
```

<details>
<summary>Alternative: conda</summary>

```bash
conda create -n env_isaacsim python=3.12
conda activate env_isaacsim
pip install --upgrade pip
```

NVIDIA notes that conda environments may need a newer `libstdc++` (CXXABI_1.3.15). Check with
`strings /usr/lib/x86_64-linux-gnu/libstdc++.so.6 | grep CXXABI`. If it's missing, fix it with `sudo apt-get install gcc-13` or `conda install -c conda-forge "libstdcxx-ng>=13"`.
</details>

### 3. Install PyTorch and Isaac Sim

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128          # CUDA 12 build
# (CUDA 13 build instead: --index-url https://download.pytorch.org/whl/cu130)

pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

The Isaac Sim download is large and takes a while.

### 4. Accept the EULA

```bash
export OMNI_KIT_ACCEPT_EULA=YES
echo 'export OMNI_KIT_ACCEPT_EULA=YES' >> ~/.bashrc     # optional: keep it for future terminals
```

### 5. Verify the installation

```bash
pip show isaacsim                              # should show version 6.2.0.0
isaacsim isaacsim.exp.compatibility_check      # checks GPU, driver, RAM, OS; warnings about VRAM are expected on 8 GB cards
```

### 6. Get the repository

```bash
git clone https://github.com/SammySuliman/SO101_Surgical_Sim.git
cd SO101_Surgical_Sim
```

---

## Setup: Windows 11

> The Windows steps follow NVIDIA's pip installation guide but haven't been tested by the team yet.

Use **PowerShell** unless noted.

### 1. Check your system

```powershell
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```

The driver must be 595.97 or newer.

### 2. Enable long path support

NVIDIA notes the installation can fail without Windows long path support. Run this in an **administrator** PowerShell, then reboot:

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```

### 3. Create a Python 3.12 environment

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# open a new PowerShell window so that `uv` is on your PATH

uv venv --python 3.12 --seed env_isaacsim
env_isaacsim\Scripts\Activate.ps1          # in cmd.exe: env_isaacsim\Scripts\activate
pip install --upgrade pip
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
If you already have Python 3.12 installed, `py -3.12 -m venv env_isaacsim` works instead of `uv venv`. So does conda:
`conda create -n env_isaacsim python=3.12` followed by `conda activate env_isaacsim`.

### 4. Install PyTorch and Isaac Sim

```powershell
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

### 5. Accept the EULA

```powershell
$env:OMNI_KIT_ACCEPT_EULA = "YES"          # in cmd.exe: set OMNI_KIT_ACCEPT_EULA=YES
```

### 6. Verify and get the repository

```powershell
pip show isaacsim
isaacsim isaacsim.exp.compatibility_check
git clone https://github.com/SammySuliman/SO101_Surgical_Sim.git
cd SO101_Surgical_Sim
```

---

## Running the simulation

1. **Start Isaac Sim** from a terminal with the environment active:

   ```bash
   source ~/env_isaacsim/bin/activate        # Windows: env_isaacsim\Scripts\Activate.ps1
   export OMNI_KIT_ACCEPT_EULA=YES           # Windows: $env:OMNI_KIT_ACCEPT_EULA = "YES"
   isaacsim
   ```

   The first launch is slow because Isaac Sim downloads extensions and builds its shader cache.

2. **Open the scene:** go to **File → Open** and select `so101_surgical_sim.usd` in the repository root. Keep the `assets/` folder next to it, because the hand and scalpel are loaded from there by relative path.

3. **Wait for the robot and table to stream in** from NVIDIA's asset server. If either is missing, check your internet connection and look for failed `https://` loads in **Window → Console**.

4. **Find your way around.** Select a prim in the **Stage** panel (for example `/World/HandFrame`) and press **F** in the viewport to frame it.

5. **Run physics:** press **Play** (▶ in the left toolbar). Physics then places the arm according to its joint values, which are all 0 at start. **Stop** (■) returns the scene to its saved state.

6. **Check positions (optional):** open **Window → Script Editor**, load `util/scene_report.py` and run it. It prints the world-space bounding boxes of the table, robot, hand, scalpel and floor, the origins of the main frames, the robot link positions, and every prim with physics. It also saves this as `scene_report.txt` next to the scene file. [docs/SIMULATION.md](docs/SIMULATION.md#checking-the-scene) lists the values you should see.

**Isaac Lab** is only needed for the PPO part. Install it once that work starts, using the Isaac Lab release paired with Isaac Sim 6.2. Check NVIDIA's compatibility table, because mismatched versions are a common cause of failures.

---

## Draw a path on the hand

1. Open `so101_surgical_sim.usd` and frame the hand in the viewport. You can draw with physics stopped.
2. Go to **Window → Script Editor → File → Open**, open [`util/surface_path_editor.py`](util/surface_path_editor.py), and click **Run**.
3. Enable drawing, then hold the left mouse button and drag across the visible hand. A live stroke follows the sampled surface. On release, orange markers show the points kept by Douglas–Peucker. The **Simplify tolerance** is in millimetres. Use **Re-simplify** to change it without redrawing, or **Undo** to restore the previous stroke.
4. Click **Close loop**, then **Save / Export JSON**. Pick a new filename for each drawing you want to keep. The v2 JSON stores `raw_points`, the ordered drag samples, and `points`, the reduced set of anchors. Both are XYZ in metres in `/World/HandFrame`. The preview follows the hand when that frame moves.

The editor previews a polyline. [`util/contour_reference.py`](util/contour_reference.py) builds a periodic cubic spline from the saved anchors for the controller. For the bundled ellipse, we sampled the full stroke more densely, projected those samples onto the hand mesh, and fit the spline through the projected anchors. A separate stroke-fidelity check measures how far the spline departs from the full drawing in either direction.

## Hand placement and the RL task (two strokes)

The hand's pose is no longer fixed by hand. `util/plan_placement.py` takes a contour and finds the HandFrame pose from which the 5-DoF arm can make the agreed cut:
- two strokes, both from apex A to apex B;
- blade square to the skin (bevel ≤ 10°);
- edge leading;
- lean ≤ 30°.

The planned pose also satisfies the table, support and forearm-clearance rules. One command, from a contour to everything RL needs (numpy, scipy and usd-core; no Isaac):

```bash
python util/prepare_contour.py util/mpcc_data/surface_path_drag_refit.json
```

This writes:
- `util/mpcc_data/placement_current.json`;
- the HandFrame in `so101_surgical_sim.usd`;
- `rl/stage_a_path.npz`;
- `rl/assets/hand_placed.usda`.

Then check the placement in Isaac Sim with `python util/check_placement_in_isaac.py`, and train the Isaac Lab task `IsaacContrib-Incision-StageA-TwoStroke-SO101` as described in **[rl/README.md](rl/README.md)**. Planner details, results and the 5-DoF limitation are in [docs/SIMULATION.md](docs/SIMULATION.md#hand-placement-planner).

> The scene now uses the planned hand pose. The MR-MPCC runner and its warm start below were made for the original pose, (0, −0.210, 0.0299) m with no rotation. To reproduce them, restore that pose on `/World/HandFrame` first, for example from `git show main:so101_surgical_sim.usd`.

## Play the integrated two-stroke MPCC demo in Script Editor

Open `so101_surgical_sim.usd` from this checkout and wait for the payloads to load. In **Window → Script Editor → File → Open**, open [`util/run_two_stroke_mpcc_in_isaac.py`](util/run_two_stroke_mpcc_in_isaac.py) and click **Run** to open the demo panel.

- Choose **Run bundled demo** to run both nominal strokes.
- To use your own contour, close and export it in the surface path editor. In the demo panel, click **Browse**, select the JSON, then click **Prepare and run JSON**. The placement planner runs in the background and saves its output in a temporary run folder. When it finds a feasible placement, the demo uses it for both strokes with tissue resistance enabled. If planning fails, the panel reports the reason.

The runner prints the CSV log path in Script Editor and stops the timeline after the second stroke. Press **Stop** to end playback early. To frame the action, select `/World/HandFrame` in the Stage panel and press **F** with the cursor over the viewport.

## Run MR-MPCC in Isaac Sim

Use the bundled ellipse for the first run. The runner loads [the fitted reference](util/mpcc_data/surface_path_drag_refit.json) and [the depth-checked joint warm start](util/mpcc_data/contour_drag_clearance_seed.csv) from `util/mpcc_data/`.

1. Open the saved `so101_surgical_sim.usd` from this checkout. Wait for the robot and table payloads to load. For the bundled test, keep the hand in its saved pose and use **CPU PhysX at 60 Hz**. The display can still use RTX.
2. Press **Play**. In **Window → Script Editor → File → Open**, open [`util/run_mpcc_in_isaac.py`](util/run_mpcc_in_isaac.py). Select that tab and click **Run** once. The runner waits for physics and attaches to the active USD stage. It loads the optimizer module automatically.
3. The runner sets the simulated arm directly to the first joint pose and gives the drives nine simulation seconds to settle. Watch the Script Editor output for progress. The default lap takes about 30 simulation seconds and pauses automatically on completion. Use **Stop** to end the run early and save the log.
4. Read the CSV path printed in Script Editor. Logs are written to `so101_mpcc_runs/` in the OS temporary directory. The CSV records progress, tip tracking error, signed tip distance in millimetres, the full-mesh depth verdict, and solve time. Negative signed distance means the tip is inside the hand.

The editable settings at the top of the runner include `ENABLE_DEPTH_CAP`, `MAX_DEPTH_MM` (default **0.0944 mm**), and `LAP_SECONDS` (default **30**). Keep those defaults when reproducing the baseline. If Isaac Sim still has an older copy of the runner open, reopen the file from disk.

### Run with a different user-drawn path

The current runner accepts a **matched pair** consisting of a closed spline-input JSON and a closed joint warm-start CSV for that spline and hand placement. Preparing a new pair is currently manual.

1. Draw, close, and export a new stroke as described above. Keep the original v2 JSON so the fidelity check has the full stroke.
2. Fit a periodic spline using the drawn anchors. Check its two-way deviation from the raw stroke and check its signed distance to the hand. If it misses the stroke or dips too deep, add surface samples in the affected spans and refit. For the bundled ellipse, we obtained those extra samples by projecting a denser sampling of the raw polyline to its nearest points on the hand mesh. The repository includes the spline loader and checkers. That mesh-guided refit is still a separate preparation step.
3. Generate a joint warm start for the fitted contour with `check_contour_reachability.py --csv`. This initial IK checks tip reachability, continuity, and joint limits. Check the **whole scalpel mesh** for the new joint trajectory and adjust the posture wherever the tip fits but the tool body exceeds the cap. The bundled warm start includes that extra clearance work. The reachability CLI alone does not do it.
4. Put the fitted JSON and validated warm-start CSV in `util/mpcc_data/`. In your runner tab, change the two filenames in `ContourReference.from_json(...)` and `load_joint_seed(...)` to the new pair. Keep the bundled pair for regression tests. The JSON needs closed hand-local points in metres. The CSV uses the same header as the bundled seed, five joint angles in radians, and progress from 0 to 1 with identical first and last joint angles.
5. Run the controller with the chosen hand pose. The runner checks whether the supplied seed still matches the contour. If it does not, the runner attempts to generate and validate a replacement before commanding the starting pose.

### Reposition the hand before a run

1. Stop the timeline and move or rotate the `/World/HandFrame` prim. This carries the hand surface and the contour together.
2. Press **Play** and rerun `util/run_mpcc_in_isaac.py`. If the old seed misses the contour, the runner uses the live `HandFrame` to solve IK around the same loop. It checks closure, joint limits, rates, sampled tip tracking error, and full-tool depth at sampled poses when the depth cap is enabled.
3. A successful replan prints the path to a `relocated_seed_*.csv` in the OS temporary directory. The current run uses the new seed automatically. If no tested branch passes, the runner reports the failure before commanding the arm to the start. Keep the hand fixed during the lap and rerun after repositioning it again.

This replan covers the contour loop. The runner still initializes directly at the first joint pose, so the approach from a resting pose remains a separate task.

### Run the offline checks

Run the following commands from the repository root in a Python environment with NumPy, SciPy, and OpenUSD (`pxr`). Isaac Sim's Python can be used when its USD modules are on the Python path. The quick import check below confirms that the terminal environment can run these tools. Replace the contour and stroke filenames to test another drawing.

```bash
python -c "import numpy, scipy; from pxr import Usd"
python util/contour_reference.py util/mpcc_data/surface_path_drag_refit.json
python util/check_stroke_fidelity.py surface_path.json --spline util/mpcc_data/surface_path_drag_refit.json
python util/check_contour_surface.py so101_surgical_sim.usd util/mpcc_data/surface_path_drag_refit.json
python util/hand_signed_distance.py so101_surgical_sim.usd util/mpcc_data/surface_path_drag_refit.json --max-depth-mm 0.0944
python util/check_contour_reachability.py so101_surgical_sim.usd util/mpcc_data/surface_path_drag_refit.json --csv candidate_ik.csv
```

If the reachability tool's USD resolver cannot load the remote SO-101 payload, pass `--robot-payload /path/to/so101_new_calib.usd` with the matching NVIDIA configuration layers alongside it. `candidate_ik.csv` is a position-only candidate, so keep it separate from the bundled clearance-checked seed.

The FK validator runs separately in Kit with PhysX. In a Linux standalone Isaac Sim installation, set the following two paths and run:

```bash
ISAAC_ROOT=/path/to/isaacsim-6.2.0
REPO_ROOT=/path/to/SO101_Surgical_Sim
"$ISAAC_ROOT/kit/kit" "$REPO_ROOT/util/so101_fk_validation.kit" \
  --ext-folder "$ISAAC_ROOT/exts" --ext-folder "$ISAAC_ROOT/extscache" \
  --ext-folder "$ISAAC_ROOT/kit/extsPhysics" --ext-folder "$ISAAC_ROOT/kit/extscore" \
  --ext-folder "$ISAAC_ROOT/kit/exts" --no-window \
  --exec "$REPO_ROOT/util/validate_so101_kinematics.py $REPO_ROOT/so101_surgical_sim.usd"
```

The validator opens a separate stage, sets test joint states, and compares predicted tool-tip positions with poses derived from PhysX link transforms. It requires the robot payload to resolve.

## How the controller works

The controller adapts the paper's moving-reference idea by defining the contour in the hand frame and evaluating tracking errors there. The paper uses a task-space optimizer that commands Cartesian twist, followed by a joint-space QP. Our five-joint variant optimizes the arm joints directly using the scene's forward kinematics. It has no prescribed orientation trajectory. The depth constraints and a small posture cost toward the validated IK branch guide the optimizer's choice of posture. [MR-MPCC for Robotic Manipulator Tracking under Moving Reference Frames](References/MR-MPCC%20for%20Robotic%20Manipulator%20Tracking%20under%20Moving%20Reference%20Frames.pdf)

- **State and inputs.** The state is five joint angles and a virtual progress value \(s\), with one lap running from 0 to 1. The control inputs are joint-position increments and forward progress increments. The implementation optimizes future states and bounds their differences, which gives those increments.
- **Cost.** Penalize contour error perpendicular to the local path tangent, lag error along it, and joint motion. Reward forward progress. The runner reads measured joint positions and refreshes the `HandFrame` transform before each solve, holding that transform fixed across the prediction horizon.
- **Depth.** The signed distance field returns positive distances outside the hand and negative distances inside. The optional cap requires \(\phi_H(p) \ge -d_{\max}\). The solver uses local SDF linearizations at the tip and selected scalpel points. A separate conservative check uses the full scalpel mesh at the first planned target and at every recorded physics step during the lap. The **0.0944 mm** default is based on reported mean epidermal thickness on the back of the hand and serves as a simulation parameter. [Epidermal thickness reference, Table 2](https://refubium.fu-berlin.de/bitstream/handle/fub188/47054/2022_Lintzeri_etal.pdf?isAllowed=y&sequence=1#page=4)
- **Execution.** SciPy SLSQP replans every six physics steps (10 Hz at 60 Hz physics), over a four-step horizon. The runner executes the first interval and uses joint feedback and velocity targets at 60 Hz. It pauses on a failed solve, lack of forward progress, or a failed depth check with the cap enabled.

## Validation so far

| Check | Result for the stationary-hand baseline |
|---|---|
| Stroke fidelity | The drag export has 120 raw samples and 32 reduced points. The spline through the reduced points deviated by about 1.79 mm. The 164-anchor mesh-guided refit bounded two-way deviation by 0.0782 mm against a 0.25 mm tolerance. |
| Reference depth | The refitted spline's inward depth was bounded by 0.0135 mm. Stroke-fidelity tolerance and inward depth are separate checks. |
| SDF and forward kinematics | The welded hand mesh was closed and consistently oriented. SDF signs matched an independent ray test at 240 of 240 points. Forward kinematics agreed with PhysX within 0.000131 mm across 13 joint configurations. |
| Kinematic tool clearance | A posture-adjusted joint loop stayed within all five joint limits and passed the full-scalpel depth check between waypoints. The first position-only solution exceeded the cap on the scalpel body. |
| PhysX drive replay | Position-target-only laps exceeded the cap at 10, 30, and 90 seconds per lap. With feedback and velocity targets, the 30- and 90-second replays passed at every recorded step. The corrected 10-second replay passed at the tip and exceeded the cap on the scalpel mesh. |
| MR-MPCC in the GUI | A complete 30-second lap passed the full-scalpel check at all 1,801 recorded poses. Peak measured inward tip depth was 0.0138 mm. The body is logged as a pass/fail verdict. |

The current tool USD shows the scalpel handle, with `tool_tip` marking its far end. The rigid hand mesh has no tissue layers or cutting model. The live run verified tracking during the recorded lap with the hand fixed. The approach, settling phase, motion between recorded physics steps, and tracking during hand motion still need validation.

## Utility files

| File | Purpose and how to use it |
|---|---|
| [`surface_path_editor.py`](util/surface_path_editor.py) | Run in Script Editor to draw, preview, simplify, save, and load hand-local contours. |
| [`contour_reference.py`](util/contour_reference.py) | Loads closed JSON anchors as a periodic cubic spline with position and tangent queries. Run from the terminal to inspect a reference. |
| [`check_stroke_fidelity.py`](util/check_stroke_fidelity.py) | Terminal check for two-way deviation between the full drag and a fitted spline. |
| [`check_contour_surface.py`](util/check_contour_surface.py) | Terminal check for unsigned distance from the spline to the hand. Also provides triangle mesh loading and nearest-surface queries. |
| [`hand_signed_distance.py`](util/hand_signed_distance.py) | Builds the hand-local SDF and exposes distance and gradient queries. Run from the terminal to check a reference against a depth cap. |
| [`so101_kinematics.py`](util/so101_kinematics.py) | Imported by the controller and checkers. Reads the five revolute joints and tool tip from USD and computes forward kinematics and the position Jacobian. |
| [`validate_so101_kinematics.py`](util/validate_so101_kinematics.py) and [`so101_fk_validation.kit`](util/so101_fk_validation.kit) | Run together with the Kit command above to compare forward kinematics with PhysX. |
| [`check_contour_reachability.py`](util/check_contour_reachability.py) | Terminal tool for position-only IK around the loop, joint-limit checks, and exporting a candidate warm-start CSV. |
| [`scalpel_depth.py`](util/scalpel_depth.py) | Imported by the runner to load the active scalpel mesh and check its depth against the hand. |
| [`so101_mpcc.py`](util/so101_mpcc.py) | Imported by the runner. Solves for bounded joint and progress increments from the measured state. |
| [`relocate_joint_seed.py`](util/relocate_joint_seed.py) | Imported by the runner to regenerate and validate the joint warm start after hand repositioning. |
| [`run_mpcc_in_isaac.py`](util/run_mpcc_in_isaac.py) | The Script Editor entry point. Connects the solver, reference, drive feedback, and depth monitor to Isaac Sim physics and logs the run. |
| [`blade_frame.py`](util/blade_frame.py) | URDF kinematics of the SO-101 (exact against USD/PhysX), blade frame and bevel/lean/edge-yaw metrics, closed-form planar IK. Tests: `python -m pytest util/tests -q`. |
| [`hand_geometry.py`](util/hand_geometry.py) | Hand surface samples, normals, signed distance, support profile, and the forearm capsule (cached in `mpcc_data/hand_geometry.npz`). |
| [`plan_placement.py`](util/plan_placement.py) | Hand placement planner: contour JSON in, best HandFrame pose and both stroke trajectories out. |
| [`apply_placement.py`](util/apply_placement.py) | Writes a placement to `/World/HandFrame` (scene file or open stage) and checks the hand's support. |
| [`prepare_contour.py`](util/prepare_contour.py) | One command: plan, apply, then regenerate the RL data and the placed-hand asset. |
| [`check_placement_in_isaac.py`](util/check_placement_in_isaac.py) | Isaac Sim check: PhysX tool tip against the planner's FK and apex A (< 1 mm), with blade angles. |
| [`make_contour_variant.py`](util/make_contour_variant.py) | Scales, shifts or rotates a contour on the hand surface (planner smoke tests). |
| [`fetch_robot_asset.py`](util/fetch_robot_asset.py) | Mirrors NVIDIA's robot USD locally for offline tools and tests (`SO101_ROBOT_USD`). |
| [`scene_report.py`](util/scene_report.py) and [`clean_scene.py`](util/clean_scene.py) | Existing scene tools. Run the reporter in Script Editor to inspect placement. The cleanup utility creates a separate USD from an input and output path. |

## Next steps

1. **Add the approach to the hand.** Plan and execute the lowering motion from a defined start pose to the contour using the current `HandFrame`. Recompute the approach as the hand placement changes, check reachability, and monitor arm and tool clearance from the first movement through contact.
2. **Simulate excision of a 3D target.** Add a predefined mole or tumor volume to the hand so the user can trace its visible perimeter. Extend the task model and controller to plan and verify removal of the simulated target volume, including the geometry below the visible perimeter. Define a completion test for removal of the full target and track what material outside the target is affected.
3. **Make new drawings runnable end to end.** Connect drag export, mesh-guided spline refitting, fidelity and depth checks, and clearance-aware IK warm-start generation. Let the runner accept a new contour directly without manually replacing the JSON and CSV.

---

## Documentation

- **[docs/SIMULATION.md](docs/SIMULATION.md):** the scene in detail, covering every asset, coordinate frames, positions and dimensions, the robot's joints and limits, the tool tip, and how to check the scene.


## Sim-to-real workflow

Open this checkout's `so101_surgical_sim.usd` in Isaac Sim 6.2.0. The robot and
table use external NVIDIA USD assets. Let them finish loading, then open
`util/run_hardware_candidate_in_isaac.py` in Script Editor and run it.
Choose **Run saved two-stroke path** to use `util/candidate_surface_path.npz`,
or **Prepare and run JSON** for a new drawing. The saved candidate includes
the bounded stroke-1 approach and the cyan and orange path overlays. Stroke 2
completed in the latest recorded simulation. Stroke 1 stopped at 51.873%
MPCC reference progress after its optimizer retry failed the blade-orientation
check.

The [Jetson hardware workflow](hardware/README.md) covers read-only inspection
and preview-first pen-up replay of exported stroke-2 targets. The
[simulation replay input](hardware/data/stroke2_simulation_targets.zip) includes
3,960 timestamped joint command samples. The observed hardware run completed
its command sequence with encoder feedback. The operator observed wrist
rotation, and physical marker-path accuracy remains unverified. Keep
arm-specific calibration, alignments and runtime logs outside Git.

### Run the saved transfer candidate from a terminal

From the `sim2real` checkout, using the Isaac Sim 6.2.0 installation:

```bash
mkdir -p results/sim2real
~/isaacsim-6.2.0/python.sh eval/sim_runner.py \
  --controller mpcc --scenario S1 --depth A \
  --hardware-candidate --transfer-approach --saved-transfer-path \
  --tissue on --out results/sim2real/mpcc_headless.csv
```

The command runs headless and uses the same prepared path and transfer
settings as the Script Editor launcher. Add `--viewer --realtime --trace` to
open a viewport from the terminal. Check the resulting episode CSV for each
stroke's completion status.
