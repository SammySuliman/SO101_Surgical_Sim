# SO101 Surgical Sim: Robotic-Assisted Hand Incision in Simulation

Course project for **ROB-GY 6323, Reinforcement Learning and Optimal Control for Autonomous Systems I** (NYU Tandon).

An SO-101 robot arm holding a scalpel performs a shallow incision along a predefined path on a simulated human hand. The project compares two ways of controlling the arm for this task:

- **Reinforcement learning:** Proximal Policy Optimization (PPO), trained with Isaac Lab.
- **Optimal control:** Model Predictive Control (MPC), formulated with CasADi. Model Predictive Contouring Control (MPCC) is under consideration.

Both controllers have to follow the incision path while respecting limits on penetration depth, scalpel speed and joint range. The project is simulation-only. It uses simplified tissue mechanics and a mathematical cutting model, with no real tissue tearing or mesh splitting.

![Scene layout](docs/figures/scene_layout.png)

---

## Repository structure

```
SO101_Surgical_Sim/
├── so101_surgical_sim.usd        # The scene: robot, table, hand, scalpel, floor, light
├── surface_path.npy              # 120-point elliptical incision path (see "Current status")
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
│   ├── scene_report.py           # Run inside Isaac Sim: prints and saves world-space positions of everything
│   └── clean_scene.py            # Script that produced the current scene layout (kept for reference)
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

## Current status

**Working:**
- The scene is assembled in Isaac Sim 6.2. The SO-101 arm is fixed on a table, the hand rests on the tabletop in front of it, and the scalpel is held in the gripper.
- Coordinate frames are consistent:
  - the **world frame is the robot base frame** (z up, metres);
  - the tabletop is at z = 0.030;
  - the hand has its own frame, `HandFrame`;
  - the scalpel's tip is marked by `tool_tip`.
- `util/scene_report.py` reports where everything is, as Isaac Sim sees it.

**Known limitations:**
- **The scalpel has no blade.** Only its handle is shown, and `tool_tip` marks the handle's far end.
- **The hand is a single rigid visual mesh.** It has no collision and no skin or tissue layers, so cutting has to be modelled geometrically.
- **The hand touches the table only at its thumb tip.** The palm sits about 5 mm above the tabletop and the fingers about 17 mm above.
- **`surface_path.npy` doesn't line up with the hand in the current scene.** It is expressed in an older world frame and needs to be regenerated in `HandFrame`.
- **Still to confirm in Isaac Sim:**
  - that the visible table lines up with its physics box;
  - that the arm behaves as expected on Play;
  - that the scalpel can reach the hand.

**Not started:** trajectory generation, the cutting and depth model, the MPC controller, the Isaac Lab / PPO environment, and the evaluation.

---

## Next steps

1. **Check the scene in Isaac Sim.** Run `util/scene_report.py` and compare against [docs/SIMULATION.md](docs/SIMULATION.md#checking-the-scene). Press Play and move the joints to confirm the scalpel can reach the incision area on the hand.
2. **Define the tool.** Either add a blade to the scalpel or confirm `tool_tip` as the cutting point used by both controllers.
3. **Generate incision paths in `HandFrame`.** Write a parametrized path generator (shape, size, position on the hand, depth profile) that projects onto the hand surface. Show the path in the scene.
4. **Build the cutting model:** track incision progress from contact, depth and speed conditions.
5. **MPC controller:** implement trajectory tracking with depth, speed and joint-limit constraints (CasADi). MPCC is a candidate formulation.
6. **PPO:** install Isaac Lab and wrap the scene as an RL environment with the same path, constraints and reward terms.
7. **Evaluation:** compare tracking error, constraint violations, incision completion, task time, and robustness to tissue stiffness and to hand/robot placement.

---

## Documentation

- **[docs/SIMULATION.md](docs/SIMULATION.md):** the scene in detail, covering every asset, coordinate frames, positions and dimensions, the robot's joints and limits, the tool tip, and how to check the scene.
