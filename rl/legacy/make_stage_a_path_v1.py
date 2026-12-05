"""LEGACY (stage A v1, original HandFrame pose and hard-coded offset). Kept so the old task stays reproducible.

Precompute the stage-A reference: contour, surface normals, 2 mm lifted target, warm-start joints.

Run from the repo root:
  uv run --no-project --with numpy --with scipy --with usd-core python rl/legacy/make_stage_a_path_v1.py

Writes rl/legacy/stage_a_path_v1.npz (world frame = robot base frame, metres):
  s (N,), surface (N,3), normal (N,3), target (N,3) = surface + LIFT * normal, joints (N,5)
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "util"))
from contour_reference import ContourReference  # noqa: E402
from hand_signed_distance import HandSignedDistance  # noqa: E402

N = 500
LIFT = 0.002  # stage A: trace 2 mm above the skin
HAND_FRAME_OFFSET = np.array([0.0, -0.210, 0.0299])  # /World/HandFrame in world, no rotation

curve = ContourReference.from_json(ROOT / "util/mpcc_data/surface_path_drag_refit.json")
s = np.linspace(0, 1, N, endpoint=False)
surface = curve.position(s)

sdf = HandSignedDistance.from_stage(ROOT / "so101_surgical_sim.usd")
values, normals = zip(*(sdf.value_and_gradient(p) for p in surface))
normal = np.array(normals)
normal /= np.linalg.norm(normal, axis=1, keepdims=True)

seed = np.loadtxt(ROOT / "util/mpcc_data/contour_drag_clearance_seed.csv", delimiter=",", skiprows=1)
joints = np.stack([np.interp(s, seed[:, 0], seed[:, k], period=1.0) for k in range(1, 6)], axis=1)

# Note: these joints put the tip ON the skin (checked in Isaac Lab: height -0.03 mm mean).
# The policy must lift to the 2 mm target first; the env's hard depth limit leaves 1 mm of margin.
np.savez(ROOT / "rl/legacy/stage_a_path_v1.npz", s=s, surface=surface + HAND_FRAME_OFFSET, normal=normal,
         target=surface + HAND_FRAME_OFFSET + LIFT * normal, joints=joints)
print(f"surface SDF on contour: {1000 * min(values):+.4f} to {1000 * max(values):+.4f} mm")
print(f"mean normal {normal.mean(0).round(3)}; seed rows {len(seed)}, s {seed[0, 0]:.4f}..{seed[-1, 0]:.4f}")
print(f"saved rl/legacy/stage_a_path_v1.npz with {N} points")
