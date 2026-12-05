"""Where on the incision loop can the blade face the cut direction?

For path points (every --step), solve the 5 joint angles so that the tool tip is on the skin AND the
gripper's +y or -y axis (across the fingers, parallel to the jaw faces = the blade's cutting direction)
points along the path tangent. 5 joints, 5 constraints: the solution is unique per side, so the
wrist tilt is forced by the cut direction. Multi-start least squares within joint limits.

Run from the repo root (takes ~30 min for --step 5):
  uv run --no-project --with numpy --with scipy python rl/analysis/blade_reach/reach.py --tip -0.0022 -0.0007 -0.1498
Tips used so far (gripper link frame, metres):
  scalpel handle end (current RL/MPCC tool tip): -0.0022 -0.0007 -0.1498  -> results_scalpel_tip.npy
  blade centred between the jaw tips:           -0.0078 -0.0002 -0.1040
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from so101_fk import LIM, gripper_pose  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tip", type=float, nargs=3, default=[-0.0022, -0.0007, -0.1498])
ap.add_argument("--step", type=int, default=5)
ap.add_argument("--out", default=str(HERE / "results.npy"))
args = ap.parse_args()

d = np.load(HERE.parents[1] / "stage_a_path.npz")
S, N, Q0 = d["surface"], d["normal"], d["joints"]
n = len(S)
TIP = np.array(args.tip)
t = np.roll(S, -3, 0) - np.roll(S, 3, 0)
t -= (t * N).sum(1, keepdims=True) * N
T = t / np.linalg.norm(t, axis=1, keepdims=True)
lo, hi = LIM[:, 0], LIM[:, 1]
rng = np.random.default_rng(0)
seeds = [Q0[0] + np.r_[0, 0, 0, 0, a] for a in np.radians(np.arange(-150, 161, 20))]
seeds += [rng.uniform(lo * 0.95, hi * 0.95) for _ in range(30)]

rows = []
for i in range(0, n, args.step):
    for sign in (1, -1):
        best = None
        for g in seeds:
            def f(q):
                R, p = gripper_pose(q)
                return np.r_[(p + R @ TIP - S[i]) * 1000, 30 * np.cross(sign * R[:, 1], T[i])]
            r = least_squares(f, np.clip(g, lo + 1e-6, hi - 1e-6), bounds=(lo, hi))
            R, p = gripper_pose(r.x)
            if np.linalg.norm(p + R @ TIP - S[i]) < 5e-5 and np.dot(sign * R[:, 1], T[i]) > 0.999:
                lean = np.degrees(np.arcsin(abs(np.dot(R[:, 0], N[i]))))  # blade plane's sideways lean
                if best is None or lean < best[0]:
                    best = (lean, r.x)
        rows.append([i, sign] + ([best[0], *best[1]] if best else [np.nan] * 6))
rows = np.array(rows)
np.save(args.out, rows)  # columns: point index, side (+1 = +y, -1 = -y), lean deg, 5 joint angles rad
for sign in (1, -1):
    ok = rows[(rows[:, 1] == sign) & ~np.isnan(rows[:, 2])]
    print(f"blade {'+y' if sign > 0 else '-y'}: reachable at {len(ok)}/{len(range(0, n, args.step))} points")
