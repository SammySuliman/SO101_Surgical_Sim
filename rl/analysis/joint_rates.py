"""Joint rates the planned strokes need at the target tip speed (for sizing the PPO action scale, P7).

For every path file (rl/stage_a_path.npz, rl/paths/*.npz, rl/paths/test/*.npz) and stroke, the planner's
joints q(i) are given at 0.18 mm spacing. At tip speed v the path index advances v / spacing per second,
so the joint rate is |dq/di| * v / spacing. Prints per-shape peaks and the 99th percentile over all
samples, per joint, in rad/s and in rad per 20 ms control step.

    python rl/analysis/joint_rates.py [--speed-mm-s 3]
"""

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SPACING_M = 0.00018
CONTROL_DT = 0.02


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed-mm-s", type=float, default=3.0)
    args = parser.parse_args()
    files = [ROOT / "rl/stage_a_path.npz", *sorted((ROOT / "rl/paths").glob("*.npz")),
             *sorted((ROOT / "rl/paths/test").glob("*.npz"))]
    index_rate = args.speed_mm_s / 1000 / SPACING_M  # path indices per second
    all_rates, peaks = [], []
    print(f"tip speed {args.speed_mm_s} mm/s = {index_rate:.2f} path indices/s")
    print(f"{'shape':12s} " + " ".join(f"{j:>13s}" for j in JOINTS) + "   (peak rad/s over both strokes)")
    for f in files:
        d = np.load(f)
        joints, surface = d["joints"], d["surface"]
        rates = []
        for k in range(joints.shape[0]):
            spacing = np.linalg.norm(np.diff(surface[k], axis=0), axis=1)  # actual spacing [m]
            dq = np.abs(np.diff(joints[k], axis=0)) / spacing[:, None] * (args.speed_mm_s / 1000)
            rates.append(dq)
        rates = np.vstack(rates)
        all_rates.append(rates)
        peaks.append(rates.max(axis=0))
        print(f"{f.stem:12s} " + " ".join(f"{v:13.3f}" for v in rates.max(axis=0)))
    all_rates = np.vstack(all_rates)
    peaks = np.array(peaks)
    print()
    for label, v in (("max over shapes", peaks.max(axis=0)), ("median of shape peaks", np.median(peaks, axis=0)),
                     ("p99 of all samples", np.percentile(all_rates, 99, axis=0)),
                     ("p95 of all samples", np.percentile(all_rates, 95, axis=0)),
                     ("mean of all samples", all_rates.mean(axis=0))):
        print(f"{label:22s} rad/s: " + " ".join(f"{x:7.3f}" for x in v)
              + "   rad/step: " + " ".join(f"{x * CONTROL_DT:7.4f}" for x in v))


if __name__ == "__main__":
    main()
