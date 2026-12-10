"""E5: perturbed start configurations for scenario S2, one seeded list per stroke, read by both controllers.

Uses the generator that made the training starts (rl/make_stage_a_path.py perturbed_starts: tip up to 1 mm
off the stroke's first skin point along the path and sideways and 0..1 mm above the skin, i.e. at most
sqrt(3) = 1.73 mm <= 2 mm; bevel and edge yaw up to 3 deg off; exact by Newton steps on the planner FK),
with a different seed (2026 instead of 0), so S2 starts are not the ones PPO trained on.

    python eval/make_starts.py --shape stage_a_path --count 256
writes eval/starts/<shape>_s2.npz: joints (2, K, 5), offsets (2, K, 5) [along, sideways, normal (m),
bevel, edge yaw (rad)], seed, and a short text summary next to it.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "rl"))
sys.path.insert(0, str(REPO / "util"))
sys.path.insert(0, str(HERE))

from blade_frame import URDFModel  # noqa: E402
from common import shape_file  # noqa: E402
from make_stage_a_path import perturbed_starts  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", default="stage_a_path")
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    data = np.load(shape_file(args.shape))
    model = URDFModel()
    rng = np.random.default_rng(args.seed)
    joints, offsets = [], []
    for k in range(data["surface"].shape[0]):
        j, o = perturbed_starts(model, data["joints"][k][0], float(data["mount_angle_rad"]), data["normal"][k][0],
                                data["heading"][k][0], data["surface"][k][0], rng, count=args.count)
        joints.append(j)
        offsets.append(o)
    joints, offsets = np.stack(joints), np.stack(offsets)
    out = HERE / "starts" / f"{args.shape}_s2.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, joints=joints, offsets=offsets, seed=np.array(args.seed), shape=np.array(args.shape))
    lines = [f"{args.shape}: {args.count} starts per stroke, seed {args.seed}"]
    for k in range(joints.shape[0]):
        o = offsets[k]
        tip = 1000 * np.linalg.norm(o[:, :3], axis=1)
        lines.append(f"stroke {k + 1}: tip offset {tip.mean():.2f} mm mean, {tip.max():.2f} mm max "
                     f"(normal {1000 * o[:, 2].min():+.2f}..{1000 * o[:, 2].max():+.2f} mm); |bevel| max "
                     f"{np.degrees(np.abs(o[:, 3])).max():.2f} deg, |edge yaw| max {np.degrees(np.abs(o[:, 4])).max():.2f} deg")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
