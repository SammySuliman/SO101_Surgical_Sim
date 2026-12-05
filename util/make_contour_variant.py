"""Make a variant of a contour by scaling, shifting and rotating it in HandFrame, then projecting it back onto the skin.

    python util/make_contour_variant.py IN.json OUT.json [--scale 0.85] [--shift-mm 5 0 0] [--rotate-deg 30]

Scaling and rotation are about the contour's centroid; rotation is about the mean skin
normal there. Each point is then projected onto the hand surface (nearest 1 mm sample's
tangent plane). Used for generality smoke tests of the placement planner.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hand_geometry import HandGeometry


def rodrigues(axis, angle):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--shift-mm", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--rotate-deg", type=float, default=0.0)
    args = parser.parse_args()
    data = json.loads(args.source.read_text())
    points = np.array(data["points"], dtype=float)
    hand = HandGeometry.load()
    centroid = points.mean(axis=0)
    normal = hand.skin_normals(points).mean(axis=0)
    rot = rodrigues(normal, np.deg2rad(args.rotate_deg))
    moved = (points - centroid) @ rot.T * args.scale + centroid + np.array(args.shift_mm) / 1000
    for _ in range(3):
        _, idx = hand.tree.query(moved)
        n = hand.normals[idx]
        moved = moved - np.sum((moved - hand.points[idx]) * n, axis=1, keepdims=True) * n
    out = {k: v for k, v in data.items() if k != "points"}
    out["points"] = moved.tolist()
    out["note"] = f"variant of {args.source.name}: scale {args.scale}, shift {list(args.shift_mm)} mm, rotate {args.rotate_deg} deg"
    out.pop("raw_samples", None)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}: {len(moved)} points, max distance to skin {1000 * np.abs(hand.signed_distance(moved)).max():.2f} mm")


if __name__ == "__main__":
    main()
