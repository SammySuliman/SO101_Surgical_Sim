"""Rigid hand geometry in HandFrame for placement planning (no USD needed at plan time).

The hand mesh never changes; only ``/World/HandFrame`` moves. This module
reduces the 500k-triangle mesh to what the planner needs and caches it in
``mpcc_data/hand_geometry.npz``:

* ``points`` / ``normals``: surface samples on a 1 mm grid with outward normals
  (area-weighted face normals within 1 mm). Used for skin normals at contour
  points and for signed robot-to-hand clearance.
* ``hull``: convex-hull vertices. The lowest point of the rotated hand is always
  one of them (support rule).
* forearm capsule: ``hand_base_mesh`` ends in a flat cut at the wrist (y = +0.092
  m in HandFrame) and has no forearm. The forearm is modelled as a capsule
  starting at the centroid of the wrist cut and running along the hand axis
  (+y in HandFrame, away from the fingers). Radius 30 mm, length 250 mm by
  default.

Build or refresh the cache (needs ``usd-core``)::

    python util/hand_geometry.py --stage so101_surgical_sim.usd
"""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / "mpcc_data" / "hand_geometry.npz"
DEFAULT_STAGE = ROOT / "so101_surgical_sim.usd"
HAND_ASSET = ROOT / "assets" / "hand" / "hand_base_mesh.usd"

FOREARM_RADIUS_M = 0.030
FOREARM_LENGTH_M = 0.250
HAND_AXIS = np.array([0.0, 1.0, 0.0])  # fingertips -> wrist, in HandFrame
SAMPLE_SPACING_M = 0.001
WRIST_SLAB_M = 0.003


def _file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def build_from_triangles(triangles, spacing=SAMPLE_SPACING_M):
    """Reduce HandFrame triangles (F, 3, 3) to the cached arrays."""
    triangles = np.asarray(triangles, dtype=float)
    a, b, c = triangles.transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    keep = area > 0
    centers = triangles.mean(axis=1)[keep]
    face_normals = cross[keep] / (2 * area[keep, None])
    area = area[keep]

    keys = np.floor(centers / spacing).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    count = inverse.max() + 1
    weights = np.bincount(inverse, weights=area, minlength=count)
    points = np.column_stack([np.bincount(inverse, weights=area * centers[:, k], minlength=count)
                              for k in range(3)]) / weights[:, None]
    normals = np.column_stack([np.bincount(inverse, weights=area * face_normals[:, k], minlength=count)
                               for k in range(3)])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    vertices = triangles.reshape(-1, 3)
    hull = vertices[ConvexHull(vertices).vertices]
    top = vertices[:, 1].max()
    slab = vertices[vertices[:, 1] > top - WRIST_SLAB_M]
    wrist = np.array([0.5 * (slab[:, 0].min() + slab[:, 0].max()), top,
                      0.5 * (slab[:, 2].min() + slab[:, 2].max())])
    wrist_size = np.array([np.ptp(slab[:, 0]), np.ptp(slab[:, 2])])
    return {
        "points": points.astype(np.float32), "normals": normals.astype(np.float32),
        "hull": hull, "wrist_center": wrist, "wrist_size": wrist_size,
        "bbox_min": vertices.min(axis=0), "bbox_max": vertices.max(axis=0),
    }


def build_cache(stage_file=DEFAULT_STAGE, out=CACHE):
    from check_contour_surface import load_hand_triangles  # needs pxr

    data = build_from_triangles(load_hand_triangles(stage_file))
    data["source_digest"] = np.array(_file_digest(HAND_ASSET) if HAND_ASSET.is_file() else "")
    np.savez_compressed(out, **data)
    return out


@dataclass
class Capsule:
    start: np.ndarray  # (3,)
    end: np.ndarray  # (3,)
    radius: float

    def distance(self, points):
        """Signed distance from points (..., 3) to the capsule surface (negative inside)."""
        axis = self.end - self.start
        t = np.clip(((points - self.start) @ axis) / (axis @ axis), 0.0, 1.0)
        closest = self.start + t[..., None] * axis
        return np.linalg.norm(points - closest, axis=-1) - self.radius

    def transformed(self, transform):
        rotation, translation = transform[:3, :3], transform[:3, 3]
        return Capsule(rotation @ self.start + translation, rotation @ self.end + translation, self.radius)


class HandGeometry:
    """Cached hand geometry in HandFrame coordinates (metres)."""

    def __init__(self, data, forearm_radius=FOREARM_RADIUS_M, forearm_length=FOREARM_LENGTH_M):
        self.points = np.asarray(data["points"], dtype=float)
        self.normals = np.asarray(data["normals"], dtype=float)
        self.hull = np.asarray(data["hull"], dtype=float)
        # decimated hull for fast screening (lowest point within about 1 mm)
        keys = np.floor(self.hull / 0.003).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        self.hull_coarse = self.hull[np.sort(first)]
        self.wrist_center = np.asarray(data["wrist_center"], dtype=float)
        self.wrist_size = np.asarray(data["wrist_size"], dtype=float)
        self.bbox_min = np.asarray(data["bbox_min"], dtype=float)
        self.bbox_max = np.asarray(data["bbox_max"], dtype=float)
        self.tree = cKDTree(self.points)
        self.forearm = Capsule(self.wrist_center, self.wrist_center + forearm_length * HAND_AXIS,
                               forearm_radius)
        self.forearm_length = forearm_length

    @classmethod
    def load(cls, cache=CACHE, stage_file=DEFAULT_STAGE, **kwargs):
        cache = Path(cache)
        if not cache.is_file():
            build_cache(stage_file, cache)
        return cls(np.load(cache), **kwargs)

    def skin_normals(self, points, radius=0.0015):
        """Outward unit normals at HandFrame points on or near the skin."""
        points = np.atleast_2d(points)
        out = np.zeros_like(points)
        for i, p in enumerate(points):
            ids = self.tree.query_ball_point(p, radius)
            if len(ids) < 3:
                ids = self.tree.query(p, k=8)[1]
            d = np.linalg.norm(self.points[ids] - p, axis=1)
            w = np.exp(-(d / radius) ** 2)
            n = (w[:, None] * self.normals[ids]).sum(axis=0)
            out[i] = n / np.linalg.norm(n)
        return out

    def signed_distance(self, points, upper_bound=np.inf):
        """Approximate signed distance to the skin (negative inside), +-1 mm.

        Distance to the nearest 1 mm surface sample, signed by that sample's
        normal. Good for clearances of a few millimetres or more. Points farther
        than ``upper_bound`` return ``upper_bound``.
        """
        points = np.asarray(points, dtype=float)
        distance, index = self.tree.query(points, distance_upper_bound=upper_bound)
        far = ~np.isfinite(distance)
        if far.all():
            return np.full(len(points), upper_bound)
        index = np.where(far, 0, index)
        sign = np.sign(np.einsum("ij,ij->i", points - self.points[index], self.normals[index]))
        sign[sign == 0] = 1.0
        return np.where(far, upper_bound, sign * distance)

    def support_profile(self, rotation, coarse=False):
        """Lowest z of the rotated hand and of the forearm capsule, relative to HandFrame origin.

        ``rotation``: (..., 3, 3). Returns (hand_min_z, forearm_min_z), each (...).
        ``coarse`` uses the decimated hull (screening only).
        """
        rotation = np.asarray(rotation, dtype=float)
        hull = self.hull_coarse if coarse else self.hull
        hand_min = np.einsum("...j,nj->...n", rotation[..., 2, :], hull).min(axis=-1)
        z_start = rotation[..., 2, :] @ self.forearm.start
        z_end = rotation[..., 2, :] @ self.forearm.end
        forearm_min = np.minimum(z_start, z_end) - self.forearm.radius
        return hand_min, forearm_min


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    out = build_cache(args.stage, args.out)
    hand = HandGeometry.load(out)
    print(f"wrote {out}: {len(hand.points)} surface samples, {len(hand.hull)} hull vertices")
    print(f"wrist cut centre (HandFrame, m): {hand.wrist_center.round(4)}, size x/z (mm): "
          f"{(1000 * hand.wrist_size).round(1)}")


if __name__ == "__main__":
    main()
