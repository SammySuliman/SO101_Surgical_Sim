"""Evaluate the SO-101 hand's mesh signed distance in HandFrame (metres)."""

import argparse
from pathlib import Path

import numpy as np

from check_contour_surface import TriangleDistance, dot, load_hand_triangles
from contour_reference import ContourReference


DEFAULT_MAX_DEPTH_M = 9.44e-5
WELD_M = 1e-9


class HandSignedDistance:
    """Mesh signed distance using angle-weighted pseudonormals.

    Positive values are outside. The value and local gradient can be queried
    directly, with no voxel spacing or interpolation error.
    """

    def __init__(self, triangles):
        triangles = np.asarray(triangles, dtype=float)
        flat = triangles.reshape(-1, 3)
        bins = np.rint(flat / WELD_M).astype(np.int64)
        _, first, ids = np.unique(bins, axis=0, return_index=True, return_inverse=True)
        self.faces = ids.reshape(-1, 3)
        welded = flat[first][self.faces]
        self.max_weld_m = np.linalg.norm(welded - triangles, axis=2).max()
        a, b, c = welded.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normals, axis=1)
        if (lengths == 0).any():
            raise ValueError("Mesh has degenerate faces after welding.")

        edges = np.stack((self.faces[:, [0, 1]], self.faces[:, [1, 2]],
                          self.faces[:, [2, 0]]), axis=1).reshape(-1, 2)
        unique_edges, edge_ids, counts = np.unique(
            np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        directions = np.bincount(edge_ids, weights=np.sign(edges[:, 1] - edges[:, 0]))
        if np.any(counts != 2) or np.any(directions != 0):
            raise ValueError("Expected a closed, consistently oriented triangle mesh.")
        volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
        if volume <= 0:
            raise ValueError("Expected outward winding and positive signed volume.")

        self.face_normals = normals / lengths[:, None]
        self.face_edges = edge_ids.reshape(-1, 3)
        self.edge_normals = np.zeros((len(unique_edges), 3))
        np.add.at(self.edge_normals, edge_ids, np.repeat(self.face_normals, 3, axis=0))
        self.vertex_normals = np.zeros((len(first), 3))
        for corner in range(3):
            p = welded[:, corner]
            u = welded[:, (corner + 1) % 3] - p
            v = welded[:, (corner + 2) % 3] - p
            angles = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), dot(u, v))
            np.add.at(self.vertex_normals, self.faces[:, corner],
                      angles[:, None] * self.face_normals)
        self.nearest = TriangleDistance(welded)

    @classmethod
    def from_stage(cls, filename):
        return cls(load_hand_triangles(filename))

    def value_and_gradient(self, position):
        """Return signed distance and its local gradient at one hand-local XYZ point."""
        p = np.asarray(position, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Expected one finite HandFrame XYZ point.")
        closest, distance, face, (kind, corner) = self.nearest.closest_feature(p)
        if kind == "vertex":
            normal = self.vertex_normals[self.faces[face, corner]]
        elif kind == "edge":
            normal = self.edge_normals[self.face_edges[face, corner]]
        else:
            normal = self.face_normals[face]
        if distance <= 1e-14:
            return 0.0, normal / np.linalg.norm(normal)
        displacement = p - closest
        sign = -1.0 if np.dot(displacement, normal) < 0 else 1.0
        return sign * distance, sign * displacement / distance

    def __call__(self, position):
        return self.value_and_gradient(position)[0]

    def depth_margin(self, position, max_depth_m=DEFAULT_MAX_DEPTH_M):
        """Return the inequality residual. A nonnegative value satisfies the cap."""
        if not np.isfinite(max_depth_m) or max_depth_m < 0:
            raise ValueError("Maximum depth must be finite and nonnegative.")
        return self(position) + max_depth_m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--samples", type=int, default=4000)
    parser.add_argument("--max-depth-mm", type=float, default=1000 * DEFAULT_MAX_DEPTH_M)
    args = parser.parse_args()
    if args.samples < 2 or not np.isfinite(args.max_depth_mm) or args.max_depth_mm < 0:
        parser.error("Use at least two samples and a finite, nonnegative depth cap.")

    field = HandSignedDistance.from_stage(args.stage)
    curve = ContourReference.from_json(args.path)
    progress = np.linspace(0, 1, args.samples, endpoint=False)
    values_mm = 1000 * np.array([field(p) for p in curve.position(progress)])
    deepest = values_mm.argmin()
    print(f"Signed distance range: {values_mm.min():+.6f} to {values_mm.max():+.6f} mm")
    print(f"Minimum depth margin: {values_mm.min() + args.max_depth_mm:+.6f} mm at s={progress[deepest]:.5f}")
    print(f"Samples exceeding cap: {np.count_nonzero(values_mm < -args.max_depth_mm)}/{len(progress)}")


if __name__ == "__main__":
    main()
