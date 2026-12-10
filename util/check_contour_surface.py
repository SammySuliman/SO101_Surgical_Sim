"""Measure unsigned distances from the SO-101 contour to the composed hand mesh."""

import argparse
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree

from contour_reference import ContourReference


def load_hand_triangles(stage_file):
    stage = Usd.Stage.Open(str(stage_file), load=Usd.Stage.LoadNone)
    return hand_triangles_in_frame(stage)


def hand_triangles_in_frame(stage):
    """Read the composed mesh in HandFrame, including live stage edits."""
    frame = stage.GetPrimAtPath("/World/HandFrame")
    if not frame or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("Expected /World/HandFrame on a stage authored in metres.")
    hand = stage.GetPrimAtPath(frame.GetPath().AppendChild("hand_base_mesh"))
    if not hand:
        raise ValueError("Hand mesh payload is missing.")
    stage.Load(hand.GetPath())
    transforms = UsdGeom.XformCache()
    frame_inverse = transforms.GetLocalToWorldTransform(frame).GetInverse()
    triangles = []
    for prim in Usd.PrimRange(hand):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if not np.all(counts == 3) or mesh.GetSubdivisionSchemeAttr().Get() != "none":
            raise ValueError(f"Expected an unsubdivided triangle mesh at {prim.GetPath()}.")
        local = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        matrix = np.asarray(transforms.GetLocalToWorldTransform(prim) * frame_inverse)
        vertices = local @ matrix[:3, :3] + matrix[3, :3]
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        triangles.append(vertices[indices])
    if not triangles:
        raise ValueError("No hand triangles were loaded.")
    return np.concatenate(triangles)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


class TriangleDistance:
    """Exact closest points on triangle faces or edges, up to floating-point error."""

    def __init__(self, triangles):
        self.triangles = triangles
        centers = triangles.mean(axis=1)
        self.centers = cKDTree(centers)
        self.radius = np.linalg.norm(triangles - centers[:, None, :], axis=2).max()
        self.vertices = cKDTree(triangles.reshape(-1, 3))

    def closest(self, point):
        closest, distance, _, _ = self.closest_feature(point)
        return closest, distance

    def closest_feature(self, point):
        vertex_distance, _ = self.vertices.query(point)
        # A triangle closer than the nearest vertex must have its center in this ball.
        indices = self.centers.query_ball_point(point, vertex_distance + self.radius + 1e-12)
        a, b, c = self.triangles[indices].transpose(1, 0, 2)
        closest = None
        best = np.inf
        for edge_index, (start, end) in enumerate(((a, b), (b, c), (c, a))):
            edge = end - start
            length_sq = dot(edge, edge)
            fraction = np.divide(dot(point - start, edge), length_sq,
                                 out=np.zeros_like(length_sq), where=length_sq > 0)
            projections = start + np.clip(fraction, 0, 1)[:, None] * edge
            errors = dot(projections - point, projections - point)
            index = errors.argmin()
            if errors[index] < best:
                closest, best = projections[index], errors[index]
                face = indices[index]
                if fraction[index] <= 0:
                    feature = ("vertex", edge_index)
                elif fraction[index] >= 1:
                    feature = ("vertex", (edge_index + 1) % 3)
                else:
                    feature = ("edge", edge_index)

        normal = np.cross(b - a, c - a)
        normal_sq = dot(normal, normal)
        height = np.divide(dot(point - a, normal), normal_sq,
                           out=np.zeros_like(normal_sq), where=normal_sq > 0)
        projection = point - height[:, None] * normal
        inside = normal_sq > 0
        for start, end in ((a, b), (b, c), (c, a)):
            inside &= dot(np.cross(end - start, projection - start), normal) >= 0
        errors = np.where(inside, height**2 * normal_sq, np.inf)
        index = errors.argmin()
        if errors[index] < best:
            closest, best = projection[index], errors[index]
            face, feature = indices[index], ("face", 0)
        return closest, np.sqrt(best), face, feature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--samples", type=int, default=4000)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")

    reference = ContourReference.from_json(args.path)
    triangles = load_hand_triangles(args.stage)
    distance = TriangleDistance(triangles)
    progress = np.linspace(0, 1, args.samples, endpoint=False)
    points = reference.position(progress)
    mm = 1000 * np.array([distance.closest(point)[1] for point in points])
    control_mm = 1000 * np.array([distance.closest(point)[1] for point in reference.points])
    worst = mm.argmax()
    span = np.searchsorted(reference.knots, progress[worst], side="right")
    print(f"Triangles: {len(triangles):,} | Spline samples: {len(mm):,}")
    print(f"Saved-point maximum: {control_mm.max():.5f} mm")
    print(f"Spline RMS: {np.sqrt(np.mean(mm**2)):.5f} mm | 95th percentile: {np.percentile(mm, 95):.5f} mm")
    print(f"Spline maximum: {mm[worst]:.5f} mm at s={progress[worst]:.5f}")
    print(f"Worst span: points {span} and {span % len(reference.points) + 1} (one-based)")
    print(f"Worst sample in HandFrame (m): {points[worst]}")
    if args.csv:
        np.savetxt(args.csv, np.column_stack((progress, points, mm)), delimiter=",",
                   header="s,x_m,y_m,z_m,unsigned_distance_mm", comments="")


if __name__ == "__main__":
    main()
