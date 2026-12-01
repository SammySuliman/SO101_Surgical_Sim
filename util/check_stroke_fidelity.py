"""Check a periodic contour against the full hand-local drag stroke."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from contour_reference import ContourReference


def load_raw_stroke(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("format") != "so101.surface_path.v2"
            or "raw_points" not in data):
        raise ValueError("This export has no raw drag samples. Save a v2 drag export in the editor.")
    if data.get("frame") != "/World/HandFrame" or data.get("units") != "m":
        raise ValueError("Expected raw samples in /World/HandFrame in metres.")
    if data.get("closed") is not True:
        raise ValueError("Close the stroke in the editor before checking fidelity.")
    points = np.asarray(data["raw_points"], dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or len(np.unique(points, axis=0)) < 3):
        raise ValueError("Expected at least three distinct finite XYZ samples.")
    return np.vstack((points, points[0]))


class PolylineDistance:
    def __init__(self, vertices):
        self.start = vertices[:-1]
        self.edges = np.diff(vertices, axis=0)
        self.length_sq = np.einsum("ij,ij->i", self.edges, self.edges)
        self.radius = np.sqrt(self.length_sq.max()) / 2
        self.centers = cKDTree(self.start + self.edges / 2)
        self.vertices = cKDTree(vertices)

    def distances(self, queries):
        nearest_vertex, _ = self.vertices.query(queries)
        candidates = self.centers.query_ball_point(queries, nearest_vertex + self.radius + 1e-12)
        distances = np.empty(len(queries))
        for index, (query, nearby) in enumerate(zip(queries, candidates)):
            offset = query - self.start[nearby]
            edges = self.edges[nearby]
            length_sq = self.length_sq[nearby]
            fraction = np.divide(np.einsum("ij,ij->i", offset, edges), length_sq,
                                 out=np.zeros_like(length_sq), where=length_sq > 0)
            residual = offset - np.clip(fraction, 0, 1)[:, None] * edges
            distances[index] = np.linalg.norm(residual, axis=1).min()
        return distances


def sample_stroke(vertices, spacing):
    edges = np.diff(vertices, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    subdivisions = np.maximum(1, np.ceil(lengths / spacing).astype(int))
    samples = np.concatenate([
        start + (np.arange(count) / count)[:, None] * edge
        for start, edge, count in zip(vertices[:-1], edges, subdivisions)
    ])
    return samples, (lengths / subdivisions).max() / 2


def sample_spline(reference, spacing):
    coefficients = reference.spline.c
    widths = np.diff(reference.knots)
    speed_bound = np.linalg.norm(
        np.abs(coefficients[2]) + 2 * np.abs(coefficients[1]) * widths[:, None]
        + 3 * np.abs(coefficients[0]) * widths[:, None] ** 2, axis=1
    )
    acceleration_bound = np.maximum(
        np.linalg.norm(2 * coefficients[1], axis=1),
        np.linalg.norm(2 * coefficients[1] + 6 * coefficients[0] * widths[:, None], axis=1),
    )
    subdivisions = np.maximum(1, np.ceil(speed_bound * widths / spacing).astype(int))
    progress = np.r_[np.concatenate([
        np.linspace(start, end, count, endpoint=False)
        for start, end, count in zip(reference.knots[:-1], reference.knots[1:], subdivisions)
    ]), 1.]
    step = widths / subdivisions
    chord_error = (acceleration_bound * step**2 / 8).max()
    return progress, (speed_bound * step).max() / 2, chord_error


def check_fidelity(stroke, reference, spacing):
    raw_samples, raw_cover = sample_stroke(stroke, spacing)
    progress, spline_cover, chord_error = sample_spline(reference, spacing)
    spline_samples = reference.position(progress)
    stroke_to_spline = PolylineDistance(spline_samples).distances(raw_samples)
    spline_to_stroke = PolylineDistance(stroke).distances(spline_samples)
    # The distance-to-set function is 1-Lipschitz. The spline-to-chord
    # approximation adds at most chord_error to the reverse distances.
    forward = spline_to_stroke.max()
    reverse = stroke_to_spline.max()
    lower = max(forward, reverse - chord_error)
    upper = max(forward + spline_cover, reverse + chord_error + raw_cover)
    return lower, upper, progress[spline_to_stroke.argmax()], raw_samples[stroke_to_spline.argmax()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stroke", type=Path, help="v2 export with raw_points")
    parser.add_argument("--spline", type=Path, help="Separate contour export to fit and check")
    parser.add_argument("--tolerance-mm", type=float, default=0.25)
    parser.add_argument("--spacing-mm", type=float, default=0.01)
    args = parser.parse_args()
    if any(not np.isfinite(x) or x <= 0 for x in (args.tolerance_mm, args.spacing_mm)):
        parser.error("Use positive finite tolerance and spacing values.")
    try:
        stroke = load_raw_stroke(args.stroke)
        reference = ContourReference.from_json(args.spline or args.stroke)
        lower, upper, worst_s, worst_raw = check_fidelity(stroke, reference, args.spacing_mm / 1000)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Cannot check stroke fidelity: {error}\n")
    lower_mm, upper_mm = 1000 * lower, 1000 * upper
    print(f"Raw samples: {len(stroke) - 1} | Spline anchors: {len(reference.points)}")
    print(f"Maximum two-way deviation: {lower_mm:.4f} to {upper_mm:.4f} mm")
    print(f"Worst sampled spline progress: {worst_s:.5f}")
    print(f"Worst sampled stroke XYZ in HandFrame (m): {worst_raw}")
    if upper_mm <= args.tolerance_mm:
        print(f"PASS at {args.tolerance_mm:g} mm.")
        return 0
    if lower_mm > args.tolerance_mm:
        print(f"FAIL at {args.tolerance_mm:g} mm.")
        return 1
    print(f"INCONCLUSIVE at {args.tolerance_mm:g} mm. Rerun with smaller --spacing-mm.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
