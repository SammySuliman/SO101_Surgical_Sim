"""Load an SO-101 surface-path export as a periodic Cartesian reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline


class ContourReference:
    """Closed cubic spline in HandFrame with a chord-length-based parameter.

    Progress s advances by one per lap. The derivative is with respect to s.
    The unit tangent gives direction independently of the parameter speed.
    """

    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected an array of finite XYZ points.")
        if len(np.unique(points, axis=0)) < 3:
            raise ValueError("A closed contour needs at least three distinct points.")

        ring = np.vstack((points, points[0]))
        distances = np.linalg.norm(np.diff(ring, axis=0), axis=1)
        if np.any(distances <= 1e-9):
            raise ValueError("Remove coincident neighbors and any repeated closing point.")
        cumulative_distance = np.concatenate(([0.0], np.cumsum(distances)))
        self.knots = cumulative_distance / cumulative_distance[-1]
        self.points = points
        self.spline = CubicSpline(self.knots, ring, axis=0, bc_type="periodic")

    @classmethod
    def from_json(cls, filename):
        data = json.loads(Path(filename).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") not in {
            "so101.surface_path.v1", "so101.surface_path.v2"
        }:
            raise ValueError("Expected an SO-101 surface path JSON export.")
        if data.get("frame") != "/World/HandFrame" or data.get("units") != "m":
            raise ValueError("Expected points in /World/HandFrame in metres.")
        if data.get("closed") is not True:
            raise ValueError("Close the contour in the editor before fitting it.")
        return cls(data["points"])

    def position(self, s):
        """Return hand-local XYZ in metres at scalar or array progress s."""
        return self.spline(np.remainder(s, 1.0))

    def derivative(self, s):
        """Return d(position)/ds at scalar or array progress s."""
        return self.spline(np.remainder(s, 1.0), 1)

    def tangent(self, s):
        derivative = self.derivative(s)
        speed = np.linalg.norm(derivative, axis=-1, keepdims=True)
        if np.any(speed <= 1e-9):
            raise ValueError("The contour tangent is undefined where the derivative vanishes.")
        return derivative / speed

    def length_m(self):
        """Numerically integrate the length of one lap in metres."""
        def speed(s):
            return np.linalg.norm(self.derivative(s))

        return sum(
            quad(speed, start, end)[0]
            for start, end in zip(self.knots, self.knots[1:])
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Closed surface path JSON export")
    args = parser.parse_args()
    reference = ContourReference.from_json(args.path)
    print(f"Input points: {len(reference.points)}")
    print(f"Spline length: {reference.length_m() * 1000:.2f} mm")
    print(f"Start point in HandFrame (m): {reference.position(0)}")
    print(f"Start unit tangent: {reference.tangent(0)}")


if __name__ == "__main__":
    main()
