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

    def second_derivative(self, s):
        """Return d^2(position)/ds^2 at scalar or array progress s."""
        return self.spline(np.remainder(s, 1.0), 2)

    def tangent(self, s):
        derivative = self.derivative(s)
        speed = np.linalg.norm(derivative, axis=-1, keepdims=True)
        if np.any(speed <= 1e-9):
            raise ValueError("The contour tangent is undefined where the derivative vanishes.")
        return derivative / speed

    def heading(self, s, window_m=0.005):
        """Unit blade heading: the chord direction across a window centred at s.

        Hand-drawn contours wiggle at sub-millimetre scale, so the spline
        tangent swings far more than a blade of finite length can follow. The
        blade heading is the direction of the chord from s - w/2 to s + w/2 (w
        in metres of arc, converted with the lap length). With ``window_m`` 0 it
        is the spline tangent.
        """
        if window_m <= 0:
            return self.tangent(s)
        if not hasattr(self, "_length"):
            self._length = self.length_m()
        half = 0.5 * window_m / self._length
        chord = self.position(np.asarray(s) + half) - self.position(np.asarray(s) - half)
        return chord / np.linalg.norm(chord, axis=-1, keepdims=True)

    def length_m(self):
        """Numerically integrate the length of one lap in metres."""
        def speed(s):
            return np.linalg.norm(self.derivative(s))

        return sum(
            quad(speed, start, end)[0]
            for start, end in zip(self.knots, self.knots[1:])
        )


class StrokeReference:
    """One stroke of a closed contour: from apex ``s_start`` to apex ``s_end``.

    ``direction`` is +1 (increasing s) or -1 (decreasing s). Stroke progress u
    runs from 0 at the start apex to 1 at the end apex; u is linear in the
    contour parameter s. ``tangent`` is the unit direction of travel. A closed
    contour is cut as two strokes with the same start and end apex and opposite
    directions.
    """

    def __init__(self, contour, s_start, s_end, direction):
        if direction not in (1, -1):
            raise ValueError("direction must be +1 or -1.")
        self.contour = contour
        self.s_start = float(np.remainder(s_start, 1.0))
        self.s_end = float(np.remainder(s_end, 1.0))
        self.direction = int(direction)
        self.span = float(np.remainder(direction * (self.s_end - self.s_start), 1.0))
        if self.span <= 1e-9:
            raise ValueError("A stroke needs distinct start and end apexes.")

    def s_of_u(self, u):
        return np.remainder(self.s_start + self.direction * self.span * np.asarray(u, dtype=float), 1.0)

    def position(self, u):
        return self.contour.position(self.s_of_u(u))

    def derivative(self, u):
        """d(position)/du."""
        return self.contour.derivative(self.s_of_u(u)) * (self.direction * self.span)

    def second_derivative(self, u):
        return self.contour.second_derivative(self.s_of_u(u)) * self.span**2

    def tangent(self, u):
        return self.direction * self.contour.tangent(self.s_of_u(u))

    def heading(self, u, window_m=0.005):
        """Unit blade heading along the direction of travel (see ContourReference.heading)."""
        return self.direction * self.contour.heading(self.s_of_u(u), window_m)

    def length_m(self, samples=2000):
        u = np.linspace(0, 1, samples + 1)
        return float(np.linalg.norm(np.diff(self.position(u), axis=0), axis=1).sum())

    def as_dict(self):
        return {"s_start": self.s_start, "s_end": self.s_end, "direction": self.direction}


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
