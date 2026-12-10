"""Plan where to put the hand so the SO-101 can cut a contour the agreed way.

Contour JSON in (``so101.surface_path.v1/v2``, points in ``/World/HandFrame``),
placement JSON out (``so101.hand_placement.v1``). Pure NumPy/SciPy: no Isaac Sim,
no USD at plan time (the hand geometry comes from ``mpcc_data/hand_geometry.npz``).

    python util/plan_placement.py util/mpcc_data/surface_path_drag_refit.json \
        --out util/mpcc_data/placement_current.json [--baseline]

The agreed way to cut
---------------------
* Blade square to the skin: |bevel| <= 10 deg (``--bevel-limit``).
* Sharp edge leading: the blade's heading error on the skin |edge_yaw| <= 10 deg
  (``--edge-yaw-limit``), and always < 90 deg.
* Lean along the travel direction is loose: |lean| <= 30 deg (``--lean-limit``).
* A closed contour is cut as two strokes, both from apex A to apex B, lifting out
  and re-entering in between. A and B start as the two contour points farthest
  apart; nearby splits and both start/end assignments are tried.

Placement rules (the robot stays at the origin; only HandFrame moves)
--------------------------------------------------------------------
1. Any hand rotation, any position on the table (the whole hand over the
   tabletop footprint).
2. The hand's lowest point rests on the tabletop (z = 0.0299 m) or on a support
   at most 3 in (76.2 mm) higher. The forearm capsule must not go below the
   tabletop and is held by its own support (arm board) of at most 3 in.
3. The forearm (capsule, see ``hand_geometry.py``) and the hand must not touch
   the robot base or any arm link, at every configuration of the cut. The arm
   must also stay above the tabletop.
4. The hand is rigid; the contour moves with HandFrame.

Method
------
Hand rotation R = Rz(yaw) Rx(pitch) Ry(roll), with roll about the forearm axis
(HandFrame +y; roll 0 = palm down, 180 = palm up, +-90 = thumb up/down).

1. Orientation screen (analytic): the handle can only move inside the vertical
   plane through the pan axis and the tip. For each rotation and each of 24
   contour points, sweep the handle direction in that plane and record the
   smallest |bevel| that keeps |lean| within its limit. Rotations are scored
   relative to the radial direction, so this runs once for all positions.
2. Position screen: the best rotations are combined with a polar grid of
   contour-centroid positions around the pan axis and the allowed support
   heights. Placement rules 1-2, a coarse base-collision test and a reach
   annulus filter candidates; the orientation metric is recomputed with the
   true arm plane at every point.
3. Batched pointwise IK (Levenberg-Marquardt, numerical Jacobian) on 16
   contour points for the best candidates: tip on the contour, bevel -> 0,
   small lean, joints inside their limits.
4. Strokes: for the best distinct candidates, continuation IK along both
   strokes (0.5 mm steps) including the edge (wrist roll), for several apex
   splits. The blade mounting angle c is chosen to centre both strokes' wrist
   roll ranges inside the joint limits; the strokes are then re-solved with it.
   Collision clearance is checked at every configuration.
5. The best feasible candidate by the score below wins. If none is feasible,
   the best candidate is written with ``"feasible": false`` and the failed
   checks, and the program exits with status 2.

Score (lower is better; only used to rank feasible candidates)::

    J = bevel_max / bevel_limit + 0.5 * bevel_mean / bevel_limit
      + 0.25 * lean_max / lean_limit + 0.25 * edge_yaw_max / edge_yaw_limit
      + 2 * max(0, 15 deg - joint_margin_min) / 15 deg
      + 0.5 * max(0, 15 mm - clearance_min) / 15 mm
      + 0.1 * support_height / 76.2 mm

``joint_margin_min`` is the smallest distance of any joint (wrist roll
included) from its limit over both strokes; ``clearance_min`` is the smallest
robot-to-hand/forearm/tabletop clearance.
"""

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from blade_frame import (  # noqa: E402
    BASE_SHIFT_M, BASE_YAW_RAD, GRIPPER_ROLL_OFFSET_RAD, JOINT_NAMES, TABLE_TOP_Z, TIP_OFFSET_M,
    PlanarArm, URDFModel, blade_axes, blade_metrics, homogeneous, matrix_to_quat_wxyz, rot_x, rot_y, rot_z,
    roll_for_edge, wrap_angle,
)
from contour_reference import ContourReference, StrokeReference  # noqa: E402
from hand_geometry import HandGeometry  # noqa: E402

FORMAT = "so101.hand_placement.v1"
DEG = np.pi / 180
TABLE_X = (-0.455, 0.455)
TABLE_Y = (-1.224, 0.056)
CURRENT_HAND_FRAME = homogeneous(None, [0.0, -0.210, TABLE_TOP_Z])
PAN_XY = URDFModel().pan_axis_xy()
CLEARANCE_CAP_M = 0.025  # hand clearances above this are reported as this value
PHI_RANGE = (-np.pi, np.pi / 6)  # handle directions screened: from horizontal-in to 30 deg above horizontal-out


@dataclass
class PlannerConfig:
    bevel_limit_deg: float = 10.0
    lean_limit_deg: float = 30.0
    edge_yaw_limit_deg: float = 10.0
    max_support_m: float = 0.0762
    forearm_radius_m: float = 0.030
    forearm_length_m: float = 0.250
    tip_tolerance_m: float = 1e-4
    heading_window_m: float = 0.005
    max_midpoint_error_mm: float = 0.25
    min_joint_margin_deg: float = 2.0
    min_clearance_m: float = 0.0
    stroke_step_m: float = 0.0005
    screen_points: int = 36
    ik_points: int = 16
    yaw_step_deg: float = 15.0
    pitch_values_deg: tuple = (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)
    roll_step_deg: float = 20.0
    radius_values_m: tuple = tuple(np.round(np.arange(0.10, 0.301, 0.02), 3))
    azimuth_values_deg: tuple = tuple(np.arange(-60.0, 60.1, 10.0))
    support_samples: int = 5
    keep_rotations: int = 300
    keep_reach: int = 1500
    keep_ik: int = 600
    keep_strokes: int = 10
    apex_splits: int = 3
    jaw_rad: float = 0.0
    seed: int = 0


# --- poses --------------------------------------------------------------------


def hand_rotation(yaw, pitch, roll):
    return rot_z(yaw) @ rot_x(pitch) @ rot_y(roll)


@dataclass
class Pose:
    """HandFrame placement: rotation angles (rad), HandFrame origin, support height."""
    yaw: float
    pitch: float
    roll: float
    position: np.ndarray
    support: float

    @property
    def rotation(self):
        return hand_rotation(self.yaw, self.pitch, self.roll)

    @property
    def matrix(self):
        return homogeneous(self.rotation, self.position)

    def as_dict(self):
        matrix = self.matrix
        return {
            "position_m": [float(v) for v in self.position],
            "quaternion_wxyz": [float(v) for v in matrix_to_quat_wxyz(matrix[:3, :3])],
            "euler_deg": {"convention": "R = Rz(yaw) Rx(pitch) Ry(roll); roll about the forearm axis (HandFrame +y)",
                          "yaw": float(np.rad2deg(self.yaw)), "pitch": float(np.rad2deg(self.pitch)),
                          "roll": float(np.rad2deg(self.roll))},
            "matrix": matrix.tolist(),
        }


def pose_from_centroid(rotation_angles, centroid_world_xy, support, hand, centroid_hand):
    yaw, pitch, roll = rotation_angles
    rotation = hand_rotation(yaw, pitch, roll)
    hand_min, _ = hand.support_profile(rotation)
    z = TABLE_TOP_Z + support - hand_min
    xy = np.asarray(centroid_world_xy) - (rotation @ centroid_hand)[:2]
    return Pose(yaw, pitch, roll, np.array([xy[0], xy[1], z]), support)


# --- analytic orientation screen --------------------------------------------


def orientation_screen(normals, tangents, points, lean_limit, planar=None, margin_min=0.0, steps=120,
                       phi_range=(-np.pi, np.pi)):
    """Best |bevel| per point with the handle inside the arm plane and |lean| <= limit.

    Arrays (..., P, 3) in world. Without ``planar`` only the orientation is
    checked. With a ``PlanarArm`` the handle direction must also be reachable by
    shoulder_lift/elbow_flex/wrist_flex with ``margin_min`` (rad) from their
    limits, evaluated separately for the two elbow branches.

    Returns (bevel, tilt, phi): bevel (..., B, P) in rad (pi/2 where nothing is
    feasible), tilt (..., B, P), phi (..., B, P) the chosen in-plane handle
    angle; B = 1 without ``planar``, 2 with it.
    """
    radial = points[..., :2] - PAN_XY
    rho = np.linalg.norm(radial, axis=-1)
    radial = radial / rho[..., None]
    u1 = np.stack((radial[..., 0], radial[..., 1], np.zeros(rho.shape)), axis=-1)
    n = normals
    t = tangents - np.sum(tangents * n, axis=-1, keepdims=True) * n
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    b = np.cross(n, t)
    d = lambda u, v: np.sum(u * v, axis=-1)[..., None]  # noqa: E731
    phi = np.linspace(phi_range[0], phi_range[1], steps, endpoint=False)
    c, s = np.cos(phi), np.sin(phi)
    hb = c * d(u1, b) + s * b[..., 2:3]
    ht = c * d(u1, t) + s * t[..., 2:3]
    hn = c * d(u1, n) + s * n[..., 2:3]
    ok = (np.abs(ht) <= np.sin(lean_limit)) & (hn <= -0.5)
    if planar is None:
        oks = [ok]
    else:
        _, margin = planar.ik(rho[..., None], points[..., 2:3], phi)
        oks = [ok & (margin[..., k] >= margin_min) for k in range(2)]
    bevels, tilts, phis = [], [], []
    for okb in oks:
        score = np.where(okb, np.abs(hb), 2.0)
        k = score.argmin(axis=-1)
        best = np.take_along_axis(score, k[..., None], axis=-1)[..., 0]
        hn_k = np.take_along_axis(hn, k[..., None], axis=-1)[..., 0]
        bevels.append(np.where(best > 1.5, np.pi / 2, np.arcsin(np.clip(best, 0, 1))))
        tilts.append(np.arccos(np.clip(-hn_k, -1, 1)))
        phis.append(phi[k])
    return np.stack(bevels, axis=-2), np.stack(tilts, axis=-2), np.stack(phis, axis=-2)


# --- batched IK ------------------------------------------------------------------


class IKTask:
    """Targets for a batch of IK problems (world frame)."""

    def __init__(self, target, normal, tangent, mount=None, config=None, roll_free=False):
        cfg = config or PlannerConfig()
        self.target = np.asarray(target, dtype=float)
        n = np.asarray(normal, dtype=float)
        n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        t = np.asarray(tangent, dtype=float)
        t = t - np.sum(t * n, axis=-1, keepdims=True) * n
        t /= np.linalg.norm(t, axis=-1, keepdims=True)
        self.n, self.t, self.b = n, t, np.cross(n, t)
        self.mount = None if mount is None else np.broadcast_to(np.asarray(mount, dtype=float),
                                                               self.target.shape[:-1])
        self.lean_limit = cfg.lean_limit_deg * DEG
        self.roll_free = roll_free
        self.previous = None  # joints at the previous sample (continuation smoothing)
        self.smooth = np.array([0.05, 0.3, 0.3, 0.3, 0.02])  # per joint, per degree of change


def ik_residual(model, q, task, roll_ref):
    g = model.gripper_pose(q)
    rotation = g[..., :3, :3]
    tip = g[..., :3, 3] + rotation @ model.tip_offset
    h = -rotation[..., :, 2]
    one = np.sin(DEG)
    dot = lambda u, v: np.sum(u * v, axis=-1)  # noqa: E731
    ht = dot(h, task.t)
    res = [
        (tip - task.target) / 1e-5,
        (dot(h, task.b) / one)[..., None],
        (0.05 * ht / one)[..., None],
        (np.sign(ht) * np.maximum(0, np.abs(ht) - np.sin(task.lean_limit)) / one)[..., None],
        (np.maximum(0, dot(h, task.n) + 0.5) / one)[..., None],
    ]
    if task.mount is not None:
        e = (rotation[..., :, 0] * np.cos(task.mount)[..., None]
             + rotation[..., :, 1] * np.sin(task.mount)[..., None])
        res.append((0.5 * dot(e, task.b) / one)[..., None])
        res.append((np.maximum(0, -dot(e, task.t)) / one)[..., None])
    else:
        res.append((0.01 * (q[..., 4] - roll_ref) / DEG)[..., None])
    lo, hi = model.joint_limits.T
    band = 5 * DEG
    lower = np.maximum(0, lo + band - q)
    upper = np.maximum(0, q - (hi - band))
    if task.roll_free:
        lower[..., 4] = upper[..., 4] = 0
    res.append(1.0 * (lower + upper) / DEG)
    if task.previous is not None:
        res.append(task.smooth * (q - task.previous) / DEG)
    return np.concatenate(res, axis=-1)


def _project_position(model, q, target, lo, hi, steps=4):
    """Damped Newton steps on the tip position only (minimum-norm joint change)."""
    for _ in range(steps):
        error = target - model.tip_position(q)
        jac = model.position_jacobian(q)
        jjt = jac @ np.swapaxes(jac, -1, -2) + 1e-8 * np.eye(3)
        q = np.clip(q + np.einsum("...ji,...j->...i", jac, np.linalg.solve(jjt, error[..., None])[..., 0]), lo, hi)
    return q


def solve_ik(model, q0, task, iterations=30, roll_ref=None, max_step=0.15):
    """Task-priority IK over a batch, with box limits. Returns (q, residual cost).

    The tip position is the primary task: every iteration re-projects the joints
    onto it with Newton steps. The blade goals (bevel, lean, edge, joint-limit
    margins) are minimised inside the 2-D null space of the position Jacobian,
    so they are never traded against position and the arm's self-motion (moving
    the handle angle while the tip stays put) is not slowed by a stiff position
    weight. The returned cost includes the position residual (0.01 mm units).
    """
    q = np.array(q0, dtype=float)
    lo, hi = model.joint_limits.T.copy()
    if task.roll_free:
        lo[4], hi[4] = -4 * np.pi, 4 * np.pi
    q = np.clip(q, lo, hi)
    roll_ref = q[..., 4].copy() if roll_ref is None else roll_ref

    def secondary(qq):
        return ik_residual(model, qq, task, roll_ref)[..., 3:]

    q = _project_position(model, q, task.target, lo, hi, steps=6)
    r = secondary(q)
    cost = np.sum(r * r, axis=-1)
    mu = np.full(q.shape[:-1], 1e-4)
    eps = 1e-6
    for _ in range(iterations):
        jac = np.empty(r.shape + (5,))
        for j in range(5):
            dq = q.copy()
            dq[..., j] += eps
            jac[..., j] = (secondary(dq) - r) / eps
        jp = model.position_jacobian(q)
        _, _, vt = np.linalg.svd(jp)
        null = np.swapaxes(vt[..., 3:, :], -1, -2)  # (..., 5, 2)
        a = jac @ null
        ata = np.swapaxes(a, -1, -2) @ a
        g = np.einsum("...ij,...i->...j", a, r)
        z = -np.linalg.solve(ata + mu[..., None, None] * np.eye(2), g[..., None])[..., 0]
        size = np.linalg.norm(z, axis=-1, keepdims=True)
        z = z * np.minimum(1.0, max_step / np.maximum(size, 1e-12))
        trial = np.clip(q + np.einsum("...ij,...j->...i", null, z), lo, hi)
        trial = _project_position(model, trial, task.target, lo, hi, steps=4)
        r_trial = secondary(trial)
        cost_trial = np.sum(r_trial * r_trial, axis=-1)
        on_target = np.linalg.norm(model.tip_position(trial) - task.target, axis=-1) < 2e-6
        better = (cost_trial < cost) & on_target
        q = np.where(better[..., None], trial, q)
        r = np.where(better[..., None], r_trial, r)
        cost = np.where(better, cost_trial, cost)
        mu = np.where(better, mu / 3, mu * 5).clip(1e-9, 1e6)
    q = _project_position(model, q, task.target, lo, hi, steps=3)
    full = ik_residual(model, q, task, roll_ref)
    return q, np.sum(full * full, axis=-1)


# --- candidate evaluation ----------------------------------------------------------


@dataclass
class Candidate:
    pose: Pose
    screen_score: float = np.inf
    ik_score: float = np.inf
    ik_metrics: dict = field(default_factory=dict)
    ik_joints: np.ndarray = None
    result: dict = None
    score: float = np.inf
    feasible: bool = False
    violations: list = field(default_factory=list)


class Planner:
    def __init__(self, contour, hand, config=None, model=None, log=print):
        self.cfg = config or PlannerConfig()
        self.contour = contour
        self.hand = hand
        self.model = model or URDFModel()
        self.log = log
        self.length = contour.length_m()
        s = np.linspace(0, 1, self.cfg.screen_points, endpoint=False)
        self.screen_s = s
        self.screen_p = contour.position(s)
        self.screen_n = hand.skin_normals(self.screen_p)
        self.screen_t = contour.heading(s, self.cfg.heading_window_m)
        self.centroid = contour.position(np.linspace(0, 1, 400, endpoint=False)).mean(axis=0)
        self.ik_s, self.ik_p, self.ik_n, self.ik_t = s, self.screen_p, self.screen_n, self.screen_t
        self.planar = PlanarArm(self.model)
        self.timings = {}
        self.counts = {}

    # --- stage 1 ---------------------------------------------------------------

    def rotation_grid(self):
        cfg = self.cfg
        yaw = np.arange(0, 360, cfg.yaw_step_deg) * DEG
        pitch = np.array(cfg.pitch_values_deg) * DEG
        roll = np.arange(-180, 180, cfg.roll_step_deg) * DEG
        grid = np.array(np.meshgrid(yaw, pitch, roll, indexing="ij")).reshape(3, -1).T
        return grid

    def support_interval(self, rotations):
        hand_min, forearm_min = self.hand.support_profile(rotations)
        d = forearm_min - hand_min
        lo = np.maximum(0.0, -d)
        hi = np.minimum(self.cfg.max_support_m, self.cfg.max_support_m - d)
        return lo, hi

    def stage_rotations(self):
        """Stage 1: orientation-only screen of all rotations at a reference position."""
        cfg = self.cfg
        grid = self.rotation_grid()
        rotations = hand_rotation(grid[:, 0], grid[:, 1], grid[:, 2])
        lo, hi = self.support_interval(rotations)
        ok = lo <= hi
        ref = PAN_XY + np.array([0.0, -0.20])  # contour centroid straight ahead at 0.2 m
        p = np.einsum("rij,pj->rpi", rotations, self.screen_p - self.centroid)
        p[..., :2] += ref
        n = np.einsum("rij,pj->rpi", rotations, self.screen_n)
        t = np.einsum("rij,pj->rpi", rotations, self.screen_t)
        bevel, tilt, _ = orientation_screen(n, t, p, cfg.lean_limit_deg * DEG)
        bevel, tilt = bevel[:, 0], tilt[:, 0]
        score = bevel.max(axis=1) + 0.5 * bevel.mean(axis=1) + 0.05 * tilt.mean(axis=1)
        score[~ok] = np.inf
        order = np.argsort(score)
        keep = [i for i in order[:cfg.keep_rotations] if np.isfinite(score[i])]
        self.counts["rotations"] = len(grid)
        self.counts["rotations_support_ok"] = int(ok.sum())
        self.best_orientation_bevel_deg = float(np.rad2deg(bevel[order[0]].max()))
        return grid[keep], score[keep], lo[keep], hi[keep]

    def stage_reach(self, rotations, lo, hi):
        """Stage 2a: reach-aware orientation screen over (rotation, radius, support).

        Positions are relative to the radial direction, so the result holds for
        every azimuth around the pan axis.
        """
        cfg = self.cfg
        radius = np.array(cfg.radius_values_m)
        frac = np.linspace(0, 1, cfg.support_samples)
        combos = []
        for r, (angles, s_lo, s_hi) in enumerate(zip(rotations, lo, hi)):
            for sup in np.unique(np.round(s_lo + frac * (s_hi - s_lo), 4)):
                for rad in radius:
                    combos.append((r, rad, sup))
        combos = np.array(combos)
        rot_all = hand_rotation(rotations[:, 0], rotations[:, 1], rotations[:, 2])
        hand_min, _ = self.hand.support_profile(rot_all, coarse=True)
        scores = np.full(len(combos), np.inf)
        branch = np.zeros(len(combos), dtype=int)
        phis = np.zeros((len(combos), len(self.screen_p)))
        chunk = 1500
        for c0 in range(0, len(combos), chunk):
            part = combos[c0:c0 + chunk]
            ri = part[:, 0].astype(int)
            rot = rot_all[ri]
            z = TABLE_TOP_Z + part[:, 2] - hand_min[ri]
            centroid = np.column_stack((PAN_XY[0] + 0 * part[:, 1], PAN_XY[1] - part[:, 1], z))
            origin = centroid - np.einsum("kij,j->ki", rot, self.centroid) * np.array([1, 1, 0])
            p = np.einsum("kij,pj->kpi", rot, self.screen_p) + origin[:, None]
            n = np.einsum("kij,pj->kpi", rot, self.screen_n)
            t = np.einsum("kij,pj->kpi", rot, self.screen_t)
            bevel, tilt, phi = orientation_screen(n, t, p, cfg.lean_limit_deg * DEG, self.planar, 3 * DEG,
                                                  steps=72, phi_range=PHI_RANGE)
            # bevel (k, 2, P)
            sc = bevel.max(axis=-1) + 0.5 * bevel.mean(axis=-1) + 0.05 * tilt.mean(axis=-1)
            k = sc.argmin(axis=-1)
            scores[c0:c0 + chunk] = sc[np.arange(len(part)), k]
            branch[c0:c0 + chunk] = k
            phis[c0:c0 + chunk] = phi[np.arange(len(part)), k]
        self.counts["reach_combos"] = len(combos)
        return combos, scores, branch, phis

    def stage_positions(self, rotations, combos, scores, branch, phis, keep):
        """Stage 2b: place the best combos at each azimuth and apply placement-rule filters."""
        cfg = self.cfg
        azimuth = np.array(cfg.azimuth_values_deg) * DEG
        out = []
        order = np.argsort(scores)[:keep]
        order = order[np.isfinite(scores[order]) & (scores[order] < np.pi / 2)]
        pan_lo, pan_hi = self.model.joint_limits[0] + np.array([5, -5]) * DEG
        for i in order:
            r, rad, sup = combos[i]
            yaw_rel, pitch, roll = rotations[int(r)]
            yaw = yaw_rel + azimuth
            rot = hand_rotation(yaw, np.full_like(yaw, pitch), np.full_like(yaw, roll))
            hand_min, _ = self.hand.support_profile(rot[0], coarse=True)
            z = TABLE_TOP_Z + sup - hand_min
            centroid_xy = PAN_XY + rad * np.column_stack((-np.sin(azimuth), -np.cos(azimuth)))
            origin_xy = centroid_xy - np.einsum("kij,j->ki", rot, self.centroid)[:, :2]
            origin = np.column_stack((origin_xy, np.full(len(yaw), z)))
            hull = np.einsum("kij,hj->khi", rot, self.hand.hull_coarse) + origin[:, None]
            on_table = ((hull[..., 0] >= TABLE_X[0]) & (hull[..., 0] <= TABLE_X[1])
                        & (hull[..., 1] >= TABLE_Y[0]) & (hull[..., 1] <= TABLE_Y[1])).all(axis=1)
            base_ok = (np.linalg.norm(hull[..., :2] - PAN_XY, axis=-1) > 0.07).all(axis=1)
            start = np.einsum("kij,j->ki", rot, self.hand.forearm.start) + origin
            end = np.einsum("kij,j->ki", rot, self.hand.forearm.end) + origin
            seg = np.linspace(0, 1, 12)
            line = start[:, None] + seg[None, :, None] * (end - start)[:, None]
            near = ((np.linalg.norm(line[..., :2] - PAN_XY, axis=-1) < 0.07 + cfg.forearm_radius_m)
                    & (line[..., 2] - cfg.forearm_radius_m < 0.15))
            base_ok &= ~near.any(axis=1)
            p = np.einsum("kij,pj->kpi", rot, self.screen_p) + origin[:, None]
            pan = self.planar.pan_for(p)
            pan_ok = ((pan >= pan_lo) & (pan <= pan_hi)).all(axis=1)
            for k in np.flatnonzero(on_table & base_ok & pan_ok):
                pose = Pose(float(wrap_angle(yaw[k])), float(pitch), float(roll), origin[k], float(sup))
                out.append((pose, float(scores[i] + 0.001 * abs(azimuth[k]) / DEG), int(branch[i]), phis[i]))
        self.counts["placements_passing_rules"] = len(out)
        return out

    # --- stage 3 -----------------------------------------------------------------

    def stage_pointwise_ik(self, entries):
        cfg = self.cfg
        poses = [e[0] for e in entries]
        rot = np.array([p.rotation for p in poses])
        origin = np.array([p.position for p in poses])
        target = np.einsum("kij,pj->kpi", rot, self.ik_p) + origin[:, None]
        n = np.einsum("kij,pj->kpi", rot, self.ik_n)
        t = np.einsum("kij,pj->kpi", rot, self.ik_t)
        task = IKTask(target, n, t, config=cfg)
        branch = np.array([e[2] for e in entries])[:, None] * np.ones(target.shape[:2], dtype=int)
        phi = np.array([e[3] for e in entries])
        seed = self.planar.seed(target, phi, branch)
        q, _ = solve_ik(self.model, seed, task, iterations=15)
        return q, self.pointwise_metrics(q, task)

    def pointwise_metrics(self, q, task):
        g = self.model.gripper_pose(q)
        tip = g[..., :3, 3] + g[..., :3, :3] @ self.model.tip_offset
        h = -g[..., :3, 2]
        err = np.linalg.norm(tip - task.target, axis=-1)
        bevel = np.abs(np.arcsin(np.clip(np.sum(h * task.b, axis=-1), -1, 1)))
        lean = np.abs(np.arcsin(np.clip(np.sum(h * task.t, axis=-1), -1, 1)))
        lo, hi = self.model.joint_limits.T
        margin = np.minimum(q - lo, hi - q)[..., :4].min(axis=-1)
        branch = self.planar.branch_of(q)
        consistent = (branch == branch[..., :1]).all(axis=-1)
        return {"err": err.max(axis=-1), "bevel_max": bevel.max(axis=-1), "bevel_mean": bevel.mean(axis=-1),
                "lean_max": lean.max(axis=-1), "margin": margin.min(axis=-1), "consistent": consistent}

    def ik_score(self, m, support):
        cfg = self.cfg
        b = cfg.bevel_limit_deg * DEG
        score = (m["bevel_max"] / b + 0.5 * m["bevel_mean"] / b + 0.25 * m["lean_max"] / (cfg.lean_limit_deg * DEG)
                 + 2 * np.maximum(0, 15 * DEG - m["margin"]) / (15 * DEG) + 0.1 * support / cfg.max_support_m)
        bad = (m["err"] > 5 * cfg.tip_tolerance_m) | (m["margin"] < 0) | ~m["consistent"]
        return np.where(bad, score + 100, score)

    # --- stage 3b: local refinement --------------------------------------------------

    def pose_from_params(self, x):
        """x = (yaw, pitch, roll, centroid_x, centroid_y, support) -> Pose (exact support height)."""
        rot = hand_rotation(x[0], x[1], x[2])
        hand_min, _ = self.hand.support_profile(rot)
        z = TABLE_TOP_Z + x[5] - hand_min
        xy = np.array(x[3:5]) - (rot @ self.centroid)[:2]
        return Pose(float(wrap_angle(x[0])), float(x[1]), float(x[2]), np.array([xy[0], xy[1], z]), float(x[5]))

    def params_from_pose(self, pose):
        c = pose.rotation @ self.centroid + pose.position
        return np.array([pose.yaw, pose.pitch, pose.roll, c[0], c[1], pose.support])

    def rules_ok(self, pose):
        r = self.placement_checks(pose)
        return (r["hand_on_table_footprint"] and r["hand_rests_on_support"] and r["forearm_above_tabletop"]
                and r["forearm_support_within_limit"])

    def refine(self, cands, iterations=8):
        """Pattern search on (yaw, pitch, roll, centroid x/y, support) with the pointwise IK score."""
        steps0 = np.array([6 * DEG, 6 * DEG, 6 * DEG, 0.010, 0.010, 0.010])
        steps = np.tile(steps0, (len(cands), 1))
        params = np.array([self.params_from_pose(c.pose) for c in cands])
        scores = np.array([c.ik_score for c in cands])
        joints = np.array([c.ik_joints for c in cands])
        for _ in range(iterations):
            trial_params, owners = [], []
            for i in range(len(cands)):
                for k in range(6):
                    for sign in (1, -1):
                        x = params[i].copy()
                        x[k] += sign * steps[i, k]
                        x[5] = np.clip(x[5], 0.0, self.cfg.max_support_m)
                        trial_params.append(x)
                        owners.append(i)
            poses = [self.pose_from_params(x) for x in trial_params]
            valid = np.array([self.rules_ok(p) for p in poses])
            rot = np.array([p.rotation for p in poses])
            origin = np.array([p.position for p in poses])
            target = np.einsum("kij,pj->kpi", rot, self.ik_p) + origin[:, None]
            task = IKTask(target, np.einsum("kij,pj->kpi", rot, self.ik_n), np.einsum("kij,pj->kpi", rot, self.ik_t),
                          config=self.cfg)
            seed = joints[owners].copy()
            seed[..., 0] = self.planar.pan_for(target)
            q, _ = solve_ik(self.model, seed, task, iterations=8)
            metrics = self.pointwise_metrics(q, task)
            sc = self.ik_score(metrics, np.array([p.support for p in poses])) + np.where(valid, 0, 1000)
            owners = np.array(owners)
            for i in range(len(cands)):
                mine = np.flatnonzero(owners == i)
                best = mine[sc[mine].argmin()]
                if sc[best] < scores[i] - 1e-4:
                    params[i], scores[i], joints[i] = trial_params[best], sc[best], q[best]
                    cands[i].pose = poses[best]
                    cands[i].ik_metrics = {k: v[best] for k, v in metrics.items()}
                else:
                    steps[i] *= 0.5
            for i, c in enumerate(cands):
                c.ik_score, c.ik_joints = float(scores[i]), joints[i]
        return cands

    # --- stage 4 -------------------------------------------------------------------

    def apex_pairs(self):
        """Apex splits (A, B) that balance how far the tangent turns on each stroke.

        Each stroke's wrist roll range follows the range of the tangent's heading
        along it, so the split minimises the larger of the two heading ranges
        (heading measured in the contour's best-fit plane), with a small
        preference for strokes of similar length. The best three distinct
        splits are returned in both start/end assignments.
        """
        count = 360
        s = np.linspace(0, 1, count, endpoint=False)
        p = self.contour.position(s)
        normal = np.linalg.svd(p - p.mean(axis=0))[2][2]
        t = self.contour.heading(s, self.cfg.heading_window_m)
        t = t - np.outer(t @ normal, normal)
        e1 = t[0] / np.linalg.norm(t[0])
        e2 = np.cross(normal, e1)
        heading = np.unwrap(np.arctan2(t @ e2, t @ e1))
        heading = np.r_[heading, heading + (heading[-1] - heading[0] + (heading[1] - heading[0]))]
        seg = np.linalg.norm(np.diff(np.vstack((p, p[:1])), axis=0), axis=1)
        cum = np.r_[0, np.cumsum(np.r_[seg, seg])]
        options = []
        step = 5
        for i in range(0, count, step):
            for j in range(i + step, i + count - step + 1, step):
                fwd = heading[i:j + 1]
                back = heading[j:i + count + 1]
                spread = max(np.ptp(fwd), np.ptp(back))
                length_fwd = cum[j] - cum[i]
                length_back = cum[i + count] - cum[j]
                balance = abs(length_fwd - length_back) / (length_fwd + length_back)
                options.append((spread + 0.3 * balance, s[i], s[j % count]))
        options.sort()
        pairs = []
        for _, a, b in options:
            if any(min(abs(a - x) % 1, 1 - abs(a - x) % 1) < 0.06 and
                   min(abs(b - y) % 1, 1 - abs(b - y) % 1) < 0.06 for x, y in pairs):
                continue
            pairs.append((a, b))
            if len(pairs) == self.cfg.apex_splits:
                break
        return [pp for a, b in pairs for pp in ((a, b), (b, a))]

    def prepare_job(self, pose, stroke, count):
        u = np.linspace(0, 1, count)
        p_h = stroke.position(u)
        n_h = self.hand.skin_normals(p_h)
        t_h = stroke.heading(u, self.cfg.heading_window_m)
        rot, origin = pose.rotation, pose.position
        return {"stroke": stroke, "pose": pose, "u": u, "s": stroke.s_of_u(u), "hand_points": p_h,
                "target": p_h @ rot.T + origin, "normal": n_h @ rot.T, "tangent": t_h @ rot.T}

    def continuation(self, jobs, q_start, mount, roll_free):
        """Lockstep continuation IK along a batch of strokes with equal sample counts."""
        target = np.stack([j["target"] for j in jobs])
        normal = np.stack([j["normal"] for j in jobs])
        tangent = np.stack([j["tangent"] for j in jobs])
        count, size = target.shape[0], target.shape[1]
        mount = np.broadcast_to(np.asarray(mount, dtype=float), (count,)).copy()
        joints = np.zeros((count, size, 5))
        q = np.array(q_start, dtype=float)
        for i in range(size):
            if i > 1:
                q = 2 * joints[:, i - 1] - joints[:, i - 2]
            elif i == 1:
                q = joints[:, 0].copy()
            if i > 0:
                q[:, 4] = roll_for_edge(self.model, q, tangent[:, i], mount)
            task = IKTask(target[:, i], normal[:, i], tangent[:, i], mount=mount, config=self.cfg,
                          roll_free=roll_free)
            if i > 0:
                task.previous = joints[:, i - 1]
            q, _ = solve_ik(self.model, q, task, iterations=40 if i == 0 else 10,
                            max_step=0.15 if i == 0 else 0.04)
            joints[:, i] = q
        return joints

    def choose_mount(self, stroke_results):
        lo, hi = self.model.joint_limits[4]
        ranges = [(r["joints"][:, 4].min(), r["joints"][:, 4].max()) for r in stroke_results]
        best = (-np.inf, 0.0, [0] * len(ranges))
        for c in np.arange(-180, 180, 0.5) * DEG:
            margins, shifts = [], []
            for a, b in ranges:
                options = []
                for k in range(-3, 4):
                    off = -c + 2 * np.pi * k
                    options.append((min(a + off - lo, hi - (b + off)), off))
                m, off = max(options)
                margins.append(m)
                shifts.append(off)
            if min(margins) > best[0] + 1e-9 or (abs(min(margins) - best[0]) < 1e-9 and abs(c) < abs(best[1])):
                best = (min(margins), c, shifts)
        return best

    def stroke_metrics(self, result, mount, pose):
        model = self.model
        q = result["joints"]
        g = model.gripper_pose(q)
        tip = g[:, :3, 3] + g[:, :3, :3] @ model.tip_offset
        h, e = blade_axes(g[:, :3, :3], mount)
        m = blade_metrics(h, e, result["normal"], result["tangent"])
        lo, hi = model.joint_limits.T
        margin = np.minimum(q - lo, hi - q).min(axis=0)
        sv = np.linalg.svd(model.position_jacobian(q), compute_uv=False)[:, -1]
        # midpoint check between samples (linear joint interpolation)
        mid_q = 0.5 * (q[1:] + q[:-1])
        mid_u = 0.5 * (result["u"][1:] + result["u"][:-1])
        mid_err = np.linalg.norm(model.tip_position(mid_q) - result["stroke"].position(mid_u) @ pose.rotation.T
                                 - pose.position, axis=1)
        step = np.abs(np.diff(q, axis=0)).max(axis=0)
        return {
            "samples": int(len(q)),
            "max_joint_step_deg": {name: float(np.rad2deg(v)) for name, v in zip(JOINT_NAMES, step)},
            "tip_error_max_mm": float(1000 * np.linalg.norm(tip - result["target"], axis=1).max()),
            "tip_error_midpoint_max_mm": float(1000 * mid_err.max()),
            "bevel_max_deg": float(np.rad2deg(np.abs(m["bevel"]).max())),
            "bevel_mean_deg": float(np.rad2deg(np.abs(m["bevel"]).mean())),
            "lean_max_deg": float(np.rad2deg(np.abs(m["lean"]).max())),
            "lean_mean_deg": float(np.rad2deg(m["lean"].mean())),
            "tilt_max_deg": float(np.rad2deg(m["tilt"].max())),
            "edge_angle_max_deg": float(np.rad2deg(m["edge_angle"].max())),
            "edge_yaw_max_deg": float(np.rad2deg(np.abs(m["edge_yaw"]).max())),
            "edge_leading_all": bool(m["edge_leading"].all()),
            "joint_margin_min_deg": {name: float(np.rad2deg(v)) for name, v in zip(JOINT_NAMES, margin)},
            "wrist_roll_range_deg": [float(np.rad2deg(q[:, 4].min())), float(np.rad2deg(q[:, 4].max()))],
            "wrist_roll_span_deg": float(np.rad2deg(np.ptp(q[:, 4]))),
            "jacobian_min_singular_value_m_per_rad": float(sv.min()),
            "_bevel": m["bevel"], "_lean": m["lean"], "_edge_yaw": m["edge_yaw"],
        }

    def clearance(self, pose, joint_sets):
        """Smallest clearances (m) over all configurations: hand, forearm, tabletop."""
        model = self.model
        inv = np.linalg.inv(pose.matrix)
        out = {"hand_m": np.inf, "forearm_m": np.inf, "tabletop_m": np.inf}
        worst = {}
        reach = 0.06
        lo = self.hand.bbox_min - reach
        hi = self.hand.bbox_max + reach
        cap = self.hand.forearm
        for q in joint_sets:
            points, labels = model.world_points(q, jaw=self.cfg.jaw_rad)
            local = points @ inv[:3, :3].T + inv[:3, 3]
            near = np.all((local >= lo) & (local <= hi), axis=1)
            if near.any():
                d = self.hand.signed_distance(local[near], upper_bound=CLEARANCE_CAP_M)
                k = d.argmin()
                if d[k] < out["hand_m"]:
                    out["hand_m"] = float(d[k])
                    worst["hand"] = str(labels[near][k])
            d = cap.distance(local)
            k = d.argmin()
            if d[k] < out["forearm_m"]:
                out["forearm_m"] = float(d[k])
                worst["forearm"] = str(labels[k])
            movable = labels != "base_link"
            z = points[movable, 2] - TABLE_TOP_Z
            k = z.argmin()
            if z[k] < out["tabletop_m"]:
                out["tabletop_m"] = float(z[k])
                worst["tabletop"] = str(labels[movable][k])
        out["closest_part"] = worst
        out["min_m"] = float(min(out["hand_m"], out["forearm_m"], out["tabletop_m"]))
        return out

    def placement_checks(self, pose):
        """Placement rules 1-2 (rule 3 is the clearance check, rule 4 holds by construction)."""
        rot, origin = pose.rotation, pose.position
        hull = self.hand.hull @ rot.T + origin
        cap = self.hand.forearm.transformed(pose.matrix)
        forearm_min = min(cap.start[2], cap.end[2]) - cap.radius
        hand_min = hull[:, 2].min()
        return {
            "hand_on_table_footprint": bool((hull[:, 0] >= TABLE_X[0]).all() and (hull[:, 0] <= TABLE_X[1]).all()
                                            and (hull[:, 1] >= TABLE_Y[0]).all() and (hull[:, 1] <= TABLE_Y[1]).all()),
            "hand_support_height_m": float(hand_min - TABLE_TOP_Z),
            "hand_rests_on_support": bool(-1e-6 <= hand_min - TABLE_TOP_Z <= self.cfg.max_support_m + 1e-6),
            "forearm_support_height_m": float(forearm_min - TABLE_TOP_Z),
            "forearm_above_tabletop": bool(forearm_min >= TABLE_TOP_Z - 1e-6),
            "forearm_support_within_limit": bool(forearm_min - TABLE_TOP_Z <= self.cfg.max_support_m + 1e-6),
            "forearm_axis_world": (cap.end - cap.start).tolist(),
        }

    def evaluate_candidates(self, cands, pairs):
        """Solve both strokes for every candidate and apex split (batched); keep each candidate's best split."""
        jobs, index = [], []
        strokes = {}
        for ci, cand in enumerate(cands):
            for pi, (a, b) in enumerate(pairs):
                for d in (+1, -1):
                    strokes[(ci, pi, d)] = StrokeReference(self.contour, a, b, d)
        count = max(int(np.ceil(s.length_m() / self.cfg.stroke_step_m)) + 1 for s in strokes.values())
        q_start = []
        for (ci, pi, d), stroke in strokes.items():
            job = self.prepare_job(cands[ci].pose, stroke, count)
            a = pairs[pi][0]
            k = np.argmin(np.abs(wrap_angle(2 * np.pi * (self.ik_s - a))))
            q = cands[ci].ik_joints[k].copy()
            q[4] = roll_for_edge(self.model, q, job["tangent"][0], 0.0)
            jobs.append(job)
            index.append((ci, pi, d))
            q_start.append(q)
        first = self.continuation(jobs, np.array(q_start), 0.0, roll_free=True)
        mounts = np.zeros(len(jobs))
        q_start = first[:, 0].copy()
        position = {key: i for i, key in enumerate(index)}
        for ci in range(len(cands)):
            for pi in range(len(pairs)):
                i1, i2 = position[(ci, pi, +1)], position[(ci, pi, -1)]
                _, mount, shifts = self.choose_mount([{"joints": first[i1]}, {"joints": first[i2]}])
                mounts[[i1, i2]] = mount
                q_start[i1, 4] += shifts[0]
                q_start[i2, 4] += shifts[1]
        final = self.continuation(jobs, q_start, mounts, roll_free=False)
        for job, q, mount in zip(jobs, final, mounts):
            job["joints"] = q
            job["mount"] = mount
            job["metrics"] = self.stroke_metrics(job, mount, job["pose"])
        for ci, cand in enumerate(cands):
            best = None
            for pi in range(len(pairs)):
                pair_jobs = [jobs[position[(ci, pi, +1)]], jobs[position[(ci, pi, -1)]]]
                summary = self.summarise([j["metrics"] for j in pair_jobs], cand.pose, None)
                if best is None or summary["score"] < best[0]["score"]:
                    best = (summary, pi, pair_jobs)
            _, pi, pair_jobs = best
            clear = self.clearance(cand.pose, np.vstack([j["joints"] for j in pair_jobs]))
            summary = self.summarise([j["metrics"] for j in pair_jobs], cand.pose, clear)
            cand.result = {"summary": summary, "apex": pairs[pi], "mount": pair_jobs[0]["mount"],
                           "strokes": pair_jobs, "metrics": [j["metrics"] for j in pair_jobs],
                           "clearance": clear}
            cand.score, cand.feasible, cand.violations = summary["score"], summary["feasible"], summary["violations"]

    def summarise(self, metrics, pose, clear):
        cfg = self.cfg
        bevel_max = max(m["bevel_max_deg"] for m in metrics)
        bevel_mean = np.mean([m["bevel_mean_deg"] for m in metrics])
        lean_max = max(m["lean_max_deg"] for m in metrics)
        yaw_max = max(m["edge_yaw_max_deg"] for m in metrics)
        margin = min(min(m["joint_margin_min_deg"].values()) for m in metrics)
        tip = max(m["tip_error_max_mm"] for m in metrics)
        mid = max(m["tip_error_midpoint_max_mm"] for m in metrics)
        clearance = clear["min_m"] if clear else np.inf
        rules = self.placement_checks(pose)
        score = (bevel_max / cfg.bevel_limit_deg + 0.5 * bevel_mean / cfg.bevel_limit_deg
                 + 0.25 * lean_max / cfg.lean_limit_deg + 0.25 * yaw_max / cfg.edge_yaw_limit_deg
                 + 2 * max(0, 15 - margin) / 15 + 0.5 * max(0, 0.015 - min(clearance, 1.0)) / 0.015
                 + 0.1 * pose.support / cfg.max_support_m)
        violations = []
        if tip > 1000 * cfg.tip_tolerance_m:
            violations.append(f"tip error {tip:.3f} mm > {1000 * cfg.tip_tolerance_m:.3f} mm")
        if mid > cfg.max_midpoint_error_mm:
            violations.append(f"joint path not continuous: tip error between samples {mid:.2f} mm > "
                              f"{cfg.max_midpoint_error_mm} mm")
        if bevel_max > cfg.bevel_limit_deg:
            violations.append(f"bevel {bevel_max:.2f} deg > {cfg.bevel_limit_deg} deg")
        if lean_max > cfg.lean_limit_deg:
            violations.append(f"lean {lean_max:.2f} deg > {cfg.lean_limit_deg} deg")
        if yaw_max > cfg.edge_yaw_limit_deg:
            violations.append(f"edge yaw {yaw_max:.2f} deg > {cfg.edge_yaw_limit_deg} deg")
        if not all(m["edge_leading_all"] for m in metrics):
            violations.append("edge not leading everywhere")
        if margin < cfg.min_joint_margin_deg:
            violations.append(f"joint margin {margin:.2f} deg < {cfg.min_joint_margin_deg} deg")
        if clear is not None and clearance <= cfg.min_clearance_m:
            violations.append(f"collision clearance {1000 * clearance:.1f} mm <= {1000 * cfg.min_clearance_m} mm "
                              f"({clear['closest_part']})")
        for key in ("hand_on_table_footprint", "hand_rests_on_support", "forearm_above_tabletop",
                    "forearm_support_within_limit"):
            if not rules[key]:
                violations.append(f"placement rule failed: {key}")
        return {"score": float(score + (100 if violations else 0)), "feasible": not violations,
                "violations": violations, "bevel_max_deg": bevel_max, "bevel_mean_deg": float(bevel_mean),
                "lean_max_deg": lean_max, "edge_yaw_max_deg": yaw_max, "joint_margin_min_deg": margin,
                "tip_error_max_mm": tip, "clearance_min_m": clearance, "rules": rules}

    # --- driver ---------------------------------------------------------------------

    def run(self):
        cfg = self.cfg
        t0 = time.perf_counter()
        rotations, rot_scores, lo, hi = self.stage_rotations()
        self.timings["orientation_screen_s"] = time.perf_counter() - t0
        self.log(f"[1] orientation screen: {self.counts['rotations']} rotations, "
                 f"{self.counts['rotations_support_ok']} meet the support rules, kept {len(rotations)} "
                 f"(best bevel ignoring reach {self.best_orientation_bevel_deg:.1f} deg)")

        t = time.perf_counter()
        combos, scores, branch, phis = self.stage_reach(rotations, lo, hi)
        entries = self.stage_positions(rotations, combos, scores, branch, phis, cfg.keep_reach)
        self.timings["position_screen_s"] = time.perf_counter() - t
        if not entries:
            raise RuntimeError("No hand placement satisfies the placement rules and the reach screen "
                               "(the arm cannot hold the blade square to this contour anywhere on the table).")
        entries.sort(key=lambda e: e[1])
        entries = entries[:cfg.keep_ik]
        for pose, *_ in entries:  # exact support height with the full hull
            hand_min, _ = self.hand.support_profile(pose.rotation)
            pose.position = np.array([pose.position[0], pose.position[1], TABLE_TOP_Z + pose.support - hand_min])
        self.log(f"[2] reach screen: {self.counts['reach_combos']} rotation/radius/support combos; "
                 f"{self.counts['placements_passing_rules']} placements pass rules 1-2, reach and pan limits; "
                 f"kept {len(entries)} (best predicted bevel {np.rad2deg(entries[0][1] / 1.5):.1f} deg)")

        t = time.perf_counter()
        q, metrics = self.stage_pointwise_ik(entries)
        support = np.array([e[0].support for e in entries])
        ik_scores = self.ik_score(metrics, support)
        self.timings["pointwise_ik_s"] = time.perf_counter() - t
        cands = []
        for i in np.argsort(ik_scores):
            pose = entries[i][0]
            # keep distinct candidates: at least 15 deg or 3 cm apart from those kept
            if any(np.linalg.norm(pose.position - c.pose.position) < 0.03
                   and np.rad2deg(rotation_distance(pose.rotation, c.pose.rotation)) < 15 for c in cands):
                continue
            cands.append(Candidate(pose, float(entries[i][1]), float(ik_scores[i]),
                                   {k: v[i] for k, v in metrics.items()}, q[i]))
            if len(cands) == cfg.keep_strokes:
                break
        good = int((ik_scores < 100).sum())
        self.log(f"[3] pointwise IK on {len(entries)} placements x {len(self.ik_p)} points: {good} pass; "
                 f"best bevel {np.rad2deg(cands[0].ik_metrics['bevel_max']):.2f} deg")

        t = time.perf_counter()
        cands = self.refine(cands)
        cands.sort(key=lambda c: c.ik_score)
        self.timings["refine_s"] = time.perf_counter() - t
        self.log(f"[3b] local refinement: best bevel {np.rad2deg(cands[0].ik_metrics['bevel_max']):.2f} deg, "
                 f"joint margin {np.rad2deg(cands[0].ik_metrics['margin']):.1f} deg")

        t = time.perf_counter()
        pairs = self.apex_pairs()
        self.evaluate_candidates(cands, pairs)
        self.timings["strokes_s"] = time.perf_counter() - t
        cands.sort(key=lambda c: c.score)
        t5 = time.perf_counter()
        best = self.refine_strokes(cands[0])
        if best is not cands[0]:
            cands.insert(0, best)
        self.timings["stroke_refine_s"] = time.perf_counter() - t5
        self.log(f"[5] stroke-level refinement: score {cands[0].score:.3f}, "
                 f"{'feasible' if cands[0].feasible else 'not feasible'}")
        self.log(f"[4] strokes ({len(pairs)} apex splits) for {len(cands)} candidates: "
                 f"{sum(c.feasible for c in cands)} feasible")
        self.timings["total_s"] = time.perf_counter() - t0
        return cands

    def refine_strokes(self, cand, iterations=4):
        """Stage 5: pattern search on the pose scored by the full two-stroke evaluation."""
        pair = [tuple(cand.result["apex"])]
        steps = np.array([3 * DEG, 3 * DEG, 3 * DEG, 0.005, 0.005, 0.005])
        params = self.params_from_pose(cand.pose)
        for _ in range(iterations):
            trials = []
            for k in range(6):
                for sign in (1, -1):
                    x = params.copy()
                    x[k] += sign * steps[k]
                    x[5] = np.clip(x[5], 0.0, self.cfg.max_support_m)
                    pose = self.pose_from_params(x)
                    if self.rules_ok(pose):
                        trials.append((x, Candidate(pose, 0.0, 0.0, {}, cand.ik_joints)))
            if not trials:
                break
            self.evaluate_candidates([c for _, c in trials], pair)
            x, best = min(trials, key=lambda item: item[1].score)
            if best.score < cand.score - 1e-4:
                params, cand = x, best
            else:
                steps *= 0.5
        return cand

    def evaluate_pose(self, pose):
        """Evaluate a fixed pose (e.g. the current scene) with the same stroke pipeline."""
        rot, origin = pose.rotation, pose.position
        target = self.ik_p @ rot.T + origin
        task = IKTask(target[None], (self.ik_n @ rot.T)[None], (self.ik_t @ rot.T)[None], config=self.cfg)
        n = self.ik_n @ rot.T
        bevel, _, phi = orientation_screen(n[None], (self.ik_t @ rot.T)[None], target[None],
                                           self.cfg.lean_limit_deg * DEG, self.planar, -np.inf)
        best_q, best_cost = None, None
        for k in range(2):
            seed = self.planar.seed(target[None], phi[:, k], np.full((1, len(target)), k))
            q, cost = solve_ik(self.model, seed, task, iterations=60)
            if best_q is None or cost.sum() < best_cost.sum():
                best_q, best_cost = q, cost
        cand = Candidate(pose, 0.0, 0.0, {}, best_q[0])
        self.evaluate_candidates([cand], self.apex_pairs())
        return cand


def rotation_distance(a, b):
    return np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))


# --- output ------------------------------------------------------------------------


def candidate_report(planner, cand, include_trajectories=True):
    res = cand.result
    a, b = res["apex"]
    mount = res["mount"]
    pose = cand.pose
    strokes = []
    for k, (r, m) in enumerate(zip(res["strokes"], res["metrics"])):
        stroke = r["stroke"]
        entry = {
            "name": f"stroke_{k + 1}",
            "s_start": float(stroke.s_start), "s_end": float(stroke.s_end), "direction": int(stroke.direction),
            "length_mm": float(1000 * stroke.length_m()),
            "starting_joints_rad": [float(v) for v in r["joints"][0]],
            "ending_joints_rad": [float(v) for v in r["joints"][-1]],
            "start_tip_world_m": [float(v) for v in planner.model.tip_position(r["joints"][0])],
            "metrics": {k2: v for k2, v in m.items() if not k2.startswith("_")},
        }
        if include_trajectories:
            entry["trajectory"] = {
                "u": np.round(r["u"], 6).tolist(),
                "s": np.round(r["s"], 6).tolist(),
                "joints_rad": np.round(r["joints"], 7).tolist(),
                "bevel_deg": np.round(np.rad2deg(m["_bevel"]), 3).tolist(),
                "lean_deg": np.round(np.rad2deg(m["_lean"]), 3).tolist(),
                "edge_yaw_deg": np.round(np.rad2deg(m["_edge_yaw"]), 3).tolist(),
            }
        strokes.append(entry)
    s = res["summary"]
    return {
        "feasible": cand.feasible,
        "violations": cand.violations,
        "score": float(cand.score),
        "hand_frame": pose.as_dict(),
        "support": {
            "table_top_z_m": TABLE_TOP_Z,
            "hand_support_height_m": s["rules"]["hand_support_height_m"],
            "forearm_support_height_m": s["rules"]["forearm_support_height_m"],
            "max_support_height_m": planner.cfg.max_support_m,
            "rule_checks": {k: v for k, v in s["rules"].items() if isinstance(v, bool)},
        },
        "apex": {"A": {"s": float(a), "hand_m": planner.contour.position(a).tolist()},
                 "B": {"s": float(b), "hand_m": planner.contour.position(b).tolist()}},
        "blade": {"mounting_angle_deg": float(np.rad2deg(mount)),
                  "definition": "edge e = R_gripper @ (cos c, sin c, 0); handle h = -z of the gripper link"},
        "strokes": strokes,
        "summary": {k: v for k, v in s.items() if k != "rules"},
        "clearance": res["clearance"],
    }


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(contour_path, config=None, baseline=False, log=print, hand=None):
    cfg = config or PlannerConfig()
    contour = ContourReference.from_json(contour_path)
    hand = hand or HandGeometry.load(forearm_radius=cfg.forearm_radius_m, forearm_length=cfg.forearm_length_m)
    planner = Planner(contour, hand, cfg, log=log)
    log(f"contour {Path(contour_path).name}: {len(contour.points)} points, {1000 * planner.length:.1f} mm")
    cands = planner.run()
    if not cands:
        raise RuntimeError("No candidate reached the stroke stage.")
    best = cands[0]
    out = {
        "format": FORMAT,
        "created_by": "util/plan_placement.py",
        "contour": {"file": str(Path(contour_path).as_posix()), "sha256": file_digest(contour_path),
                    "frame": "/World/HandFrame", "length_mm": 1000 * planner.length},
        "robot_model": {"urdf": "util/so101_urdf/so101_new_calib.urdf",
                        "base_yaw_deg": float(np.rad2deg(BASE_YAW_RAD)), "base_shift_m": BASE_SHIFT_M.tolist(),
                        "gripper_roll_offset_rad": GRIPPER_ROLL_OFFSET_RAD, "tip_offset_m": TIP_OFFSET_M.tolist(),
                        "joint_names": list(JOINT_NAMES),
                        "joint_limits_rad": planner.model.joint_limits.tolist()},
        "forearm": {"model": "capsule", "radius_m": cfg.forearm_radius_m, "length_m": cfg.forearm_length_m,
                    "start_hand_m": hand.forearm.start.tolist(), "axis_hand": [0.0, 1.0, 0.0]},
        "blade_heading": {"window_m": cfg.heading_window_m,
                          "definition": "unit chord from s - w/2 to s + w/2 along the contour, times the stroke direction"},
        "limits": {"bevel_deg": cfg.bevel_limit_deg, "lean_deg": cfg.lean_limit_deg,
                   "edge_yaw_deg": cfg.edge_yaw_limit_deg, "tip_tolerance_mm": 1000 * cfg.tip_tolerance_m},
        **candidate_report(planner, best),
        "alternatives": [
            {"score": float(c.score), "feasible": c.feasible, "violations": c.violations,
             "hand_frame": c.pose.as_dict(), "support_height_m": c.pose.support,
             "summary": {k: v for k, v in c.result["summary"].items() if k != "rules"}}
            for c in cands[1:]
        ],
        "search": {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
                   "counts": planner.counts, "timings_s": planner.timings},
    }
    if baseline:
        current = Pose(0.0, 0.0, 0.0, CURRENT_HAND_FRAME[:3, 3].copy(), 0.0)
        base = planner.evaluate_pose(current)
        out["baseline_current_scene"] = candidate_report(planner, base, include_trajectories=False)
    return out, planner, best


def to_jsonable(value):
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def print_summary(out, log=print):
    s = out["summary"]
    hf = out["hand_frame"]
    log("")
    log(f"{'FEASIBLE' if out['feasible'] else 'NOT FEASIBLE'}  score {out['score']:.3f}")
    for v in out["violations"]:
        log(f"  violation: {v}")
    e = hf["euler_deg"]
    log(f"HandFrame position (m) {np.round(hf['position_m'], 4).tolist()}  quaternion wxyz "
        f"{np.round(hf['quaternion_wxyz'], 5).tolist()}")
    log(f"  yaw {e['yaw']:.1f} deg, pitch {e['pitch']:.1f} deg, roll {e['roll']:.1f} deg; "
        f"hand support {1000 * out['support']['hand_support_height_m']:.1f} mm, forearm support "
        f"{1000 * out['support']['forearm_support_height_m']:.1f} mm")
    log(f"apex A s={out['apex']['A']['s']:.4f}, B s={out['apex']['B']['s']:.4f}; blade mounting angle "
        f"{out['blade']['mounting_angle_deg']:.1f} deg")
    for st in out["strokes"]:
        m = st["metrics"]
        margins = m["joint_margin_min_deg"]
        log(f"  {st['name']}: s {st['s_start']:.4f} -> {st['s_end']:.4f} (dir {st['direction']:+d}), "
            f"{st['length_mm']:.1f} mm, {m['samples']} samples")
        log(f"    bevel max {m['bevel_max_deg']:.2f} / mean {m['bevel_mean_deg']:.2f} deg | lean max "
            f"{m['lean_max_deg']:.2f} deg | edge yaw max {m['edge_yaw_max_deg']:.2f} deg | edge angle max "
            f"{m['edge_angle_max_deg']:.2f} deg | leading {m['edge_leading_all']}")
        log(f"    tip error max {m['tip_error_max_mm']:.4f} mm (midpoints {m['tip_error_midpoint_max_mm']:.4f}) | "
            f"wrist_roll {m['wrist_roll_range_deg'][0]:.1f}..{m['wrist_roll_range_deg'][1]:.1f} deg "
            f"(span {m['wrist_roll_span_deg']:.1f})")
        log("    joint margins (deg): " + ", ".join(f"{k} {v:.1f}" for k, v in margins.items()))
    c = out["clearance"]
    if c:
        log(f"  clearance (mm): hand {1000 * c['hand_m']:.1f}, forearm {1000 * c['forearm_m']:.1f}, tabletop "
            f"{1000 * c['tabletop_m']:.1f}; closest parts {c['closest_part']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("contour", type=Path, help="Closed contour JSON in HandFrame")
    parser.add_argument("--out", type=Path, help="Placement JSON to write")
    parser.add_argument("--baseline", action="store_true", help="Also evaluate the current scene HandFrame pose")
    parser.add_argument("--bevel-limit", type=float, default=PlannerConfig.bevel_limit_deg)
    parser.add_argument("--lean-limit", type=float, default=PlannerConfig.lean_limit_deg)
    parser.add_argument("--edge-yaw-limit", type=float, default=PlannerConfig.edge_yaw_limit_deg)
    parser.add_argument("--max-support-mm", type=float, default=1000 * PlannerConfig.max_support_m)
    parser.add_argument("--heading-window-mm", type=float, default=1000 * PlannerConfig.heading_window_m)
    parser.add_argument("--forearm-radius-mm", type=float, default=1000 * PlannerConfig.forearm_radius_m)
    parser.add_argument("--forearm-length-mm", type=float, default=1000 * PlannerConfig.forearm_length_m)
    args = parser.parse_args(argv)
    cfg = PlannerConfig(bevel_limit_deg=args.bevel_limit, lean_limit_deg=args.lean_limit,
                        edge_yaw_limit_deg=args.edge_yaw_limit, max_support_m=args.max_support_mm / 1000,
                        forearm_radius_m=args.forearm_radius_mm / 1000,
                        heading_window_m=args.heading_window_mm / 1000,
                        forearm_length_m=args.forearm_length_mm / 1000)
    out, planner, best = plan(args.contour, cfg, baseline=args.baseline)
    print_summary(out)
    if args.baseline:
        b = out["baseline_current_scene"]
        print(f"\nBaseline (current scene HandFrame): {'feasible' if b['feasible'] else 'NOT feasible'}; "
              f"bevel max {b['summary']['bevel_max_deg']:.1f} deg, violations: {b['violations']}")
    print(f"\nplanning time {planner.timings['total_s']:.1f} s "
          f"({', '.join(f'{k} {v:.1f}' for k, v in planner.timings.items())})")
    if args.out:
        args.out.write_text(json.dumps(to_jsonable(out), indent=1), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0 if out["feasible"] else 2


if __name__ == "__main__":
    sys.exit(main())
