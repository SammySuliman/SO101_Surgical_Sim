"""The scalpel shape and the tissue resistance, shared by PPO training, the evaluation runner and MPCC.

One file, so both controllers use the same scalpel and feel the same tissue. It has no Isaac Lab or Isaac Sim
imports: NumPy, plus PyTorch versions of the force for the batched training environment (torch is imported
only when those are called). The evaluation scripts load it by file path (``load_module``), so they do not
import the Isaac Lab task package.

Scalpel (PPO's stand-in, from visuals_two_stroke.py, now the one model for everything)
------------------------------------------------------------------------------------
Blade frame (util/blade_frame.py): handle axis ``h`` = gripper -z (towards the tip), cutting-edge direction
``e = (cos c, sin c, 0)`` in the gripper frame at the contour's mounting angle ``c`` (from the path file),
``w = h x e`` across the blade. The tip is the tool tip (``TIP_OFFSET`` in the gripper frame).

* blade: a flat triangle, 10 mm long (from the tip back along -h), 6 mm wide at its base, 0.5 mm thick; its
  point is the tool tip.
* handle: a flat bar 8 mm (along e) x 2.5 mm (along w), from the blade base to 43 mm below the gripper
  origin.

The mounting angle differs per contour (the planner's choice: the scalpel is clamped at that roll for each
procedure), so the scalpel always lines up with the blade the controllers steer.

Tissue resistance (placeholder values, see tissue_params.json)
-------------------------------------------------------------
Only while the tip is inside the skin and within ``engage_dist_m`` of the path. Depth ``d`` = -height of the
tip above the skin's tangent plane at the nearest path point (the trackers' ``height``), skin normal ``n``
(outward), tip velocity ``v``::

    F = (k d + c_n max(-v.n, 0)) n  -  (mu d + c_t |v_s|) v_s / sqrt(|v_s|^2 + v_eps^2),   v_s = v - (v.n) n

The first term pushes the tip out of the skin (stiffness, plus damping while it moves deeper); the second
resists motion along the skin (cutting drag that grows with depth, plus a viscous part). The force acts at the
tool tip on the gripper link. Training scales the tissue per episode by a random factor in ``randomize``;
evaluation uses the nominal tissue (factor 1).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARAMS_FILE = HERE / "tissue_params.json"
SCALPEL_NAME = "ppo_standin_v1"  # recorded in eval logs so analysis knows which scalpel a run used

# --- scalpel ---------------------------------------------------------------------------------------------------

TIP_OFFSET = np.array((-0.0022, -0.0007, -0.1498))  # tool tip in the gripper link frame [m]
HANDLE_TOP_BELOW_GRIPPER = 0.043  # the handle starts 43 mm below the gripper origin (as in the scene)
TIP_TO_HANDLE_TOP = -TIP_OFFSET[2] - HANDLE_TOP_BELOW_GRIPPER  # 0.1068 m
HANDLE_WIDTH, HANDLE_THICK = 0.008, 0.0025
BLADE_LEN, BLADE_HALF_WIDTH, BLADE_THICK = 0.010, 0.003, 0.0005
HANDLE_LEN = TIP_TO_HANDLE_TOP - BLADE_LEN


def blade_axes(mount: float):
    """(h, e, w) in the gripper frame for mounting angle ``mount`` [rad]."""
    h = np.array((0.0, 0.0, -1.0))
    e = np.array((math.cos(mount), math.sin(mount), 0.0))
    return h, e, np.cross(h, e)


def _to_gripper(s, a, b, mount):
    """Points given as (back from the tip along -h, along e, along w) -> gripper frame."""
    h, e, w = blade_axes(mount)
    s, a, b = (np.asarray(x, dtype=float)[..., None] for x in (s, a, b))
    return TIP_OFFSET - s * h + a * e + b * w


def _segment(p, q, spacing):
    n = max(1, int(math.ceil(np.linalg.norm(np.subtract(q, p)) / spacing)))
    f = np.linspace(0.0, 1.0, n + 1)[:, None]
    return np.asarray(p) + f * (np.subtract(q, p))


def scalpel_points_sab(blade_spacing=0.0005, handle_spacing=0.002) -> np.ndarray:
    """Sample points of the scalpel's outline as (s, a, b): back from the tip, along e, along w [m].

    The blade's three edges on both faces every 0.5 mm, and the handle's edges every 2 mm. The tip is row 0.
    """
    pts = [np.zeros((1, 3))]
    t = BLADE_THICK / 2
    for b in (-t, t):
        tip, c1, c2 = (0.0, 0.0, b), (BLADE_LEN, BLADE_HALF_WIDTH, b), (BLADE_LEN, -BLADE_HALF_WIDTH, b)
        for p, q in ((tip, c1), (tip, c2), (c1, c2)):
            pts.append(_segment(p, q, blade_spacing))
    hw, ht = HANDLE_WIDTH / 2, HANDLE_THICK / 2
    corners = [(a, b) for a in (-hw, hw) for b in (-ht, ht)]
    for a, b in corners:  # the four long edges
        pts.append(_segment((BLADE_LEN, a, b), (TIP_TO_HANDLE_TOP, a, b), handle_spacing))
    for s in (BLADE_LEN, TIP_TO_HANDLE_TOP):  # the two end faces' outlines
        ring = [(s, a, b) for a, b in ((-hw, -ht), (hw, -ht), (hw, ht), (-hw, ht), (-hw, -ht))]
        for p, q in zip(ring[:-1], ring[1:]):
            pts.append(_segment(p, q, handle_spacing))
    sab = np.unique(np.round(np.vstack(pts), 9), axis=0)
    tip_row = np.flatnonzero(np.all(np.abs(sab) < 1e-12, axis=1))
    return np.vstack([sab[tip_row], np.delete(sab, tip_row, axis=0)])


def scalpel_points_gripper(mount: float, **kw) -> np.ndarray:
    """(P, 3) scalpel sample points in the gripper link frame; row 0 is the tool tip."""
    sab = scalpel_points_sab(**kw)
    return _to_gripper(sab[:, 0], sab[:, 1], sab[:, 2], mount)


def scalpel_points_tip(mount: float, **kw) -> np.ndarray:
    """The same points relative to the tool tip, in the gripper (= tool tip prim) orientation.

    The scene's ``tool_tip`` prim has the gripper's orientation (eval/geometry/scene_geometry.npz:
    tip_to_gripper rotation = identity), which is the "tip frame" MPCC and the analysis use."""
    return scalpel_points_gripper(mount, **kw) - TIP_OFFSET


def _box(s0, s1, a0, a1, b0, b1):
    v = [(s, a, b) for s in (s0, s1) for a in (a0, a1) for b in (b0, b1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return [(v[i], v[j], v[k]) for f in faces for i, j, k in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))]


def scalpel_triangles_gripper(mount: float) -> np.ndarray:
    """(T, 3, 3) triangles of the scalpel surface in the gripper frame (for drawing it in the scene)."""
    t, hw, ht = BLADE_THICK / 2, HANDLE_WIDTH / 2, HANDLE_THICK / 2
    tip, c1, c2 = (0.0, 0.0), (BLADE_LEN, BLADE_HALF_WIDTH), (BLADE_LEN, -BLADE_HALF_WIDTH)
    tris = []
    for b, flip in ((-t, True), (t, False)):  # the two faces of the blade
        tri = [(*tip, b), (*c1, b), (*c2, b)]
        tris.append(tri[::-1] if flip else tri)
    for p, q in ((tip, c1), (c1, c2), (c2, tip)):  # its three sides
        tris += [((*p, -t), (*q, -t), (*q, t)), ((*p, -t), (*q, t), (*p, t))]
    tris += _box(BLADE_LEN, TIP_TO_HANDLE_TOP, -hw, hw, -ht, ht)
    sab = np.asarray(tris, dtype=float)
    return _to_gripper(sab[..., 0], sab[..., 1], sab[..., 2], mount)


# --- tissue resistance ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TissueParams:
    stiffness_n_per_m: float = 200.0  # push-out force per metre of depth (0.2 N per mm)
    damping_n_s_per_m: float = 5.0  # extra push-out while the tip moves deeper
    drag_n_per_m: float = 300.0  # cutting drag along the skin per metre of depth (0.3 N per mm)
    viscous_n_s_per_m: float = 20.0  # cutting drag per m/s of speed along the skin
    v_eps_m_s: float = 1e-4  # smooths the drag direction near zero speed
    # Speeds above v_sat count as v_sat in the two speed terms. Both simulators compute the force from the
    # previous physics step's velocity and hold it for the 10 ms step; the SO-101 tip's effective mass is only
    # 0.02-0.04 kg (URDF), so an unbounded c*v term overshoots every step and grows (seen in Isaac Lab:
    # 24.6 N spikes, 53 mm RMS error). Capped, the force stays bounded and matches the model at cutting speed.
    v_sat_m_s: float = 0.005
    # The tip velocity the force sees is low-pass filtered (time constant vel_filter_s, filter_velocity below).
    # With the raw one-step velocity, the drag direction flips whenever the light tip wobbles back, which
    # shoves it the other way next step: a ~50 Hz buzz (MPCC: median tip speed 40 mm/s on a 3 mm/s cut).
    vel_filter_s: float = 0.1
    # "path" (v4, default): no velocity in the force at all. The drag acts against the incision direction (the
    # path heading at the nearest path point) with the magnitude it has at the nominal cutting speed:
    # (drag * depth + viscous * cut_speed). Velocity-dependent forces computed in one physics step and held for
    # the next destabilise the light (0.02-0.04 kg), springy SO-101 tip: unfiltered they buzzed at ~50 Hz
    # (v2), filtered the lag made it worse (v3: median tip speed 150 mm/s). "velocity": the v2/v3 law.
    drag_mode: str = "path"
    cut_speed_m_s: float = 0.003
    engage_dist_m: float = 0.003  # the force acts only within this distance of the path (tangent-plane depth)
    randomize: tuple = (0.5, 1.5)  # training: per-episode factor on all four coefficients
    note: str = ""

    def scaled(self, factor: float) -> "TissueParams":
        return TissueParams(**{**asdict(self), "stiffness_n_per_m": self.stiffness_n_per_m * factor,
                               "damping_n_s_per_m": self.damping_n_s_per_m * factor,
                               "drag_n_per_m": self.drag_n_per_m * factor,
                               "viscous_n_s_per_m": self.viscous_n_s_per_m * factor})


def load_params(path: str | os.PathLike | None = None) -> TissueParams:
    """tissue_params.json next to this file, or ``path``, or $STAGE_A2_TISSUE_PARAMS."""
    path = Path(path or os.environ.get("STAGE_A2_TISSUE_PARAMS") or PARAMS_FILE)
    data = json.loads(path.read_text(encoding="utf-8"))
    known = {f.name for f in fields(TissueParams)}
    unknown = set(data) - known - {"_comment"}
    if unknown:
        raise ValueError(f"{path}: unknown tissue parameters {sorted(unknown)}")
    if "randomize" in data:
        data["randomize"] = tuple(data["randomize"])
    return TissueParams(**{k: v for k, v in data.items() if k in known})


def filter_velocity(vel_filtered, vel_raw, dt: float, p: TissueParams):
    """One step of the tip-velocity low-pass filter (NumPy arrays or torch tensors): every caller keeps
    ``vel_filtered`` per episode, starts it at zero and passes the result to tissue_force_*."""
    if p.vel_filter_s <= 0:
        return vel_raw
    return vel_filtered + min(1.0, dt / p.vel_filter_s) * (vel_raw - vel_filtered)


def tissue_force_np(height, dist, normal, tip_vel, p: TissueParams, scale=1.0, heading=None) -> np.ndarray:
    """World force on the tool tip [N]. Arrays broadcast over leading dimensions; vectors are (..., 3).

    height: tip height above the skin's tangent plane at the nearest path point [m] (negative = in the skin);
    dist: distance to the nearest path point [m]; normal: outward skin normal (unit); tip_vel: [m/s];
    scale: tissue factor (scalar or (...,))."""
    height, dist, scale = (np.asarray(x, dtype=float) for x in (height, dist, scale))
    n, v = np.asarray(normal, dtype=float), np.asarray(tip_vel, dtype=float)
    depth = np.maximum(-height, 0.0)
    active = ((depth > 0) & (dist <= p.engage_dist_m)).astype(float)
    if p.drag_mode == "path":  # position-only: push along n, drag against the incision direction
        if heading is None:
            raise ValueError("drag_mode 'path' needs the path heading")
        t = np.asarray(heading, dtype=float)
        t = t - (t * n).sum(-1, keepdims=True) * n
        t = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
        drag = p.drag_n_per_m * depth + p.viscous_n_s_per_m * p.cut_speed_m_s
        return (active * scale)[..., None] * ((p.stiffness_n_per_m * depth)[..., None] * n - drag[..., None] * t)
    vn = (v * n).sum(-1)
    push = p.stiffness_n_per_m * depth + p.damping_n_s_per_m * np.clip(-vn, 0.0, p.v_sat_m_s)
    vs = v - vn[..., None] * n
    speed = np.sqrt((vs * vs).sum(-1))
    drag = (p.drag_n_per_m * depth + p.viscous_n_s_per_m * np.minimum(speed, p.v_sat_m_s)) \
        / np.sqrt(speed ** 2 + p.v_eps_m_s ** 2)
    return (active * scale)[..., None] * (push[..., None] * n - drag[..., None] * vs)


def tissue_force_torch(height, dist, normal, tip_vel, p: TissueParams, scale=1.0, heading=None):
    """The same force with torch tensors (batched over environments)."""
    import torch

    depth = (-height).clamp(min=0.0)
    active = ((depth > 0) & (dist <= p.engage_dist_m)).to(height.dtype)
    if p.drag_mode == "path":
        if heading is None:
            raise ValueError("drag_mode 'path' needs the path heading")
        t = heading - (heading * normal).sum(-1, keepdim=True) * normal
        t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        drag = p.drag_n_per_m * depth + p.viscous_n_s_per_m * p.cut_speed_m_s
        return (active * scale)[..., None] * ((p.stiffness_n_per_m * depth)[..., None] * normal - drag[..., None] * t)
    vn = (tip_vel * normal).sum(-1)
    push = p.stiffness_n_per_m * depth + p.damping_n_s_per_m * (-vn).clamp(min=0.0, max=p.v_sat_m_s)
    vs = tip_vel - vn[..., None] * normal
    speed = torch.sqrt((vs * vs).sum(-1))
    drag = (p.drag_n_per_m * depth + p.viscous_n_s_per_m * speed.clamp(max=p.v_sat_m_s)) \
        / torch.sqrt(speed ** 2 + p.v_eps_m_s ** 2)
    return (active * scale)[..., None] * (push[..., None] * normal - drag[..., None] * vs)


def expected_force_np(depth_target, normal, heading, speed, p: TissueParams) -> np.ndarray:
    """The force the tissue model predicts for a tip on plan: ``depth_target`` [m] deep, moving at ``speed``
    [m/s] along ``heading`` (projected onto the skin). MPCC's feed-forward uses this, like gravity's."""
    n = np.asarray(normal, dtype=float)
    t = np.asarray(heading, dtype=float)
    t = t - (t @ n) * n
    t = t / np.linalg.norm(t)
    return tissue_force_np(-depth_target, 0.0, n, speed * t, p, heading=t)


def load_module(name: str = "scalpel_tissue"):
    """Import this file by path (for code outside the Isaac Lab package)."""
    import sys

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up while the file runs
    spec.loader.exec_module(mod)
    return mod
