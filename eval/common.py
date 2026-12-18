"""Shared evaluation pieces for both Isaac Sim runners (MPCC and the PPO port): path files, depth specs,
hand poses, and the stroke tracker.

The tracker is a NumPy port of rl/so101_incision/mdp_two_stroke.py (_update, path_obs, stroke_done and the
per-episode stats), for one robot. Both controllers are logged and their episodes are ended by this one
tracker, so progress, tracking error, depth (tangent-plane, as PPO measures it), blade angles and "stroke
completed" mean the same thing for both. It also builds the PPO policy's 36-D path observation.

Frames: world = robot base frame (the scene's /World; the robot base is at the origin with identity
rotation, as in Isaac Lab's env-local frame). Path files store everything in world for the planned hand
pose (``hand_to_world``); the tracker keeps the path in HandFrame and maps it with the live hand pose, so it
follows the hand if it moves (scenario S4).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

# --- constants shared with the Isaac Lab task (rl/so101_incision/mdp_two_stroke.py, stage_a_two_stroke_env_cfg.py)
TIP_OFFSET = np.array((-0.0022, -0.0007, -0.1498))  # scalpel tip in the gripper link frame [m]
HANDLE_AXIS = np.array((0.0, 0.0, -1.0))  # handle axis in the gripper frame
WINDOW = np.arange(-10, 31)  # progress search window [path indices, ~0.18 mm each]
LOOKAHEAD = np.array((5, 10, 20, 30, 40))  # observed path points ahead [indices]
OBS_SCALE = 100.0  # metres -> centimetres
CONTROL_DT = 0.02  # PPO control period and the tracker's tick (50 Hz)
PATH_SPACING_M = 0.00018
TARGET_SPEED_M_S = 0.003
REF_INDICES_PER_STEP = TARGET_SPEED_M_S * CONTROL_DT / PATH_SPACING_M  # 1/3 index per 20 ms tick
FINISH_WINDOW = 3
DONE_MARGIN = 2
OFF_PATH_M = 0.003  # "near the path" for depth statistics and strict success
EPISODE_S = 20.0  # timeout per stroke episode, as in PPO training
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# Isaac Lab SO101_CFG init_state.joint_pos: the reference of joint_pos_rel and the gripper's reset angle
DEFAULT_JOINT_POS = {"shoulder_pan": -0.1221070742, "shoulder_lift": -0.9066845838, "elbow_flex": 0.1900876486,
                     "wrist_flex": 1.4797928525, "wrist_roll": -0.8044013083, "gripper": 0.2555162024919699}


@dataclass(frozen=True)
class DepthSpec:
    """A depth specification: band [low, high] into the skin and the target depth (all in metres)."""
    name: str
    band_low: float
    band_high: float  # = the cap
    target: float  # depth the reference path sits at (PPO's target height = -target)

    @property
    def lift(self) -> float:
        """Target height above the skin (negative = into it), as mdp_two_stroke's st.lift."""
        return -self.target


DEPTH_SPECS = {
    "A": DepthSpec("A", 0.0, 0.0000944, 0.0000472),  # 0..0.0944 mm, target mid-band (PPO band task)
    "B": DepthSpec("B", 0.0005, 0.0015, 0.0010),  # 0.5..1.5 mm, target 1.0 mm (PPO deep task)
    # port validation only (P10/E11): PPO stage A traces 2 mm ABOVE the skin; "band" 1.5..2.5 mm above
    "stageA": DepthSpec("stageA", -0.0025, -0.0015, -0.0020),
}


def shape_file(shape: str) -> Path:
    """rl/stage_a_path.npz for 'stage_a_path' (the training contour), rl/paths[/test]/<shape>.npz otherwise."""
    if shape == "stage_a_path":
        return REPO / "rl" / "stage_a_path.npz"
    for candidate in (REPO / "rl" / "paths" / f"{shape}.npz", REPO / "rl" / "paths" / "test" / f"{shape}.npz"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no path file for shape {shape!r}")


@dataclass
class StrokePath:
    """One stroke of a path file, in HandFrame."""
    shape: str
    stroke: int  # 0 or 1 (stroke 1 / 2 of the file)
    surface: np.ndarray  # (N, 3) HandFrame
    normal: np.ndarray
    heading: np.ndarray
    joints: np.ndarray  # (N, 5) planner joints (tip on the skin)
    start_joints: np.ndarray | None  # (K, 5) perturbed starts used in training
    mount: float  # blade mounting angle [rad]
    length: float  # [m]
    hand_to_world: np.ndarray  # planned hand pose (4x4)
    limits_deg: dict = field(default_factory=dict)  # bevel / edge yaw / lean limits from the placement

    @property
    def last(self) -> int:
        return len(self.surface) - 1

    @property
    def name(self) -> str:
        return f"{self.shape}/{self.stroke + 1}"


def load_strokes(shape: str, path_file: Path | None = None) -> list[StrokePath]:
    with np.load(path_file if path_file is not None else shape_file(shape)) as archive:
        data = {key: archive[key] for key in archive.files}
    m = np.asarray(data["hand_to_world"], dtype=float)
    rot, origin = m[:3, :3], m[:3, 3]
    limits = {}
    if "placement_json" in data:
        try:
            limits = json.loads(str(data["placement_json"]))["limits"]
        except (KeyError, ValueError):
            limits = {}
    out = []
    for k in range(data["surface"].shape[0]):
        out.append(StrokePath(
            shape=shape, stroke=k,
            surface=(data["surface"][k] - origin) @ rot, normal=data["normal"][k] @ rot,
            heading=data["heading"][k] @ rot, joints=np.asarray(data["joints"][k], dtype=float),
            start_joints=np.asarray(data["start_joints"][k], dtype=float) if "start_joints" in data else None,
            mount=float(data["mount_angle_rad"]), length=float(data["length_m"][k]), hand_to_world=m,
            limits_deg=limits))
    return out


# --- rotations ---------------------------------------------------------------------------------------------


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat_wxyz(r) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s)
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
        q = [0.0] * 4
        q[0] = (r[k, j] - r[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (r[j, i] + r[i, j]) / s
        q[1 + k] = (r[k, i] + r[i, k]) / s
    q = np.array(q)
    return q if q[0] >= 0 else -q


def rotation_about(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def blade_angles(gripper_rotation, mount, normal, heading):
    """(bevel, lean, edge yaw) in radians, util/blade_frame.py's definitions."""
    h = gripper_rotation @ HANDLE_AXIS
    e = gripper_rotation @ np.array((math.cos(mount), math.sin(mount), 0.0))
    n = normal / np.linalg.norm(normal)
    t = heading - (heading @ n) * n
    t = t / np.linalg.norm(t)
    b = np.cross(n, t)
    e_s = e - (e @ n) * n
    return (math.asin(float(np.clip(h @ b, -1, 1))), math.asin(float(np.clip(h @ t, -1, 1))),
            math.atan2(float(e_s @ b), float(e_s @ t)))


# --- hand motion (S4) ----------------------------------------------------------------------------------------


@dataclass
class HandMotion:
    """Rigid HandFrame motion: from the start pose, translate by ``translation_m`` (world) and rotate by
    ``rotation_deg`` about ``rotation_axis`` (world) through the HandFrame origin, along a minimum-jerk
    profile from ``onset_s`` (time since the episode started) over ``duration_s``; then hold."""
    translation_m: tuple = (0.0, 0.0, 0.0)
    rotation_axis: tuple = (0.0, 0.0, 1.0)
    rotation_deg: float = 0.0
    onset_s: float = 0.0
    duration_s: float = 1.0
    name: str = "none"

    @classmethod
    def load(cls, path) -> "HandMotion":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(tuple(d["translation_m"]), tuple(d["rotation_axis"]), float(d["rotation_deg"]),
                   float(d["onset_s"]), float(d["duration_s"]), d.get("name", Path(path).stem))

    def fraction(self, t: float) -> float:
        x = min(max((t - self.onset_s) / self.duration_s, 0.0), 1.0)
        return x * x * x * (10 - 15 * x + 6 * x * x)

    def pose(self, start: np.ndarray, t: float) -> np.ndarray:
        f = self.fraction(t)
        m = start.copy()
        if f > 0:
            r = rotation_about(self.rotation_axis, math.radians(self.rotation_deg) * f)
            m[:3, :3] = r @ start[:3, :3]
            m[:3, 3] = start[:3, 3] + f * np.asarray(self.translation_m)
        return m


# --- the stroke tracker ------------------------------------------------------------------------------------------


class StrokeTracker:
    """mdp_two_stroke's per-env progress state for one robot and one stroke episode."""

    def __init__(self, path: StrokePath, spec: DepthSpec, speed_scale=1.0):
        self.speed_scale = speed_scale
        self.path, self.spec = path, spec
        self.target_h = path.surface + spec.lift * path.normal  # lifted path in HandFrame
        self.reset()

    def reset(self, start_idx: int = 0):
        self.idx = self.start_idx = start_idx
        self.ticks = 0  # control ticks since the reset (mdp: common_step_counter - reset_step)
        self.ref = start_idx
        self.dist = self.ref_dist = self.height = 0.0
        self.bevel = self.lean = self.edge_yaw = 0.0
        self.delta = 0.0
        self.stats = dict(steps=0, err_sq=0.0, dist_max=0.0, depth_max=0.0, in_cap=0, in_band=0, bevel_sum=0.0,
                          bevel_max=0.0, lean_max=0.0, yaw_max=0.0, lag_max=0.0)

    def world(self, hand_to_world, points):
        return points @ hand_to_world[:3, :3].T + hand_to_world[:3, 3]

    def update(self, tip_w, gripper_rot_w, hand_to_world):
        """Advance progress to the nearest lifted-path point in the window (mdp _update)."""
        p, last = self.path, self.path.last
        cand = np.clip(np.minimum(self.idx + WINDOW, last), 0, None)
        target_w = self.world(hand_to_world, self.target_h[cand])
        d = np.linalg.norm(target_w - tip_w, axis=1)
        k = int(np.argmin(d))
        new = int(cand[k])
        self.delta = float(new - self.idx)
        self.idx, self.dist = new, float(d[k])
        self.ref = min(self.start_idx + int(self.ticks * REF_INDICES_PER_STEP * self.speed_scale), last)
        self.ref_dist = float(np.linalg.norm(self.world(hand_to_world, self.target_h[self.ref]) - tip_w))
        rot = hand_to_world[:3, :3]
        n_w, t_w = rot @ p.normal[new], rot @ p.heading[new]
        surf_w = self.world(hand_to_world, p.surface[new])
        self.height = float((tip_w - surf_w) @ n_w)
        self.bevel, self.lean, self.edge_yaw = blade_angles(gripper_rot_w, p.mount, n_w, t_w)
        return self

    def tick(self):
        """One control period (20 ms) has passed."""
        self.ticks += 1

    def done(self) -> bool:
        last = self.path.last
        return self.idx >= last - DONE_MARGIN and self.ref >= last - FINISH_WINDOW

    def path_obs(self, tip_w, hand_to_world) -> np.ndarray:
        """The 36-D path observation (mdp path_obs with the default LOOKAHEAD)."""
        p, last = self.path, self.path.last
        rot = hand_to_world[:3, :3]
        ahead = self.world(hand_to_world, self.target_h[np.minimum(self.idx + LOOKAHEAD, last)]) - tip_w
        here = self.world(hand_to_world, self.target_h[self.idx]) - tip_w
        to_ref = self.world(hand_to_world, self.target_h[self.ref]) - tip_w
        lag = (self.ref - self.idx) / 100.0
        progress = self.idx / last
        stroke = np.eye(2)[p.stroke % 2]
        blade = (math.sin(self.bevel), math.sin(self.lean), math.sin(self.edge_yaw), math.cos(self.edge_yaw))
        return np.concatenate([OBS_SCALE * ahead.ravel(), OBS_SCALE * here, OBS_SCALE * to_ref, [lag],
                               rot @ p.normal[self.idx], rot @ p.heading[self.idx], [OBS_SCALE * self.height],
                               [progress], stroke, blade]).astype(np.float32)

    def accumulate(self):
        """Per-episode statistics, as mdp bevel_penalty accumulates them (once per control step)."""
        s, spec = self.stats, self.spec
        depth_mm = -1000 * self.height
        bevel = abs(math.degrees(self.bevel))
        s["steps"] += 1
        s["err_sq"] += (1000 * self.dist) ** 2
        s["dist_max"] = max(s["dist_max"], 1000 * self.dist)
        if self.dist <= OFF_PATH_M:
            s["depth_max"] = max(s["depth_max"], depth_mm)
        s["in_cap"] += int(depth_mm <= 1000 * spec.band_high)
        s["in_band"] += int(1000 * spec.band_low <= depth_mm <= 1000 * spec.band_high)
        s["bevel_sum"] += bevel
        s["bevel_max"] = max(s["bevel_max"], bevel)
        s["lean_max"] = max(s["lean_max"], abs(math.degrees(self.lean)))
        s["yaw_max"] = max(s["yaw_max"], abs(math.degrees(self.edge_yaw)))
        s["lag_max"] = max(s["lag_max"], (self.ref - self.idx) * 0.18)
