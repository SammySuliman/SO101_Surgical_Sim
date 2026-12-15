"""Two-stroke stage-A MDP terms: trace each apex-to-apex stroke 2 mm above the skin, blade square, edge leading.

Data: SO101_Surgical_Sim/rl/stage_a_path.npz from rl/make_stage_a_path.py (placed hand,
world = robot base = env-local frame). An episode is one stroke; reset puts the arm at the
planner's starting joints of a random stroke (tip on the contour at apex A, blade square, edge
leading). Per-env state lives on ``env._stage_a2``; ``_update`` refreshes it once per step.

STAGE_A2_PATH may list several path files separated by commas (or the OS path separator) to
train on several contours at once: every file adds its two strokes to the pool, each episode
picks one stroke at random. Strokes of different lengths are padded with their last sample;
each stroke keeps its own end index and blade mounting angle. With one file the behaviour is
exactly the single-path task.

Blade model (same as util/blade_frame.py): handle h = gripper -z; edge e = gripper @ (cos c, sin c, 0)
with the planner's mounting angle c. With skin normal n, travel heading t and b = n x t:
bevel = asin(h.b), lean = asin(h.t), edge yaw = angle of e (projected into the skin plane) from t.
"""

import csv
import glob
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from isaaclab.utils.math import quat_apply

PATH_FILE = os.environ.get(
    "STAGE_A2_PATH", r"C:\Users\kepte\Documents\PlatformIO\SO101_Surgical_Sim\rl\stage_a_path.npz"
)
TIP_OFFSET = (-0.0022, -0.0007, -0.1498)  # scalpel tip in the gripper link frame [m]
WINDOW = range(-10, 31)  # progress search window [indices, ~0.18 mm each]
LOOKAHEAD = (5, 10, 20, 30, 40)  # observed path points ahead [indices] (~0.9-7 mm)
# generalization tasks (*-Gen-*): look ~15 mm ahead and also see the travel heading ahead (curvature)
LOOKAHEAD_GEN = (5, 10, 20, 30, 40, 55, 70, 85)
HEADING_AHEAD_GEN = (20, 40, 85)
OBS_SCALE = 100.0  # metres -> centimetres
# moving reference: advances at the target tip speed (3 mm/s at 50 Hz control, 0.18 mm spacing)
REF_INDICES_PER_STEP = 0.003 * 0.02 / 0.00018
DEPTH_CAP = 0.0000944  # stage B: the tip may go at most 0.0944 mm into the skin (agreed with the MPC team)
AHEAD_ALLOWANCE = 3  # path indices (~0.5 mm) the tip may lead the reference and still earn progress
# (17 = 3 mm let the policy run ~5 mm ahead and drift ~1.6 mm off the path over the last quarter;
#  8 = 1.5 mm still drifted >3 mm off near the end of an unseen shape)
FINISH_WINDOW = 3  # a stroke only counts as done once the reference is within ~0.5 mm of the end too
# (17 = 3 mm: the policy learned to finish ~2.7 mm ahead of the reference, right at the 3 mm ran_ahead
#  limit, and on the held-out shape overshot it at the end of stroke 2: off_path + ran_ahead)


def path_files() -> list[str]:
    """The path files in STAGE_A2_PATH: comma- or os.pathsep-separated entries; ~ is expanded in each
    and an entry with * is a glob (e.g. rl/paths/*.npz, which leaves out held-out files in rl/paths/test/)."""
    files = []
    for f in PATH_FILE.replace(os.pathsep, ",").split(","):
        f = os.path.expanduser(f.strip())
        if "*" in f:
            matches = sorted(glob.glob(f))
            if not matches:
                raise FileNotFoundError(f"STAGE_A2_PATH entry {f} matches no files")
            files.extend(matches)
        elif f:
            files.append(f)
    return files


def repo_root() -> Path:
    """The SO101_Surgical_Sim checkout holding the (first) path file: the nearest parent with rl/ and util/."""
    first = Path(path_files()[0]).resolve()
    for parent in first.parents:
        if (parent / "rl").is_dir() and (parent / "util").is_dir():
            return parent
    return first.parents[1]


def hand_asset_for_path() -> Path:
    """Visual hand for play mode: rl/assets/hand_placed_<name>.usda for rl/paths/<name>.npz,
    rl/assets/hand_placed.usda for rl/stage_a_path.npz (with several path files: the first one's)."""
    stem = Path(path_files()[0]).stem
    assets = repo_root() / "rl" / "assets"
    named = assets / f"hand_placed_{stem}.usda"
    return named if named.is_file() else assets / "hand_placed.usda"


def load_paths(files):
    """Stack the strokes of one or more path files. Returns (arrays dict, per-stroke last index,
    per-stroke mounting angle, bevel limit). Arrays are (S, N_max, k) with S = 2 x number of files;
    "start_joints" (S, K, 5) is included only if every file has it (rl/make_stage_a_path.py)."""
    keys = ("target", "surface", "normal", "heading", "joints")
    strokes = {k: [] for k in keys}
    starts = []  # perturbed start configurations (S, K, 5), if every file has them
    last, mount, names = [], [], []
    bevel_limit = lift = None
    for f in files:
        data = np.load(f)
        if "joints" not in data.files or data["joints"].ndim != 3:
            raise ValueError(f"{f} is not a two-stroke stage-A file; run rl/make_stage_a_path.py.")
        for k in keys:
            strokes[k].extend(list(data[k]))
        starts.extend(list(data["start_joints"]) if "start_joints" in data.files else [None] * data["target"].shape[0])
        n = data["target"].shape[1]
        last.extend([n - 1] * data["target"].shape[0])
        mount.extend([float(data["mount_angle_rad"])] * data["target"].shape[0])
        names.extend([f"{Path(f).stem}/{k + 1}" for k in range(data["target"].shape[0])])
        if bevel_limit is None:
            bevel_limit = float(data["bevel_limit_rad"])
        file_lift = float(data["lift_m"]) if "lift_m" in data.files else 0.002
        if lift is not None and abs(file_lift - lift) > 1e-9:
            raise ValueError(f"{f}: lift {file_lift} differs from the first file's {lift}")
        lift = file_lift
    n_max = max(last) + 1
    pad = lambda a: np.concatenate([a, np.repeat(a[-1:], n_max - len(a), axis=0)])  # noqa: E731
    arrays = {k: np.stack([pad(a) for a in v]) for k, v in strokes.items()}
    if all(x is not None for x in starts) and len({x.shape for x in starts}) == 1:
        arrays["start_joints"] = np.stack(starts)
    return arrays, np.array(last), np.array(mount), bevel_limit, names, lift


def _st(env) -> SimpleNamespace:
    st = getattr(env, "_stage_a2", None)
    if st is not None:
        return st
    arrays, last, mount, bevel_limit, names, lift = load_paths(path_files())
    dev = env.device
    t = lambda k: torch.tensor(arrays[k], dtype=torch.float32, device=dev)  # noqa: E731
    robot = env.scene["robot"]
    n_env = env.num_envs
    st = SimpleNamespace(
        target=t("target"), surface=t("surface"), normal=t("normal"), heading=t("heading"), joints=t("joints"),
        stroke_last=torch.tensor(last, dtype=torch.long, device=dev),  # last valid index of each stroke
        stroke_names=names,  # "<path file stem>/<stroke 1 or 2>" per stroke
        lift=lift,  # current height of the target above the skin [m] (stage B lowers it, see set_lift)
        start_joints=t("start_joints") if "start_joints" in arrays else None,  # perturbed starts (S, K, 5)
        edge_axes=torch.tensor(np.stack([np.cos(mount), np.sin(mount), np.zeros_like(mount)], -1),
                               dtype=torch.float32, device=dev),  # per-stroke edge axis in the gripper frame
        body=robot.find_bodies("gripper(_link)?")[0][0],
        arm=robot.find_joints(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                              preserve_order=True)[0],
        offset=torch.tensor(TIP_OFFSET, device=dev).expand(n_env, 3),
        handle_axis=torch.tensor((0.0, 0.0, -1.0), device=dev).expand(n_env, 3),
        window=torch.tensor(list(WINDOW), device=dev),
        ahead=torch.tensor(LOOKAHEAD, device=dev),
        stroke=torch.zeros(n_env, dtype=torch.long, device=dev),
        idx=torch.zeros(n_env, dtype=torch.long, device=dev),
        start_idx=torch.zeros(n_env, dtype=torch.long, device=dev),
        reset_step=torch.zeros(n_env, dtype=torch.long, device=dev),
        ep_steps=torch.zeros(n_env, device=dev),  # per-episode stats (see episode_stats)
        ep_bevel_sum=torch.zeros(n_env, device=dev),
        ep_bevel_max=torch.zeros(n_env, device=dev),
        ep_lag_max=torch.zeros(n_env, device=dev),
        ep_dist_max=torch.zeros(n_env, device=dev),
        ep_err_sq=torch.zeros(n_env, device=dev),  # sum of squared path distance [mm^2]
        ep_depth_max=torch.zeros(n_env, device=dev),  # deepest the tip went into the skin within 3 mm of the path [mm]
        ep_in_cap=torch.zeros(n_env, device=dev),  # steps with depth <= band_high (the cap)
        ep_in_band=torch.zeros(n_env, device=dev),  # steps with band_low <= depth <= band_high
        band_low=0.0,  # depth band [m into the skin]; set by the lower_target curriculum term
        band_high=DEPTH_CAP,
        ep_id=torch.zeros(n_env, dtype=torch.long, device=dev),  # episodes started per env (eval CSV)
        ref=torch.zeros(n_env, dtype=torch.long, device=dev),
        ref_dist=torch.zeros(n_env, device=dev),
        delta=torch.zeros(n_env, device=dev),
        dist=torch.zeros(n_env, device=dev),
        height=torch.zeros(n_env, device=dev),
        bevel=torch.zeros(n_env, device=dev),
        lean=torch.zeros(n_env, device=dev),
        edge_yaw=torch.zeros(n_env, device=dev),
        step=-1,
        bevel_limit=bevel_limit,
    )
    st.n_strokes = st.target.shape[0]
    env._stage_a2 = st
    if os.environ.get("STAGE_A2_DEBUG"):
        print_robot_drives(env, robot)
    return st


def print_robot_drives(env, robot) -> None:
    """STAGE_A2_DEBUG: the joint drives, limits and defaults PhysX actually uses (P1 record), env 0."""
    data = robot.data
    rows = {
        "default_pos_rad": data.default_joint_pos, "stiffness_Nm_per_rad": data.joint_stiffness,
        "damping_Nms_per_rad": data.joint_damping, "effort_limit_Nm": data.joint_effort_limits,
        "vel_limit_rad_s": data.joint_vel_limits, "armature": data.joint_armature,
        "friction_coeff": data.joint_friction_coeff,
    }
    print(f"[STAGE_A2] robot {robot.cfg.spawn.usd_path} variants {robot.cfg.spawn.variants}; "
          f"gravity {tuple(env.sim.cfg.gravity)}; physics dt {env.sim.cfg.dt}; decimation {env.cfg.decimation}")
    print(f"[STAGE_A2] joints {robot.joint_names}")
    for name, value in rows.items():
        v = value.torch[0] if hasattr(value, "torch") else value[0]
        print(f"[STAGE_A2]   {name:22s} {[round(float(x), 6) for x in v]}")
    lim = data.joint_pos_limits
    lim = lim.torch[0] if hasattr(lim, "torch") else lim[0]
    print(f"[STAGE_A2]   {'pos_limits_rad':22s} {[[round(float(a), 4), round(float(b), 4)] for a, b in lim]}")


def _last(st) -> torch.Tensor:
    """Last valid path index of each env's current stroke."""
    return st.stroke_last[st.stroke]


def edge_axis(st) -> torch.Tensor:
    """Each env's blade edge axis in the gripper frame (its stroke's mounting angle)."""
    return st.edge_axes[st.stroke]


def set_lift(st, lift: float):
    """Move the target to ``lift`` metres above the skin (stage A: 2 mm; stage B lowers it to the skin)."""
    if abs(lift - st.lift) > 1e-12:
        st.target = st.surface + lift * st.normal
        st.lift = lift
        st.step = -1  # recompute progress and distances against the new target


def tip_pose(env):
    """Tip position (env-local) and gripper quaternion."""
    st, data = _st(env), env.scene["robot"].data
    pos = data.body_pos_w.torch[:, st.body]
    quat = data.body_quat_w.torch[:, st.body]
    return pos + quat_apply(quat, st.offset) - env.scene.env_origins, quat


def _blade(st, quat, idx):
    """Bevel, lean, edge yaw (rad) at path index idx for each env's stroke."""
    h = quat_apply(quat, st.handle_axis)
    e = quat_apply(quat, edge_axis(st))
    n = st.normal[st.stroke, idx]
    t = st.heading[st.stroke, idx]
    t = t - (t * n).sum(-1, keepdim=True) * n
    t = t / t.norm(dim=-1, keepdim=True)
    b = torch.cross(n, t, dim=-1)
    bevel = torch.asin((h * b).sum(-1).clamp(-1, 1))
    lean = torch.asin((h * t).sum(-1).clamp(-1, 1))
    e_s = e - (e * n).sum(-1, keepdim=True) * n
    yaw = torch.atan2((e_s * b).sum(-1), (e_s * t).sum(-1))
    return bevel, lean, yaw


def _update(env) -> SimpleNamespace:
    """Advance progress to the nearest lifted-path point within the window (once per step)."""
    st = _st(env)
    if st.step == env.common_step_counter:
        return st
    tip, quat = tip_pose(env)
    last = _last(st)
    cand = torch.minimum(st.idx[:, None] + st.window[None], last[:, None]).clamp(min=0)
    d = (st.target[st.stroke[:, None], cand] - tip[:, None]).norm(dim=-1)
    dist, k = d.min(dim=1)
    new = cand.gather(1, k[:, None]).squeeze(1)
    st.delta = (new - st.idx).float()
    st.idx, st.dist = new, dist
    # moving reference point: where the tip should be by now at the target speed. Its clock is our own
    # (steps since this env's last reset), not episode_length_buf, which RSL-RL randomizes at start.
    elapsed = (env.common_step_counter - st.reset_step).clamp(min=0).float() * REF_INDICES_PER_STEP
    st.ref = torch.minimum(st.start_idx + elapsed.long(), last)
    st.ref_dist = (st.target[st.stroke, st.ref] - tip).norm(dim=-1)
    st.height = ((tip - st.surface[st.stroke, new]) * st.normal[st.stroke, new]).sum(-1)
    st.bevel, st.lean, st.edge_yaw = _blade(st, quat, new)
    st.step = env.common_step_counter
    if os.environ.get("STAGE_A2_DEBUG") and st.step < 3:
        mm = lambda x: f"mean {1000 * x.mean():.3f} max {1000 * x.abs().max():.3f} mm"  # noqa: E731
        deg = lambda x: f"mean {math.degrees(x.mean()):+.2f} max |{math.degrees(x.abs().max()):.2f}| deg"  # noqa: E731
        print(f"[STAGE_A2] step {st.step}: path dist {mm(dist)}; ref dist {mm(st.ref_dist)}; height {mm(st.height)}; "
              f"bevel {deg(st.bevel)}; edge yaw {deg(st.edge_yaw)}; lean {deg(st.lean)}")
    return st


# --- events ---------------------------------------------------------------


def gravity_hold_offset(robot, env_ids: torch.Tensor) -> torch.Tensor:
    """Joint-target offsets (E, dofs) that hold the arm still under gravity at its current joint positions.

    The realistic robot's drives are springs, torque = k (target - q) (their damping is ~0), so a target
    equal to the start joints lets the arm sag ~1-3 mm at the tip within 40 ms of a reset. With
    target = q + tau_g / k the drive torque cancels gravity and the episode starts at rest, like the MPCC
    runner's settle phase. tau_g comes from PhysX (generalized gravity-compensation forces for the joint
    positions just written); k is the drive stiffness PhysX uses.
    """
    import warp as wp

    if robot.data.has_joint_ordering:
        raise NotImplementedError("gravity_hold_offset assumes PhysX joint order = Isaac Lab joint order")
    tau = wp.to_torch(robot.root_view.get_gravity_compensation_forces())[env_ids]
    stiffness = robot.data.joint_stiffness.torch[env_ids]
    return tau / stiffness.clamp(min=1e-6)


def reset_at_stroke_start(env, env_ids: torch.Tensor, start_fraction_max: float = 0.0,
                          gripper_rad: float | None = None, start_noise: bool = False,
                          hold_gravity: bool = False):
    """Start a random stroke (1 or 2 of a random path file) at apex A with the planner's joints.

    ``hold_gravity`` (realistic robot) offsets the joint targets so the arm starts at rest under gravity
    (see :func:`gravity_hold_offset`); the joints themselves start exactly at the start configuration.

    ``start_fraction_max`` > 0 starts at a random point within that fraction of the stroke
    (a curriculum option; 0 = always at apex A, as agreed).
    ``start_noise`` starts episodes at apex A from one of the path file's perturbed start configurations
    (tip up to ~2 mm off the start target, bevel and edge yaw up to 3 deg off), so the policy learns
    to recover from an imperfect arrival; files made before this option have none (no noise).
    ``gripper_rad`` (play mode only) closes the jaw to that angle so it looks like it holds the handle;
    the jaw is not part of the action and does not move the tool tip (the tip is fixed to the gripper link).
    """
    st = _st(env)
    robot = env.scene["robot"]
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    stroke = torch.randint(0, st.n_strokes, (len(env_ids),), device=env.device)
    idx = (torch.rand(len(env_ids), device=env.device) * start_fraction_max * st.stroke_last[stroke]).long()
    q = robot.data.default_joint_pos.torch[env_ids].clone()
    q[:, st.arm] = st.joints[stroke, idx]
    if start_noise and st.start_joints is not None:
        pick = torch.randint(0, st.start_joints.shape[1], (len(env_ids),), device=env.device)
        at_a = idx == 0
        arm_q = q[:, st.arm]
        arm_q[at_a] = st.start_joints[stroke[at_a], pick[at_a]]
        q[:, st.arm] = arm_q
    if gripper_rad is not None:
        q[:, robot.find_joints("gripper")[0][0]] = gripper_rad
    robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
    target = q + gravity_hold_offset(robot, env_ids) if hold_gravity else q
    robot.set_joint_position_target_index(target=target, env_ids=env_ids)
    st.stroke[env_ids] = stroke
    st.idx[env_ids] = idx
    st.start_idx[env_ids] = idx
    st.reset_step[env_ids] = env.common_step_counter
    st.ep_id[env_ids] += 1
    for buf in (st.ep_steps, st.ep_bevel_sum, st.ep_bevel_max, st.ep_lag_max, st.ep_dist_max, st.ep_err_sq,
                st.ep_depth_max, st.ep_in_cap, st.ep_in_band):
        buf[env_ids] = 0.0
    st.ref[env_ids] = idx
    st.delta[env_ids] = 0.0
    st.dist[env_ids] = 0.0
    st.height[env_ids] = 0.0
    st.bevel[env_ids] = 0.0
    st.lean[env_ids] = 0.0
    st.edge_yaw[env_ids] = 0.0
    st.step = -1  # recompute on the next query


# --- observations -----------------------------------------------------------


def path_obs(env, lookahead=None, heading_ahead=()) -> torch.Tensor:
    """Lookahead vectors, current error, moving-reference error and lag, normal, heading, height,
    progress, stroke id, blade angles [, travel heading at the ``heading_ahead`` points].

    ``lookahead`` (indices, default LOOKAHEAD) and ``heading_ahead`` change the observation size, so a
    model trained with one setting cannot be resumed or played with another."""
    st = _update(env)
    tip, _ = tip_pose(env)
    last = _last(st)
    ahead_steps = st.ahead if lookahead is None else torch.tensor(lookahead, device=st.idx.device)
    ahead_idx = torch.minimum(st.idx[:, None] + ahead_steps[None], last[:, None])
    ahead = st.target[st.stroke[:, None], ahead_idx] - tip[:, None]  # (E, len(lookahead), 3)
    extra = []
    if heading_ahead:
        h_idx = torch.minimum(st.idx[:, None] + torch.tensor(heading_ahead, device=st.idx.device)[None], last[:, None])
        extra = [st.heading[st.stroke[:, None], h_idx].flatten(1)]
    here = st.target[st.stroke, st.idx] - tip
    to_ref = st.target[st.stroke, st.ref] - tip
    lag = (st.ref - st.idx).float() / 100.0
    progress = st.idx.float() / last.float()
    stroke = torch.nn.functional.one_hot(st.stroke % 2, 2).float()  # stroke 1 / 2 of its path file
    return torch.cat(
        [OBS_SCALE * ahead.flatten(1), OBS_SCALE * here, OBS_SCALE * to_ref, lag[:, None],
         st.normal[st.stroke, st.idx],
         st.heading[st.stroke, st.idx], OBS_SCALE * st.height[:, None], progress[:, None], stroke,
         torch.stack([st.bevel.sin(), st.lean.sin(), st.edge_yaw.sin(), st.edge_yaw.cos()], dim=-1)] + extra,
        dim=-1,
    )


# --- rewards ---------------------------------------------------------------


def progress(env, sigma: float, max_indices_per_step: float) -> torch.Tensor:
    """Indices advanced this step (capped at the target speed), gated by closeness to the path.

    Forward progress made while the tip is more than AHEAD_ALLOWANCE (3 mm) ahead of the moving
    reference earns nothing: rushing the end of the stroke does not pay, but the policy may run a
    little ahead (e.g. through the section where the wrist must swing fastest). A zero allowance made
    the policy trail the reference and stall at ~60% of the stroke."""
    st = _update(env)
    step = st.delta.clamp(-10, max_indices_per_step)
    step = torch.where((st.idx > st.ref + AHEAD_ALLOWANCE) & (step > 0), torch.zeros_like(step), step)
    return step * torch.exp(-st.dist / sigma)


def tracking(env, sigma: float) -> torch.Tensor:
    """Closeness to the nearest path point (can be earned by hovering; kept for reference)."""
    return torch.exp(-_update(env).dist / sigma)


def tracking_ref(env, sigma: float) -> torch.Tensor:
    """Closeness to the moving reference point (advances at the target speed): hovering loses it."""
    return torch.exp(-_update(env).ref_dist / sigma)


def too_low(env, floor: float) -> torch.Tensor:
    """Squared shortfall below ``floor`` metres above the skin, in mm^2."""
    st = _update(env)
    return (1000 * (floor - st.height).clamp(min=0.0)) ** 2


def depth_over_cap(env, cap: float) -> torch.Tensor:
    """Stage B: how far the tip is deeper than ``cap`` metres into the skin, in mm (0 within the cap)."""
    st = _update(env)
    return (1000 * (-st.height - cap)).clamp(min=0.0)


def _tool_points(st, device):
    """Per-stroke scalpel sample points relative to the tool tip, in the gripper frame (S, P, 3): the shared
    scalpel model (scalpel_tissue.py) at each stroke's mounting angle. Row 0 is the tip."""
    if not hasattr(st, "tool_rel"):
        from .scalpel_tissue import scalpel_points_tip

        mounts = torch.atan2(st.edge_axes[:, 1], st.edge_axes[:, 0]).tolist()
        st.tool_rel = torch.tensor(np.stack([scalpel_points_tip(m) for m in mounts]), dtype=torch.float32,
                                   device=device)
        st.ep_body_depth_max = torch.zeros(st.idx.shape[0], device=device)
        st.body_step = -1
    return st.tool_rel


def body_height(env) -> torch.Tensor:
    """Height of the LOWEST point of the whole scalpel (tip, blade, handle) above the skin's tangent plane at
    the nearest path point [m]; negative = in the skin. The same scalpel and the same rule as MPCC's depth
    rows and the evaluation's body depth (tangent plane here, exact mesh distance there)."""
    st = _update(env)
    rel = _tool_points(st, env.device)
    if st.body_step == env.common_step_counter:
        return st.body_h
    tip, quat = tip_pose(env)
    pts = rel[st.stroke]  # (E, P, 3)
    n_pts = pts.shape[1]
    world = tip[:, None] + quat_apply(quat[:, None].expand(-1, n_pts, -1).reshape(-1, 4),
                                      pts.reshape(-1, 3)).reshape(-1, n_pts, 3)
    surf = st.surface[st.stroke, st.idx]
    normal = st.normal[st.stroke, st.idx]
    st.body_h = ((world - surf[:, None]) * normal[:, None]).sum(-1).min(dim=1).values
    near = st.dist <= 0.003
    st.ep_body_depth_max = torch.where(near, torch.maximum(st.ep_body_depth_max, -1000 * st.body_h),
                                       st.ep_body_depth_max)
    st.body_step = env.common_step_counter
    return st.body_h


def body_depth_over_cap(env, cap: float) -> torch.Tensor:
    """depth_over_cap for the whole scalpel: mm by which its deepest point is past ``cap`` (0 within)."""
    return (1000 * (-body_height(env) - cap)).clamp(min=0.0)


def lower_target(env, env_ids, start_mm: float = 2.0, end_mm: float = 0.0, start_step: int = 0,
                 end_step: int = 100_000, band_low_mm: float = 0.0, band_high_mm: float = 1000 * DEPTH_CAP) -> dict:
    """Stage B curriculum: lower the target from ``start_mm`` to ``end_mm`` above the skin (negative = into
    the skin), linearly in env steps (common_step_counter: 24 per PPO iteration), then hold it. Also sets the
    depth band [band_low_mm, band_high_mm] into the skin used by band_reward, the stats, the CSV and the
    safety filter (band_high_mm is the cap). Logged as Curriculum/lower_target/*.

    STAGE_CURRICULUM_OFFSET (env steps, default 0) continues the schedule when a stage is restarted from its
    own checkpoint (a fresh process restarts common_step_counter at 0): set it to the steps already done."""
    st = _st(env)
    steps = env.common_step_counter + int(os.environ.get("STAGE_CURRICULUM_OFFSET", "0"))
    frac = min(max((steps - start_step) / max(1, end_step - start_step), 0.0), 1.0)
    set_lift(st, (start_mm + frac * (end_mm - start_mm)) / 1000)
    st.band_low, st.band_high = band_low_mm / 1000, band_high_mm / 1000
    return {"target_height_mm": 1000 * st.lift}


def band_reward(env, sigma: float) -> torch.Tensor:
    """exp(-gap / sigma): 1 while the tip is inside the depth band (band_low..band_high into the skin),
    falling off with the distance outside it; only near the path (depth is undefined far from it)."""
    st = _update(env)
    depth = -st.height
    gap = (st.band_low - depth).clamp(min=0.0) + (depth - st.band_high).clamp(min=0.0)
    return torch.exp(-gap / sigma) * (st.dist <= 0.003).float()


def bevel_penalty(env, scale_deg: float) -> torch.Tensor:
    """(bevel / scale)^2: 1 at the scale angle. Also accumulates the per-episode stats: the reward
    manager calls this exactly once per step (zero-weight terms are skipped, so they cannot log)."""
    st = _update(env)
    bevel = torch.rad2deg(st.bevel.abs())
    st.ep_steps += 1
    st.ep_bevel_sum += bevel
    st.ep_bevel_max = torch.maximum(st.ep_bevel_max, bevel)
    st.ep_lag_max = torch.maximum(st.ep_lag_max, (st.ref - st.idx).float() * 0.18)
    st.ep_dist_max = torch.maximum(st.ep_dist_max, st.dist * 1000)
    depth = -1000 * st.height  # mm into the skin (negative = above it)
    st.ep_err_sq += (1000 * st.dist) ** 2
    # deepest point only while the tip is within 3 mm of the path: farther off, the skin at the nearest
    # path point is the wrong reference (e.g. past the end of a stroke) and the number means nothing
    near = st.dist <= 0.003
    st.ep_depth_max = torch.where(near, torch.maximum(st.ep_depth_max, depth), st.ep_depth_max)
    st.ep_in_cap += (depth <= 1000 * st.band_high).float()
    st.ep_in_band += ((depth >= 1000 * st.band_low) & (depth <= 1000 * st.band_high)).float()
    if os.environ.get("STAGE_A2_CSV"):
        _log_steps(env, st, depth)
    return (torch.rad2deg(st.bevel) / scale_deg) ** 2


# --- evaluation CSV (play mode with STAGE_A2_CSV=<file>.csv; nothing is written in training) -------------

STEP_COLUMNS = ["time_s", "env", "episode", "path", "progress", "ref_progress", "tracking_error_mm",
                "signed_tip_distance_mm", "depth_mm", "depth_ok", "in_band", "bevel_deg", "edge_yaw_deg", "lag_mm",
                "target_height_mm", "band_low_mm", "band_high_mm", "step_wall_ms"]
EPISODE_COLUMNS = ["env", "episode", "path", "completed", "end_reason", "duration_s", "progress",
                   "rms_tracking_error_mm", "max_tracking_error_mm", "max_depth_mm", "pct_steps_within_cap",
                   "pct_steps_in_band", "mean_abs_bevel_deg", "max_abs_bevel_deg", "target_height_mm",
                   "band_low_mm", "band_high_mm", "tissue_factor", "tissue_force_mean_n", "tissue_force_max_n",
                   "max_body_depth_mm"]  # the last four: tissue tasks only (empty otherwise)


def _csv_writers(st):
    """Open <STAGE_A2_CSV> (one row per env per step) and <stem>_episodes.csv (one row per episode)."""
    if not hasattr(st, "csv_steps"):
        steps_path = Path(os.environ["STAGE_A2_CSV"]).expanduser()
        steps_path.parent.mkdir(parents=True, exist_ok=True)
        eps_path = steps_path.with_name(steps_path.stem + "_episodes.csv")
        st.csv_files = [open(steps_path, "w", newline=""), open(eps_path, "w", newline="")]
        st.csv_steps, st.csv_eps = csv.writer(st.csv_files[0]), csv.writer(st.csv_files[1])
        st.csv_steps.writerow(STEP_COLUMNS)
        st.csv_eps.writerow(EPISODE_COLUMNS)
        st.csv_wall = None
        print(f"[CSV] writing {steps_path} and {eps_path}", flush=True)
    return st.csv_steps, st.csv_eps


def _log_steps(env, st, depth):
    steps, _ = _csv_writers(st)
    now = time.perf_counter()
    wall_ms = "" if st.csv_wall is None else f"{1000 * (now - st.csv_wall):.2f}"
    st.csv_wall = now
    last = _last(st).float()
    cols = torch.stack([
        st.idx.float() / last, st.ref.float() / last, 1000 * st.dist, 1000 * st.height, depth,
        torch.rad2deg(st.bevel), torch.rad2deg(st.edge_yaw), (st.ref - st.idx).float() * 0.18,
    ], dim=1).cpu().numpy()
    t_s = env.common_step_counter * env.step_dt
    eps, strokes = st.ep_id.cpu().numpy(), st.stroke.cpu().numpy()
    lo, hi = 1000 * st.band_low, 1000 * st.band_high
    for e in range(env.num_envs):
        prog, ref, err, signed, dep, bev, yaw, lag = cols[e]
        steps.writerow([f"{t_s:.2f}", e, int(eps[e]), st.stroke_names[strokes[e]], f"{prog:.4f}", f"{ref:.4f}",
                        f"{err:.4f}", f"{signed:.4f}", f"{dep:.4f}", int(dep <= hi), int(lo <= dep <= hi),
                        f"{bev:.2f}", f"{yaw:.2f}", f"{lag:.2f}", f"{1000 * st.lift:.4f}", f"{lo:.4f}", f"{hi:.4f}",
                        wall_ms])


def _log_episodes(env, st, env_ids):
    _, eps = _csv_writers(st)
    tm = env.termination_manager
    reasons = {name: tm.get_term(name)[env_ids].bool().cpu().numpy() for name in tm.active_terms}
    last = st.stroke_last[st.stroke[env_ids]].float()
    steps = st.ep_steps[env_ids].clamp(min=1)
    rows = torch.stack([
        st.ep_steps[env_ids] * env.step_dt, (st.idx[env_ids] - st.start_idx[env_ids]).float() / last,
        (st.ep_err_sq[env_ids] / steps).sqrt(), st.ep_dist_max[env_ids], st.ep_depth_max[env_ids],
        100 * st.ep_in_cap[env_ids] / steps, 100 * st.ep_in_band[env_ids] / steps,
        st.ep_bevel_sum[env_ids] / steps, st.ep_bevel_max[env_ids],
    ], dim=1).cpu().numpy()
    ids, strokes, ep = env_ids.cpu().numpy(), st.stroke[env_ids].cpu().numpy(), st.ep_id[env_ids].cpu().numpy()
    extra = [[""] * len(ids) for _ in range(4)]
    if hasattr(st, "ep_force_sum"):
        extra[0] = [f"{v:.3f}" for v in (st.tissue_scale[env_ids] * st.tissue_gain).tolist()]
        extra[1] = [f"{v:.4f}" for v in (st.ep_force_sum[env_ids] / st.ep_force_n[env_ids].clamp(min=1)).tolist()]
        extra[2] = [f"{v:.4f}" for v in st.ep_force_max[env_ids].tolist()]
    if hasattr(st, "ep_body_depth_max"):
        extra[3] = [f"{v:.4f}" for v in st.ep_body_depth_max[env_ids].tolist()]
    for i, e in enumerate(ids):
        if st.ep_steps[e] == 0:  # the start-up reset: no episode yet
            continue
        why = "+".join(name for name, hit in reasons.items() if hit[i]) or "?"
        dur, prog, rms, emax, dmax, pct, pband, bmean, bmax = rows[i]
        eps.writerow([int(e), int(ep[i]), st.stroke_names[strokes[i]], int("stroke_done" in why), why,
                      f"{dur:.2f}", f"{prog:.4f}", f"{rms:.4f}", f"{emax:.4f}", f"{dmax:.4f}", f"{pct:.1f}",
                      f"{pband:.1f}", f"{bmean:.2f}", f"{bmax:.2f}", f"{1000 * st.lift:.4f}",
                      f"{1000 * st.band_low:.4f}", f"{1000 * st.band_high:.4f}", *(col[i] for col in extra)])
    for f in st.csv_files:
        f.flush()


def episode_stats(env, env_ids) -> dict:
    """Curriculum-manager hook used only for logging (TensorBoard: Curriculum/episode_stats/*).

    Runs at the start of a reset, so ``st`` still holds the finished episodes' final state."""
    st = getattr(env, "_stage_a2", None)
    if st is None or env_ids is None:
        return {}
    if isinstance(env_ids, slice):  # Isaac Lab passes slice(None) for "all envs" at startup
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return {}
    if os.environ.get("STAGE_A2_CSV"):
        _log_episodes(env, st, env_ids)
    last = st.stroke_last[st.stroke[env_ids]]
    frac = (st.idx[env_ids] - st.start_idx[env_ids]).float() / last.float()
    steps = st.ep_steps[env_ids].clamp(min=1)
    out = {}
    if hasattr(st, "ep_force_sum"):  # tissue tasks (tissue_two_stroke.py)
        out["tissue_force_mean_N"] = (st.ep_force_sum[env_ids] / st.ep_force_n[env_ids].clamp(min=1)).mean().item()
        out["tissue_force_max_N"] = st.ep_force_max[env_ids].mean().item()
    if hasattr(st, "ep_body_depth_max"):  # whole-scalpel depth (body_depth_over_cap)
        out["max_body_depth_mm"] = st.ep_body_depth_max[env_ids].mean().item()
        st.ep_body_depth_max[env_ids] = 0.0
    return out | {
        "stroke_fraction": frac.mean().item(),
        "stroke_complete": (st.idx[env_ids] >= last - 2).float().mean().item(),
        "mean_abs_bevel_deg": (st.ep_bevel_sum[env_ids] / steps).mean().item(),
        "max_abs_bevel_deg": st.ep_bevel_max[env_ids].mean().item(),
        "max_lag_mm": st.ep_lag_max[env_ids].mean().item(),
        "max_path_dist_mm": st.ep_dist_max[env_ids].mean().item(),
        "final_lag_mm": ((st.ref[env_ids] - st.idx[env_ids]).float() * 0.18).mean().item(),
        "rms_path_err_mm": (st.ep_err_sq[env_ids] / steps).sqrt().mean().item(),
        "max_depth_mm": st.ep_depth_max[env_ids].mean().item(),
        "pct_steps_within_cap": (100 * st.ep_in_cap[env_ids] / steps).mean().item(),
        "pct_steps_in_band": (100 * st.ep_in_band[env_ids] / steps).mean().item(),
    }


def edge_penalty(env, scale_deg: float) -> torch.Tensor:
    """(edge yaw / scale)^2: blade heading error on the skin."""
    return (torch.rad2deg(_update(env).edge_yaw) / scale_deg) ** 2


def stroke_done(env, margin: int = 2) -> torch.Tensor:
    """The tip reached the end of the stroke AND the moving reference is near the end too: racing
    ahead no longer ends the episode (and collects the bonus) sooner, so there is nothing to gain."""
    st = _update(env)
    last = _last(st)
    return (st.idx >= last - margin) & (st.ref >= last - FINISH_WINDOW)


def past_end(env) -> torch.Tensor:
    """How far the tip is beyond the end of the stroke along the path's final heading, in mm (0 before
    it). On the unseen mix_c shape the policy ran 2.6-4 mm past the end of stroke 1, leaving the path
    where the depth cannot be measured."""
    st = _update(env)
    tip, _ = tip_pose(env)
    last = _last(st)
    beyond = ((tip - st.target[st.stroke, last]) * st.heading[st.stroke, last]).sum(-1)
    return 1000 * beyond.clamp(min=0.0)


def success(env) -> torch.Tensor:
    return stroke_done(env).float()


# --- terminations / metrics ---------------------------------------------------


def off_path(env, limit: float) -> torch.Tensor:
    return _update(env).dist > limit


def fell_behind(env, limit: int) -> torch.Tensor:
    """The tip's progress lags the moving reference by more than ``limit`` indices."""
    st = _update(env)
    return (st.ref - st.idx) > limit


def ran_ahead(env, limit: int) -> torch.Tensor:
    """The tip's progress leads the moving reference by more than ``limit`` indices (racing to the end
    of the stroke for the completion bonus; seen with no such limit: 46 mm strokes in ~2 s)."""
    st = _update(env)
    return (st.idx - st.ref) > limit


def below_skin(env, depth: float) -> torch.Tensor:
    return _update(env).height < -depth


def bevel_exceeded(env, limit_deg: float) -> torch.Tensor:
    return torch.rad2deg(_update(env).bevel.abs()) > limit_deg


def edge_lost(env, limit_deg: float) -> torch.Tensor:
    return torch.rad2deg(_update(env).edge_yaw.abs()) > limit_deg


def progress_metric(env) -> torch.Tensor:
    """Zero-weight reward used only to log stroke progress (summed per episode = fraction completed)."""
    st = _update(env)
    return st.delta / _last(st).float()


def bevel_metric(env) -> torch.Tensor:
    """Zero-weight reward: |bevel| in degrees (log only)."""
    return torch.rad2deg(_update(env).bevel.abs())
