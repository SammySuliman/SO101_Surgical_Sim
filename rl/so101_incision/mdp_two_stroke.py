"""Two-stroke stage-A MDP terms: trace each apex-to-apex stroke 2 mm above the skin, blade square, edge leading.

Data: SO101_Surgical_Sim/rl/stage_a_path.npz from rl/make_stage_a_path.py (placed hand,
world = robot base = env-local frame). An episode is one stroke; reset puts the arm at the
planner's starting joints of stroke 1 or 2 (tip on the contour at apex A, blade square, edge
leading). Per-env state lives on ``env._stage_a2``; ``_update`` refreshes it once per step.

Blade model (same as util/blade_frame.py): handle h = gripper -z; edge e = gripper @ (cos c, sin c, 0)
with the planner's mounting angle c. With skin normal n, travel heading t and b = n x t:
bevel = asin(h.b), lean = asin(h.t), edge yaw = angle of e (projected into the skin plane) from t.
"""

import math
import os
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
LOOKAHEAD = (5, 10, 20, 30, 40)  # observed path points ahead [indices]
OBS_SCALE = 100.0  # metres -> centimetres
# moving reference: advances at the target tip speed (3 mm/s at 50 Hz control, 0.18 mm spacing)
REF_INDICES_PER_STEP = 0.003 * 0.02 / 0.00018
AHEAD_ALLOWANCE = 17  # path indices (~3 mm) the tip may lead the reference and still earn progress


def repo_root() -> Path:
    return Path(PATH_FILE).resolve().parents[1]


def _st(env) -> SimpleNamespace:
    st = getattr(env, "_stage_a2", None)
    if st is not None:
        return st
    data = np.load(PATH_FILE)
    if "joints" not in data.files or data["joints"].ndim != 3:
        raise ValueError(f"{PATH_FILE} is not a two-stroke stage-A file; run rl/make_stage_a_path.py.")
    dev = env.device
    t = lambda k: torch.tensor(data[k], dtype=torch.float32, device=dev)  # noqa: E731
    robot = env.scene["robot"]
    c = float(data["mount_angle_rad"])
    n_env = env.num_envs
    st = SimpleNamespace(
        target=t("target"), surface=t("surface"), normal=t("normal"), heading=t("heading"), joints=t("joints"),
        body=robot.find_bodies("gripper(_link)?")[0][0],
        arm=robot.find_joints(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                              preserve_order=True)[0],
        offset=torch.tensor(TIP_OFFSET, device=dev).expand(n_env, 3),
        handle_axis=torch.tensor((0.0, 0.0, -1.0), device=dev).expand(n_env, 3),
        edge_axis=torch.tensor((math.cos(c), math.sin(c), 0.0), device=dev).expand(n_env, 3),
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
        ref=torch.zeros(n_env, dtype=torch.long, device=dev),
        ref_dist=torch.zeros(n_env, device=dev),
        delta=torch.zeros(n_env, device=dev),
        dist=torch.zeros(n_env, device=dev),
        height=torch.zeros(n_env, device=dev),
        bevel=torch.zeros(n_env, device=dev),
        lean=torch.zeros(n_env, device=dev),
        edge_yaw=torch.zeros(n_env, device=dev),
        step=-1,
        bevel_limit=float(data["bevel_limit_rad"]),
    )
    st.n = st.target.shape[1]
    env._stage_a2 = st
    return st


def tip_pose(env):
    """Tip position (env-local) and gripper quaternion."""
    st, data = _st(env), env.scene["robot"].data
    pos = data.body_pos_w.torch[:, st.body]
    quat = data.body_quat_w.torch[:, st.body]
    return pos + quat_apply(quat, st.offset) - env.scene.env_origins, quat


def _blade(st, quat, idx):
    """Bevel, lean, edge yaw (rad) at path index idx for each env's stroke."""
    h = quat_apply(quat, st.handle_axis)
    e = quat_apply(quat, st.edge_axis)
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
    cand = (st.idx[:, None] + st.window[None]).clamp(0, st.n - 1)
    d = (st.target[st.stroke[:, None], cand] - tip[:, None]).norm(dim=-1)
    dist, k = d.min(dim=1)
    new = cand.gather(1, k[:, None]).squeeze(1)
    st.delta = (new - st.idx).float()
    st.idx, st.dist = new, dist
    # moving reference point: where the tip should be by now at the target speed. Its clock is our own
    # (steps since this env's last reset), not episode_length_buf, which RSL-RL randomizes at start.
    elapsed = (env.common_step_counter - st.reset_step).clamp(min=0).float() * REF_INDICES_PER_STEP
    st.ref = (st.start_idx + elapsed.long()).clamp(max=st.n - 1)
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


def reset_at_stroke_start(env, env_ids: torch.Tensor, start_fraction_max: float = 0.0,
                          gripper_rad: float | None = None):
    """Start a stroke (1 or 2, at random) at apex A with the planner's joints.

    ``start_fraction_max`` > 0 starts at a random point within that fraction of the stroke
    (a curriculum option; 0 = always at apex A, as agreed).
    ``gripper_rad`` (play mode only) closes the jaw to that angle so it looks like it holds the handle;
    the jaw is not part of the action and does not move the tool tip (the tip is fixed to the gripper link).
    """
    st = _st(env)
    robot = env.scene["robot"]
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    stroke = torch.randint(0, 2, (len(env_ids),), device=env.device)
    idx = (torch.rand(len(env_ids), device=env.device) * start_fraction_max * (st.n - 1)).long()
    q = robot.data.default_joint_pos.torch[env_ids].clone()
    q[:, st.arm] = st.joints[stroke, idx]
    if gripper_rad is not None:
        q[:, robot.find_joints("gripper")[0][0]] = gripper_rad
    robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
    robot.set_joint_position_target_index(target=q, env_ids=env_ids)
    st.stroke[env_ids] = stroke
    st.idx[env_ids] = idx
    st.start_idx[env_ids] = idx
    st.reset_step[env_ids] = env.common_step_counter
    for buf in (st.ep_steps, st.ep_bevel_sum, st.ep_bevel_max, st.ep_lag_max):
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


def path_obs(env) -> torch.Tensor:
    """Lookahead vectors, current error, moving-reference error and lag, normal, heading, height,
    progress, stroke id, blade angles."""
    st = _update(env)
    tip, _ = tip_pose(env)
    ahead_idx = (st.idx[:, None] + st.ahead[None]).clamp(max=st.n - 1)
    ahead = st.target[st.stroke[:, None], ahead_idx] - tip[:, None]  # (E, 5, 3)
    here = st.target[st.stroke, st.idx] - tip
    to_ref = st.target[st.stroke, st.ref] - tip
    lag = (st.ref - st.idx).float() / 100.0
    progress = st.idx.float() / (st.n - 1)
    stroke = torch.nn.functional.one_hot(st.stroke, 2).float()
    return torch.cat(
        [OBS_SCALE * ahead.flatten(1), OBS_SCALE * here, OBS_SCALE * to_ref, lag[:, None],
         st.normal[st.stroke, st.idx],
         st.heading[st.stroke, st.idx], OBS_SCALE * st.height[:, None], progress[:, None], stroke,
         torch.stack([st.bevel.sin(), st.lean.sin(), st.edge_yaw.sin(), st.edge_yaw.cos()], dim=-1)],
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


def bevel_penalty(env, scale_deg: float) -> torch.Tensor:
    """(bevel / scale)^2: 1 at the scale angle. Also accumulates the per-episode stats: the reward
    manager calls this exactly once per step (zero-weight terms are skipped, so they cannot log)."""
    st = _update(env)
    bevel = torch.rad2deg(st.bevel.abs())
    st.ep_steps += 1
    st.ep_bevel_sum += bevel
    st.ep_bevel_max = torch.maximum(st.ep_bevel_max, bevel)
    st.ep_lag_max = torch.maximum(st.ep_lag_max, (st.ref - st.idx).float() * 0.18)
    return (torch.rad2deg(st.bevel) / scale_deg) ** 2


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
    frac = (st.idx[env_ids] - st.start_idx[env_ids]).float() / (st.n - 1)
    steps = st.ep_steps[env_ids].clamp(min=1)
    return {
        "stroke_fraction": frac.mean().item(),
        "stroke_complete": (st.idx[env_ids] >= st.n - 3).float().mean().item(),
        "mean_abs_bevel_deg": (st.ep_bevel_sum[env_ids] / steps).mean().item(),
        "max_abs_bevel_deg": st.ep_bevel_max[env_ids].mean().item(),
        "max_lag_mm": st.ep_lag_max[env_ids].mean().item(),
        "final_lag_mm": ((st.ref[env_ids] - st.idx[env_ids]).float() * 0.18).mean().item(),
    }


def edge_penalty(env, scale_deg: float) -> torch.Tensor:
    """(edge yaw / scale)^2: blade heading error on the skin."""
    return (torch.rad2deg(_update(env).edge_yaw) / scale_deg) ** 2


def stroke_done(env, margin: int = 2) -> torch.Tensor:
    st = _update(env)
    return st.idx >= st.n - 1 - margin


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
    return st.delta / (st.n - 1)


def bevel_metric(env) -> torch.Tensor:
    """Zero-weight reward: |bevel| in degrees (log only)."""
    return torch.rad2deg(_update(env).bevel.abs())
