"""Stage-A MDP terms: trace the incision contour 2 mm above the skin (no contact).

Path data comes from SO101_Surgical_Sim/rl/stage_a_path.npz (robot base frame = env-local frame).
Per-env progress lives on ``env._stage_a``; ``_update`` refreshes it once per control step.
"""

import os
from types import SimpleNamespace

import numpy as np
import torch

from isaaclab.utils.math import quat_apply

PATH_FILE = os.environ.get(
    "STAGE_A_PATH", r"C:\Users\kepte\Documents\PlatformIO\SO101_Surgical_Sim\rl\stage_a_path.npz"
)
TIP_OFFSET = (-0.0022, -0.0007, -0.1498)  # scalpel tip in the gripper link frame [m]
WINDOW = range(-10, 31)  # progress search window [path indices, ~0.18 mm each]
LOOKAHEAD = (5, 10, 20, 30, 40)  # observed path points ahead [indices]
OBS_SCALE = 100.0  # metres -> centimetres for O(1) observations
SPEED_EMA = 0.2  # smoothing of the per-step progress speed (~5 control steps = 0.1 s)


def _st(env) -> SimpleNamespace:
    st = getattr(env, "_stage_a", None)
    if st is None:
        data = np.load(PATH_FILE)
        dev = env.device
        t = lambda k: torch.tensor(data[k], dtype=torch.float32, device=dev)  # noqa: E731
        robot = env.scene["robot"]
        # stage A uses the stored 2 mm-lifted target; later stages set env.cfg.path_lift [m along the normal]
        lift = getattr(env.cfg, "path_lift", None)
        target = t("target") if lift is None else t("surface") + lift * t("normal")
        st = SimpleNamespace(
            target=target, surface=t("surface"), normal=t("normal"), joints=t("joints"),
            body=robot.find_bodies("gripper(_link)?")[0][0],
            arm=robot.find_joints(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                                  preserve_order=True)[0],
            offset=torch.tensor(TIP_OFFSET, device=dev).expand(env.num_envs, 3),
            window=torch.tensor(list(WINDOW), device=dev),
            ahead=torch.tensor(LOOKAHEAD, device=dev),
            idx=torch.zeros(env.num_envs, dtype=torch.long, device=dev),
            delta=torch.zeros(env.num_envs, device=dev),
            dist=torch.zeros(env.num_envs, device=dev),
            height=torch.full((env.num_envs,), 0.002, device=dev),
            laps=torch.zeros(env.num_envs, device=dev),
            s=torch.zeros(env.num_envs, device=dev),  # continuous progress [path indices]
            fdelta=torch.zeros(env.num_envs, device=dev),  # continuous progress this step [path indices]
            speed=torch.zeros(env.num_envs, device=dev),  # smoothed fdelta [path indices per step]
            step=-1,
        )
        st.n = len(st.target)
        seg = (st.target.roll(-1, 0) - st.target).norm(dim=-1)
        st.ds = seg.mean().item()  # mean spacing between path points [m]
        tangent = st.target.roll(-1, 0) - st.target.roll(1, 0)
        st.tangent = tangent / tangent.norm(dim=-1, keepdim=True)
        env._stage_a = st
    return st


def tip_pos(env) -> torch.Tensor:
    """Scalpel tip in the env-local (robot base) frame."""
    st, data = _st(env), env.scene["robot"].data
    pos = data.body_pos_w.torch[:, st.body]
    quat = data.body_quat_w.torch[:, st.body]
    return pos + quat_apply(quat, st.offset) - env.scene.env_origins


def _update(env) -> SimpleNamespace:
    """Advance progress to the nearest lifted-path point within the window (once per step)."""
    st = _st(env)
    if st.step == env.common_step_counter:
        return st
    tip = tip_pos(env)
    cand = (st.idx[:, None] + st.window[None]) % st.n
    d = (st.target[cand] - tip[:, None]).norm(dim=-1)
    dist, k = d.min(dim=1)
    new = cand.gather(1, k[:, None]).squeeze(1)
    st.delta = (((new - st.idx + st.n // 2) % st.n) - st.n // 2).float()
    st.laps += st.delta / st.n
    st.idx, st.dist = new, dist
    # continuous progress: nearest index plus the tip's offset along the local tangent
    s_new = new.float() + (((tip - st.target[new]) * st.tangent[new]).sum(-1) / st.ds).clamp(-1.0, 1.0)
    st.fdelta = ((s_new - st.s + st.n / 2) % st.n) - st.n / 2
    st.s = s_new
    st.speed += SPEED_EMA * (st.fdelta - st.speed)
    st.height = ((tip - st.surface[new]) * st.normal[new]).sum(-1)
    st.step = env.common_step_counter
    if os.environ.get("STAGE_A_DEBUG") and st.step < 5:
        mm = lambda x: f"mean {1000 * x.mean():.2f} max {1000 * x.abs().max():.2f} mm"  # noqa: E731
        print(f"[STAGE_A] step {st.step}: path dist {mm(dist)}; height {mm(st.height)}; tip0 {tip[0].tolist()}")
    return st


# --- events ---------------------------------------------------------------


def reset_on_contour(env, env_ids: torch.Tensor):
    """Place the arm at the warm-start joints of a random contour point."""
    st = _st(env)
    robot = env.scene["robot"]
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    if os.environ.get("STAGE_A_LAPS"):
        # print laps of the episodes that just ended (skip the initial reset, where laps are 0)
        done = st.laps[env_ids]
        done = done[done != 0]
        if len(done):
            per_lap_mm = (st.target.roll(-1, 0) - st.target).norm(dim=-1).sum().item() * 1000
            episode_s = env.max_episode_length * env.step_dt
            for laps in done.tolist():
                print(f"[STAGE_A_LAPS] laps {laps:.2f} = {laps * per_lap_mm:.0f} mm "
                      f"(~{laps * per_lap_mm / episode_s:.1f} mm/s if the episode ran the full {episode_s:.0f} s)")
    idx = torch.randint(0, st.n, (len(env_ids),), device=env.device)
    q = robot.data.default_joint_pos.torch[env_ids].clone()
    q[:, st.arm] = st.joints[idx]
    robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
    robot.set_joint_position_target_index(target=q, env_ids=env_ids)
    st.idx[env_ids] = idx
    st.delta[env_ids] = 0.0
    st.s[env_ids] = idx.float()
    st.fdelta[env_ids] = 0.0
    st.speed[env_ids] = 0.0
    st.laps[env_ids] = 0.0
    st.dist[env_ids] = 0.0
    st.height[env_ids] = 0.002


# --- observations -----------------------------------------------------------


def path_obs(env) -> torch.Tensor:
    """Tip-relative lookahead vectors, current error, surface normal, height, phase."""
    st = _st(env)
    tip = tip_pos(env)
    ahead = st.target[(st.idx[:, None] + st.ahead[None]) % st.n] - tip[:, None]  # (E, 5, 3)
    here = st.target[st.idx] - tip
    phase = 2 * torch.pi * st.idx.float() / st.n
    height = ((tip - st.surface[st.idx]) * st.normal[st.idx]).sum(-1, keepdim=True)
    return torch.cat(
        [OBS_SCALE * ahead.flatten(1), OBS_SCALE * here, st.normal[st.idx], OBS_SCALE * height,
         torch.stack([phase.sin(), phase.cos()], dim=-1)],
        dim=-1,
    )


def speed_obs(env, speed: float) -> torch.Tensor:
    """Smoothed progress speed as a fraction of the target speed (1 = on target)."""
    st = _st(env)
    return (st.speed / _cap(env, speed)).clamp(-5.0, 5.0).unsqueeze(-1)


# --- rewards ---------------------------------------------------------------


def _cap(env, speed: float) -> float:
    """Path indices per control step at ``speed`` [m/s]."""
    return speed * env.step_dt / _st(env).ds


def progress_capped(env, speed: float, sigma: float) -> torch.Tensor:
    """Smoothed progress speed as a fraction of the target speed, capped at 1, gated by distance to the path."""
    st = _update(env)
    return (st.speed / _cap(env, speed)).clamp(-1.0, 1.0) * torch.exp(-st.dist / sigma)


def overspeed(env, speed: float, slack: float = 1.0) -> torch.Tensor:
    """Squared excess of the smoothed speed over ``slack`` x the target speed, in multiples of it (capped at 5)."""
    st = _update(env)
    return (st.speed / _cap(env, speed) - slack).clamp(0.0, 5.0) ** 2


def depth_band(env, lo: float, hi: float) -> torch.Tensor:
    """Squared distance outside the depth band [lo, hi] metres below the skin, in mm^2."""
    depth = -_update(env).height
    return (1000 * (lo - depth).clamp(min=0.0)) ** 2 + (1000 * (depth - hi).clamp(min=0.0)) ** 2



def progress(env, sigma: float) -> torch.Tensor:
    """Path indices advanced this step, gated by how close the tip is to the path."""
    st = _update(env)
    return st.delta.clamp(-10, 30) * torch.exp(-st.dist / sigma)


def tracking(env, sigma: float) -> torch.Tensor:
    st = _update(env)
    return torch.exp(-st.dist / sigma)


def too_low(env, floor: float) -> torch.Tensor:
    """Squared shortfall below ``floor`` metres above the skin, in mm^2."""
    st = _update(env)
    return (1000 * (floor - st.height).clamp(min=0.0)) ** 2


# --- terminations / metrics ---------------------------------------------------


def off_path(env, limit: float) -> torch.Tensor:
    return _update(env).dist > limit


def below_skin(env, depth: float) -> torch.Tensor:
    return _update(env).height < -depth


def laps_metric(env) -> torch.Tensor:
    """Zero-weight reward used only to log laps completed (summed per episode)."""
    return _update(env).delta / _st(env).n
