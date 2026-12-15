"""Play-mode visuals for the two-stroke task: a stand-in scalpel, the stroke path and the moving reference.

Drawing only (VisualizationMarkers: no physics, no collision, no effect on the task). It reads the
same state as the MDP (env._stage_a2) and the same tip offset and blade mounting angle, so the
drawn blade edge passes exactly through the task's tool tip. Nothing here changes rewards,
observations or the scalpel geometry used by the task.

  grey bar      scalpel handle: flat bar 8 x 2.5 mm, along the handle axis from 43 mm below the gripper
                origin (as in the scene) to the base of the blade
  silver point  blade: flat point 10 mm long, 6 mm wide at the base, 0.5 mm thick; its point IS the
                task's tool tip; the red line marks the cutting edge (the side facing the edge direction)
  red dot       tool tip (the point the task tracks)
  green dots    current stroke on the skin; grey dots the other stroke
  yellow dot    moving reference (the target: 2 mm above the skin in stage A, on the skin in stage B;
                advancing at 3 mm/s)

Play-mode pacing: each step is held to at least step_dt x STAGE_A2_SLOWMO seconds of wall time
(default 1 = real time; 3 = three times slower). Once per simulated second the terminal shows,
for env 0: stroke fraction, lag behind the reference, bevel, edge yaw and how far the tip moved.
Every STAGE_A2_EVAL_EVERY simulated seconds (default 10) an [EVAL] line sums up all envs since the
start: episodes finished, share that completed the stroke, why the others ended, and the mean and
worst |bevel| over all steps. STAGE_A2_SLOWMO=0 runs as fast as possible (for evaluation).
"""

import math
import os
import time

import torch

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.math import quat_apply, quat_from_matrix

from . import mdp_two_stroke as mdp

# the scalpel's dimensions come from the shared model (also used by MPCC, the eval runner and the depth terms)
from .scalpel_tissue import (BLADE_HALF_WIDTH, BLADE_LEN, BLADE_THICK, HANDLE_LEN, HANDLE_THICK,  # noqa: E402
                             HANDLE_WIDTH, TIP_TO_HANDLE_TOP)
EDGE_LEN = math.hypot(BLADE_LEN, BLADE_HALF_WIDTH)
PATH_STRIDE = 4  # draw every 4th path point (~0.7 mm apart)


def _material(rgb, metallic=0.0):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, metallic=metallic)


def _markers() -> VisualizationMarkers:
    cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/so101_scalpel",
        markers={
            "handle": sim_utils.CuboidCfg(size=(HANDLE_LEN, HANDLE_WIDTH, HANDLE_THICK),
                                          visual_material=_material((0.45, 0.45, 0.5))),
            # a cone flattened to BLADE_THICK (per-instance scale) = a flat pointed blade, apex at +z
            "blade": sim_utils.ConeCfg(radius=BLADE_HALF_WIDTH, height=BLADE_LEN, axis="Z",
                                       visual_material=_material((0.85, 0.85, 0.9), metallic=0.8)),
            "edge": sim_utils.CuboidCfg(size=(EDGE_LEN, 0.0006, 0.0008), visual_material=_material((0.9, 0.1, 0.1))),
            "tip": sim_utils.SphereCfg(radius=0.0008, visual_material=_material((1.0, 0.0, 0.0))),
            "path_on": sim_utils.SphereCfg(radius=0.0004, visual_material=_material((0.1, 0.8, 0.2))),
            "path_off": sim_utils.SphereCfg(radius=0.0003, visual_material=_material((0.5, 0.5, 0.5))),
            "ref": sim_utils.SphereCfg(radius=0.0012, visual_material=_material((1.0, 0.85, 0.0))),
        },
    )
    return VisualizationMarkers(cfg)


def _pace_and_report(env, st, tip):
    """Hold playback to (slowed) real time and print a short readout once per simulated second."""
    slowmo = float(os.environ.get("STAGE_A2_SLOWMO", "1"))
    now = time.perf_counter()
    last = getattr(st, "vis_wall", None)
    if last is not None:
        wait = env.step_dt * slowmo - (now - last)
        if wait > 0:
            time.sleep(wait)
    st.vis_wall = time.perf_counter()

    _evaluate(env, st)

    # why and when env 0's episodes end (reset_buf is still set during the interval events)
    st.vis_ep_len = getattr(st, "vis_ep_len", 0) + 1
    st.vis_resets = getattr(st, "vis_resets", 0)
    if bool(env.reset_buf[0]):
        tm = env.termination_manager
        reasons = [name for name in tm.active_terms if bool(tm.get_term(name)[0])]
        st.vis_last_end = f"{'+'.join(reasons) or '?'} after {st.vis_ep_len} steps"
        st.vis_resets += 1
        st.vis_ep_len = 0

    steps_per_s = max(1, round(1.0 / env.step_dt))
    st.vis_count = getattr(st, "vis_count", 0) + 1
    if st.vis_count % steps_per_s == 0:
        moved = 1000 * (tip[0] - st.vis_tip0).norm().item() if hasattr(st, "vis_tip0") else float("nan")
        st.vis_tip0 = tip[0].clone()
        print(f"[PLAY] env0 stroke {int(st.stroke[0]) + 1}: {100 * st.idx[0].item() / st.stroke_last[st.stroke[0]].item():5.1f}% done, "
              f"lag {0.18 * (st.ref[0] - st.idx[0]).item():+6.1f} mm, path dist {1000 * st.dist[0].item():5.2f} mm, "
              f"bevel {math.degrees(st.bevel[0].item()):+6.1f} deg, edge yaw {math.degrees(st.edge_yaw[0].item()):+6.1f} deg, "
              f"tip moved {moved:6.1f} mm in the last second", flush=True)
        if st.vis_resets:
            print(f"[PLAY]   env0 episodes ended in the last second: {st.vis_resets}; "
                  f"last one: {getattr(st, 'vis_last_end', '?')}", flush=True)
        st.vis_resets = 0
    elif not hasattr(st, "vis_tip0"):
        st.vis_tip0 = tip[0].clone()


def _evaluate(env, st):
    """Running success summary over all envs (play mode): counts every finished episode by reason."""
    if not hasattr(st, "eval_ends"):
        st.eval_ends, st.eval_episodes, st.eval_steps = {}, 0, 0
        st.eval_bevel_sum, st.eval_bevel_max = 0.0, 0.0
        st.eval_dist_max = 0.0
        st.eval_depth_max, st.eval_in_cap, st.eval_err_sq, st.eval_in_band = -1e9, 0, 0.0, 0
    bevel = torch.rad2deg(st.bevel.abs())
    st.eval_steps += bevel.numel()
    st.eval_bevel_sum += bevel.sum().item()
    st.eval_bevel_max = max(st.eval_bevel_max, bevel.max().item())
    st.eval_dist_max = max(st.eval_dist_max, 1000 * st.dist.max().item())
    depth = -1000 * st.height
    near = st.dist <= 0.003  # depth is only meaningful near the path (see mdp.bevel_penalty)
    if near.any():
        st.eval_depth_max = max(st.eval_depth_max, depth[near].max().item())
    st.eval_in_cap += int((depth <= 1000 * st.band_high).sum())
    st.eval_in_band += int(((depth >= 1000 * st.band_low) & (depth <= 1000 * st.band_high)).sum())
    st.eval_err_sq += float(((1000 * st.dist) ** 2).sum())
    if hasattr(st, "tissue_force"):  # tissue tasks: force on the tip at the last physics substep
        f = st.tissue_force.norm(dim=-1)
        st.eval_force_sum = getattr(st, "eval_force_sum", 0.0) + f.sum().item()
        st.eval_force_max = max(getattr(st, "eval_force_max", 0.0), f.max().item())
    ended = env.reset_buf.bool()
    if ended.any():
        tm = env.termination_manager
        st.eval_episodes += int(ended.sum())
        for name in tm.active_terms:
            hits = int((tm.get_term(name).bool() & ended).sum())
            if hits:
                st.eval_ends[name] = st.eval_ends.get(name, 0) + hits
    every = max(1, round(float(os.environ.get("STAGE_A2_EVAL_EVERY", "10")) / env.step_dt))
    st.eval_count = getattr(st, "eval_count", 0) + 1
    if st.eval_count % every == 0 and st.eval_episodes:
        done = st.eval_ends.get("stroke_done", 0)
        others = ", ".join(f"{k} {v}" for k, v in sorted(st.eval_ends.items()) if k != "stroke_done")
        print(f"[EVAL] {st.eval_episodes} episodes: {100 * done / st.eval_episodes:.0f}% completed the stroke"
              f"{'; others ended by ' + others if others else ''}; |bevel| mean "
              f"{st.eval_bevel_sum / max(1, st.eval_steps):.1f} deg, worst {st.eval_bevel_max:.1f} deg; "
              f"worst path dist {st.eval_dist_max:.1f} mm, RMS {math.sqrt(st.eval_err_sq / max(1, st.eval_steps)):.2f} mm; "
              f"depth: max {st.eval_depth_max:+.3f} mm, within the {1000 * st.band_high:.4f} mm cap "
              f"{100 * st.eval_in_cap / max(1, st.eval_steps):.1f}% of steps, in the {1000 * st.band_low:.4f}-"
              f"{1000 * st.band_high:.4f} mm band {100 * st.eval_in_band / max(1, st.eval_steps):.1f}% "
              f"(target {1000 * st.lift:+.4f} mm above skin)"
              + (f"; safety filter changed {100 * st.safety_hits / max(1, st.safety_steps):.1f}% of actions "
                 f"({st.safety_ms / max(1, st.safety_steps / env.num_envs):.2f} ms/step)" if hasattr(st, "safety_hits") else "")
              + (f"; tissue force mean {st.eval_force_sum / max(1, st.eval_steps):.3f} N, max {st.eval_force_max:.3f} N"
                 if hasattr(st, "eval_force_sum") else ""),
              flush=True)


def draw(env, env_ids):
    """Event term (mode="interval", every step, play mode only): redraw all markers."""
    st = mdp._update(env)
    if not hasattr(st, "vis"):
        st.vis = _markers()
        st.vis_path_idx = torch.arange(0, st.target.shape[1], PATH_STRIDE, device=env.device)
    robot = env.scene["robot"].data
    origin = env.scene.env_origins  # (E, 3)
    g_pos = robot.body_pos_w.torch[:, st.body]
    q = robot.body_quat_w.torch[:, st.body]
    n_env = q.shape[0]

    tip = g_pos + quat_apply(q, st.offset)
    h = quat_apply(q, st.handle_axis)  # handle direction, toward the tip
    e = quat_apply(q, mdp.edge_axis(st))  # cutting-edge direction
    w = torch.cross(h, e, dim=-1)
    handle_q = quat_from_matrix(torch.stack([h, e, w], dim=-1))  # local x = h (length), y = e (width), z = thickness
    handle_c = tip - (BLADE_LEN + 0.5 * HANDLE_LEN) * h
    blade_q = quat_from_matrix(torch.stack([e, w, h], dim=-1))  # cone axis (local z) = h: apex on the tip
    blade_c = tip - 0.5 * BLADE_LEN * h
    d = -BLADE_LEN * h + BLADE_HALF_WIDTH * e  # cutting edge: from the tip back to the blade's +e corner
    d = d / d.norm(dim=-1, keepdim=True)
    y = e - (e * d).sum(-1, keepdim=True) * d
    y = y / y.norm(dim=-1, keepdim=True)
    edge_q = quat_from_matrix(torch.stack([d, y, torch.cross(d, y, dim=-1)], dim=-1))
    edge_c = tip + 0.5 * EDGE_LEN * d

    # path dots: current stroke green, other stroke grey (on the skin surface)
    k = st.vis_path_idx
    on = st.surface[st.stroke][:, k] + origin[:, None]  # (E, K, 3)
    off = st.surface[st.stroke + 1 - 2 * (st.stroke % 2)][:, k] + origin[:, None]  # the other stroke of its file
    ref = st.target[st.stroke, st.ref] + origin
    n_path = k.numel()

    trans = torch.cat([handle_c, blade_c, edge_c, tip, on.reshape(-1, 3), off.reshape(-1, 3), ref])
    quat_path = q[:, None].expand(n_env, n_path, 4).reshape(-1, 4)  # orientation irrelevant for spheres
    orient = torch.cat([handle_q, blade_q, edge_q, q, quat_path, quat_path, q])
    idx = torch.cat([
        torch.full((n_env,), 0), torch.full((n_env,), 1), torch.full((n_env,), 2), torch.full((n_env,), 3),
        torch.full((n_env * n_path,), 4), torch.full((n_env * n_path,), 5), torch.full((n_env,), 6),
    ]).to(env.device)
    scales = torch.ones_like(trans)
    scales[n_env:2 * n_env, 1] = BLADE_THICK / (2 * BLADE_HALF_WIDTH)  # flatten the cone into a blade
    st.vis.visualize(translations=trans, orientations=orient, scales=scales, marker_indices=idx)
    _pace_and_report(env, st, tip - origin)
