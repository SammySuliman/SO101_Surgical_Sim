"""Stage C: tissue resistance on the scalpel tip in the Isaac Lab tasks (the *-Tissue-* tasks).

At every physics substep, after the arm action writes its joint targets, this applies the shared tissue force
(scalpel_tissue.py, the same function and parameters the evaluation runner applies) at the tool tip of the
gripper link, through Isaac Lab 3's instantaneous wrench composer (cleared after each physics step, so it is
re-added every substep).

Inputs, as in the evaluation runner: the nearest path point from the last control step (st.idx, st.dist), the
tip's current height above the skin's tangent plane there, the outward skin normal there and the tip velocity
(finite difference of the tip over one physics step). Each episode draws a tissue
factor in ``randomize`` (randomize_tissue, a reset event) that scales all four coefficients.

The policy does not observe the force: it feels it through the joints, as the real arm would.
"""

from __future__ import annotations

import copy

import torch

from . import mdp_two_stroke as mdp
from . import scalpel_tissue as tissue
from .safety_two_stroke import _base_action_class, _t


def _state_tissue(st, env):
    if not hasattr(st, "tissue_scale"):
        st.tissue_params = tissue.load_params()
        st.tissue_scale = torch.ones(env.num_envs, device=env.device)
        st.tissue_gain = 1.0  # tissue_ramp curriculum: fades the tissue in when fine-tuning a policy without it
        st.tissue_force = torch.zeros(env.num_envs, 3, device=env.device)
        st.prev_tip = torch.zeros(env.num_envs, 3, device=env.device)
        st.prev_ok = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        st.vel_f = torch.zeros(env.num_envs, 3, device=env.device)  # filtered tip velocity (filter_velocity)
        st.ep_force_sum = torch.zeros(env.num_envs, device=env.device)  # sum of |F| over physics substeps [N]
        st.ep_force_n = torch.zeros(env.num_envs, device=env.device)
        st.ep_force_max = torch.zeros(env.num_envs, device=env.device)
        print(f"[TISSUE] tissue force on: {st.tissue_params}", flush=True)
    return st


def randomize_tissue(env, env_ids: torch.Tensor, fixed: float | None = None):
    """Reset event: draw each env's tissue factor in the params' ``randomize`` range (``fixed``: use it)."""
    st = _state_tissue(mdp._st(env), env)
    if env_ids is None or isinstance(env_ids, slice):  # Isaac Lab passes slice(None) for "all envs" at startup
        env_ids = torch.arange(env.num_envs, device=env.device)
    lo, hi = st.tissue_params.randomize
    n = len(env_ids)
    if fixed is not None:
        st.tissue_scale[env_ids] = float(fixed)
    else:
        st.tissue_scale[env_ids] = lo + (hi - lo) * torch.rand(n, device=env.device)
    st.prev_ok[env_ids] = False  # the tip jumped to the start pose: no velocity until the next substep
    st.vel_f[env_ids] = 0.0
    st.ep_force_sum[env_ids] = 0.0
    st.ep_force_n[env_ids] = 0.0
    st.ep_force_max[env_ids] = 0.0


def tip_force(env):
    """The tissue force on each env's tool tip now (E, 3) and the tip (E, 3), world frame.

    The tip velocity is the finite difference of the tip position over one physics step (zero on the first
    substep of an episode), low-pass filtered (scalpel_tissue.filter_velocity), exactly as the evaluation
    runner computes it."""
    st = _state_tissue(mdp._st(env), env)
    data = env.scene["robot"].data
    b = st.body
    tip = _t(data.body_link_pos_w)[:, b] + mdp.quat_apply(_t(data.body_link_quat_w)[:, b], st.offset)
    raw = torch.where(st.prev_ok[:, None], (tip - st.prev_tip) / env.physics_dt, torch.zeros_like(tip))
    vel = st.vel_f = tissue.filter_velocity(st.vel_f, raw, env.physics_dt, st.tissue_params)
    st.prev_tip, st.prev_ok = tip.clone(), torch.ones_like(st.prev_ok)
    normal = st.normal[st.stroke, st.idx]
    height = ((tip - env.scene.env_origins - st.surface[st.stroke, st.idx]) * normal).sum(-1)
    force = tissue.tissue_force_torch(height, st.dist, normal, vel, st.tissue_params, st.tissue_scale * st.tissue_gain,
                                      heading=st.heading[st.stroke, st.idx])
    st.tissue_force = force
    return force, tip


def tissue_action_cfg(cfg):
    """A copy of the arm action cfg whose action term also applies the tissue force every physics substep."""
    base = _base_action_class(cfg)

    class TissueForceAction(base):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            _state_tissue(mdp._st(env), env)

        def apply_actions(self):
            super().apply_actions()
            force, tip = tip_force(self._env)
            st = self._env._stage_a2
            self._asset.instantaneous_wrench_composer.add_forces_and_torques_index(
                forces=force[:, None], positions=tip[:, None], body_ids=[st.body], is_global=True)
            mag = force.norm(dim=-1)  # per-episode force stats (logged by mdp.episode_stats)
            st.ep_force_sum += mag
            st.ep_force_n += 1
            st.ep_force_max = torch.maximum(st.ep_force_max, mag)

    new = copy.deepcopy(cfg)
    new.class_type = TissueForceAction
    return new



def tissue_ramp(env, env_ids, end_step: int = 30_000) -> dict:
    """Curriculum term: tissue strength from 0 to 1 over the first ``end_step`` env steps (24 per PPO
    iteration), then 1. Logged as Curriculum/tissue_ramp/tissue_gain."""
    st = _state_tissue(mdp._st(env), env)
    st.tissue_gain = 1.0 if end_step <= 0 else min(1.0, env.common_step_counter / end_step)
    return {"tissue_gain": st.tissue_gain}
