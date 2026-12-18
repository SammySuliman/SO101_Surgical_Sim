"""Stage E: a depth safety filter on the policy's joint actions (STAGE_A2_SAFETY=1: at test time, or also
in training for the filter-trained variant).

Each step, before the action is applied, the filter predicts how deep the tool tip will go:

    depth_next = depth_now + g . dq,    g = d(depth)/d(joints) = -n^T J_tip

- depth_now comes from the simulation (the task's own tip and skin normal);
- J_tip is the tip's position Jacobian from the planner's URDF kinematics (util/blade_frame.py,
  finite differences);
- dq is the joint change the action asks for.

If depth_next would exceed MARGIN x cap, the filter removes only the part of dq that pushes deeper:
the smallest change to dq (in joint space) that brings the predicted depth back to MARGIN x cap. This
is the closed-form solution of a one-constraint QP, so motion along the skin is left alone.
The filter only acts while the tip is within ENGAGE_DIST (3 mm) of the path, where the tangent-plane
skin model is valid.

It is only built when STAGE_A2_SAFETY=1 (in training too, if set there). A policy trained without it is the
same with and without the filter. Interventions are counted in
env._stage_a2.safety_hits and reported in the [EVAL] line.
"""

import copy
import importlib
import sys
import time

import numpy as np
import torch

from . import mdp_two_stroke as mdp

MARGIN = 0.5  # keep the predicted depth under half the cap
# act only while the tip is within this distance of the path: the skin is modelled as the tangent plane
# at the nearest path point, which is only valid near the path. Far from it (on an unseen shape the
# policy drifted up to 60 mm away) that plane is the wrong skin, and filtering against it made the
# policy worse (completion 100% -> 52%, bevel up to 59 deg).
ENGAGE_DIST = 0.003
FD_EPS = 1e-5  # finite-difference step for the Jacobian [rad]


def _t(x):
    """Isaac Lab 3 data buffers expose a torch view as .torch; older versions are tensors already."""
    return x.torch if hasattr(x, "torch") else x


def _base_action_class(cfg):
    cls = getattr(cfg, "class_type", None)
    if isinstance(cls, str):  # "module:Class" (lazy class reference)
        module, name = cls.split(":")
        cls = getattr(importlib.import_module(module), name)
    if cls is None:
        from isaaclab.envs.mdp.actions.joint_actions import RelativeJointPositionAction as cls  # noqa: N813
    return cls


def _model():
    util = str(mdp.repo_root() / "util")
    if util not in sys.path:
        sys.path.insert(0, util)
    from blade_frame import URDFModel  # planner kinematics (same tip as the task)

    return URDFModel()


def depth_gradient(model, q: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """d(depth)/d(q) for each env: q (E,5) joints, normal (E,3) skin normals -> (E,5)."""
    n_env = q.shape[0]
    qs = np.concatenate([q[:, None, :], q[:, None, :] + FD_EPS * np.eye(5)[None]], axis=1)  # (E,6,5)
    tips = model.tip_position(qs.reshape(-1, 5)).reshape(n_env, 6, 3)
    jac = (tips[:, 1:] - tips[:, :1]) / FD_EPS  # (E,5 joints,3)
    return -np.einsum("ejk,ek->ej", jac, normal)  # depth = -height


def filter_dq(dq: np.ndarray, depth_now: np.ndarray, grad: np.ndarray, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Smallest change to dq (E,5) so that depth_now + grad . dq <= limit. Returns (dq, intervened)."""
    excess = depth_now + (grad * dq).sum(1) - limit
    hit = (excess > 0) & ((grad * grad).sum(1) > 1e-12)
    out = dq.copy()
    out[hit] -= (excess[hit] / (grad[hit] * grad[hit]).sum(1))[:, None] * grad[hit]
    return out, hit


def safe_action_cfg(cfg, cap: float):
    """A copy of the relative joint-position action cfg whose action term filters the depth."""
    base = _base_action_class(cfg)

    class DepthSafeRelativeJointPositionAction(base):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self._model = _model()
            print(f"[SAFETY] depth filter on: predicted depth kept halfway between the target "
                  f"depth and the cap (cap {1000 * cap:.4f} mm with the target on the skin: {1000 * MARGIN * cap:.4f} mm)", flush=True)

        def process_actions(self, actions):
            super().process_actions(actions)
            st = getattr(self._env, "_stage_a2", None)
            if st is None or st.step < 0:  # nothing measured yet (first step after a reset)
                return
            t0 = time.perf_counter()
            # joint change per physics substep (relative action): the processed-actions buffer, edited in place
            delta = self._processed_actions if hasattr(self, "_processed_actions") else self.processed_actions
            # Isaac Lab's relative action re-applies the change every substep; the target-increment action
            # (actions_two_stroke.py, realistic robot) applies it once per control step
            steps = 1 if getattr(self, "increment_once_per_step", False) else getattr(self._env.cfg, "decimation", 1)
            q = _t(self._asset.data.joint_pos)[:, self._joint_ids].detach().cpu().numpy().astype(float)
            normal = st.normal[st.stroke, st.idx].detach().cpu().numpy().astype(float)
            depth_now = (-st.height).detach().cpu().numpy().astype(float)
            grad = depth_gradient(self._model, q, normal)
            dq = steps * delta.detach().cpu().numpy().astype(float)
            # limit: halfway between the target depth and the cap (band top); with the target on the skin
            # this is MARGIN x cap, as before
            hi = getattr(st, "band_high", cap)
            limit = hi - MARGIN * (hi - max(0.0, -st.lift))
            safe, hit = filter_dq(dq, depth_now, grad, limit)
            near = (st.dist <= ENGAGE_DIST).detach().cpu().numpy()
            safe[~near], hit = dq[~near], hit & near
            if hit.any():
                delta[:] = torch.as_tensor(safe / steps, dtype=delta.dtype, device=delta.device)
            st.safety_hits = getattr(st, "safety_hits", 0) + int(hit.sum())
            st.safety_steps = getattr(st, "safety_steps", 0) + len(hit)
            st.safety_ms = getattr(st, "safety_ms", 0.0) + 1000 * (time.perf_counter() - t0)

    new = copy.deepcopy(cfg)
    new.class_type = DepthSafeRelativeJointPositionAction
    return new
