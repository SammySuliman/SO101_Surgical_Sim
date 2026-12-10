"""Joint-target increment action for the realistic SO-101 (P1/P7).

PPO v3 used Isaac Lab's ``RelativeJointPositionAction``: at every physics substep the position target is
set to the MEASURED joint position plus ``scale * action``. On the idealized robot (stiff PD 400/80,
heavily overdamped) that is a joint-velocity command, ``q_dot ~ (kp/kd) * scale * action``. On the Isaac
Sim scene's SO-101 the drives are almost undamped (kp/kd = 2500 1/s, damping ratio ~0.02), so the same
rule becomes a constant torque ``kp * scale * action`` (10 N m at the limit) whatever the joint does: the
policy would have to stabilise a double integrator at 50 Hz, and a random 0.06 rad action swings the tip
tens of millimetres within 40 ms.

``TargetIncrementJointPositionAction`` keeps the meaning the action had on the idealized robot, a joint
change per control step, by accumulating it on the previous TARGET instead of the measured position::

    target_k = clamp(target_{k-1} + scale * action_k, joint limits)

and ramping the target linearly over the ``decimation`` physics substeps (as the MPCC runner interpolates
its targets), so the underdamped joints see no step input. After a reset the episode starts from the
target the reset event wrote (the planner's start joints). The observation, the action size and the scale
are unchanged (53-D obs, 5-D action), so the policy port only has to keep its own target the same way.

Scale. The v3 scale 0.06 was never the joint change per step: on the idealized robot the measured-relative
action moves a joint (kp/kd) * dt_control * 0.06 = 0.1 * 0.06 per control step per unit action, and
rl/analysis/action_probe.py measured 0.0058 rad/step (0.29 rad/s) on every arm joint
(results/p7_action/probe_summary.txt). The target-increment action therefore uses 0.0058 rad per unit
action by default (TARGET_SCALE), which reproduces that gain on the realistic robot (measured 0.0057-0.0060
rad/step, zero-action drift 0.03 mm) and keeps the v3 policy hyperparameters (init_std 0.3, ...) meaning
the same thing. With 0.06 a random initial policy moves the tip ~15 mm per step and every episode ends
after one step (3 mm off-path limit).

Selected with ``STAGE_A2_ACTION=target`` (the default for the realistic robot); ``STAGE_A2_ACTION=measured``
restores Isaac Lab's relative action (on the realistic robot its zero action lets the arm fall: the target
equals the measured position, so the drive springs exert no torque; the tip dropped 135 mm in 0.6 s).
"""

from __future__ import annotations

import os

import torch

from isaaclab.envs.mdp.actions.actions_cfg import RelativeJointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointAction
from isaaclab.utils import configclass


def _t(x):
    return x.torch if hasattr(x, "torch") else x


class TargetIncrementJointPositionAction(JointAction):
    """Position target = previous target + scale * action, ramped over the physics substeps."""

    cfg: TargetIncrementJointPositionActionCfg
    # the increment is applied once per control step, not once per physics substep (safety filter reads this)
    increment_once_per_step = True

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._offset = 0.0
        self._decimation = max(1, int(getattr(env.cfg, "decimation", 1)))
        n, d = self.num_envs, self.action_dim
        self._start = torch.zeros(n, d, device=self.device)  # target at the start of this control step
        self._target = torch.zeros(n, d, device=self.device)  # target at its end
        self._substep = 0
        limits = _t(self._asset.data.joint_pos_limits)[:, self._joint_ids]
        self._lo, self._hi = limits[..., 0].clone(), limits[..., 1].clone()

    def process_actions(self, actions: torch.Tensor):
        # store raw actions and scale them (no offset); the safety filter edits _processed_actions in place
        super().process_actions(actions)
        # the previous target: what the asset holds now (a reset event writes the start joints there)
        self._start[:] = _t(self._asset.data.joint_pos_target)[:, self._joint_ids]
        self._substep = 0

    def apply_actions(self):
        if self._substep == 0:
            self._target = torch.clamp(self._start + self._processed_actions, self._lo, self._hi)
        self._substep += 1
        frac = min(self._substep / self._decimation, 1.0)
        target = self._start + frac * (self._target - self._start)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)


@configclass
class TargetIncrementJointPositionActionCfg(RelativeJointPositionActionCfg):
    """Same fields as the relative action cfg (joint names, scale, preserve_order)."""

    class_type: type = TargetIncrementJointPositionAction


def action_mode(robot: str) -> str:
    """STAGE_A2_ACTION: 'target' (default on the realistic robot) or 'measured' (Isaac Lab relative action,
    the v3 default, kept on the idealized robot)."""
    default = "target" if robot == "realistic" else "measured"
    mode = os.environ.get("STAGE_A2_ACTION", default).strip().lower()
    if mode not in ("target", "measured"):
        raise ValueError(f"STAGE_A2_ACTION={mode!r}: expected 'target' or 'measured'")
    return mode


TARGET_SCALE = 0.0058  # rad per control step per unit action: the measured gain of v3 on the idealized robot


def action_scale(default: float) -> float:
    """STAGE_A2_ACTION_SCALE overrides the action scale (rad per unit action); unset keeps ``default``."""
    value = os.environ.get("STAGE_A2_ACTION_SCALE", "").strip()
    return float(value) if value else default


def arm_action_cfg(base_cfg, robot: str):
    """The arm action for this run: base_cfg (Isaac Lab relative action) or the target-increment action."""
    if action_mode(robot) == "measured":
        base_cfg.scale = action_scale(base_cfg.scale)
        return base_cfg
    return TargetIncrementJointPositionActionCfg(asset_name=base_cfg.asset_name, joint_names=base_cfg.joint_names,
                                                 scale=action_scale(TARGET_SCALE),
                                                 preserve_order=base_cfg.preserve_order)
