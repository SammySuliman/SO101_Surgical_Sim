"""The two controllers for the shared Isaac Sim runner (eval/sim_runner.py).

Both expose the same interface: ``reset(...)`` at the start of an episode and ``command(ctx)`` before every
physics step, returning the five arm joint position targets, the velocity targets and what was computed.

MPCCController (M4-M12): StrokeMPCC (util/so101_mpcc_stroke.py) driven the way util/run_mpcc_in_isaac.py's
MPCCSession drives SO101MPCC: a solve every ``period`` seconds from the measured joints, joint targets
interpolated along the posture prior between the last two solves at every physics step, velocity targets,
and the integral sag correction (gain 2.4/s, i.e. 0.04 per step at the runner's 60 Hz, clipped to
+-0.025 rad). Its 9 s settle/integration warm-up is replaced by the shared start state: the correction
starts at the static gravity offset tau_g / k that warm-up converges to (the runner starts every episode
at rest under gravity, for both controllers).

PPOController (P10): the exported policy (TorchScript) with the observation rebuilt as in Isaac Lab
(joint_pos_rel, joint_vel_rel, path_obs, last_action = 53 values) and the target-increment action of
actions_two_stroke.py (scale 0.0058 rad, ramped over the two 100 Hz substeps of each 50 Hz step); optional
depth safety filter, a NumPy copy of safety_two_stroke.py.
"""

from __future__ import annotations

import math
import os
import time

import numpy as np

from common import CONTROL_DT, DEFAULT_JOINT_POS, JOINTS, OFF_PATH_M


class Command:
    __slots__ = ("q", "qd", "compute_ms", "flags", "abort", "filter_active", "ctrl_progress")

    def __init__(self, q, qd=None, compute_ms=None, flags="", abort=None, filter_active=False, ctrl_progress=None):
        self.q, self.qd, self.compute_ms, self.flags, self.abort, self.filter_active = q, qd, compute_ms, flags, abort, filter_active
        self.ctrl_progress = ctrl_progress


class HoldController:
    """Sanity check (E11): keep the reset targets (start joints + gravity offset); the tip should not move."""
    name = "hold"

    def reset(self, target):
        self.target = target.copy()

    def command(self, ctx):
        return Command(self.target.copy(), np.zeros(5))


# --- MPCC -------------------------------------------------------------------------------------------------------


class MPCCController:
    name = "mpcc"

    def __init__(self, optimizer, physics_dt, period=0.1, hand_motion="abort", correction_rate=2.4,
                 correction_clip=0.025, feedback="measured", damping_gain=None, gravity="integral"):
        self.opt = optimizer
        self.dt = physics_dt
        self.steps_per_solve = int(round(period / physics_dt))
        if abs(self.steps_per_solve * physics_dt - period) > 1e-9:
            raise ValueError(f"control period {period} s is not a whole number of {physics_dt} s physics steps")
        self.period = period
        self.hand_motion = hand_motion  # "abort": stop when the hand moves (the runner's behaviour); "track"
        self.gain = correction_rate * physics_dt
        self.clip = correction_clip
        # "measured": each solve starts from the measured joints (SO101MPCC / MPCCSession);
        # "nominal": from the joints the last plan commanded for now (the drives + correction track the plan)
        self.feedback = feedback
        # inner-loop joint damping through the position target: q_cmd += Kd * (qd_plan - qd_measured), per joint
        # [s]; None = off (the original runner). The scene's drives are nearly undamped (k/c ~ 2500 /s).
        self.kd = None if damping_gain is None else np.asarray(damping_gain, dtype=float)
        # "integral": MPCCSession's correction (here started at the static gravity offset tau_g/k);
        # "ff": tau_g(q)/k at the measured joints every physics step + the integral on what remains
        self.gravity = gravity

    def reset(self, q, gravity_offset, hand_to_world):
        self.opt.plan = None
        self.seed = self.opt.stroke.seed
        self.correction = np.zeros(5) if self.gravity == "ff" else np.clip(gravity_offset, -self.clip, self.clip)
        self.nominal = q.copy()
        self.q0 = self.q1 = q.copy()
        self.s = self.s1 = 0.0
        self.tick = self.steps_per_solve  # solve before the first physics step
        self.start_pose = hand_to_world.copy()
        self.previous_plan_velocity = np.zeros(5)
        self.fallbacks = 0
        self.velocity = np.zeros(5)

    def command(self, ctx):
        flags, compute_ms = [], None
        if self.hand_motion == "abort" and not np.allclose(ctx.hand_to_world, self.start_pose, atol=1e-8, rtol=0):
            return Command(self.nominal + self.correction, np.zeros(5), abort="hand_moved")
        measured = ctx.q
        if self.tick == self.steps_per_solve:
            self.s = self.s1
            self.q0 = self.nominal.copy()
            if self.s1 < 1 - 1e-8:
                hand_from_world = np.linalg.inv(ctx.hand_to_world)
                start = measured if self.feedback == "measured" else self.nominal
                # The acceleration model must use velocity from the same state
                # as its position anchor when replanning from measured feedback.
                if getattr(self.opt, "strict_feasibility", False) and self.feedback == "measured":
                    self.opt.previous_velocity = ctx.qd.copy()
                else:
                    self.opt.previous_velocity = self.previous_plan_velocity.copy()
                t0 = time.perf_counter()
                try:
                    self.q1, self.s1, info = self.opt.solve(start, self.s, hand_from_world, self.period)
                    if info["status"] == 9:
                        flags.append("maxiter")
                except RuntimeError as exc:
                    if getattr(self.opt, 'strict_feasibility', False):
                        return Command(self.nominal.copy(), np.zeros(5), abort=f'hardware_optimizer_rejected: {exc}')
                    try:  # blade rows linearized at a poor warm start can make the QP infeasible: retry without
                        self.q1, self.s1, info = self.opt.solve(start, self.s, hand_from_world, self.period,
                                                                use_blade=False)
                        flags.append("blade_relaxed")
                    except RuntimeError:  # hold progress, keep the posture prior's joints for this progress
                        self.q1, self.s1 = self.q0.copy(), self.s
                        self.opt.plan = None
                        self.fallbacks += 1
                        flags.append("fallback")
                compute_ms = 1000 * (time.perf_counter() - t0)
            else:  # stroke finished: hold the last target
                self.q1, self.s1 = self.q0.copy(), self.s
            self.previous_plan_velocity = (self.q1 - self.q0) / self.period
            self.tick = 0
        self.correction = np.clip(self.correction + self.gain * (self.nominal - measured), -self.clip, self.clip)
        self.tick += 1
        f = self.tick / self.steps_per_solve
        progress = self.s + f * (self.s1 - self.s)
        base = self.seed(progress)
        offset0 = self.q0 - self.seed(self.s)
        offset1 = self.q1 - self.seed(self.s1)
        self.nominal = base + (1 - f) * offset0 + f * offset1
        velocity = (self.seed(progress, 1) * (self.s1 - self.s) + offset1 - offset0) / (self.steps_per_solve * self.dt)
        q_cmd = self.nominal + self.correction
        if self.gravity == "ff":
            q_cmd = q_cmd + ctx.gravity_offset
        if getattr(ctx, "tissue_offset", None) is not None:  # tissue feed-forward -J^T F / k (sim_runner.py)
            q_cmd = q_cmd + ctx.tissue_offset
        if self.kd is not None:
            q_cmd = q_cmd + self.kd * (velocity - ctx.qd)
        return Command(q_cmd, velocity, compute_ms, "+".join(flags), ctrl_progress=progress)


# --- PPO --------------------------------------------------------------------------------------------------------

SAFETY_MARGIN = 0.5  # safety_two_stroke.MARGIN
SAFETY_ENGAGE_DIST = 0.003  # safety_two_stroke.ENGAGE_DIST
SAFETY_FD_EPS = 1e-5  # safety_two_stroke.FD_EPS


class PPOController:
    name = "ppo"

    def __init__(self, policy_path, tracker, physics_dt, scale=0.0058, safety=False, urdf_model=None,
                 joint_limits=None, threads=1):
        import torch

        torch.set_num_threads(threads)
        self.torch = torch
        self.policy = torch.jit.load(str(policy_path), map_location="cpu").eval()
        self.tracker = tracker
        self.decimation = int(round(CONTROL_DT / physics_dt))
        self.scale = scale
        self.safety = safety
        self.urdf = urdf_model
        self.lo, self.hi = joint_limits[:, 0], joint_limits[:, 1]
        self.default = np.array([DEFAULT_JOINT_POS[j] for j in (*JOINTS, "gripper")])

    def reset(self, target):
        """target: the arm joint targets the reset wrote (start joints + gravity offset)."""
        self.target = target.copy()
        self.start = target.copy()
        self.last_action = np.zeros(5, dtype=np.float32)
        self.substep = 0
        self.filter_active = False
        self.dump = int(os.environ.get("EVAL_DUMP", "0"))

    def observation(self, ctx):
        tr = self.tracker
        joint_pos_rel = ctx.q_all - self.default
        joint_vel_rel = ctx.qd_all
        path = tr.path_obs(ctx.tip_w, ctx.hand_to_world)
        return np.concatenate([joint_pos_rel, joint_vel_rel, path, self.last_action]).astype(np.float32)

    def _filter(self, ctx, delta):
        """safety_two_stroke.DepthSafeRelativeJointPositionAction.process_actions for one env (steps = 1)."""
        tr = self.tracker
        if tr.dist > SAFETY_ENGAGE_DIST:
            return delta, False
        q = ctx.q
        normal = ctx.hand_to_world[:3, :3] @ tr.path.normal[tr.idx]
        qs = np.vstack([q, q + SAFETY_FD_EPS * np.eye(5)])
        tips = self.urdf.tip_position(qs)
        jac = (tips[1:] - tips[:1]) / SAFETY_FD_EPS  # (5 joints, 3)
        grad = -(jac @ normal)
        depth_now = -tr.height
        hi = tr.spec.band_high
        limit = hi - SAFETY_MARGIN * (hi - max(0.0, -tr.spec.lift))
        excess = depth_now + grad @ delta - limit
        if excess > 0 and grad @ grad > 1e-12:
            return delta - excess / (grad @ grad) * grad, True
        return delta, False

    def command(self, ctx):
        compute_ms = None
        if self.substep % self.decimation == 0:
            t0 = time.perf_counter()
            obs = self.observation(ctx)
            with self.torch.inference_mode():
                action = self.policy(self.torch.from_numpy(obs)[None]).numpy()[0].astype(np.float32)
            if self.dump > 0:  # debug (EVAL_DUMP=N): the first N observations and actions of each episode
                self.dump -= 1
                print("[dump] obs " + " ".join(f"{v:.5f}" for v in obs.tolist()) + " | act "
                      + " ".join(f"{v:.5f}" for v in action.tolist()), flush=True)
            delta = self.scale * action.astype(float)
            self.filter_active = False
            if self.safety:
                delta, self.filter_active = self._filter(ctx, delta)
            self.start = ctx.q_target.copy()  # the previous target (what the asset holds)
            self.target = np.clip(self.start + delta, self.lo, self.hi)
            self.last_action = action
            compute_ms = 1000 * (time.perf_counter() - t0)
        self.substep += 1
        frac = min((self.substep - 1) % self.decimation + 1, self.decimation) / self.decimation
        q = self.start + frac * (self.target - self.start)
        return Command(q, np.zeros(5), compute_ms, "", None, self.filter_active)
