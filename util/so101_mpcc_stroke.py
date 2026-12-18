"""Per-stroke MPCC for the SO-101 (prompt M3-M8): the team's SO101MPCC (util/so101_mpcc.py) generalized to

* an open reference per stroke (M3): a cubic spline through one stroke of an rl/*.npz path file, in
  HandFrame, offset to the depth spec's target depth along the skin normal; progress u in [0, 1] by chord
  length, stopping at u = 1;
* a posture prior q_bar(u) from the planner's joints in the same file (M3), refined by IK onto the offset
  reference;
* per-stroke timing (M5): v <= rate_factor / T_stroke, T_stroke = stroke length / 3 mm/s;
* blade constraints (M6): |bevel| <= 10 deg, |edge yaw| <= 10 deg, |lean| <= 30 deg (the placement's
  limits), linearized at the warm start like the depth rows;
* a depth cap for Depth A or Depth B and a soft lower band (M7): phi >= -(cap - 5 um) on the tip and five
  scalpel points (as SO101MPCC), and a quadratic penalty when the tip is shallower than band_low;
* a joint-rate bound qdot_max (M8, nominal 1.5 rad/s, 0.5 rad/s as an ablation) and the cost weights as
  parameters (E8).

The cost, the decision variables (joint positions and progress offsets over the horizon) and the analytic
gradient are SO101MPCC's, with its constants turned into parameters: w_lag 0.5, w_posture 0.2,
w_input 0.4, w_progress 0.08 reproduce it.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

HANDLE_AXIS = np.array((0.0, 0.0, -1.0))
DEPTH_RESERVE_M = 5e-6  # SO101MPCC plans with a 0.005 mm reserve below the cap



def wrist_roll_slowdown(progress):
    """Smooth speed reduction around the saved stroke's wrist-roll conflict."""
    if progress < 0.35:
        fraction = np.clip((progress - 0.28) / (0.35 - 0.28), 0, 1)
    else:
        fraction = np.clip((0.72 - progress) / (0.72 - 0.61), 0, 1)
    base = 1 - 0.65 * fraction**2 * (3 - 2 * fraction)
    # The replay near 51.6% became feasible at half the previous path
    # rate. Begin that reduction early to leave time for wrist reversal.
    if progress < 0.49:
        braking = np.clip((progress - 0.45) / (0.49 - 0.45), 0, 1)
    else:
        braking = np.clip((0.60 - progress) / (0.60 - 0.55), 0, 1)
    return base * (1 - 0.5 * braking**2 * (3 - 2 * braking))


class OpenStroke:
    """One stroke in HandFrame: target path = surface - depth * normal, chord-length progress u in [0, 1]."""

    def __init__(self, surface, normal, heading, joints, depth_m):
        normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        points = surface - depth_m * normal
        seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
        keep = np.r_[True, seg > 1e-9]
        points, normal, heading, joints = points[keep], normal[keep], heading[keep], joints[keep]
        cumulative = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        self.length = float(cumulative[-1])
        self.knots = cumulative / cumulative[-1]
        self.points = points
        self.spline = CubicSpline(self.knots, points, axis=0)
        self.normal_spline = CubicSpline(self.knots, normal, axis=0)
        self.heading_spline = CubicSpline(self.knots, heading, axis=0)
        self.joints = joints
        self.seed = CubicSpline(self.knots, joints, axis=0)

    def position(self, u):
        return self.spline(np.clip(u, 0.0, 1.0))

    def derivative(self, u):
        return self.spline(np.clip(u, 0.0, 1.0), 1)

    def second_derivative(self, u):
        return self.spline(np.clip(u, 0.0, 1.0), 2)

    def tangent(self, u):
        d = self.derivative(u)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def normal(self, u):
        n = self.normal_spline(np.clip(u, 0.0, 1.0))
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def heading(self, u):
        h = self.heading_spline(np.clip(u, 0.0, 1.0))
        return h / np.linalg.norm(h, axis=-1, keepdims=True)

    def refine_seed(self, model, hand_to_world, iterations=4, damping=1e-6):
        """IK the planner joints onto the offset reference (damped least squares, minimal joint change)."""
        target = self.points @ hand_to_world[:3, :3].T + hand_to_world[:3, 3]
        q = self.joints.copy()
        lo, hi = model.joint_limits_rad.T
        for _ in range(iterations):
            for k in range(len(q)):
                err = target[k] - model.tip_position(q[k])
                if np.linalg.norm(err) < 1e-8:
                    continue
                jac = model.position_jacobian(q[k])
                q[k] = np.clip(q[k] + jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(3), err), lo, hi)
        error = np.array([np.linalg.norm(target[k] - model.tip_position(q[k])) for k in range(len(q))])
        self.seed = CubicSpline(self.knots, q, axis=0)
        return float(error.max())


class StrokeMPCC:
    """Moving-reference MPCC over one open stroke (see the module docstring)."""

    def __init__(self, model, stroke, field=None, tool_vertices=None, cap_m=9.44e-5, band_low_m=None,
                 horizon=4, stroke_seconds=15.3, qdot_max=1.5, rate_factor=1.0, w_lag=0.5, w_posture=0.2,
                 w_input=0.4, w_progress=0.08, w_band=1.0, blade=None, maxiter=35):
        self.model, self.stroke, self.field = model, stroke, field
        self.cap_m, self.band_low_m = cap_m, band_low_m
        self.horizon, self.stroke_seconds = horizon, stroke_seconds
        self.qdot_max, self.rate_factor = qdot_max, rate_factor
        self.slow_wrist_segment = False
        self.w_lag, self.w_posture, self.w_input, self.w_progress, self.w_band = w_lag, w_posture, w_input, w_progress, w_band
        self.blade = blade  # dict(mount=rad, bevel=rad, edge_yaw=rad, lean=rad) or None
        self.maxiter = maxiter
        self.plan = None
        self.tool_points = None
        if field is not None:
            self.tool_points = np.vstack(([0.0, 0.0, 0.0], tool_vertices))
        self.gripper_from_tip = model.tip_to_gripper[:3, :3].T

    # --- linearized constraints -------------------------------------------------------------------------------

    def _depth_rows(self, q, hand_from_world):
        """SO101MPCC._depth_rows: tip + 5 lowest scalpel points; also returns the tip's (phi, dphi/dq)."""
        tip, axes, origins = self.model._chain(q, None)
        body_world = self.tool_points @ tip[:3, :3].T + tip[:3, 3]
        rotation, translation = hand_from_world[:3, :3], hand_from_world[:3, 3]
        body = body_world @ rotation.T + translation
        closest, _, face, _ = self.field.nearest.closest_feature(body[0])
        normal = self.field.face_normals[face]
        ranked = np.argsort((body[1:] - closest) @ normal)[:5] + 1
        selected = np.r_[0, ranked]
        values, directions = zip(*(self.field.value_and_gradient(p) for p in body[selected]))
        point_jac = np.cross(axes[None], body_world[selected, None] - origins[None])
        grad = np.einsum("kjd,kd->kj", point_jac, np.asarray(directions) @ rotation)
        minimum = grad @ q - np.asarray(values) - self.cap_m + DEPTH_RESERVE_M
        return grad, minimum, float(values[0]), grad[0]

    def _blade_rows(self, q, u, hand_to_world):
        """Linear rows A q >= b for |bevel|, |lean| <= limits and |edge yaw| <= limit at progress u."""
        tip, axes, _ = self.model._chain(q, None)
        rg = tip[:3, :3] @ self.gripper_from_tip
        c = self.blade["mount"]
        h = rg @ HANDLE_AXIS
        e = rg @ np.array((np.cos(c), np.sin(c), 0.0))
        rot = hand_to_world[:3, :3]
        n = rot @ self.stroke.normal(u)
        t = rot @ self.stroke.heading(u)
        t = t - (t @ n) * n
        t /= np.linalg.norm(t)
        b = np.cross(n, t)
        dh = np.cross(axes, h)  # (5, 3): d h / d q_j = a_j x h
        de = np.cross(axes, e)
        rows, lower = [], []

        def two_sided(value, grad, limit):  # -limit <= value + grad (q - q0) <= limit
            rows.extend([grad, -grad])
            lower.extend([-limit - value + grad @ q, -limit + value - grad @ q])

        two_sided(h @ b, dh @ b, np.sin(self.blade["bevel"]))
        two_sided(h @ t, dh @ t, np.sin(self.blade["lean"]))
        tan_y = np.tan(self.blade["edge_yaw"])
        for sign in (1.0, -1.0):  # tan(y) (e.t) - sign (e.b) >= 0
            g = tan_y * (de @ t) - sign * (de @ b)
            v = tan_y * (e @ t) - sign * (e @ b)
            rows.append(g)
            lower.append(g @ q - v)
        return np.array(rows), np.array(lower)

    # --- solve ------------------------------------------------------------------------------------------------

    def solve(self, q, progress, hand_from_world, dt, use_blade=True):
        n = self.horizon
        stride = dt / self.stroke_seconds
        rate_factor = self.rate_factor
        if self.slow_wrist_segment:
            rate_factor *= wrist_roll_slowdown(progress)
        offsets = np.minimum(np.arange(1, n + 1) * rate_factor, (1 - progress) / stride)
        desired = progress + offsets * stride
        initial = np.column_stack((self.stroke.seed(desired), offsets))
        if self.plan is not None:
            shifted = np.vstack((self.plan[1:], initial[-1]))
            shifted[:-1, 5] = np.clip((shifted[:-1, 5] - progress) / stride, 0, offsets[-1])
            initial = shifted
        lower, upper = self.model.joint_limits_rad.T
        bounds = Bounds(np.tile(np.r_[lower, 0.0], n), np.tile(np.r_[upper, max(offsets[-1], 1e-9)], n))
        difference = np.kron(np.eye(n) - np.eye(n, k=-1), np.eye(6))
        base = np.zeros((n, 6))
        base[0, :5] = q
        dq_max = self.qdot_max * dt
        constraints = [LinearConstraint(difference, (base + np.r_[[-dq_max] * 5, 0.0]).ravel(),
                                        (base + np.r_[[dq_max] * 5, rate_factor]).ravel())]
        labels = ["joint velocity / path progression"]
        if getattr(self, 'acceleration_max', None) is not None:
            # Differences of successive interval velocities, including the prior interval.
            joint_rows = np.array([6*i+j for i in range(n) for j in range(5)])
            dq_matrix = difference[joint_rows]
            dq_base = base[:, :5].ravel()
            d2 = np.kron(np.eye(n)-np.eye(n,k=-1), np.eye(5))
            acceleration_matrix = d2 @ dq_matrix
            center = d2 @ dq_base
            center[:5] += np.asarray(getattr(self, 'previous_velocity', np.zeros(5))) * dt
            bound = self.acceleration_max * dt * dt
            constraints.append(LinearConstraint(acceleration_matrix, center-bound, center+bound))
            labels.append("joint acceleration")
        hand_to_world = np.linalg.inv(hand_from_world)
        tip_lin = []
        if self.field is not None:
            rows, lows = [], []
            for i, stage_q in enumerate(initial[:, :5]):
                gradient, minimum, phi0, gphi = self._depth_rows(stage_q, hand_from_world)
                row = np.zeros((len(minimum), n, 6))
                row[:, i, :5] = gradient * 1000
                rows.append(row.reshape(len(minimum), -1))
                lows.extend(minimum * 1000)
                tip_lin.append((phi0, gphi, stage_q.copy()))
            constraints.append(LinearConstraint(np.vstack(rows), lows, np.inf))
            labels.append("depth")
        if use_blade and self.blade is not None:
            rows, lows = [], []
            for i, stage in enumerate(initial):
                a, b = self._blade_rows(stage[:5], progress + stage[5] * stride, hand_to_world)
                row = np.zeros((len(b), n, 6))
                row[:, i, :5] = 10 * a
                rows.append(row.reshape(len(b), -1))
                lows.extend(10 * b)
            constraints.append(LinearConstraint(np.vstack(rows), lows, np.inf))
            labels.append("blade orientation")

        rotation, translation = hand_from_world[:3, :3], hand_from_world[:3, 3]
        w_lag, w_q, w_u, w_s, w_b = self.w_lag, self.w_posture, self.w_input, self.w_progress, self.w_band
        band = self.band_low_m if (self.band_low_m is not None and tip_lin) else None
        ref = self.stroke

        def objective(x):
            states = x.reshape(n, 6)
            ss = progress + states[:, 5] * stride
            r = ref.position(ss)
            r_prime = ref.derivative(ss)
            tangent = r_prime / np.linalg.norm(r_prime, axis=1)[:, None]
            second = ref.second_derivative(ss)
            tangent_prime = (second - (second * tangent).sum(axis=1)[:, None] * tangent)
            tangent_prime /= np.linalg.norm(r_prime, axis=1)[:, None]
            gradient = np.zeros_like(states)
            prior = ref.seed(np.clip(ss, 0, 1))
            prior_prime = ref.seed(np.clip(ss, 0, 1), 1)
            cost = 0.0
            for i, state in enumerate(states):
                angles = state[:5]
                tip_pose, axes, origins = self.model._chain(angles, None)
                p = tip_pose[:3, 3]
                error = 1000 * (rotation @ p + translation - r[i])
                lag = tangent[i] @ error
                contour_error = error - tangent[i] * lag
                bias = angles - prior[i]
                cost += contour_error @ contour_error + w_lag * lag ** 2 + w_q * (bias @ bias)
                cost -= w_s * state[5] / n
                p_jac = rotation @ np.cross(axes, p - origins).T
                grad_error = 2 * error - 2 * (1 - w_lag) * lag * tangent[i]
                gradient[i, :5] = grad_error @ (1000 * p_jac) + 2 * w_q * bias
                ds = grad_error @ (-1000 * r_prime[i]) - 2 * (1 - w_lag) * lag * (tangent_prime[i] @ error)
                gradient[i, 5] = stride * (ds - 2 * w_q * bias @ prior_prime[i]) - w_s / n
                if band is not None:
                    phi0, gphi, q0 = tip_lin[i]
                    shallow = 1000 * (phi0 + gphi @ (angles - q0) + band)  # mm shallower than band_low
                    if shallow > 0:
                        cost += w_b * shallow ** 2
                        gradient[i, :5] += 2 * w_b * shallow * 1000 * gphi
            changes = states[:, :5] - np.vstack((q, states[:-1, :5]))
            cost += w_u * np.sum(changes ** 2)
            gradient[:, :5] += 2 * w_u * changes
            gradient[:-1, :5] -= 2 * w_u * changes[1:]
            return cost, gradient.ravel()

        def optimize(start, maxiter):
            return minimize(objective, start, method="SLSQP", jac=True, bounds=bounds,
                            constraints=constraints, options={"maxiter": maxiter, "ftol": 5e-8})

        result = optimize(initial.ravel(), self.maxiter)
        if getattr(self, "strict_feasibility", False):
            from hardware_limits import assert_feasible

            def validate(candidate):
                assert_feasible(candidate.x, bounds, constraints, labels=labels)
                if not candidate.success and candidate.status != 9:
                    raise RuntimeError(f"MPCC solve failed: {candidate.message}")

            try:
                validate(result)
            except RuntimeError as first_error:
                def check_linear_feasibility(exclude=None):
                    rows, limits = [], []
                    for label, constraint in zip(labels, constraints):
                        if label == exclude:
                            continue
                        for sign, side in ((1, constraint.ub), (-1, constraint.lb)):
                            side = np.broadcast_to(side, (constraint.A.shape[0],))
                            finite = np.isfinite(side)
                            rows.append(sign * constraint.A[finite])
                            limits.append(sign * side[finite])
                    return linprog(np.zeros(initial.size), A_ub=np.vstack(rows),
                                   b_ub=np.concatenate(limits),
                                   bounds=list(zip(bounds.lb, bounds.ub)), method="highs")

                feasible = check_linear_feasibility()
                if not feasible.success:
                    detail = ""
                    if feasible.status == 2:
                        # These diagnostic solves never supply a target to the controller.
                        blocking = [label for label in labels
                                    if check_linear_feasibility(exclude=label).success]
                        detail = (f" Diagnostic only: feasible with a single family omitted: {blocking}."
                                  f" Anchor q={q}; qd={getattr(self, 'previous_velocity', None)}.")
                    raise RuntimeError(f"{result.message}. {first_error} "
                                       f"Feasibility check: {feasible.message}{detail}") from first_error
                result = optimize(feasible.x, 3 * self.maxiter)
                try:
                    validate(result)
                except RuntimeError as retry_error:
                    raise RuntimeError(f"{result.message}. {retry_error} "
                                       "Retry from a feasible warm start failed.") from retry_error
        elif not result.success and result.status != 9:
            raise RuntimeError(f"MPCC solve failed: {result.message}")
        info = {"success": bool(result.success), "status": int(result.status), "nit": int(result.nit),
                "message": str(result.message), "blade": bool(use_blade and self.blade is not None)}
        solution = result.x.reshape(n, 6)
        self.plan = solution.copy()
        self.plan[:, 5] = progress + solution[:, 5] * stride
        return self.plan[0, :5].copy(), float(np.clip(self.plan[0, 5], progress, 1.0)), info
