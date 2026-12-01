"""First joint-space moving-reference MPCC for the SO-101 simulation."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from hand_signed_distance import DEFAULT_MAX_DEPTH_M


class SO101MPCC:
    """Optimize future joint positions and progress with bounded increments.

    Consecutive state differences are the joint and progression inputs.
    Depth rows are local linearizations, refreshed around a warm start.
    """

    def __init__(self, model, contour, seed, field=None, tool_vertices=None,
                 max_depth_m=DEFAULT_MAX_DEPTH_M, horizon=4, lap_seconds=30.0):
        self.model = model
        self.contour = contour
        self.seed = seed
        self.field = field
        self.max_depth_m = max_depth_m
        self.horizon = horizon
        self.lap_seconds = lap_seconds
        self.plan = None
        self.tool_points = None
        if field is not None:
            self.tool_points = np.vstack(([0., 0., 0.], tool_vertices))

    def _depth_rows(self, q, hand_from_world):
        tip, axes, origins = self.model._chain(q, None)
        body_world = self.tool_points @ tip[:3, :3].T + tip[:3, 3]
        rotation, translation = hand_from_world[:3, :3], hand_from_world[:3, 3]
        body = body_world @ rotation.T + translation
        # Use the local surface plane to choose candidate contact points.
        closest, _, face, _ = self.field.nearest.closest_feature(body[0])
        normal = self.field.face_normals[face]
        ranked = np.argsort((body[1:] - closest) @ normal)[:5] + 1
        selected = np.r_[0, ranked]
        values, directions = zip(*(self.field.value_and_gradient(p) for p in body[selected]))
        point_jac = np.cross(axes[None], body_world[selected, None] - origins[None])
        grad = np.einsum("kjd,kd->kj", point_jac, np.asarray(directions) @ rotation)
        # Plan with a 0.005 mm reserve. The measured full mesh is checked separately.
        minimum = grad @ q - np.asarray(values) - self.max_depth_m + 5e-6
        return grad, minimum

    def solve(self, q, progress, hand_from_world, dt):
        n = self.horizon
        stride = dt / self.lap_seconds
        progress_scale = stride
        offsets = np.minimum(np.arange(1, n + 1), (1 - progress) / stride)
        desired = progress + offsets * stride
        seed_q = self.seed(desired)
        initial = np.column_stack((seed_q, offsets))
        if self.plan is not None:
            shifted = np.vstack((self.plan[1:], initial[-1]))
            shifted[:-1, 5] = np.clip((shifted[:-1, 5] - progress) / stride, 0, offsets[-1])
            initial = shifted

        lower, upper = self.model.joint_limits_rad.T
        bounds = Bounds(np.tile(np.r_[lower, 0.], n), np.tile(np.r_[upper, offsets[-1]], n))
        difference = np.kron(np.eye(n) - np.eye(n, k=-1), np.eye(6))
        base = np.zeros((n, 6))
        base[0, :5] = q
        dq_max = 0.50 * dt
        increments = LinearConstraint(difference, (base + np.r_[[-dq_max]*5, 0.]).ravel(),
                                      (base + np.r_[[dq_max]*5, 1.]).ravel())
        constraints = [increments]
        if self.field is not None:
            rows, bounds_depth = [], []
            for i, stage_q in enumerate(initial[:, :5]):
                gradient, minimum = self._depth_rows(stage_q, hand_from_world)
                row = np.zeros((len(minimum), n, 6))
                row[:, i, :5] = gradient * 1000
                rows.append(row.reshape(len(minimum), -1))
                bounds_depth.extend(minimum * 1000)
            constraints.append(LinearConstraint(np.vstack(rows), bounds_depth, np.inf))

        rotation, translation = hand_from_world[:3, :3], hand_from_world[:3, 3]

        def objective(x):
            states = x.reshape(n, 6)
            ss = progress + states[:, 5] * progress_scale
            r = self.contour.position(ss)
            r_prime = self.contour.derivative(ss)
            tangent = self.contour.tangent(ss)
            second = self.contour.spline(np.remainder(ss, 1.0), 2)
            tangent_prime = (second - (second*tangent).sum(axis=1)[:, None]*tangent)
            tangent_prime /= np.linalg.norm(r_prime, axis=1)[:, None]
            gradient = np.zeros_like(states)
            prior = self.seed(ss)
            prior_prime = self.seed(ss, 1)
            cost = 0.0
            for i, state in enumerate(states):
                angles = state[:5]
                tip_pose, axes, origins = self.model._chain(angles, None)
                p = tip_pose[:3, 3]
                error = 1000*(rotation @ p + translation - r[i])
                lag = tangent[i] @ error
                contour_error = error - tangent[i]*lag
                # Position cost in mm. Keep a small posture bias toward the feasible IK branch.
                bias = angles - prior[i]
                cost += contour_error @ contour_error + 0.5*lag**2 + 0.2*(bias @ bias)
                cost -= 0.08*state[5]/n
                p_jac = rotation @ np.cross(axes, p-origins).T
                grad_error = 2*error - lag*tangent[i]
                gradient[i, :5] = grad_error @ (1000*p_jac) + 0.4*bias
                ds = grad_error @ (-1000*r_prime[i]) - lag*(tangent_prime[i] @ error)
                gradient[i, 5] = progress_scale*(ds - 0.4*bias@prior_prime[i]) - 0.08/n
            changes = states[:, :5] - np.vstack((q, states[:-1, :5]))
            cost += 0.4*np.sum(changes**2)
            gradient[:, :5] += 0.8*changes
            gradient[:-1, :5] -= 0.8*changes[1:]
            return cost, gradient.ravel()

        result = minimize(objective, initial.ravel(), method="SLSQP", jac=True,
                          bounds=bounds, constraints=constraints,
                          options={"maxiter": 35, "ftol": 5e-8})
        if not result.success:
            raise RuntimeError(f"MPCC solve failed: {result.message}")
        solution = result.x.reshape(n, 6)
        self.plan = solution.copy()
        self.plan[:, 5] = progress + solution[:, 5] * stride
        return self.plan[0, :5].copy(), float(np.clip(self.plan[0, 5], progress, 1.0))
