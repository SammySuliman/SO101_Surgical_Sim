"""Recompute a closed SO-101 joint warm start in a relocated HandFrame."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from check_contour_reachability import solve_position
from so101_kinematics import require_rigid


def seed_tracking_error(model, contour, seed, hand_to_world, progress):
    target = contour.position(progress)
    target = target @ hand_to_world[:3, :3].T + hand_to_world[:3, 3]
    predicted = np.array([model.tip_position(q) for q in seed(progress)])
    return np.linalg.norm(predicted - target, axis=1)


def validate_seed(model, contour, seed, hand_to_world, field, monitor, cap, lap_seconds):
    progress = np.unique(np.r_[seed.x, np.linspace(0, 1, 4 * len(seed.x))])
    peak_error = seed_tracking_error(model, contour, seed, hand_to_world, progress).max()
    if peak_error > 1e-5:
        return f"peak sampled tip error {peak_error*1000:.3f} mm"
    lower, upper = model.joint_limits_rad.T
    for i, roots in enumerate(seed.derivative().roots(extrapolate=False)):
        angles = seed(np.r_[seed.x, roots[np.isfinite(roots)]])[:, i]
        if angles.min() < lower[i] - 1e-8 or angles.max() > upper[i] + 1e-8:
            return "joint limit exceeded between knots"
    rates = seed.derivative()
    for i, roots in enumerate(rates.derivative().roots(extrapolate=False)):
        values = rates(np.r_[seed.x, roots[np.isfinite(roots)]])[:, i]
        if np.abs(values).max() / lap_seconds > 0.5:
            return "joint speed exceeded 0.5 rad/s"
    if monitor is not None:
        hand_from_world = np.linalg.inv(hand_to_world)
        for s, q in zip(progress, seed(progress)):
            tip = hand_from_world @ model.tip_pose(q)
            if field(tip[:3, 3]) < -cap or not monitor.allows(tip, cap):
                return f"tool depth check failed at progress {s:.4f}"
    return None


def regenerate_seed(model, contour, prior, hand_to_world, field, monitor, cap, lap_seconds,
                    report=print):
    """Find and check a joint loop for the current hand pose."""
    require_rigid(hand_to_world, "HandFrame")
    lo, hi = model.joint_limits_rad.T
    bounds = list(zip(lo, hi))
    hand_from_world = np.linalg.inv(hand_to_world)
    rotation = hand_to_world[:3, :3]
    knots = np.linspace(0, 1, max(361, len(prior.x)))
    local = contour.position(knots[:-1])
    target = local @ rotation.T + hand_to_world[:3, 3]
    tool_hull = None
    normals = None
    if monitor is not None:
        vertices = np.unique(monitor.tool_triangles.reshape(-1, 3), axis=0)
        tool_hull = vertices[ConvexHull(vertices).vertices]
        normals = np.array([field.face_normals[field.nearest.closest_feature(p)[2]] for p in local])
        normals = sum(np.roll(normals, i, axis=0) for i in range(-3, 4))
        normals = normals @ rotation.T
        normals /= np.linalg.norm(normals, axis=1)[:, None]

    def clear(q):
        if monitor is None:
            return True
        tip = hand_from_world @ model.tip_pose(q)
        return field(tip[:3, 3]) >= -cap and monitor.allows(tip, cap)

    def fit(i, initial, preferred, use_plane):
        if not use_plane:
            q = solve_position(model, target[i], initial, posture=preferred)
        else:
            normal = normals[i]
            # The plane guides IK. The mesh/SDF checks decide acceptance.
            plane_depth = cap * 0.65

            def equality(q):
                return 1000 * (model.tip_position(q) - target[i])

            def inequality(q):
                tip = model.tip_pose(q)
                points = tool_hull @ tip[:3, :3].T + tip[:3, 3]
                return 1000 * ((points - target[i]) @ normal + plane_depth)

            def plane_jacobian(q):
                tip, axes, origins = model._chain(q, None)
                points = tool_hull @ tip[:3, :3].T + tip[:3, 3]
                return 1000 * (np.cross(axes, points[:, None, :] - origins) @ normal)

            result = minimize(lambda q: 0.5 * np.sum((q - preferred)**2), initial,
                              jac=lambda q: q - preferred, bounds=bounds, method="SLSQP",
                              constraints=[
                                  {"type": "eq", "fun": equality,
                                   "jac": lambda q: 1000 * model.position_jacobian(q)},
                                  {"type": "ineq", "fun": inequality, "jac": plane_jacobian},
                              ], options={"ftol": 1e-10, "maxiter": 65})
            q = result.x
        if np.linalg.norm(model.tip_position(q) - target[i]) <= 1e-5 and clear(q):
            return q
        return None

    random = np.random.default_rng(101)
    starting_points = np.vstack((np.clip(prior(0), lo, hi), random.uniform(lo, hi, size=(12, 5))))
    last_error = "no feasible starting posture"
    attempts = [(starting_points[0], False)]
    if monitor is not None:
        attempts.append((starting_points[0], True))
    attempts.extend((initial, False) for initial in starting_points[1:])
    for branch, (initial, use_plane) in enumerate(attempts, 1):
        q = fit(0, initial, initial, use_plane)
        if q is None and monitor is not None and not use_plane:
            q = fit(0, initial, initial, True)
        if q is None:
            continue
        poses = [q]
        baseline = prior(knots)
        offset = q - baseline[0]
        for i in range(1, len(knots) - 1):
            preferred = np.clip(baseline[i] + offset, lo, hi)
            q = fit(i, poses[-1], preferred, use_plane)
            if q is None and monitor is not None and not use_plane:
                q = fit(i, poses[-1], preferred, True)
            if q is None:
                last_error = f"IK or tool clearance failed at progress {knots[i]:.4f}"
                break
            poses.append(q)
        else:
            seed = CubicSpline(knots, np.vstack((poses, poses[0])), axis=0, bc_type="periodic")
            last_error = validate_seed(model, contour, seed, hand_to_world, field, monitor,
                                       cap, lap_seconds)
            if last_error is None:
                report(f"Replanned joint seed with {len(knots)-1} waypoints (branch {branch}).")
                return seed
        report(f"Relocated seed branch {branch}: {last_error}.")
    raise RuntimeError(f"No tested joint trajectory passed for this hand pose: {last_error}.")
