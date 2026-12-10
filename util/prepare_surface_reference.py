"""Prepare a non-contact reference and periodic joint seed from a v2 editor export."""

import numpy as np
from pxr import UsdGeom
from scipy.interpolate import CubicSpline

from check_contour_reachability import joint_limit_clearance, joint_loop_candidates, solve_position
from check_contour_surface import hand_triangles_in_frame
from check_stroke_fidelity import check_fidelity, load_raw_stroke, sample_spline, sample_stroke
from contour_reference import ContourReference
from hand_signed_distance import DEFAULT_MAX_DEPTH_M, HandSignedDistance
from scalpel_depth import ScalpelDepthMonitor, tool_triangles_in_tip
from so101_kinematics import SO101Kinematics, require_rigid
from so101_mpcc import MAX_JOINT_RATE_RAD_S


STANDOFF_M = 0.005
MIN_CLEARANCE_M = 0.0001
TRACKING_TOLERANCE_M = 0.00001
WAYPOINTS = 360
STROKE_TOLERANCE_M = 0.00025
MESH_TOLERANCE_M = 0.00025


def hand_to_world(stage):
    hand = stage.GetPrimAtPath("/World/HandFrame")
    if not hand:
        raise ValueError("The current stage has no /World/HandFrame.")
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(hand)).T.copy()
    if not np.isfinite(matrix).all():
        raise ValueError("HandFrame contains a nonfinite transform.")
    return require_rigid(matrix, "HandFrame")


def fit_surface(stroke, field, report):
    raw_distance = max(field.nearest.closest(point)[1] for point in stroke[:-1])
    if raw_distance - field.max_weld_m > STROKE_TOLERANCE_M + MESH_TOLERANCE_M:
        raise ValueError(f"A raw HandFrame sample is {raw_distance*1000:.3f} mm from the hand mesh. "
                         "The export cannot meet the stroke and mesh tolerances on this stage.")
    for spacing in (0.001, 0.0005, 0.00025):
        samples, _ = sample_stroke(stroke, spacing)
        points = np.asarray([field.nearest.closest(point)[0] for point in samples])
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]
        points = points[keep]
        if len(points) and np.linalg.norm(points[-1] - points[0]) <= 1e-9:
            points = points[:-1]
        surface = ContourReference(points)
        _, fidelity, _, _ = check_fidelity(stroke, surface, 1e-5)
        progress, cover, _ = sample_spline(surface, 1e-5)
        signed = np.array([field(point) for point in surface.position(progress)])
        uncertainty = cover + field.max_weld_m
        distance_bound = np.abs(signed).max() + uncertainty
        report(f"Surface fit ({len(points)} anchors): stroke deviation ≤ {fidelity*1000:.3f} mm; "
               f"mesh distance ≤ {distance_bound*1000:.3f} mm; "
               f"minimum signed distance ≥ {(signed.min()-uncertainty)*1000:+.3f} mm.")
        if (fidelity <= STROKE_TOLERANCE_M and distance_bound <= MESH_TOLERANCE_M
                and signed.min() - uncertainty >= -DEFAULT_MAX_DEPTH_M):
            return surface
    raise ValueError("The surface fit failed the stroke-fidelity, mesh-distance, or inward-depth check.")


def prepare_reference(stage, path, lap_seconds, report=print, *, standoff_m=STANDOFF_M):
    """Return the validated contour, joint seed, SDF and HandFrame pose for immediate use."""
    if not np.isfinite(lap_seconds) or lap_seconds <= 0:
        raise ValueError("Lap time must be positive and finite.")
    if not np.isfinite(standoff_m) or standoff_m <= 0:
        raise ValueError("Standoff must be positive and finite.")
    stroke = load_raw_stroke(path)
    # Remove consecutive duplicates while keeping the closed stroke.
    stroke = stroke[np.r_[True, np.linalg.norm(np.diff(stroke, axis=0), axis=1) > 1e-9]]
    matrix = hand_to_world(stage)
    world_to_hand = np.linalg.inv(matrix)
    model = SO101Kinematics.from_stage(stage)
    field = HandSignedDistance(hand_triangles_in_frame(stage))
    monitor = ScalpelDepthMonitor(field.nearest.triangles, tool_triangles_in_tip(stage, model))
    surface = fit_surface(stroke, field, report)
    contour = ContourReference(surface.points + [0, 0, standoff_m])
    progress, cover, _ = sample_spline(contour, 1e-5)
    contour.tangent(progress)
    clearance = min(field(point) for point in contour.position(progress)) - cover - field.max_weld_m
    report(f"Reference lifted {standoff_m*1000:g} mm: minimum signed clearance ≥ {clearance*1000:.3f} mm.")
    if clearance < MIN_CLEARANCE_M:
        raise ValueError("The lifted reference approaches or intersects the hand.")

    def world_positions(s):
        return contour.position(s) @ matrix[:3, :3].T + matrix[:3, 3]

    def pose_is_clear(q):
        tip = world_to_hand @ model.tip_pose(q)
        return (field(tip[:3, 3]) >= MIN_CLEARANCE_M
                and monitor.allows(tip, -MIN_CLEARANCE_M))

    initial_knots = np.linspace(0, 1, WAYPOINTS + 1)
    for branch, poses in enumerate(joint_loop_candidates(model, world_positions(initial_knots[:-1]),
                                                         TRACKING_TOLERANCE_M, pose_is_clear), 1):
        knots = initial_knots
        seed = CubicSpline(knots, np.vstack((poses, poses[0])), axis=0, bc_type="periodic")
        for refinement in range(3):
            # Keep eight validation intervals per spline span after subdivision.
            dense = np.r_[np.linspace(knots[:-1], knots[1:], 8, endpoint=False).T.ravel(), 1.0]
            dense_joints = seed(dense)
            errors = np.linalg.norm(
                np.array([model.tip_position(q) for q in dense_joints]) - world_positions(dense), axis=1
            )
            if errors.max() <= TRACKING_TOLERANCE_M or refinement == 2:
                break
            failing_spans = errors[:-1].reshape(-1, 8).max(axis=1) > TRACKING_TOLERANCE_M
            midpoints = ((knots[:-1] + knots[1:]) / 2)[failing_spans]
            lower, upper = model.joint_limits_rad.T
            midpoint_joints = [
                solve_position(model, target, np.clip(q, lower, upper))
                for target, q in zip(world_positions(midpoints), seed(midpoints))
            ]
            report(f"IK branch {branch}: refining {len(midpoints)} spans after "
                   f"{errors.max()*1000:.4f} mm peak interpolation error.")
            progress = np.r_[knots, midpoints]
            order = np.argsort(progress)
            joints = np.vstack((seed(knots), midpoint_joints))
            knots = progress[order]
            seed = CubicSpline(knots, joints[order], axis=0, bc_type="periodic")
        joint_margin = joint_limit_clearance(model, seed)
        rates = seed.derivative()
        extrema = np.concatenate(rates.derivative().roots(extrapolate=False))
        peak_rate = np.abs(rates(np.r_[knots, extrema[np.isfinite(extrema)]])).max() / lap_seconds
        report(f"IK branch {branch}: peak error {errors.max()*1000:.4f} mm; "
               f"joint margin {np.rad2deg(joint_margin):.3f}°; peak rate {peak_rate:.3f} rad/s.")
        if errors.max() > TRACKING_TOLERANCE_M or joint_margin < 0 or peak_rate > MAX_JOINT_RATE_RAD_S:
            continue
        for s, q in zip(dense, dense_joints):
            if not pose_is_clear(q):
                report(f"IK branch {branch}: interpolated tool clearance failed at s={s:.5f}.")
                break
        else:
            report(f"PASS: reachable closed seed and full-tool clearance at {len(dense)} poses.")
            return contour, seed, field, matrix
    raise ValueError("No tested closed IK branch passed tracking, joint limits, rate and full-tool clearance.")
