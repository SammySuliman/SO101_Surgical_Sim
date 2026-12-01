"""Find a closed, position-only SO-101 joint path for a hand-local contour."""

import argparse
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from contour_reference import ContourReference
from so101_kinematics import JOINT_NAMES, ROBOT_PATH, SO101Kinematics


def load_scene(filename, robot_payload=None):
    stage = Usd.Stage.Open(str(filename.resolve()), load=Usd.Stage.LoadNone)
    robot = stage.GetPrimAtPath(ROBOT_PATH)
    hand = stage.GetPrimAtPath("/World/HandFrame")
    if not (robot and hand):
        raise ValueError("Expected the SO-101 robot and HandFrame on the stage.")
    if robot_payload is not None:
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            robot.GetPayloads().SetPayloads([Sdf.Payload(str(robot_payload.resolve()))])
    stage.Load(ROBOT_PATH)
    hand_to_world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(hand)).T.copy()
    return SO101Kinematics.from_stage(stage), hand_to_world


def solve_position(model, target, seed, posture=None):
    lower, upper = model.joint_limits_rad.T
    if posture is None:
        posture = seed
    # A small posture term resolves redundancy while tool orientation stays free.
    posture_weight = 1e-5

    def residual(q):
        return np.r_[model.tip_position(q) - target, posture_weight * (q - posture)]

    def jacobian(q):
        return np.vstack((model.position_jacobian(q), posture_weight * np.eye(5)))

    return least_squares(residual, seed, jac=jacobian, bounds=(lower, upper),
                         ftol=1e-12, xtol=1e-11, gtol=1e-12, max_nfev=100).x


def solve_loop(model, targets, tolerance_m):
    lower, upper = model.joint_limits_rad.T
    rng = np.random.default_rng(101)
    starts = np.vstack((np.zeros(5), rng.uniform(lower, upper, size=(24, 5))))
    candidates = []
    for seed in starts:
        initial = solve_position(model, targets[0], seed)
        error = np.linalg.norm(model.tip_position(initial) - targets[0])
        if error <= tolerance_m:
            clearance = np.minimum(initial - lower, upper - initial).min()
            candidates.append((clearance, initial))
    if not candidates:
        raise RuntimeError("Could not find a bounded position-only IK solution at the loop start.")

    best_error = np.inf
    for _, initial in sorted(candidates, key=lambda item: item[0], reverse=True):
        poses = [initial]
        for target in targets[1:]:
            pose = solve_position(model, target, poses[-1], posture=initial)
            error = np.linalg.norm(model.tip_position(pose) - target)
            if error > tolerance_m:
                best_error = min(best_error, error)
                break
            poses.append(pose)
        if len(poses) == len(targets):
            return np.array(poses)
    raise RuntimeError(f"No tested IK branch followed the whole loop; smallest failed error "
                       f"was {best_error * 1000:.3f} mm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--robot-payload", type=Path, help="Optional local copy of the NVIDIA robot payload")
    parser.add_argument("--samples", type=int, default=360)
    parser.add_argument("--tolerance-mm", type=float, default=0.01)
    parser.add_argument("--csv", type=Path, help="Export sampled joint angles including the closing pose")
    args = parser.parse_args()
    if args.samples < 8 or not np.isfinite(args.tolerance_mm) or args.tolerance_mm <= 0:
        parser.error("Use at least eight samples and a finite positive tolerance.")

    model, matrix = load_scene(args.stage, args.robot_payload)
    contour = ContourReference.from_json(args.path)

    def world_positions(s):
        return contour.position(s) @ matrix[:3, :3].T + matrix[:3, 3]

    s = np.linspace(0, 1, args.samples + 1)
    targets = world_positions(s)
    joints = solve_loop(model, targets[:-1], args.tolerance_mm / 1000)
    joints = np.vstack((joints, joints[0]))
    dense = np.linspace(0, 1, 8 * args.samples + 1)
    joint_curve = CubicSpline(s, joints, bc_type="periodic", axis=0)
    dense_joints = joint_curve(dense)
    tip = np.array([model.tip_position(q) for q in dense_joints])
    errors = np.linalg.norm(tip - world_positions(dense), axis=1)
    lower, upper = model.joint_limits_rad.T
    # Include all analytic extrema of each cubic joint in the limit check.
    extrema = joint_curve.derivative().roots(extrapolate=False)
    clearances = []
    for i, roots in enumerate(extrema):
        progress = np.r_[s, roots[np.isfinite(roots)]]
        values = joint_curve(progress)[:, i]
        clearances.append(np.min(np.minimum(values - lower[i], upper[i] - values)))
    clearance = min(clearances)
    minimum_singular_value = min(
        np.linalg.svd(model.position_jacobian(q), compute_uv=False)[-1] for q in dense_joints
    )
    steps = np.max(np.abs(np.diff(joints, axis=0)), axis=1)
    print(f"IK waypoints: {args.samples} | Dense validation samples: {len(dense)}")
    print(f"Tip tracking max: {1000 * errors.max():.6f} mm at s={dense[errors.argmax()]:.5f}")
    print(f"Tip tracking RMS: {1000 * np.sqrt(np.mean(errors**2)):.6f} mm")
    print(f"Smallest joint-limit clearance: {np.rad2deg(clearance):.3f} deg")
    print(f"Largest joint step: {np.rad2deg(steps.max()):.3f} deg "
          f"(closing step: {np.rad2deg(steps[-1]):.3f} deg)")
    print(f"Smallest position Jacobian singular value: {minimum_singular_value:.6f} m/rad")
    print(f"Starting joint angles (rad): {np.array2string(joints[0], precision=8)}")
    if errors.max() > args.tolerance_mm / 1000 or clearance < 0:
        raise RuntimeError("The interpolated joint path failed the tracking or joint-limit check.")
    if args.csv:
        np.savetxt(args.csv, np.column_stack((s, joints)), delimiter=",",
                   header="s," + ",".join(f"{name}_rad" for name in JOINT_NAMES), comments="")


if __name__ == "__main__":
    main()
