"""One read-only SO-101 snapshot; no motor configuration or torque writes."""
import argparse
import json
import hashlib
from pathlib import Path
import sys

import numpy as np

JOINT_NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
DEFAULT_ALIGNMENT = Path(__file__).parent / 'local_arm.json'
FIRST_MPCC_RAD = np.array([-.001795, .188289, -.450236, 1.328377, 1.712914])
DEFAULT_MODEL = Path(__file__).parent / 'so101_jetson' / 'so101_model.json'


def validate_model(model):
    if model.get('version') != 1 or model.get('units') != {'translation': 'metres', 'angles': 'radians'}:
        raise ValueError('Expected export version 1, metres and radians.')
    if tuple(j['name'] for j in model['joints']) != JOINT_NAMES:
        raise ValueError('Unexpected joint names or order.')
    for joint in model['joints']:
        axis = np.asarray(joint['axis_in_joint_frame'], float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1):
            raise ValueError('Expected finite unit joint axes.')
        limits = np.asarray(joint['limits_rad'], float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError('Invalid joint limits.')
    matrices = [model['tool_to_gripper']]
    matrices += [j[key] for j in model['joints'] for key in ('joint_to_parent', 'joint_to_child')]
    for value in matrices:
        t = np.asarray(value, float)
        if t.shape != (4, 4) or not np.isfinite(t).all():
            raise ValueError('Expected finite 4x4 transforms.')
        if (not np.allclose(t[3], [0, 0, 0, 1]) or
                not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6) or
                not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-6)):
            raise ValueError('Expected rigid transforms.')
    return model


def load_model(path):
    return validate_model(json.loads(Path(path).read_text()))


def tip_pose(model, angles):
    """Return exported tool-to-base pose for MODEL angles, in radians."""
    q = np.asarray(angles, float)
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError('Expected five finite joint angles.')
    pose = np.eye(4)
    for joint, angle in zip(model['joints'], q):
        x, y, z = joint['axis_in_joint_frame']
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        spin = np.eye(4)
        spin[:3, :3] += np.sin(angle)*skew + (1-np.cos(angle))*(skew @ skew)
        pose = pose @ joint['joint_to_parent'] @ spin @ np.linalg.inv(joint['joint_to_child'])
    return pose @ model['tool_to_gripper']


def read_state(bus):
    """Connect/read/close only. Preserve the existing torque state on close."""
    bus.connect()
    try:
        if not bus.is_calibrated:
            raise ValueError('Motor calibration differs from saved file; no reads performed.')
        values = bus.sync_read('Present_Position', num_retry=2)
        degrees = np.array([values[name] for name in JOINT_NAMES], float)
        gripper = float(values['gripper'])
        if not np.isfinite(degrees).all() or not np.isfinite(gripper):
            raise ValueError('Nonfinite motor reading.')
        return degrees, np.deg2rad(degrees), gripper
    finally:
        bus.disconnect(disable_torque=False)


def mapping_inputs(values, zero, signs):
    values, zero, signs = (np.asarray(x, float) for x in (values, zero, signs))
    if any(x.shape != (5,) or not np.isfinite(x).all() for x in (values, zero, signs)):
        raise ValueError('Expected five finite values for angles, zeros and signs.')
    if not np.isin(signs, [-1, 1]).all():
        raise ValueError('Each sign must be +1 or -1.')
    return values, zero, signs


def model_angles(degrees, zero, signs):
    degrees, zero, signs = mapping_inputs(degrees, zero, signs)
    return signs * np.deg2rad(degrees - zero)


def motor_angles(radians, zero, signs):
    radians, zero, signs = mapping_inputs(radians, zero, signs)
    return zero + np.rad2deg(radians / signs)


def motor_limits(calibration, resolutions):
    bounds = []
    for name, resolution in zip(JOINT_NAMES, resolutions):
        c = calibration[name]
        if resolution <= 1 or not 0 <= c.range_min < c.range_max < resolution:
            raise ValueError(f'Invalid encoder range for {name}.')
        half_span = (c.range_max - c.range_min) * 180 / (resolution - 1)
        bounds.append([-half_span, half_span])
    return np.asarray(bounds)


def within_limits(values, limits):
    values, limits = np.asarray(values, float), np.asarray(limits, float)
    return np.isfinite(values) & (values >= limits[:, 0]) & (values <= limits[:, 1])


def wrap_wrist_roll(target, bounds):
    """Select a 360-degree equivalent inside saved wrist limits; never wrap other joints."""
    target, bounds = np.asarray(target, float).copy(), np.asarray(bounds, float)
    if target.shape != (5,) or not np.isfinite(target).all():
        raise ValueError('Expected five finite motor angles.')
    if (bounds.shape != (5, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError('Invalid saved motor bounds.')
    lo, hi = bounds[4]
    if lo <= target[4] <= hi:
        return target
    # Preserve an already valid endpoint; otherwise choose the lowest equivalent.
    value = lo + (target[4] - lo) % 360.0
    if value > hi:
        raise ValueError('No equivalent wrist-roll target inside saved encoder range.')
    target[4] = value
    return target


def wrist_seam_jump(current, target):
    """A single-turn position command cannot assume shortest-path travel across its seam."""
    return abs(float(target[4]) - float(current[4])) >= 180.0


def start_report(model, alignment, bounds, current=None):
    target = motor_angles(FIRST_MPCC_RAD, alignment['zero_deg'], alignment['signs'])
    raw_target = target.copy()
    target = wrap_wrist_roll(target, bounds)
    model_ok = within_limits(FIRST_MPCC_RAD, np.array([j['limits_rad'] for j in model['joints']]))
    motor_ok = within_limits(target, bounds)
    print('First commanded MPCC pose (stroke 1, t=0.02 s; operator supplied):')
    print(f"{'Joint':<18} {'Model rad':>10} {'Motor deg':>10} {'Saved range deg':>23} {'Result':>10}")
    for name, q, d, b, ok in zip(JOINT_NAMES, FIRST_MPCC_RAD, target, bounds, model_ok & motor_ok):
        print(f'{name:<18} {q:10.6f} {d:10.3f} [{b[0]:9.3f}, {b[1]:9.3f}] {"IN RANGE" if ok else "BLOCKED":>10}')
    if raw_target[4] != target[4]:
        print(f'Wrist roll wrapped: {raw_target[4]:.3f} -> {target[4]:.3f} deg.')
    print('Only wrist roll wraps. Other joints remain subject to range rejection; nothing is clipped.')
    if current is None:
        print('Approach UNCHECKED: no current reading. In-range targets are not motion approval.')
    elif wrist_seam_jump(current, target):
        print('APPROACH BLOCKED: wrist-roll coordinate change is >=180 deg; do not send as a direct command.')
    else:
        print('No wrist seam jump detected. Speed, collisions and the complete approach remain unchecked.')
    if not (model_ok & motor_ok).all():
        print('START BLOCKED: at least one target is outside the model or saved encoder range.')
    print(f"Candidate pen grip: {alignment['pen_grip_candidate']:.3f}/100; powered holding untested.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--robot-id', default='mpcc_follower')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--offline-check', action='store_true', help='Verify exported reference poses without opening serial.')
    parser.add_argument('--alignment', type=Path, default=DEFAULT_ALIGNMENT)
    parser.add_argument('--check-start', action='store_true', help='Check MPCC start against local calibration without opening serial.')
    args = parser.parse_args()
    model = load_model(args.model)
    if args.offline_check:
        if not model.get('samples'):
            raise ValueError('No reference samples.')
        for sample in model['samples']:
            np.testing.assert_allclose(tip_pose(model, sample['measured_q_rad']), sample['physx_tool_to_base'], atol=2e-6, rtol=0)
        print(f"PASS: {len(model['samples'])} exported reference poses; no serial connection.")
        return
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.robot_id, use_degrees=True))
    if not robot.calibration:
        raise ValueError('No saved calibration for this robot ID. Stopping without connecting.')
    alignment = json.loads(args.alignment.read_text())
    if alignment['robot_id'] != args.robot_id or tuple(alignment['joint_names']) != JOINT_NAMES:
        raise ValueError('Alignment robot ID or joint order mismatch.')
    digest = hashlib.sha256(robot.calibration_fpath.read_bytes()).hexdigest()
    if digest != alignment['calibration_sha256']:
        raise ValueError('Calibration changed since zero alignment; revalidate the mapping.')
    mapping_inputs([0]*5, alignment['zero_deg'], alignment['signs'])
    bounds = motor_limits(robot.calibration, [robot.bus.resolution(robot.bus.motors[n].model) for n in JOINT_NAMES])
    if args.check_start:
        start_report(model, alignment, bounds)
        return
    degrees, _, gripper = read_state(robot.bus)
    radians = model_angles(degrees, alignment['zero_deg'], alignment['signs'])
    print('Serial closed. No configuration, torque, or position writes sent.')
    print(f"{'Joint':<18} {'LeRobot deg':>12} {'Model rad':>12}")
    for name, deg, rad in zip(JOINT_NAMES, degrees, radians):
        print(f'{name:<18} {deg:12.3f} {rad:12.5f}')
    print(f'Gripper: {gripper:.3f} / 100')
    print('\nOperator-verified visual zero and manual direction mapping applied; no automatic wrapping.')
    print('Tool preview uses the simulated scalpel handle, not a measured physical pen.')
    print('Exported tool XYZ in robot base [m]:', np.array2string(tip_pose(model, radians)[:3, 3], precision=6))
    limits = np.array([j['limits_rad'] for j in model['joints']])
    if np.any(radians < limits[:, 0]) or np.any(radians > limits[:, 1]):
        print('Mapped angles exceed exported model limits; no values were clipped.')
    start_report(model, alignment, bounds, current=degrees)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, ConnectionError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
