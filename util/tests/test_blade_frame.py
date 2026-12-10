"""Unit tests for util/blade_frame.py and the placement output.

    python -m pytest util/tests -q

The USD comparison needs the NVIDIA robot asset. usd-core cannot open the
scene's https payload, so point SO101_ROBOT_USD at a local copy (for example a
mirror made with util/fetch_robot_asset.py); without it that test is skipped.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

UTIL = Path(__file__).resolve().parents[1]
ROOT = UTIL.parent
sys.path.insert(0, str(UTIL))

import blade_frame as bf  # noqa: E402

MODEL = bf.URDFModel()
OLD_HAND_FRAME = np.array([0.0, -0.210, 0.0299])


def test_fk_matches_warm_start_seed():
    """The old warm-start joints put the tip on the contour in the old HandFrame pose."""
    from contour_reference import ContourReference

    seed = np.loadtxt(UTIL / "mpcc_data/contour_drag_clearance_seed.csv", delimiter=",", skiprows=1)
    contour = ContourReference.from_json(UTIL / "mpcc_data/surface_path_drag_refit.json")
    tip = MODEL.tip_position(seed[:, 1:])
    error = np.linalg.norm(tip - (contour.position(seed[:, 0]) + OLD_HAND_FRAME), axis=1)
    assert error.max() < 5e-5, error.max()


def test_default_pose_matches_scene_report():
    # SIMULATION.md: tool_tip ~ (0.020, -0.427, 0.265) before Play (q = 0)
    assert np.allclose(MODEL.tip_position(np.zeros(5)), [0.0199, -0.4273, 0.2647], atol=5e-4)


@pytest.mark.skipif(not os.environ.get("SO101_ROBOT_USD"), reason="set SO101_ROBOT_USD to a local robot USD")
def test_matches_usd_kinematics():
    from pxr import Sdf, Usd
    from so101_kinematics import ROBOT_PATH, SO101Kinematics

    stage = Usd.Stage.Open(str(ROOT / "so101_surgical_sim.usd"), load=Usd.Stage.LoadNone)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath(ROBOT_PATH).GetPayloads().SetPayloads([Sdf.Payload(os.environ["SO101_ROBOT_USD"])])
    stage.Load(ROBOT_PATH)
    usd = SO101Kinematics.from_stage(stage)
    assert np.allclose(usd.joint_limits_rad, MODEL.joint_limits, atol=1e-5)
    q = np.random.default_rng(0).uniform(*MODEL.joint_limits.T, size=(100, 5))
    for qi in q:
        expected = usd.tip_pose(qi)
        got = MODEL.tip_pose(qi)
        assert np.abs(got[:3, 3] - expected[:3, 3]).max() < 1e-5
        assert np.abs(got[:3, :3] - expected[:3, :3]).max() < 1e-5


def test_handle_stays_in_arm_plane():
    q = np.random.default_rng(1).uniform(*MODEL.joint_limits.T, size=(500, 5))
    _, links = MODEL._frames(q)
    lift_axis = MODEL.axes_origins(q)[0][:, 1]
    handle = -MODEL.gripper_pose(q)[:, :3, 2]
    assert np.abs(np.sum(handle * lift_axis, axis=1)).max() < 1e-5


def test_blade_metrics_square_and_leading():
    n, t = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    h, e = -n, t
    m = bf.blade_metrics(h, e, n, t)
    assert abs(m["bevel"]) < 1e-12 and abs(m["lean"]) < 1e-12 and abs(m["edge_yaw"]) < 1e-12
    assert m["edge_leading"]
    # tilt the handle 10 deg sideways (towards b = n x t = +y): bevel +10 deg
    a = np.deg2rad(10)
    m = bf.blade_metrics(np.array([0, np.sin(a), -np.cos(a)]), e, n, t)
    assert np.isclose(m["bevel"], a) and np.isclose(m["lean"], 0)
    # tilt along travel: lean, and edge angle >= |lean|
    h = np.array([np.sin(a), 0, -np.cos(a)])
    e = np.array([np.cos(a), 0, np.sin(a)])
    m = bf.blade_metrics(h, e, n, t)
    assert np.isclose(m["lean"], a) and np.isclose(m["bevel"], 0) and m["edge_angle"] >= abs(m["lean"]) - 1e-12
    # edge pointing backwards is not leading
    assert not bf.blade_metrics(-n, -t, n, t)["edge_leading"]


def test_roll_for_edge_aligns_edge():
    rng = np.random.default_rng(2)
    for _ in range(20):
        q = rng.uniform(*MODEL.joint_limits.T)
        c = rng.uniform(-np.pi, np.pi)
        h = -MODEL.gripper_pose(q)[:3, 2]
        t = rng.normal(size=3)
        t -= (t @ h) * h
        t /= np.linalg.norm(t)
        q[4] = bf.roll_for_edge(MODEL, q, t, c)
        _, e = bf.blade_axes(MODEL.gripper_pose(q)[:3, :3], c)
        assert e @ t > 1 - 1e-9


def test_quaternion_round_trip():
    rng = np.random.default_rng(3)
    for _ in range(50):
        r = bf.rot_z(rng.uniform(-3, 3)) @ bf.rot_x(rng.uniform(-3, 3)) @ bf.rot_y(rng.uniform(-3, 3))
        assert np.allclose(bf.quat_wxyz_to_matrix(bf.matrix_to_quat_wxyz(r)), r, atol=1e-12)


def test_planar_ik_reproduces_fk():
    planar = bf.PlanarArm(MODEL)
    rng = np.random.default_rng(4)
    q = np.zeros((300, 5))
    q[:, 1:4] = rng.uniform(*MODEL.joint_limits[1:4].T, size=(300, 3))
    q[:, 0] = rng.uniform(-1, 1, 300)
    tip = MODEL.tip_position(q)
    h = -MODEL.gripper_pose(q)[:, :3, 2]
    d = tip[:, :2] - MODEL.pan_axis_xy()
    rho = np.linalg.norm(d, axis=1)
    phi = np.arctan2(h[:, 2], np.sum(h[:, :2] * d / rho[:, None], axis=1))
    joints, _ = planar.ik(rho, tip[:, 2], phi)
    err = np.abs(bf.wrap_angle(joints - q[:, None, 1:4])).max(axis=-1).min(axis=-1)
    front = rho > 0.05
    assert np.median(err[front]) < np.deg2rad(0.2)


def test_current_placement_file():
    """The committed placement meets the agreed limits (re-evaluated with the FK here)."""
    data = json.loads((UTIL / "mpcc_data/placement_current.json").read_text())
    assert data["feasible"]
    matrix = np.array(data["hand_frame"]["matrix"])
    assert np.allclose(bf.quat_wxyz_to_matrix(data["hand_frame"]["quaternion_wxyz"]), matrix[:3, :3], atol=1e-9)
    mount = np.deg2rad(data["blade"]["mounting_angle_deg"])
    for stroke in data["strokes"]:
        m = stroke["metrics"]
        assert m["bevel_max_deg"] <= data["limits"]["bevel_deg"]
        assert m["edge_leading_all"]
        assert min(m["joint_margin_min_deg"].values()) > 0
        q = np.array(stroke["trajectory"]["joints_rad"])
        lo, hi = MODEL.joint_limits.T
        assert ((q >= lo) & (q <= hi)).all()
        assert np.allclose(MODEL.tip_position(q[0]), stroke["start_tip_world_m"], atol=1e-9)
    assert data["clearance"]["min_m"] > 0
