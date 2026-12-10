"""Check a hand placement in Isaac Sim: tool tip measured by PhysX vs the planner's FK and the contour.

Standalone (Isaac Sim 6.2 pip environment, from the repo root):

    python util/check_placement_in_isaac.py [--placement util/mpcc_data/placement_current.json] [--gui]

It opens so101_surgical_sim.usd, applies the placement to /World/HandFrame in memory
(the file on disk is not changed), puts the arm at each stroke's starting joints, steps
physics once and compares:
  * the measured tool_tip position with the planner's FK  (must agree to < 1 mm)
  * the measured tool_tip with apex A of the contour, mapped through the HandFrame read
    back from the stage (< 1 mm)
  * bevel / lean / edge yaw at the start of each stroke, from the measured gripper pose.
Prints PASS/FAIL and exits with status 0/1.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--placement", type=Path, default=HERE / "mpcc_data/placement_current.json")
parser.add_argument("--scene", type=Path, default=ROOT / "so101_surgical_sim.usd")
parser.add_argument("--gui", action="store_true")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": not args.gui})

import numpy as np  # noqa: E402
import omni.physics.tensors as tensors  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import UsdGeom  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

sys.path.insert(0, str(HERE))
from apply_placement import apply_to_stage  # noqa: E402
from blade_frame import URDFModel, blade_axes, blade_metrics  # noqa: E402
from contour_reference import ContourReference, StrokeReference  # noqa: E402
from hand_geometry import HandGeometry  # noqa: E402
from so101_kinematics import JOINT_NAMES, ROBOT_PATH, SO101Kinematics  # noqa: E402


def main():
    placement = json.loads(args.placement.read_text())
    ctx = omni.usd.get_context()
    ctx.open_stage(str(args.scene))
    for _ in range(30):
        app.update()
    stage = ctx.get_stage()
    apply_to_stage(stage, args.placement)
    hand_to_world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(
        stage.GetPrimAtPath("/World/HandFrame"))).T
    usd_model = SO101Kinematics.from_stage(stage)
    urdf = URDFModel()
    contour = ContourReference.from_json(ROOT / placement["contour"]["file"])
    hand = HandGeometry.load()
    mount = np.deg2rad(placement["blade"]["mounting_angle_deg"])
    window = placement["blade_heading"]["window_m"]

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(10):
        app.update()
    sim = tensors.create_simulation_view("numpy", stage_id=ctx.get_stage_id())
    sim.set_subspace_roots("/")
    arm = sim.create_articulation_view(str(ROBOT_PATH.AppendChild("root_joint")))
    meta = arm.shared_metatype
    joints = [list(meta.dof_names).index(name) for name in JOINT_NAMES]
    gripper = list(meta.link_names).index("gripper")
    row = np.array([0], dtype=np.uint32)

    ok = True
    for stroke_entry in placement["strokes"]:
        q_start = np.array(stroke_entry["starting_joints_rad"])
        q = arm.get_dof_positions().copy()
        q[0, joints] = q_start
        arm.set_dof_positions(q, row)
        arm.set_dof_velocities(np.zeros_like(q), row)
        sim.update_articulations_kinematic()
        pose = arm.get_link_transforms()[0, gripper]
        g = np.eye(4)
        g[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        g[:3, 3] = pose[:3]
        tip = (g @ usd_model.tip_to_gripper)[:3, 3]
        fk = urdf.tip_position(q_start)
        stroke = StrokeReference(contour, stroke_entry["s_start"], stroke_entry["s_end"], stroke_entry["direction"])
        apex = hand_to_world[:3, :3] @ stroke.position(0.0) + hand_to_world[:3, 3]
        n = hand_to_world[:3, :3] @ hand.skin_normals(stroke.position(0.0)[None])[0]
        t = hand_to_world[:3, :3] @ stroke.heading(0.0, window)
        h, e = blade_axes(g[:3, :3], mount)
        m = blade_metrics(h, e, n, t)
        err_fk = 1000 * np.linalg.norm(tip - fk)
        err_apex = 1000 * np.linalg.norm(tip - apex)
        good = err_fk < 1.0 and err_apex < 1.0
        ok &= good
        print(f"{stroke_entry['name']}: tip vs planner FK {err_fk:.3f} mm, tip vs apex A {err_apex:.3f} mm; "
              f"bevel {np.rad2deg(m['bevel']):+.2f} deg, lean {np.rad2deg(m['lean']):+.2f} deg, "
              f"edge yaw {np.rad2deg(m['edge_yaw']):+.2f} deg, leading {bool(m['edge_leading'])} "
              f"-> {'PASS' if good else 'FAIL'}")
    timeline.stop()
    print("PLACEMENT CHECK", "PASS" if ok else "FAIL")
    return ok


try:
    passed = main()
finally:
    if not args.gui:
        app.close()
if args.gui:
    while app.is_running():
        app.update()
sys.exit(0 if passed else 1)
