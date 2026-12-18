"""Kit: --export STAGE OUTPUT. Jetson: --check MODEL_JSON (NumPy only)."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def fk(model, q):
    """Return tool-to-base for the exported five-joint angle order, in radians."""
    q = np.asarray(q, float)
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError("Expected five finite joint angles.")
    pose = np.eye(4)
    for joint, angle in zip(model["joints"], q):
        x, y, z = joint["axis_in_joint_frame"]
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        spin = np.eye(4)
        spin[:3, :3] += np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
        pose = pose @ joint["joint_to_parent"] @ spin @ np.linalg.inv(joint["joint_to_child"])
    return pose @ model["tool_to_gripper"]


def check(model):
    distances, angles = [], []
    for sample in model["samples"]:
        expected = np.array(sample["physx_tool_to_base"])
        result = fk(model, sample["measured_q_rad"])
        distances.append(1000 * np.linalg.norm(result[:3, 3] - expected[:3, 3]))
        relative = result[:3, :3].T @ expected[:3, :3]
        angles.append(np.rad2deg(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1))))
    print(f"{len(distances)} poses: max {max(distances):.6f} mm, {max(angles):.6f} deg", flush=True)
    if max(distances) > .01 or max(angles) > .01:
        raise RuntimeError("FK disagrees with PhysX beyond 0.01 mm or 0.01 deg.")


def images(output, diagrams):
    """Write orthographic images from measured link origins and tool axes."""
    all_points = np.vstack(list(diagrams.values()))
    for name, points in diagrams.items():
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="470">',
               '<rect width="840" height="470" fill="#f0f4f8"/>',
               f'<text x="24" y="34" font-size="22">{name} — PhysX link origins</text>']
        for panel, (axes, label) in enumerate([([0, 2], "XZ"), ([0, 1], "XY")]):
            bounds = all_points[:, axes]
            center = (bounds.min(axis=0) + bounds.max(axis=0)) / 2
            coords = (points[:, axes] - center) * (320 / max(np.ptp(bounds, axis=0)))
            coords = coords * [1, -1] + [210 + 420 * panel, 240]
            svg.append(f'<text x="{24+420*panel}" y="65" font-size="18">{label}</text>')
            chain = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords[:7])
            svg.append(f'<polyline points="{chain}" fill="none" stroke="#213547" stroke-width="3"/>')
            for x, y in coords[:7]:
                svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#213547"/>')
            u, v = coords[6]
            for color, (x, y) in zip(("#b53335", "#1e784a", "#3153b4"), coords[7:]):
                svg.append(f'<line x1="{u:.2f}" y1="{v:.2f}" x2="{x:.2f}" y2="{y:.2f}" stroke="{color}" stroke-width="3"/>')
        svg.append('<text x="24" y="450">Base → gripper → tip. Tool axes X red, Y green, Z blue.</text></svg>')
        (output / f"{name}.svg").write_text("\n".join(svg), encoding="utf-8")


def export(stage_file, output, robot_payload=None):
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import Sdf, Usd, UsdUtils
    from scipy.spatial.transform import Rotation

    sys.path.insert(0, str(stage_file.resolve().parent / "util"))
    from so101_kinematics import JOINT_NAMES, ROBOT_PATH, SO101Kinematics

    stage = Usd.Stage.Open(str(stage_file.resolve()), load=Usd.Stage.LoadNone)
    if robot_payload:
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            robot = stage.GetPrimAtPath(ROBOT_PATH)
            robot.GetPayloads().SetPayloads([Sdf.Payload(str(robot_payload.resolve()))])
            for path in ("/World/table", "/World/HandFrame",
                         str(ROBOT_PATH.AppendPath("gripper/ScalpelMount/scalpel"))):
                prim = stage.GetPrimAtPath(path)
                if prim:
                    prim.SetActive(False)
    stage.Load(ROBOT_PATH)
    source = SO101Kinematics.from_stage(stage)
    links = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
    model = {
        "version": 1, "stage": stage_file.name, "robot_prim": str(ROBOT_PATH),
        "robot_payload_override": robot_payload.name if robot_payload else None,
        "units": {"translation": "metres", "angles": "radians"},
        "matrix_convention": "4x4 row arrays acting on column vectors, names are source_to_destination",
        "base_to_world": source.base_to_world.tolist(),
        "tool_to_gripper": source.tip_to_gripper.tolist(),
        "gripper_to_tool": np.linalg.inv(source.tip_to_gripper).tolist(),
        "joints": [
            {"name": name, "parent": parent, "child": child,
             "axis_in_joint_frame": joint.axis.tolist(),
             "joint_to_parent": joint.parent_frame.tolist(),
             "joint_to_child": np.linalg.inv(joint.child_frame_inverse).tolist(),
             "limits_rad": list(joint.limits_rad)}
            for name, parent, child, joint in zip(JOINT_NAMES, links, links[1:], source.joints)
        ],
        "samples": [],
    }
    samples = [("zero", np.zeros(5))]
    samples += [(f"positive_{name}", q) for name, q in zip(JOINT_NAMES, np.eye(5) * .1)]
    samples += [("combined_1", np.array([.37, -.60, .49, -.27, .58])),
                ("combined_2", np.array([-.26, .48, -.34, .19, -.53]))]
    diagrams = {}
    cache = UsdUtils.StageCache.Get()
    cache_id = cache.Insert(stage)
    stage_id = cache_id.ToLongInt()
    physics = get_physx_simulation_interface()
    try:
        physics.attach_stage(stage_id)
        physics.simulate(1/60, 0)
        physics.fetch_results()
        sim = tensors.create_simulation_view("numpy", stage_id=stage_id)
        sim.set_subspace_roots("/")
        arm = sim.create_articulation_view(str(ROBOT_PATH.AppendChild("root_joint")))
        if arm.count != 1:
            raise RuntimeError("Expected one SO-101 articulation.")
        meta = arm.shared_metatype
        dofs = [list(meta.dof_names).index(name) for name in JOINT_NAMES]
        bodies = [list(meta.link_names).index(name) for name in links]
        row = np.array([0], dtype=np.uint32)
        positions = arm.get_dof_positions().copy()
        lower, upper = source.joint_limits_rad.T
        for name, q in samples:
            if np.any(q < lower) or np.any(q > upper):
                raise ValueError(f"Pose {name} is outside the composed joint limits.")
            positions[0, dofs] = q
            arm.set_dof_positions(positions, row)
            sim.update_articulations_kinematic()
            measured = arm.get_dof_positions()[0, dofs].copy()
            np.testing.assert_allclose(measured, q, atol=1e-6, rtol=0)
            poses = arm.get_link_transforms()[0, bodies]
            transforms = np.repeat(np.eye(4)[None], len(links), axis=0)
            transforms[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
            transforms[:, :3, 3] = poses[:, :3]
            local = np.linalg.inv(transforms[0]) @ transforms
            tip = local[-1] @ source.tip_to_gripper
            model["samples"].append({"name": name, "requested_q_rad": q.tolist(),
                                     "measured_q_rad": measured.tolist(), "physx_tool_to_base": tip.tolist()})
            if not name.startswith("combined"):
                origin = tip[:3, 3]
                diagrams[name] = np.vstack((local[:, :3, 3], origin, origin + .03 * tip[:3, :3].T))
    finally:
        physics.detach_stage()
        cache.Erase(cache_id)
    check(model)
    output.mkdir(parents=True, exist_ok=True)
    images(output, diagrams)
    (output / "so101_model.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path)
    mode.add_argument("--export", nargs=2, type=Path, metavar=("STAGE", "OUTPUT"))
    parser.add_argument("--robot-payload", type=Path, help="Local mirror of the scene robot payload")
    args = parser.parse_args()
    if args.check:
        check(json.loads(args.check.read_text(encoding="utf-8")))
        return
    import omni.kit.app
    import traceback

    try:
        export(*args.export, robot_payload=args.robot_payload)
    except Exception:
        traceback.print_exc()
        omni.kit.app.get_app().post_quit(1)
    else:
        omni.kit.app.get_app().post_quit(0)


if __name__ == "__main__":
    main()
