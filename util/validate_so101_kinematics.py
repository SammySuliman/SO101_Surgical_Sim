"""Compare SO-101 forward kinematics with Isaac Sim PhysX link transforms.

Run as a standalone Kit script on a disposable stage. This writes joint states
directly for geometric validation and restores them before returning.
"""

import argparse
import traceback
from pathlib import Path
import sys

import numpy as np
import omni.kit.app
import omni.physics.tensors as tensors
from omni.physx import get_physx_simulation_interface
from pxr import Usd, UsdUtils
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kinematics import JOINT_NAMES, ROBOT_PATH, SO101Kinematics


def link_matrix(pose):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def validate(stage, stage_id):
    reference = SO101Kinematics.from_stage(stage)
    sim = tensors.create_simulation_view("numpy", stage_id=stage_id)
    sim.set_subspace_roots("/")
    arm = sim.create_articulation_view(str(ROBOT_PATH.AppendChild("root_joint")))
    if arm.count != 1:
        raise RuntimeError("Expected one SO-101 articulation in the physics view.")
    meta = arm.shared_metatype
    indices = [list(meta.dof_names).index(name) for name in JOINT_NAMES]
    base_index = list(meta.link_names).index("base")
    gripper_index = list(meta.link_names).index("gripper")
    row = np.array([0], dtype=np.uint32)
    saved_q = arm.get_dof_positions().copy()
    saved_v = arm.get_dof_velocities().copy()
    samples = [np.zeros(5)]
    samples.extend(np.eye(5) * 0.2)
    samples.extend((-np.eye(5)) * 0.2)
    samples.extend(([0.37, -0.60, 0.49, -0.27, 0.58],
                    [-0.26, 0.48, -0.34, 0.19, -0.53]))
    errors = []
    try:
        for sample in samples:
            q = saved_q.copy()
            q[0, indices] = sample
            arm.set_dof_positions(q, row)
            sim.update_articulations_kinematic()
            measured_q = arm.get_dof_positions()[0, indices]
            links = arm.get_link_transforms()[0]
            base = link_matrix(links[base_index])
            gripper = link_matrix(links[gripper_index])
            measured = (gripper @ reference.tip_to_gripper)[:3, 3]
            predicted = reference.tip_position(measured_q, base_to_world=base)
            errors.append(np.linalg.norm(predicted - measured))
    finally:
        arm.set_dof_positions(saved_q, row)
        arm.set_dof_velocities(saved_v, row)
        sim.update_articulations_kinematic()
    print(f"SO-101 FK CHECK: {len(errors)} poses, RMS {np.sqrt(np.mean(np.square(errors))) * 1000:.6f} mm, "
          f"max {max(errors) * 1000:.6f} mm", flush=True)
    if max(errors) > 1e-5:
        raise AssertionError("Tool-tip FK differs from PhysX by more than 0.01 mm.")


def run(stage_file):
    stage = Usd.Stage.Open(str(stage_file.resolve()), load=Usd.Stage.LoadNone)
    stage.Load(ROBOT_PATH)
    cache = UsdUtils.StageCache.Get()
    cache_id = cache.Insert(stage)
    stage_id = cache_id.ToLongInt()
    simulation = get_physx_simulation_interface()
    try:
        simulation.attach_stage(stage_id)
        simulation.simulate(1 / 60, 0)
        simulation.fetch_results()
        validate(stage, stage_id)
    finally:
        simulation.detach_stage()
        cache.Erase(cache_id)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", type=Path)
try:
    run(parser.parse_args().stage)
except Exception:
    traceback.print_exc()
    omni.kit.app.get_app().post_quit(1)
else:
    omni.kit.app.get_app().post_quit(0)
