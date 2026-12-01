"""SO-101 five-joint tool-tip forward kinematics from the composed USD."""

from dataclasses import dataclass

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

ROBOT_PATH = Sdf.Path("/World/so101_new_calib")
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def joint_frame(position, quaternion):
    matrix = Gf.Matrix4d(1)
    matrix.SetRotate(Gf.Quatd(quaternion.GetReal(), Gf.Vec3d(quaternion.GetImaginary())).GetNormalized())
    matrix.SetTranslateOnly(Gf.Vec3d(position))
    return np.asarray(matrix).T.copy()


def require_rigid(matrix, name):
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(rotation) <= 0):
        raise ValueError(f"{name} must have a rigid, unscaled transform.")
    return matrix


@dataclass(frozen=True)
class RevoluteJoint:
    parent_frame: np.ndarray
    child_frame_inverse: np.ndarray
    axis: np.ndarray
    cross_matrix: np.ndarray
    limits_rad: tuple[float, float]


class SO101Kinematics:
    """Evaluate the tip pose or position Jacobian for five angles in radians."""

    def __init__(self, joints, base_to_world, tip_to_gripper):
        self.joints = tuple(joints)
        self.base_to_world = base_to_world
        self.tip_to_gripper = tip_to_gripper
        self.joint_limits_rad = np.array([joint.limits_rad for joint in joints])

    @classmethod
    def from_stage(cls, stage, robot_path=ROBOT_PATH):
        robot_path = Sdf.Path(str(robot_path))
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1, rtol=0, atol=1e-12):
            raise ValueError("Expected a stage authored in metres.")
        links = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
        transforms = UsdGeom.XformCache()
        joints = []
        for name, parent, child in zip(JOINT_NAMES, links, links[1:]):
            path = robot_path.AppendPath(f"joints/{name}")
            joint = UsdPhysics.RevoluteJoint.Get(stage, path)
            if not joint:
                raise ValueError(f"Missing revolute joint {path}. Load the robot payload first.")
            if (joint.GetBody0Rel().GetTargets() != [robot_path.AppendChild(parent)]
                    or joint.GetBody1Rel().GetTargets() != [robot_path.AppendChild(child)]):
                raise ValueError(f"Unexpected body order on {path}.")
            axis_name = joint.GetAxisAttr().Get()
            if axis_name not in ("X", "Y", "Z"):
                raise ValueError(f"Unsupported joint axis {axis_name} on {path}.")
            axis = np.eye(3)["XYZ".index(axis_name)]
            x, y, z = axis
            skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
            joint0 = joint_frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
            joint1 = joint_frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
            limits = np.deg2rad((joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()))
            joints.append(RevoluteJoint(joint0, np.linalg.inv(joint1), axis, skew, tuple(limits)))

        base = stage.GetPrimAtPath(robot_path.AppendChild("base"))
        gripper = stage.GetPrimAtPath(robot_path.AppendChild("gripper"))
        tip = stage.GetPrimAtPath(robot_path.AppendPath("gripper/tool_tip"))
        if not (base and gripper and tip):
            raise ValueError("The robot base, gripper and tool tip must be present.")
        tip_to_gripper, reset = transforms.ComputeRelativeTransform(tip, gripper)
        if reset:
            raise ValueError("The tool tip must inherit the gripper transform.")
        return cls(
            joints,
            require_rigid(np.asarray(transforms.GetLocalToWorldTransform(base)).T.copy(), "Base"),
            require_rigid(np.asarray(tip_to_gripper).T.copy(), "Tool tip"),
        )

    def _chain(self, q, base_to_world):
        q = np.asarray(q, dtype=float)
        if q.shape != (5,) or not np.isfinite(q).all():
            raise ValueError("Expected five finite joint angles in radians.")
        transform = self.base_to_world if base_to_world is None else base_to_world
        axes, origins = [], []
        for angle, joint in zip(q, self.joints):
            joint_to_world = transform @ joint.parent_frame
            axes.append(joint_to_world[:3, :3] @ joint.axis)
            origins.append(joint_to_world[:3, 3])
            spin = np.eye(4)
            skew = joint.cross_matrix
            spin[:3, :3] += np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
            transform = joint_to_world @ spin @ joint.child_frame_inverse
        return transform @ self.tip_to_gripper, np.array(axes), np.array(origins)

    def tip_pose(self, q, *, base_to_world=None):
        """Return a 4x4 tool-to-world transform using column-vector convention."""
        return self._chain(q, base_to_world)[0]

    def tip_position(self, q, *, base_to_world=None):
        """Return world XYZ in metres."""
        return self.tip_pose(q, base_to_world=base_to_world)[:3, 3]

    def position_jacobian(self, q, *, base_to_world=None):
        """Return a 3x5 world position Jacobian in metres per radian."""
        tip, axes, origins = self._chain(q, base_to_world)
        return np.cross(axes, tip[:3, 3] - origins).T
