"""SO-101 forward kinematics from the URDF, the scalpel blade frame and blade metrics.

Pure NumPy: runs without Isaac Sim or USD. World frame = robot base frame of the
scene (``/World``), metres, z up.

Kinematics
----------
``so101_urdf/so101_new_calib.urdf`` (TheRobotStudio/SO-ARM100, Apache-2.0) is the
kinematic source. It reproduces the scene's USD/PhysX kinematics
(``util/so101_kinematics.py``) to 1e-4 mm with two fixed transforms:

* ``BASE_TO_WORLD``: URDF ``base_link`` -> scene world. Yaw -90 deg, shift
  (20.79, 15.76, 32.48) mm. Fitted against ``SO101Kinematics`` on 200 random
  poses; ``tests/test_blade_frame.py`` re-checks it.
* ``GRIPPER_URDF_TO_SCENE``: the scene's ``gripper`` link frame is the URDF
  ``gripper_link`` frame turned by 0.0486795 rad (2.79 deg) about its z axis.
  ``TIP_OFFSET_M`` (the ``tool_tip`` prim) is given in the scene gripper frame.

Blade model (the scene has no blade yet)
----------------------------------------
* handle axis ``h`` = gripper -z, pointing from the gripper towards the tool tip
  (towards the skin when cutting).
* edge direction ``e`` = unit vector perpendicular to the handle, at the blade
  mounting angle ``c`` about the handle: ``e = R_gripper @ (cos c, sin c, 0)``.
  ``e`` points from the blade's spine to its sharp edge, so the edge leads when
  ``e`` points along the direction of travel.

With outward skin normal ``n`` and travel tangent ``t`` (projected into the skin
plane) and ``b = n x t``:

* ``bevel = asin(h . b)``: sideways tilt of the blade plane; 0 means square to
  the skin.
* ``lean = asin(h . t)``: tilt along the travel direction. Positive lean means the
  tip is ahead of the gripper (the handle trails).
* ``tilt = acos(-h . n)``: total angle between the handle and the inward normal.
* ``edge_angle = acos(e . t)``: 3D angle between edge and travel. Because
  ``e`` is perpendicular to ``h``, ``edge_angle >= |lean|``.
* ``edge_yaw``: signed angle between ``e`` projected into the skin plane and
  ``t``. This is the blade's heading error on the skin. The edge leads when
  ``|edge_yaw| < 90 deg``.

Structural limit
----------------
shoulder_lift, elbow_flex and wrist_flex are parallel, and the wrist_roll axis
(= handle axis) is perpendicular to them. The handle therefore always lies in
the vertical plane through the shoulder_pan axis and the wrist (offset 0.18 mm).
The arm cannot tilt the handle sideways out of that plane; only the hand's
placement can fix skin that slopes sideways relative to the arm.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URDF_PATH = HERE / "so101_urdf" / "so101_new_calib.urdf"
LINK_POINTS_PATH = HERE / "so101_urdf" / "link_points.npz"

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
LINK_NAMES = ("base_link", "shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link",
              "gripper_link")
JAW_LINK = "moving_jaw_so101_v1_link"

TABLE_TOP_Z = 0.0299
TIP_OFFSET_M = np.array([-0.0022, -0.0007, -0.1498])  # tool_tip in the scene gripper frame
HANDLE_AXIS_GRIPPER = np.array([0.0, 0.0, -1.0])
HANDLE_Z_RANGE_M = (-0.043, -0.1498)  # scalpel handle extent along gripper z (SIMULATION.md)

BASE_YAW_RAD = np.deg2rad(-90.0)
BASE_SHIFT_M = np.array([0.0207915, 0.0157608, 0.0324816])
GRIPPER_ROLL_OFFSET_RAD = 0.0486795


def rot_z(angle):
    """Rotation matrices about z for an array of angles: (..., 3, 3)."""
    angle = np.asarray(angle, dtype=float)
    c, s = np.cos(angle), np.sin(angle)
    out = np.zeros(angle.shape + (3, 3))
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = c, -s, s, c
    out[..., 2, 2] = 1.0
    return out


def rot_x(angle):
    angle = np.asarray(angle, dtype=float)
    c, s = np.cos(angle), np.sin(angle)
    out = np.zeros(angle.shape + (3, 3))
    out[..., 0, 0] = 1.0
    out[..., 1, 1], out[..., 1, 2], out[..., 2, 1], out[..., 2, 2] = c, -s, s, c
    return out


def rot_y(angle):
    angle = np.asarray(angle, dtype=float)
    c, s = np.cos(angle), np.sin(angle)
    out = np.zeros(angle.shape + (3, 3))
    out[..., 1, 1] = 1.0
    out[..., 0, 0], out[..., 0, 2], out[..., 2, 0], out[..., 2, 2] = c, s, -s, c
    return out


def rpy_matrix(rpy):
    """URDF roll-pitch-yaw (fixed axes x, y, z) to a rotation matrix."""
    r, p, y = rpy
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def homogeneous(rotation=None, translation=None):
    matrix = np.eye(4)
    if rotation is not None:
        matrix[:3, :3] = rotation
    if translation is not None:
        matrix[:3, 3] = translation
    return matrix


BASE_TO_WORLD = homogeneous(rot_z(BASE_YAW_RAD), BASE_SHIFT_M)
GRIPPER_URDF_TO_SCENE = homogeneous(rot_z(GRIPPER_ROLL_OFFSET_RAD))


def matrix_to_quat_wxyz(rotation):
    """Rotation matrix to a unit quaternion (w, x, y, z) with w >= 0."""
    m = np.asarray(rotation, dtype=float)
    trace = np.trace(m)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = np.zeros(4)
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.asarray(q, dtype=float)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_wxyz_to_matrix(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


class URDFModel:
    """Batched SO-101 forward kinematics in the scene's world frame.

    All methods take joint angles ``q`` with shape (..., 5) in radians, ordered as
    ``JOINT_NAMES``, and broadcast over the leading dimensions.
    """

    def __init__(self, urdf_path=URDF_PATH, base_to_world=BASE_TO_WORLD,
                 gripper_urdf_to_scene=GRIPPER_URDF_TO_SCENE, tip_offset=TIP_OFFSET_M):
        root = ET.parse(urdf_path).getroot()
        joints = {}
        for joint in root.findall("joint"):
            origin = joint.find("origin")
            xyz = np.array(origin.get("xyz", "0 0 0").split(), dtype=float)
            rpy = np.array(origin.get("rpy", "0 0 0").split(), dtype=float)
            limit = joint.find("limit")
            joints[joint.get("name")] = {
                "parent": joint.find("parent").get("link"),
                "child": joint.find("child").get("link"),
                "origin": homogeneous(rpy_matrix(rpy), xyz),
                "axis": np.array(joint.find("axis").get("xyz").split(), dtype=float),
                "limits": (float(limit.get("lower")), float(limit.get("upper"))) if limit is not None else None,
            }
        for name, parent, child in zip(JOINT_NAMES, LINK_NAMES, LINK_NAMES[1:]):
            j = joints[name]
            if j["parent"] != parent or j["child"] != child or not np.allclose(j["axis"], [0, 0, 1]):
                raise ValueError(f"Unexpected URDF structure at joint {name}.")
        self.joint_origins = np.array([joints[name]["origin"] for name in JOINT_NAMES])
        self.joint_limits = np.array([joints[name]["limits"] for name in JOINT_NAMES])
        self.jaw_origin = joints["gripper"]["origin"]
        self.jaw_limits = joints["gripper"]["limits"]
        self.base_to_world = np.asarray(base_to_world, dtype=float)
        self.gripper_urdf_to_scene = np.asarray(gripper_urdf_to_scene, dtype=float)
        self.tip_offset = np.asarray(tip_offset, dtype=float)
        self.tip_in_gripper = homogeneous(None, self.tip_offset)

        self.collisions = {}
        for link in root.findall("link"):
            items = []
            for collision in link.findall("collision"):
                origin = collision.find("origin")
                mesh = collision.find("geometry/mesh")
                if mesh is None:
                    continue
                items.append((np.array(origin.get("xyz", "0 0 0").split(), dtype=float),
                              np.array(origin.get("rpy", "0 0 0").split(), dtype=float),
                              mesh.get("filename")))
            if items:
                self.collisions[link.get("name")] = items
        self._link_points = None

    # --- forward kinematics -------------------------------------------------

    def _frames(self, q):
        """Joint frames before rotation and link frames after it (world)."""
        q = np.asarray(q, dtype=float)
        if q.shape[-1] != 5:
            raise ValueError("Expected joint angles with a last dimension of 5.")
        lead = q.shape[:-1]
        transform = np.broadcast_to(self.base_to_world, lead + (4, 4))
        joint_frames, link_frames = [], [transform]
        for i in range(5):
            frame = transform @ self.joint_origins[i]
            spin = np.zeros(lead + (4, 4))
            spin[..., :3, :3] = rot_z(q[..., i])
            spin[..., 3, 3] = 1.0
            transform = frame @ spin
            joint_frames.append(frame)
            link_frames.append(transform)
        return joint_frames, link_frames

    def link_transforms(self, q, jaw=0.0):
        """World transforms of every URDF link (dict name -> (..., 4, 4))."""
        _, links = self._frames(q)
        out = dict(zip(LINK_NAMES, links))
        jaw_frame = links[-1] @ self.jaw_origin
        spin = np.zeros(jaw_frame.shape)
        spin[..., :3, :3] = rot_z(np.broadcast_to(jaw, jaw_frame.shape[:-2]))
        spin[..., 3, 3] = 1.0
        out[JAW_LINK] = jaw_frame @ spin
        return out

    def gripper_pose(self, q):
        """World transform of the scene's ``gripper`` link frame."""
        return self._frames(q)[1][-1] @ self.gripper_urdf_to_scene

    def tip_pose(self, q):
        """World transform at the tool tip, with the gripper's orientation."""
        return self.gripper_pose(q) @ self.tip_in_gripper

    def tip_position(self, q):
        return self.tip_pose(q)[..., :3, 3]

    def axes_origins(self, q):
        """World joint axes and origins, each (..., 5, 3)."""
        joint_frames, _ = self._frames(q)
        axes = np.stack([f[..., :3, 2] for f in joint_frames], axis=-2)
        origins = np.stack([f[..., :3, 3] for f in joint_frames], axis=-2)
        return axes, origins

    def position_jacobian(self, q):
        """d tip / d q, (..., 3, 5)."""
        axes, origins = self.axes_origins(q)
        tip = self.tip_position(q)
        return np.swapaxes(np.cross(axes, tip[..., None, :] - origins), -1, -2)

    # --- geometry used for collision checks ---------------------------------

    def link_points(self):
        """Collision point clouds in each link's URDF frame (dict name -> (N, 3))."""
        if self._link_points is None:
            if not LINK_POINTS_PATH.is_file():
                raise FileNotFoundError(f"{LINK_POINTS_PATH} is missing; run so101_urdf/make_link_points.py.")
            data = np.load(LINK_POINTS_PATH)
            self._link_points = {k: data[k].astype(float) for k in data.files if k != "voxel_m"}
            self.link_points_voxel_m = float(data["voxel_m"])
        return self._link_points

    def handle_points(self, spacing=0.002, exclude_tip_m=0.012):
        """Points on the scalpel handle axis in the scene gripper frame.

        The last ``exclude_tip_m`` before the tip are left out: the tip touches
        the skin by design, so it would always read as a collision.
        """
        top, tip = HANDLE_Z_RANGE_M
        z = np.arange(top, tip + exclude_tip_m, -spacing)
        xy = self.tip_offset[:2] * (z[:, None] - top) / (tip - top)
        return np.column_stack((xy, z))

    def world_points(self, q, jaw=0.0, include_handle=True, links=None):
        """Robot collision points in world for joint angles ``q`` of shape (5,).

        Returns (points (M, 3), labels (M,) of link names).
        """
        transforms = self.link_transforms(np.asarray(q, dtype=float), jaw)
        clouds = self.link_points()
        points, labels = [], []
        for name, cloud in clouds.items():
            if links is not None and name not in links:
                continue
            t = transforms[name]
            points.append(cloud @ t[:3, :3].T + t[:3, 3])
            labels.extend([name] * len(cloud))
        if include_handle and (links is None or "scalpel_handle" in links):
            g = self.gripper_pose(q)
            handle = self.handle_points()
            points.append(handle @ g[:3, :3].T + g[:3, 3])
            labels.extend(["scalpel_handle"] * len(handle))
        return np.vstack(points), np.array(labels)

    # --- arm plane -----------------------------------------------------------

    def pan_axis_xy(self):
        """World XY of the shoulder_pan axis (vertical)."""
        frame = self.base_to_world @ self.joint_origins[0]
        return frame[:2, 3].copy()

    def arm_plane_normal(self, points):
        """Horizontal unit normal of the arm plane that contains each world point.

        The handle is confined to the vertical plane through the pan axis and the
        wrist; for a tip at ``points`` this is (to 0.2 mm) the vertical plane
        through the pan axis and the point.
        """
        radial = np.asarray(points, dtype=float)[..., :2] - self.pan_axis_xy()
        radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
        return np.stack((-radial[..., 1], radial[..., 0], np.zeros(radial.shape[:-1])), axis=-1)


# --- blade frame and metrics -------------------------------------------------


def blade_axes(gripper_rotation, mount_angle):
    """Handle axis ``h`` and edge direction ``e`` in world, each (..., 3)."""
    rotation = np.asarray(gripper_rotation, dtype=float)
    h = rotation @ HANDLE_AXIS_GRIPPER
    c = np.asarray(mount_angle, dtype=float)
    local = np.stack((np.cos(c), np.sin(c), np.zeros_like(c)), axis=-1)
    e = np.einsum("...ij,...j->...i", rotation, np.broadcast_to(local, rotation.shape[:-2] + (3,)))
    return h, e


def skin_frame(normal, tangent):
    """Orthonormal (n, t, b): outward normal, tangent projected into the skin plane, b = n x t."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    t = np.asarray(tangent, dtype=float)
    t = t - np.sum(t * n, axis=-1, keepdims=True) * n
    t = t / np.linalg.norm(t, axis=-1, keepdims=True)
    return n, t, np.cross(n, t)


def blade_metrics(h, e, normal, tangent):
    """Blade angles in radians (see the module docstring). Arrays broadcast."""
    n, t, b = skin_frame(normal, tangent)
    h = np.asarray(h, dtype=float)
    e = np.asarray(e, dtype=float)
    dot = lambda u, v: np.sum(u * v, axis=-1)  # noqa: E731
    e_skin = e - dot(e, n)[..., None] * n
    yaw = np.arctan2(dot(e_skin, b), dot(e_skin, t))
    return {
        "bevel": np.arcsin(np.clip(dot(h, b), -1, 1)),
        "lean": np.arcsin(np.clip(dot(h, t), -1, 1)),
        "tilt": np.arccos(np.clip(-dot(h, n), -1, 1)),
        "edge_angle": np.arccos(np.clip(dot(e, t), -1, 1)),
        "edge_yaw": yaw,
        "edge_leading": np.abs(yaw) < np.pi / 2,
    }


def roll_for_edge(model, q, tangent, mount_angle):
    """Wrist roll that turns the edge onto ``tangent`` (projected normal to the handle).

    Keeps the other joints and returns the roll nearest to ``q[..., 4]`` (the
    change is wrapped to [-pi, pi)), so following it along a stroke stays
    continuous.
    """
    q = np.asarray(q, dtype=float)
    rotation = model.gripper_pose(q)[..., :3, :3]
    local = np.einsum("...ji,...j->...i", rotation, np.asarray(tangent, dtype=float))
    target = np.arctan2(local[..., 1], local[..., 0])
    return q[..., 4] + wrap_angle(target - mount_angle)


class PlanarArm:
    """Closed-form IK of the three parallel joints (shoulder_lift, elbow_flex, wrist_flex).

    Works in the arm plane: ``rho`` is the horizontal distance of the tip from
    the pan axis, ``z`` its world height and ``phi`` the handle direction in
    that plane (``h = cos(phi) * radial + sin(phi) * up``, ``radial`` pointing
    away from the pan axis). Wrist roll is taken as 0, so the tool tip's 2.3 mm
    offset from the roll axis is ignored; use it for screening and IK seeds.
    """

    def __init__(self, model):
        self.model = model
        q0 = np.zeros(5)
        _, links = model._frames(q0)
        joint_frames, _ = model._frames(q0)
        pan = model.pan_axis_xy()
        # at pan = 0 the arm reaches along the tip's horizontal direction
        tip = model.tip_position(q0)
        radial = np.r_[tip[:2] - pan, 0.0]
        radial /= np.linalg.norm(radial)
        self.radial0 = radial

        def planar(x):
            return np.array([(x[:2] - pan) @ radial[:2], x[2]])

        lift, elbow, flex = (joint_frames[i][:3, 3] for i in (1, 2, 3))
        h = -model.gripper_pose(q0)[:3, 2]
        self.L = planar(lift)
        self.e0 = planar(elbow) - self.L
        self.f0 = planar(flex) - planar(elbow)
        self.t0 = planar(tip) - planar(flex)
        self.h0 = np.arctan2(h[2], h[:2] @ radial[:2])
        axis = joint_frames[1][:3, 2]  # lift axis; rotation sense in the (radial, up) plane
        self.sigma = float(np.sign(np.cross(radial, [0, 0, 1]) @ axis))
        self.limits = model.joint_limits[1:4]

    @staticmethod
    def _rot(angle, v):
        c, s = np.cos(angle), np.sin(angle)
        return np.stack((c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]), axis=-1)

    def ik(self, rho, z, phi):
        """Return joints (..., 2, 3) for both elbow branches and their limit margins (..., 2) in rad.

        The margin is the smallest distance of the three joints from their limits;
        it is negative when a limit is exceeded and -inf when out of reach.
        """
        sg = self.sigma
        theta = np.asarray(phi, dtype=float) - self.h0  # sigma * (lift + elbow + flex)
        c, s = np.cos(theta), np.sin(theta)
        fx = rho - (c * self.t0[0] - s * self.t0[1]) - self.L[0]
        fz = z - (s * self.t0[0] + c * self.t0[1]) - self.L[1]
        a, b = np.linalg.norm(self.e0), np.linalg.norm(self.f0)
        cos_g = (fx * fx + fz * fz - a * a - b * b) / (2 * a * b)
        reachable = np.abs(cos_g) <= 1
        gamma0 = np.arccos(np.clip(cos_g, -1, 1))
        ang_e, ang_f = np.arctan2(self.e0[1], self.e0[0]), np.arctan2(self.f0[1], self.f0[0])
        ang_d = np.arctan2(fz, fx)
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        out, margins = [], []
        for gamma in (gamma0, -gamma0):
            elbow = wrap_angle(sg * (gamma - ang_f + ang_e))
            lift = wrap_angle(sg * (ang_d - ang_e - np.arctan2(b * np.sin(gamma), a + b * np.cos(gamma))))
            flex = wrap_angle(sg * theta - lift - elbow)
            margin = np.minimum(np.minimum(np.minimum(lift - lo[0], hi[0] - lift),
                                           np.minimum(elbow - lo[1], hi[1] - elbow)),
                                np.minimum(flex - lo[2], hi[2] - flex))
            out.append(np.stack((lift, elbow, flex), axis=-1))
            margins.append(np.where(reachable, margin, -np.inf))
        return np.stack(out, axis=-2), np.stack(margins, axis=-1)

    def branch_of(self, q):
        """Elbow branch (0 or 1, as ordered by ``ik``) of joint vectors (..., 5)."""
        ang_e, ang_f = np.arctan2(self.e0[1], self.e0[0]), np.arctan2(self.f0[1], self.f0[0])
        gamma = wrap_angle(self.sigma * np.asarray(q)[..., 2] + ang_f - ang_e)
        return (gamma < 0).astype(int)

    def pan_for(self, points):
        """shoulder_pan angle that turns the arm plane onto world points (tip in front of the pan axis)."""
        d = np.asarray(points, dtype=float)[..., :2] - self.model.pan_axis_xy()
        r0 = self.radial0
        # the pan axis points down (-z), so a positive pan angle turns the arm clockwise seen from above
        return -np.arctan2(r0[0] * d[..., 1] - r0[1] * d[..., 0], r0[0] * d[..., 0] + r0[1] * d[..., 1])

    def seed(self, points, phi, branch):
        """Full 5-joint seeds (roll 0) for world tip points and in-plane handle angles."""
        points = np.asarray(points, dtype=float)
        rho = np.linalg.norm(points[..., :2] - self.model.pan_axis_xy(), axis=-1)
        joints, margin = self.ik(rho, points[..., 2], phi)
        pick = np.take_along_axis(joints, np.asarray(branch)[..., None, None] * np.ones(joints.shape[:-2] + (1, 3),
                                                                                         dtype=int), axis=-2)[..., 0, :]
        q = np.zeros(points.shape[:-1] + (5,))
        q[..., 0] = self.pan_for(points)
        q[..., 1:4] = pick
        return q
