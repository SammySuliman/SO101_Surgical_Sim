"""Precompute the two-stroke stage-A reference from a hand placement.

Run from the repo root (numpy + scipy; no USD needed):
  python rl/make_stage_a_path.py [--placement util/mpcc_data/placement_current.json] [--out rl/stage_a_path.npz]

Everything is in the world frame = robot base frame = Isaac Lab env-local frame (metres).
The hand pose comes from the placement JSON (``util/plan_placement.py``), not from a
hard-coded HandFrame offset. Both strokes run from apex A to apex B.

Keys (k = stroke 0 or 1, N samples per stroke, ~0.18 mm apart):
  surface (2,N,3)  contour points on the skin
  normal  (2,N,3)  outward skin normals
  heading (2,N,3)  blade heading = direction of travel (chord over the placement's heading window)
  target  (2,N,3)  surface + LIFT * normal (stage A traces 2 mm above the skin)
  joints  (2,N,5)  planner joints along each stroke (tip ON the skin, blade square, edge leading)
  u (N,), s (2,N)  stroke progress 0..1 and contour parameter
  length_m (2,), mount_angle_rad (), lift_m (), bevel_limit_rad (), hand_to_world (4,4)
  placement_json   the placement file's text, for traceability
  start_joints (2,K,5)  K perturbed start configurations per stroke: the tip up to START_POS_MM off the
                   stroke's first skin point along the path and sideways, 0..START_NORMAL_MM above the skin, and
                   the blade up to START_ANGLE_DEG off in bevel and edge yaw (exact, by Newton steps
                   on the FK). The env starts each episode from one of them (start_noise in the cfg).
  start_offsets (2,K,5)  the achieved [along, sideways, normal (m), bevel, edge yaw (rad)] of each

The v1 single-lap file is kept as rl/legacy/stage_a_path_v1.npz for the original task.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "util"))
from blade_frame import URDFModel, blade_axes, blade_metrics  # noqa: E402
from contour_reference import ContourReference, StrokeReference  # noqa: E402
from hand_geometry import HandGeometry  # noqa: E402

LIFT = 0.002
SPACING = 0.00018
START_COUNT = 256  # perturbed start configurations per stroke
START_POS_MM = 1.0  # max start offset of the tip along the path and sideways [mm]
START_NORMAL_MM = 1.0  # start 0..1 mm ABOVE the skin (never in it), whatever the target height:
                       # stage A aims 2 mm above the skin, stage B lowers the aim to the skin
START_ANGLE_DEG = 3.0  # max start offset of bevel and of edge yaw [deg]


def start_features(model, q, mount, normal, heading):
    """[tip x, y, z (m), bevel, edge yaw (rad)] for joint vectors q (M,5) at one path sample."""
    g = model.gripper_pose(q)
    h, e = blade_axes(g[:, :3, :3], mount)
    m = blade_metrics(h, e, normal[None], heading[None])
    return np.column_stack([model.tip_position(q), m["bevel"], m["edge_yaw"]])


def perturbed_starts(model, q0, mount, normal, heading, surface, rng, count=START_COUNT):
    """``count`` start configurations near q0 with random tip and blade offsets (see START_*)."""
    n = normal / np.linalg.norm(normal)
    t = heading - heading @ n * n
    t /= np.linalg.norm(t)
    b = np.cross(n, t)
    frame = np.stack([t, b, n])  # rows: along, sideways, normal
    f0 = start_features(model, q0[None], mount, normal, heading)[0]
    lim = np.array([START_POS_MM / 1000, START_POS_MM / 1000, START_NORMAL_MM / 1000,
                    np.deg2rad(START_ANGLE_DEG), np.deg2rad(START_ANGLE_DEG)])
    joints, offsets = [], []
    for _ in range(count):
        off = rng.uniform(-1, 1, 5) * lim
        off[2] = rng.uniform(0, 1) * lim[2]  # above the skin only
        want = np.concatenate([surface + off[:3] @ frame, f0[3:] + off[3:]])
        q = q0.copy()
        for _ in range(8):  # Newton steps with a finite-difference Jacobian
            err = want - start_features(model, q[None], mount, normal, heading)[0]
            if np.abs(err[:3]).max() < 1e-6 and np.abs(err[3:]).max() < 1e-5:
                break
            eps = 1e-6
            qs = np.vstack([q + eps * np.eye(5)[j] for j in range(5)])
            jac = ((start_features(model, qs, mount, normal, heading) -
                    start_features(model, q[None], mount, normal, heading)) / eps).T
            q = q + np.linalg.solve(jac, err)
        got = start_features(model, q[None], mount, normal, heading)[0]
        joints.append(q)
        offsets.append(np.concatenate([(got[:3] - surface) @ frame.T, got[3:] - f0[3:]]))
    return np.array(joints), np.array(offsets)


def build(placement_path, spacing=SPACING, lift=LIFT, *, include_starts=True):
    placement = json.loads(Path(placement_path).read_text(encoding="utf-8"))
    contour = ContourReference.from_json(ROOT / placement["contour"]["file"]
                                         if not Path(placement["contour"]["file"]).is_absolute()
                                         else placement["contour"]["file"])
    hand = HandGeometry.load()
    model = URDFModel()
    matrix = np.array(placement["hand_frame"]["matrix"])
    rot, origin = matrix[:3, :3], matrix[:3, 3]
    window = placement["blade_heading"]["window_m"]
    mount = np.deg2rad(placement["blade"]["mounting_angle_deg"])
    strokes = [StrokeReference(contour, s["s_start"], s["s_end"], s["direction"]) for s in placement["strokes"]]
    count = int(np.ceil(max(s.length_m() for s in strokes) / spacing)) + 1
    u = np.linspace(0, 1, count)
    out = {k: [] for k in ("surface", "normal", "heading", "target", "joints", "s")}
    for stroke, entry in zip(strokes, placement["strokes"]):
        p = stroke.position(u)
        n = hand.skin_normals(p)
        surface = p @ rot.T + origin
        normal = n @ rot.T
        heading = stroke.heading(u, window) @ rot.T
        traj = entry["trajectory"]
        joints = CubicSpline(traj["u"], np.array(traj["joints_rad"]), axis=0)(u)
        out["surface"].append(surface)
        out["normal"].append(normal)
        out["heading"].append(heading)
        out["target"].append(surface + lift * normal)
        out["joints"].append(joints)
        out["s"].append(stroke.s_of_u(u))
    data = {k: np.array(v) for k, v in out.items()}
    if include_starts:
        rng = np.random.default_rng(0)
        starts = [perturbed_starts(model, data["joints"][k][0], mount, data["normal"][k][0], data["heading"][k][0],
                                   data["surface"][k][0], rng) for k in range(2)]
        data["start_joints"] = np.stack([j for j, _ in starts])
        data["start_offsets"] = np.stack([o for _, o in starts])
    data.update(u=u, length_m=np.array([s.length_m() for s in strokes]), mount_angle_rad=np.array(mount),
                lift_m=np.array(lift), bevel_limit_rad=np.deg2rad(placement["limits"]["bevel_deg"]),
                hand_to_world=matrix, placement_json=np.array(Path(placement_path).read_text(encoding="utf-8")))

    # report the reset state the env will see
    for k in range(2):
        q = data["joints"][k]
        g = model.gripper_pose(q)
        h, e = blade_axes(g[:, :3, :3], mount)
        m = blade_metrics(h, e, data["normal"][k], data["heading"][k])
        tip_err = np.linalg.norm(model.tip_position(q) - data["surface"][k], axis=1)
        print(f"stroke {k + 1}: {count} samples, {1000 * data['length_m'][k]:.1f} mm; "
              f"start tip-to-contour {1000 * tip_err[0]:.4f} mm (max {1000 * tip_err.max():.3f}); "
              f"start bevel {np.rad2deg(m['bevel'][0]):+.2f} deg, lean {np.rad2deg(m['lean'][0]):+.2f} deg, "
              f"edge yaw {np.rad2deg(m['edge_yaw'][0]):+.2f} deg, leading {bool(m['edge_leading'][0])}; "
              f"max |bevel| along stroke {np.rad2deg(np.abs(m['bevel']).max()):.2f} deg")
        if include_starts:
            off = data["start_offsets"][k]
            print(f"  {len(off)} perturbed starts: tip offset up to {1000 * np.linalg.norm(off[:, :3], axis=1).max():.2f} mm "
                  f"(normal {1000 * off[:, 2].min():+.2f}..{1000 * off[:, 2].max():+.2f} mm), bevel up to "
                  f"{np.rad2deg(np.abs(off[:, 3]).max()):.2f} deg, edge yaw up to {np.rad2deg(np.abs(off[:, 4]).max()):.2f} deg")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--placement", type=Path, default=ROOT / "util/mpcc_data/placement_current.json")
    parser.add_argument("--out", type=Path, default=ROOT / "rl/stage_a_path.npz")
    args = parser.parse_args()
    data = build(args.placement)
    np.savez(args.out, **data)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
