"""Shared headless Isaac Sim runner for MPCC and the PPO port (M14, P10, E1, E7).

One standalone Isaac Sim app opens the surgical scene (so101_surgical_sim.usd: the scene's SO-101, its
authored drives, gravity on, the scalpel, the hand), places the hand, runs CPU PhysX at --physics-hz and
evaluates one controller over a batch of stroke episodes, logging through eval/eval_logger.py.

Every episode (both controllers, docs/EVALUATION.md):
* HandFrame at the shape's planned pose (the path file's hand_to_world; S3 = mix_c's own placement);
* arm joints at the start configuration (S1/S3/S4: the planner's joints at apex A; S2: a perturbed start
  from eval/starts/<shape>_s2.npz), gripper at Isaac Lab's default 0.2555 rad, zero velocity, joint
  targets = joints + tau_g / k so the arm starts at rest under gravity (as the PPO training reset);
* the shared StrokeTracker (eval/common.py) ticks every 20 ms; the episode ends when the stroke is done
  (tip within 2 indices of the end and the 3 mm/s reference within 3) or after 20 s, or when a controller
  aborts (MPCC with --mpcc-hand-motion abort when the hand moves);
* S4: the hand moves along --hand-motion (eval/profiles/*.json) during the episode.

Usage (Isaac Lab venv python):
    python eval/sim_runner.py --controller mpcc --scenario S1 --depth A --out results/eval/S1/mpcc_A.csv
    python eval/sim_runner.py --controller ppo --policy <exported/policy.pt> --scenario S2 --depth B \
        --starts 0:64 --safety --out results/eval/S2/ppo_safe_B_0.csv
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "util"))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--controller", choices=("mpcc", "ppo", "hold"), required=True)
    p.add_argument("--scenario", choices=("S1", "S2", "S3", "S4"), required=True)
    p.add_argument("--depth", choices=("A", "B", "stageA"), required=True)
    p.add_argument("--shape", default=None, help="path file stem (default: mix_c for S3, stage_a_path otherwise)")
    p.add_argument("--strokes", type=int, nargs="+", default=[1, 2])
    p.add_argument("--starts", default=None, help="S2 start ids a:b (default all in the start file)")
    p.add_argument("--repeats", type=int, default=1, help="episodes per start (determinism check)")
    p.add_argument("--hand-motion", type=Path, default=HERE / "profiles" / "s4_hand_motion.json")
    p.add_argument("--physics-hz", type=float, default=100.0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--notes", default="")
    # viewing / recording (no effect on the controllers or the logged results)
    p.add_argument("--viewer", action="store_true", help="open the Isaac Sim window and render while running")
    p.add_argument("--realtime", action="store_true", help="with --viewer: pace the run to wall-clock time")
    p.add_argument("--record", type=Path, default=None,
                   help="save viewport frames here (implies --viewer) and encode <dir>.mp4 with ffmpeg")
    p.add_argument("--fps", type=float, default=30.0, help="render / record rate in simulated time")
    p.add_argument("--camera", default=None,
                   help="eye_x,eye_y,eye_z,target_x,target_y,target_z [m]; default: wrist, scalpel and hand")
    p.add_argument("--trace", action="store_true", help="with --viewer: draw the tip trajectory (debug draw)")
    p.add_argument("--label", default=None, help="with --record: caption burned into the video (top left)")
    p.add_argument("--camera-side", type=float, default=-1.0, help="default camera: -1 / +1 picks the side")
    p.add_argument("--camera-distance", type=float, default=1.0, help="default camera: distance scale (2 = wider)")
    # PPO
    p.add_argument("--policy", type=Path)
    p.add_argument("--safety", action="store_true")
    p.add_argument("--controller-name", default=None,
                   help="label in the logs instead of the default (e.g. ppo_safetrained for the filter-trained policy)")
    p.add_argument("--action-scale", type=float, default=0.0058)
    # Separate simulation candidate; benchmark defaults stay unchanged.
    p.add_argument('--hardware-candidate', action='store_true')
    p.add_argument("--saved-transfer-path", action="store_true",
                   help="use the same saved two-stroke path as the Script Editor launcher")
    p.add_argument("--transfer-approach", action="store_true",
                   help="Simulate a bounded zero-to-start approach before stroke 1")
    p.add_argument('--hardware-speed-scale', type=float, default=.25)
    p.add_argument('--hardware-qdot', type=float, default=.25)
    p.add_argument('--hardware-qdd', type=float, default=.5)
    # MPCC
    p.add_argument("--period", type=float, default=0.1)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--qdot-max", type=float, default=1.5)
    p.add_argument("--rate-factor", type=float, default=1.0, help="progress bound as a multiple of 1/T_stroke")
    p.add_argument("--w-lag", type=float, default=0.5)
    p.add_argument("--w-posture", type=float, default=0.2)
    p.add_argument("--w-input", type=float, default=0.4)
    p.add_argument("--w-progress", type=float, default=0.08)
    p.add_argument("--w-band", type=float, default=1.0)
    p.add_argument("--no-depth", action="store_true", help="MPCC without the depth cap rows (ablation)")
    p.add_argument("--no-blade", action="store_true", help="MPCC without the blade rows (ablation)")
    p.add_argument("--depth-a-target", choices=("mid", "surface"), default="mid",
                   help="MPCC Depth A reference: 0.0472 mm into the skin like PPO (mid) or on it")
    p.add_argument("--mpcc-hand-motion", choices=("abort", "track"), default="abort")
    p.add_argument("--mpcc-feedback", choices=("measured", "nominal"), default="measured",
                   help="start each solve from the measured joints (original) or from the commanded plan")
    p.add_argument("--mpcc-damping", type=float, default=None,
                   help="inner-loop damping ratio zeta through the position target (off by default)")
    p.add_argument("--mpcc-ki", type=float, default=0.5, help="integral sag-correction rate [1/s] (original 2.4: unstable here)")
    p.add_argument("--mpcc-gravity", choices=("integral", "ff"), default="ff",
                   help="sag handling: the original integral correction (started at tau_g/k), or gravity "
                        "feed-forward tau_g(q)/k each physics step plus the integral on the residual")
    p.add_argument("--settle", type=float, default=2.0, help="hold time before each episode [s] (both controllers)")
    # integration branch (docs/EVALUATION.md, "Shared scalpel and tissue"): the defaults are the shared scalpel and
    # the tissue force; --scalpel scene --tissue off reproduce the runs made before them
    p.add_argument("--scalpel", choices=("shared", "scene"), default="shared",
                   help="shared: PPO's stand-in scalpel (rl/so101_incision/scalpel_tissue.py) for MPCC's depth rows, "
                        "the drawn scalpel and the logged label; scene: the scene's scalpel mesh (old runs)")
    p.add_argument("--tissue", choices=("on", "off"), default="on", help="tissue resistance on the tool tip")
    p.add_argument("--tissue-factor", type=float, default=1.0, help="tissue strength (1 = tissue_params.json)")
    p.add_argument("--tissue-params", type=Path, default=None, help="tissue parameter file (default: the shared one)")
    p.add_argument("--mpcc-tissue", choices=("ff", "none"), default="ff",
                   help="ff: MPCC offsets its joint targets by -J^T F_expected / k (the tissue model's force on plan), "
                        "as it does for gravity; none: it only sees the force through its measured joints")
    p.add_argument("--physics-settings", choices=("isaaclab", "scene"), default="isaaclab",
                   help="PhysX scene solver settings: Isaac Lab's PhysxCfg defaults (as PPO trained) or the scene "
                        "USD's unauthored defaults (external forces once per step: noisy TGS joint velocities)")
    return p.parse_args(argv)


def align_physics_scene(stage):
    """Write Isaac Lab's PhysxCfg defaults (isaaclab_physx/physics/physx_manager_cfg.py, as applied by
    physx_manager.py) onto /PhysicsScene, so the evaluation scene solves the robot exactly as PPO's training
    simulator did. The scene USD authors none of them. The one that matters: TGS with external forces
    (gravity) applied once per step instead of every position iteration reports phantom joint velocities on
    a static arm (-0.09 rad/s shoulder lift, -0.15 rad/s elbow) and kicks the arm after a reset."""
    from pxr import PhysxSchema

    prim = stage.GetPrimAtPath("/PhysicsScene")
    api = PhysxSchema.PhysxSceneAPI.Apply(prim)
    api.CreateSolverTypeAttr().Set("TGS")
    api.CreateEnableExternalForcesEveryIterationAttr().Set(True)
    api.CreateEnableStabilizationAttr().Set(False)
    api.CreateEnableCCDAttr().Set(False)
    api.CreateEnableEnhancedDeterminismAttr().Set(False)
    api.CreateMinPositionIterationCountAttr().Set(1)
    api.CreateMaxPositionIterationCountAttr().Set(255)
    api.CreateMinVelocityIterationCountAttr().Set(0)
    api.CreateMaxVelocityIterationCountAttr().Set(255)
    api.CreateBounceThresholdAttr().Set(0.5)
    api.CreateFrictionOffsetThresholdAttr().Set(0.04)
    api.CreateFrictionCorrelationDistanceAttr().Set(0.025)
    print("[runner] physics scene: Isaac Lab PhysxCfg defaults (TGS, external forces every iteration)", flush=True)


def use_shared_scalpel(stage, robot_path, triangles):
    """Swap the scene's scalpel (gripper/ScalpelMount, a handle mounted ~85 deg off the virtual blade) for the
    shared stand-in scalpel (blade + handle along the virtual blade), as a visual-only mesh on the gripper link.
    Nothing in the scene collides with it; depth is geometric (MPCC's rows, the analysis)."""
    import numpy as np
    from pxr import Gf, UsdGeom, Vt

    mount = stage.GetPrimAtPath(robot_path.AppendPath("gripper/ScalpelMount"))
    if mount:
        mount.SetActive(False)
    mesh = UsdGeom.Mesh.Define(stage, robot_path.AppendPath("gripper/SharedScalpel"))
    pts = np.asarray(triangles, dtype=float).reshape(-1, 3)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(triangles)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(len(pts)))))
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.75, 0.75, 0.8)]))
    print(f"[runner] scalpel: shared stand-in ({len(triangles)} triangles); scene ScalpelMount deactivated", flush=True)


class Viewer:
    """Render the Isaac Sim viewport while the runner steps physics itself (RenderingManager.render() updates
    the app without stepping physics), optionally pacing to wall-clock time and saving frames for a video."""

    def __init__(self, app, args, hand_to_world, strokes):
        import numpy as np
        from isaacsim.core.rendering_manager import RenderingManager, ViewportManager

        self.app, self.args, self.np = app, args, np
        self.rm = RenderingManager
        self.period = 1.0 / args.fps
        self.next_t = 0.0
        self.frame = 0
        self.wall0 = None
        self.trace = []
        if args.camera:
            v = [float(x) for x in args.camera.split(",")]
            eye, target = v[:3], v[3:]
        else:  # look at the back of the hand (the contour) along the skin normal, from slightly above
            pts = np.vstack([p.surface for p in strokes])
            centre_h = 0.5 * (pts.min(0) + pts.max(0))
            normal_h = np.mean(np.vstack([p.normal for p in strokes]), axis=0)
            normal_h /= np.linalg.norm(normal_h)
            centre = hand_to_world[:3, :3] @ centre_h + hand_to_world[:3, 3]
            normal = hand_to_world[:3, :3] @ normal_h
            side = np.cross([0.0, 0.0, 1.0], normal)
            side /= np.linalg.norm(side)  # horizontal, across the arm's approach (the arm comes along the normal)
            target = centre.tolist()
            r = args.camera_distance
            eye = (centre + r * (0.10 * normal + args.camera_side * 0.13 * side + np.array([0.0, 0.0, 0.02]))).tolist()
        self.eye, self.target, self.vm = eye, target, ViewportManager
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=eye, target=target)
        self.draw = None
        if args.trace:
            try:
                from isaacsim.util.debug_draw import _debug_draw

                self.draw = _debug_draw.acquire_debug_draw_interface()
            except Exception as exc:  # noqa: BLE001
                print(f"[runner] no debug draw ({exc}); tip trace off", flush=True)
        if args.record is not None:
            args.record.mkdir(parents=True, exist_ok=True)
            for old in args.record.glob("frame_*.png"):
                old.unlink()
            from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

            self.viewport, self.capture = get_active_viewport(), capture_viewport_to_file
        for _ in range(30):  # let the window and the first frames come up
            self.rm.render()

    def render(self, tip):
        # re-apply the camera every frame: mouse input on the window must not move a recording
        self.vm.set_camera_view("/OmniverseKit_Persp", eye=self.eye, target=self.target)
        if self.draw is not None and tip is not None:
            self.trace.append(tuple(float(x) for x in tip))
            if len(self.trace) > 1:
                self.draw.draw_lines([self.trace[-2]], [self.trace[-1]], [(1.0, 0.1, 0.1, 1.0)], [4.0])
        self.rm.render()

    def tick(self, t, tip):
        import time

        if t + 1e-9 < self.next_t:
            return
        self.next_t += self.period
        self.render(tip)
        if self.args.record is not None:
            self.capture(self.viewport, str(self.args.record / f"frame_{self.frame:05d}.png"))
            self.frame += 1
        if self.args.realtime:
            if self.wall0 is None:
                self.wall0 = time.perf_counter() - t
            lag = (self.wall0 + t) - time.perf_counter()
            if lag > 0:
                time.sleep(lag)

    def end_episode(self):
        self.next_t = 0.0
        self.wall0 = None
        for _ in range(int(self.args.fps)):  # hold the last frame (with the trace) for 1 s
            self.render(None)
            if self.args.record is not None:
                self.capture(self.viewport, str(self.args.record / f"frame_{self.frame:05d}.png"))
                self.frame += 1
        if self.draw is not None:
            self.trace.clear()
            self.draw.clear_lines()

    def close(self):
        import shutil
        import subprocess

        for _ in range(20):  # flush pending captures
            self.rm.render()
        if self.args.record is None:
            return
        ffmpeg = shutil.which("ffmpeg") or "C:/ffmpeg-7.1.1-full_build/bin/ffmpeg.exe"
        out = self.args.record.with_suffix(".mp4")
        vf = []
        if self.args.label:  # drawtext reads the caption from a file (no escaping of ':' or quotes needed)
            label_file = self.args.record / "label.txt"
            label_file.write_text(self.args.label, encoding="utf-8")
            esc = lambda p: str(p).replace("\\", "/").replace(":", "\\:")  # noqa: E731
            vf = ["-vf", f"drawtext=fontfile='{esc('C:/Windows/Fonts/arialbd.ttf')}':textfile='{esc(label_file)}':"
                         "fontsize=40:fontcolor=white:box=1:boxcolor=0x57068C@0.85:boxborderw=18:x=40:y=40"]
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(self.args.fps), "-i",
               str(self.args.record / "frame_%05d.png"), *vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
               str(out)]
        code = subprocess.call(cmd)
        print(f"[runner] video {'written' if code == 0 else 'FAILED'}: {out} ({self.frame} frames)", flush=True)


def main():
    args = parse()
    path_file = REPO / "util" / "candidate_surface_path.npz" if args.saved_transfer_path else None
    if path_file is not None:
        if not args.transfer_approach or args.shape not in (None, "surface_path"):
            raise SystemExit("--saved-transfer-path requires --transfer-approach and the surface_path shape.")
        if not path_file.is_file():
            raise SystemExit(f"Missing saved transfer path: {path_file}")
        args.shape = "surface_path"
    from isaacsim import SimulationApp

    show = args.viewer or args.record is not None
    app = SimulationApp({"headless": not show, "width": 1920, "height": 1080} if show else {"headless": True})
    try:
        for _ in run_steps(args, app, path_file=path_file):
            pass
    finally:
        app.close()


def run_steps(args, app=None, *, stage=None, edit_layer=None, cleanup=None, path_file=None):
    """Run the shared benchmark. In Kit, yield at physics-step boundaries."""
    from hardware_limits import approach_samples, candidate_settings
    speed_scale, command_guard = candidate_settings(args)
    if args.transfer_approach and (command_guard is None or args.depth != "A" or args.no_depth
                                  or args.strokes != [1, 2] or args.repeats != 1):
        raise ValueError("The transfer approach requires the candidate, Depth A, and one run of strokes 1 and 2.")
    if command_guard is not None:
        print(f"[hardware candidate] Bounded command ramp active "
              f"(velocity {args.hardware_qdot:g} rad/s, acceleration {args.hardware_qdd:g} rad/s²).",
              flush=True)
    embedded = stage is not None
    show = not embedded and (args.viewer or args.record is not None)
    import numpy as np
    import omni.physics.tensors as tensors
    import omni.usd
    from pxr import Gf, Usd, UsdGeom

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.simulation_manager import SimulationManager

    from common import (DEFAULT_JOINT_POS, DEPTH_SPECS, EPISODE_S, JOINTS, TARGET_SPEED_M_S, TIP_OFFSET, HandMotion,
                        StrokeTracker, load_strokes, matrix_to_quat_wxyz, quat_wxyz_to_matrix)
    from controllers import HoldController, MPCCController, PPOController
    from eval_logger import EvalLogger

    sys.path.insert(0, str(REPO / "rl" / "so101_incision"))
    import scalpel_tissue  # the shared scalpel and tissue model (no Isaac Lab imports)

    tissue_params = scalpel_tissue.load_params(args.tissue_params)
    tissue_factor = args.tissue_factor if args.tissue == "on" else 0.0
    print(f"[runner] scalpel {args.scalpel}; tissue {args.tissue} (factor {tissue_factor}): {tissue_params}", flush=True)

    shape = args.shape or ("mix_c" if args.scenario == "S3" else "stage_a_path")
    strokes = load_strokes(shape, path_file)
    spec = DEPTH_SPECS[args.depth]
    if args.transfer_approach:
        spec = replace(spec, band_high=0.005)
    hand_to_world0 = strokes[0].hand_to_world

    if not embedded:
        stage_utils.open_stage(str(REPO / "so101_surgical_sim.usd"))
        while stage_utils.is_stage_loading():
            app.update()
        stage = omni.usd.get_context().get_stage()
    edit_target = edit_layer if embedded else stage.GetEditTarget()
    hand_xform = UsdGeom.Xformable(stage.GetPrimAtPath("/World/HandFrame"))
    with Usd.EditContext(stage, edit_target):
        hand_xform.ClearXformOpOrder()
        if embedded:
            hand_op = hand_xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "twoStrokeDemo")
        else:
            hand_prim = hand_xform.GetPrim()
            for name in hand_prim.GetPropertyNames():
                if name.startswith("xformOp:"):
                    hand_prim.RemoveProperty(name)
            hand_op = hand_xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)

    def set_hand(m):
        with Usd.EditContext(stage, edit_target):
            hand_op.Set(Gf.Matrix4d(m.T.tolist()))

    set_hand(hand_to_world0)
    if embedded and args.transfer_approach:
        colors = {1: Gf.Vec3f(0.05, 0.8, 1.0), 2: Gf.Vec3f(1.0, 0.38, 0.04)}
        width = 0.0012
        with Usd.EditContext(stage, edit_target):
            for stroke_no in args.strokes:
                stroke = strokes[stroke_no - 1]
                # Raise the display line slightly above the mesh to keep it visible.
                points = stroke.surface + 0.001 * stroke.normal
                curve = UsdGeom.BasisCurves.Define(
                    stage, f"/World/HandFrame/MPCCReferencePreview/Stroke{stroke_no}")
                curve.CreateTypeAttr(UsdGeom.Tokens.linear)
                curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
                curve.CreateCurveVertexCountsAttr([len(points)])
                curve.CreatePointsAttr([Gf.Vec3f(*map(float, point)) for point in points])
                curve.CreateWidthsAttr([width])
                curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
                curve.CreateDisplayColorAttr([colors[stroke_no]])
                curve.CreateExtentAttr([
                    Gf.Vec3f(*map(float, points.min(axis=0) - width / 2)),
                    Gf.Vec3f(*map(float, points.max(axis=0) + width / 2)),
                ])

    from so101_kinematics import ROBOT_PATH, SO101Kinematics

    model = SO101Kinematics.from_stage(stage)
    geometry_file = HERE / "geometry" / "scene_geometry.npz"
    if not embedded and not geometry_file.is_file():  # E4: what eval/analyze.py needs to recompute exact-SDF depths post hoc
        import check_contour_surface
        from scalpel_depth import tool_triangles_in_tip

        geometry_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(geometry_file, hand_triangles=check_contour_surface.hand_triangles_in_frame(stage),
                 tool_triangles_tip=tool_triangles_in_tip(stage, model), tip_to_gripper=model.tip_to_gripper,
                 joint_limits_rad=model.joint_limits_rad)
        print(f"[runner] wrote {geometry_file}", flush=True)
    with Usd.EditContext(stage, edit_target):
        if args.scalpel == "shared":
            use_shared_scalpel(stage, ROBOT_PATH, scalpel_tissue.scalpel_triangles_gripper(strokes[0].mount))
        if args.physics_settings == "isaaclab":
            align_physics_scene(stage)
        SimulationManager.setup_simulation(dt=1.0 / args.physics_hz, device="cpu")
    if embedded:
        yield  # The Script Editor entry point starts the timeline.
    else:
        app_utils.play()
        app.update()
    dt = SimulationManager.get_physics_dt()
    sim = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id(), backend="physx")
    sim.set_subspace_roots("/")
    arm = sim.create_articulation_view(str(ROBOT_PATH.AppendChild("root_joint")))
    meta = arm.shared_metatype
    dof_names = list(meta.dof_names)
    arm_ids = [dof_names.index(j) for j in JOINTS]
    grip_id = dof_names.index("gripper")
    grip_target = DEFAULT_JOINT_POS["gripper"]
    if args.transfer_approach:
        # Match the opening fraction using the simulated closed/open endpoints.
        closed, opened = arm.get_dof_limits()[0, grip_id]
        if not np.isfinite([closed, opened]).all() or closed >= opened:
            raise RuntimeError("The simulated gripper requires finite closed and open joint limits.")
        grip_target = float(closed + (opened - closed) * (6.841 / 100))
        print(f"[runner] transfer gripper target: 6.841/100 opening ({grip_target:.6f} rad); "
              f"depth cap {1000 * spec.band_high:g} mm", flush=True)
    il_order = arm_ids + [grip_id]  # Isaac Lab's joint order for this robot (joint_pos_rel / joint_vel_rel)
    gripper_link = list(meta.link_names).index("gripper")
    row = np.array([0], dtype=np.uint32)
    stiffness = arm.get_dof_stiffnesses()[0].astype(float)
    if args.transfer_approach:
        # Apply damping in the PhysX drive, downstream of the guarded joint
        # command. Adding it to the target itself would fight the command ramp.
        mass = np.asarray(arm.get_generalized_mass_matrices()[0], dtype=float)
        mass = mass.reshape(len(dof_names), len(dof_names))
        inertia = np.diag(mass)[arm_ids]
        if np.any(inertia <= 0) or not np.all(np.isfinite(inertia)):
            raise RuntimeError("Cannot configure transfer drive damping: invalid joint inertia.")
        damping = arm.get_dof_dampings().copy()
        damping[0, arm_ids] = np.maximum(damping[0, arm_ids],
                                        2 * 0.7 * np.sqrt(stiffness[arm_ids] * inertia))
        arm.set_dof_dampings(damping, row)
        print(f"[runner] transfer PhysX drive damping: {damping[0, arm_ids]}", flush=True)
    print(f"[runner] physics dt {dt} s; dofs {dof_names}; stiffness {np.round(stiffness, 3)}; damping "
          f"{np.round(arm.get_dof_dampings()[0], 5)}", flush=True)

    # controller-specific setup
    field = tool_vertices = urdf = None
    if args.controller == "mpcc" and not args.no_depth:
        import check_contour_surface
        from hand_signed_distance import HandSignedDistance
        from scalpel_depth import tool_triangles_in_tip

        field = HandSignedDistance(check_contour_surface.hand_triangles_in_frame(stage))
        if args.scalpel == "shared":  # the same points as PPO's whole-scalpel depth term (row 0 = the tip)
            tool_vertices = scalpel_tissue.scalpel_points_tip(strokes[0].mount)[1:]
        else:
            tool_vertices = np.unique(tool_triangles_in_tip(stage, model).reshape(-1, 3), axis=0)
    if args.controller == "ppo":
        from blade_frame import URDFModel

        urdf = URDFModel()
        if args.policy is None or not args.policy.is_file():
            raise SystemExit("--policy <exported policy.pt> is required for --controller ppo")

    motion = HandMotion.load(args.hand_motion) if args.scenario == "S4" else None
    starts_file = HERE / "starts" / f"{shape}_s2.npz"
    meta_row = {"controller": args.controller_name or (args.controller + ("_safe" if args.safety else "")
                + ("_track" if args.controller == "mpcc" and args.mpcc_hand_motion == "track" else "")),
                "scenario": args.scenario,
                "scalpel": scalpel_tissue.SCALPEL_NAME if args.scalpel == "shared" else "scene",
                "tissue_factor": tissue_factor}
    logger = EvalLogger(args.out, meta_row)
    if cleanup is not None:
        cleanup.callback(logger.close)
    view = Viewer(app, args, hand_to_world0, strokes) if show else None
    run_info = dict(vars(args), shape=shape, physics_dt=dt, policy=str(args.policy) if args.policy else None,
                    out=str(args.out), hand_motion=str(args.hand_motion) if motion else None)
    if path_file is not None:
        run_info["prepared_path"] = str(path_file)
    run_info["depth_cap_mm"] = 1000 * spec.band_high
    run_info.pop("hand_motion_obj", None)
    args.out.with_suffix(".json").write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")

    def read_state():
        q_all = arm.get_dof_positions()[0].astype(float)
        qd_all = arm.get_dof_velocities()[0].astype(float)
        pose = arm.get_link_transforms()[0, gripper_link].astype(float)  # x y z qx qy qz qw
        rot = quat_wxyz_to_matrix((pose[6], pose[3], pose[4], pose[5]))
        tip = pose[:3] + rot @ TIP_OFFSET
        return q_all, qd_all, rot, tip, (pose[6], pose[3], pose[4], pose[5])

    class Ctx:
        pass

    # the depth the tissue feed-forward assumes: MPCC's own target depth (the surface for the surfaceA ablation)
    depth_m_ff = 0.0 if (args.depth == "A" and args.depth_a_target == "surface") else spec.target
    n_links = int(arm.max_links)
    force_buf = np.zeros((1, n_links, 3), dtype=np.float32)
    pos_buf = np.zeros((1, n_links, 3), dtype=np.float32)
    k_arm = np.maximum(stiffness[arm_ids], 1e-6)

    vel_f = np.zeros(3)  # filtered tip velocity for the tissue force (scalpel_tissue.filter_velocity)

    def tissue_force(tip, prev_tip, hand_now, path, tracker):
        """The shared tissue force on the tool tip (world) for the state after the last physics step: the
        tracker's nearest path point (last 20 ms tick), the tip's height above that point's tangent plane and
        the tip velocity over the last physics step (low-pass filtered), as tissue_two_stroke.py computes it in
        training."""
        nonlocal vel_f
        rot = hand_now[:3, :3]
        n_w = rot @ path.normal[tracker.idx]
        surf_w = rot @ path.surface[tracker.idx] + hand_now[:3, 3]
        height = float((tip - surf_w) @ n_w)
        vel_f = scalpel_tissue.filter_velocity(vel_f, (tip - prev_tip) / dt, dt, tissue_params)
        return scalpel_tissue.tissue_force_np(height, tracker.dist, n_w, vel_f, tissue_params, tissue_factor,
                                              heading=rot @ path.heading[tracker.idx])

    def apply_tip_force(force, tip):
        force_buf[0, gripper_link], pos_buf[0, gripper_link] = force, tip
        arm.apply_forces_and_torques_at_position(force_buf, None, pos_buf, row, True)

    def tissue_feed_forward(q, hand_now, path, tracker):
        """MPCC: joint-target offset -J^T F / k for the force the tissue model predicts on plan (the target
        depth, 3 mm/s along the path), like its gravity feed-forward tau_g / k."""
        rot = hand_now[:3, :3]
        f = scalpel_tissue.expected_force_np(depth_m_ff, rot @ path.normal[tracker.idx], rot @ path.heading[tracker.idx],
                                             TARGET_SPEED_M_S, tissue_params) * tissue_factor
        tip_t, axes, origins = model._chain(q, None)
        jac = np.cross(axes, tip_t[:3, 3] - origins)  # (5 joints, 3): d tip / d q_j
        return -(jac @ f) / k_arm

    total_t0 = time.perf_counter()
    for stroke_no in args.strokes:
        path = strokes[stroke_no - 1]
        tracker = StrokeTracker(path, spec, speed_scale=speed_scale)
        # starts for this stroke
        if args.scenario == "S2":
            data = np.load(starts_file)
            all_starts = data["joints"][stroke_no - 1]
            a, b = (0, len(all_starts)) if args.starts is None else (int(x) for x in args.starts.split(":"))
            start_list = [(str(i), all_starts[i]) for i in range(a, min(b, len(all_starts)))]
        else:
            start_list = [("exact", path.joints[0])]
        controller = None
        episode_seconds = EPISODE_S / speed_scale
        if args.controller == "mpcc":
            from so101_mpcc_stroke import OpenStroke, StrokeMPCC, wrist_roll_slowdown

            depth_m = 0.0 if (args.depth == "A" and args.depth_a_target == "surface") else spec.target
            ref = OpenStroke(path.surface, path.normal, path.heading, path.joints, depth_m)
            seed_err = ref.refine_seed(model, hand_to_world0)
            lim = path.limits_deg or {"bevel_deg": 10.0, "edge_yaw_deg": 10.0, "lean_deg": 30.0}
            blade = None if args.no_blade else dict(mount=path.mount, bevel=math.radians(lim["bevel_deg"]),
                                                    edge_yaw=math.radians(lim["edge_yaw_deg"]),
                                                    lean=math.radians(lim["lean_deg"]))
            opt = StrokeMPCC(model, ref, field, tool_vertices, cap_m=spec.band_high,
                             band_low_m=spec.band_low if not args.no_depth else None, horizon=args.horizon,
                             stroke_seconds=ref.length / (TARGET_SPEED_M_S * speed_scale), qdot_max=args.qdot_max,
                             rate_factor=args.rate_factor, w_lag=args.w_lag, w_posture=args.w_posture,
                             w_input=args.w_input, w_progress=args.w_progress, w_band=args.w_band, blade=blade)
            opt.strict_feasibility = args.hardware_candidate
            opt.slow_wrist_segment = args.transfer_approach and args.saved_transfer_path and stroke_no == 1
            if opt.slow_wrist_segment:
                progress_samples = np.linspace(0, 1, 1001)
                time_multiplier = np.mean([1 / wrist_roll_slowdown(p) for p in progress_samples])
                episode_seconds += opt.stroke_seconds * (time_multiplier - 1)
                print("[runner] stroke 1 wrist slowdown: ramp down at 28–35%, "
                      f"35% of nominal rate through 61%, with early braking to 17.5% at 49–55%; recover by 72%. "
                      f"Episode timeout: {episode_seconds:.1f} s.", flush=True)
            kd = None
            if args.mpcc_damping is not None:
                # per-joint damping gain from the joint-space inertia at the start pose: c = 2 zeta sqrt(k M_jj),
                # applied as q_cmd += (c / k) (qd_plan - qd); capped at c dt / M_jj <= 0.5 (explicit, one step late)
                q_tmp = arm.get_dof_positions().copy()
                q_tmp[0, arm_ids] = path.joints[0]
                arm.set_dof_positions(q_tmp, row)
                sim.update_articulations_kinematic()
                mass = np.asarray(arm.get_generalized_mass_matrices()[0], dtype=float)
                mass = mass.reshape(len(dof_names), len(dof_names)) if mass.ndim == 1 else mass
                m_jj = np.diag(mass)[arm_ids]
                k_j = stiffness[arm_ids]
                c = np.minimum(2 * args.mpcc_damping * np.sqrt(k_j * m_jj), 0.5 * m_jj / dt)
                kd = c / k_j
                print(f"[runner] joint inertia M_jj {np.round(m_jj, 5)}; natural freq "
                      f"{np.round(np.sqrt(k_j / m_jj) / (2 * np.pi), 2)} Hz; damping gain Kd {np.round(kd, 4)} s", flush=True)
            controller = MPCCController(opt, dt, period=args.period, hand_motion=args.mpcc_hand_motion,
                                        correction_rate=args.mpcc_ki, feedback=args.mpcc_feedback, damping_gain=kd,
                                        gravity=args.mpcc_gravity)
            print(f"[runner] MPCC stroke {stroke_no}: length {1000 * ref.length:.2f} mm, T {ref.length / (TARGET_SPEED_M_S * speed_scale):.2f} s, "
                  f"seed IK error {1000 * seed_err:.4f} mm, depth target {1000 * depth_m:.4f} mm", flush=True)
        elif args.controller == "hold":
            controller = HoldController()
        else:
            controller = PPOController(args.policy, tracker, dt, scale=args.action_scale, safety=args.safety,
                                       urdf_model=urdf, joint_limits=model.joint_limits_rad)
        for start_id, q_start in start_list:
            for repeat in range(args.repeats):
                sid = start_id if args.repeats == 1 else f"{start_id}.{repeat}"
                set_hand(hand_to_world0)
                live_approach = args.transfer_approach and stroke_no == 1
                if live_approach:
                    zero = np.zeros(5)
                    # This target belongs to the saved surface_path run. New
                    # drawings use their own stroke-start IK pose.
                    finish = (np.array([-0.001795, 0.188289, -0.450236, 1.328377, 1.712914])
                              if args.saved_transfer_path else np.asarray(q_start, dtype=float))
                    lower, upper = model.joint_limits_rad.T
                    if np.any(zero < lower) or np.any(zero > upper) or np.any(finish < lower) or np.any(finish > upper):
                        raise RuntimeError("Transfer approach endpoints exceed the joint limits.")
                    samples = approach_samples(zero, finish, dt, args.hardware_qdot, args.hardware_qdd)
                    hand_inverse = np.linalg.inv(hand_to_world0)
                    if args.scalpel == "shared":
                        triangles = scalpel_tissue.scalpel_triangles_gripper(strokes[0].mount) - TIP_OFFSET
                        vertices = triangles.reshape(-1, 3)
                        edge_midpoints = ((triangles + np.roll(triangles, 1, axis=1)) / 2).reshape(-1, 3)
                        tool_points = np.unique(np.vstack((np.zeros(3), vertices, edge_midpoints)), axis=0)
                    else:
                        tool_points = np.vstack((np.zeros(3), tool_vertices))

                    def check_tool(q, label):
                        tool_to_hand = hand_inverse @ model.tip_pose(q)
                        points = tool_points @ tool_to_hand[:3, :3].T + tool_to_hand[:3, 3]
                        clearance = min(field(point) for point in points)
                        if clearance < -spec.band_high:
                            raise RuntimeError(f"Stroke 1 approach stopped: {label} tool penetration "
                                               f"{-1000 * clearance:.3f} mm exceeds the {1000 * spec.band_high:g} mm cap.")

                    sample_stride = max(1, round(0.10 / dt))
                    for index, sample in enumerate(np.vstack((zero, samples[::sample_stride], samples[-1]))):
                        check_tool(sample, f"preflight sample {index}")
                    print(f"[runner] Stroke 1 approach: {len(samples) * dt:.2f} s from model zero; "
                          "sampled tool/hand clearance check passed.", flush=True)
                    q_all = arm.get_dof_positions().copy()
                    q_all[0, arm_ids] = zero
                    q_all[0, grip_id] = grip_target
                    arm.set_dof_positions(q_all, row)
                    arm.set_dof_velocities(np.zeros_like(q_all), row)
                    sim.update_articulations_kinematic()
                    target_all = q_all[0].astype(float)
                    command_guard.reset(zero)
                    for index, target in enumerate(samples):
                        command_guard.check(target, dt)
                        target_all[arm_ids] = target
                        arm.set_dof_position_targets(target_all[None].astype(np.float32), row)
                        speed = np.zeros_like(target_all)
                        speed[arm_ids] = command_guard.velocity
                        arm.set_dof_velocity_targets(speed[None].astype(np.float32), row)
                        if embedded:
                            yield
                        else:
                            SimulationManager.step(steps=1)
                            if view is not None and index % 4 == 0:
                                view.render(None)
                        if index % sample_stride == 0 or index == len(samples) - 1:
                            check_tool(arm.get_dof_positions()[0, arm_ids], f"measured sample {index + 1}")
                    arm.set_dof_velocity_targets(np.zeros_like(q_all), row)
                    q_target = finish.copy()
                else:
                    # Shared benchmark reset and the existing stroke-2 reset.
                    q_all = arm.get_dof_positions().copy()
                    q_all[0, arm_ids] = q_start
                    q_all[0, grip_id] = grip_target
                    arm.set_dof_positions(q_all, row)
                    arm.set_dof_velocities(np.zeros_like(q_all), row)
                    sim.update_articulations_kinematic()
                    tau = arm.get_gravity_compensation_forces()[0].astype(float)
                    target_all = q_all[0] + tau / np.maximum(stiffness, 1e-6)
                    if args.transfer_approach:
                        target_all[grip_id] = grip_target
                    arm.set_dof_position_targets(target_all[None].astype(np.float32), row)
                    arm.set_dof_velocity_targets(np.zeros_like(q_all), row)
                    q_target = target_all[arm_ids].copy()
                # settle (both controllers): hold these targets for --settle s before the episode clock starts.
                # PhysX gives the arm a deterministic ~1.5 mrad shoulder-lift kick on the first step after a
                # reset (CPU and GPU alike, whatever the write order), ringing for ~0.5 s (tip ~1 mm, depth
                # spike ~0.26 mm); the episode starts from the settled state, like MPCCSession's warm-up.
                for i in range(int(round(args.settle / dt))):
                    arm.set_dof_position_targets(target_all[None].astype(np.float32), row)
                    if embedded:
                        yield
                    else:
                        SimulationManager.step(steps=1)
                    if live_approach and i % sample_stride == 0:
                        check_tool(arm.get_dof_positions()[0, arm_ids], f"settling sample {i + 1}")
                    if view is not None and i % 4 == 0:
                        view.render(None)
                tracker.reset()
                q_all_now, qd_all, rot, tip, grip_q = read_state()
                if live_approach:
                    check_tool(q_all_now[arm_ids], "settled pose")
                    error = np.max(np.abs(q_all_now[arm_ids] - q_target))
                    speed = np.max(np.abs(qd_all[arm_ids]))
                    if error > 0.02 or speed > 0.015:
                        raise RuntimeError(f"Stroke 1 approach did not settle (error {error:.4f} rad, "
                                           f"speed {speed:.4f} rad/s). MPCC progression was not started.")
                    q_start = q_all_now[arm_ids].copy()
                    tau = arm.get_gravity_compensation_forces()[0].astype(float)
                prev_tip, force = tip.copy(), np.zeros(3)  # no tip velocity before the first episode step
                vel_f = np.zeros(3)
                tracker.update(tip, rot, hand_to_world0)
                if args.controller == "mpcc":
                    # nominal = the start joints, so the first command equals the hold target (no step)
                    controller.reset(np.asarray(q_start, dtype=float), (tau / np.maximum(stiffness, 1e-6))[arm_ids],
                                     hand_to_world0)
                else:  # PPO, hold
                    controller.reset(q_target)
                if command_guard is not None:
                    command_guard.reset(q_target)
                    controller.opt.acceleration_max = args.hardware_qdd
                logger.begin(tracker, sid)
                k, reason, tick_compute, tick_flags, tick_filter, ctrl_progress = 0, None, None, [], False, None
                need_gravity = args.controller == "mpcc" and args.mpcc_gravity == "ff"
                need_tissue_ff = args.controller == "mpcc" and args.mpcc_tissue == "ff" and tissue_factor > 0
                hand_now = hand_to_world0
                ep_t0 = tick_t0 = time.perf_counter()
                while reason is None:
                    t = k * dt
                    if motion is not None:
                        hand_now = motion.pose(hand_to_world0, t)
                        set_hand(hand_now)
                    ctx = Ctx()
                    ctx.q_all, ctx.qd_all = q_all_now[il_order], qd_all[il_order]
                    ctx.q, ctx.qd = q_all_now[arm_ids], qd_all[arm_ids]
                    ctx.tip_w, ctx.rot, ctx.hand_to_world, ctx.q_target = tip, rot, hand_now, q_target
                    if need_gravity:  # tau_g(q) / k at the measured joints (MPCC gravity feed-forward)
                        ctx.gravity_offset = (arm.get_gravity_compensation_forces()[0].astype(float)
                                              / np.maximum(stiffness, 1e-6))[arm_ids]
                    if need_tissue_ff:
                        ctx.tissue_offset = tissue_feed_forward(ctx.q, hand_now, path, tracker)
                    cmd = controller.command(ctx)
                    if cmd.abort:
                        reason = f"aborted_{cmd.abort}"
                        break
                    if cmd.compute_ms is not None:
                        tick_compute = (tick_compute or 0.0) + cmd.compute_ms
                    if cmd.flags:
                        tick_flags.append(cmd.flags)
                    tick_filter |= bool(cmd.filter_active)
                    ctrl_progress = cmd.ctrl_progress
                    lo, hi = model.joint_limits_rad.T
                    if command_guard is not None:
                        if not np.isfinite(cmd.q).all() or np.any(cmd.q < lo) or np.any(cmd.q > hi):
                            reason = 'aborted_hardware_joint_limits'
                            print('[hardware candidate] rejected final command outside joint limits')
                            break
                        try:
                            bounded_target = command_guard.preview(cmd.q, dt, lo, hi)
                            if np.any(bounded_target < lo) or np.any(bounded_target > hi):
                                raise ValueError("Bounded command would exceed joint position limits.")
                            if (np.max(np.abs(bounded_target - cmd.q)) > 1e-8
                                    and "command_shaped" not in tick_flags):
                                tick_flags.append("command_shaped")
                            cmd.q = bounded_target
                            command_guard.check(cmd.q, dt)
                        except ValueError as exc:
                            reason = 'aborted_hardware_command_rate'
                            print(f'[hardware candidate] {exc}; stroke={stroke_no}, tick={k}, '
                                  f'previous_target_rad={command_guard.position}, '
                                  f'proposed_target_rad={cmd.q}, measured_rad={ctx.q}, '
                                  f'gravity_offset_rad={getattr(ctx, "gravity_offset", None)}, '
                                  f'tissue_offset_rad={getattr(ctx, "tissue_offset", None)}', flush=True)
                            break
                        cmd.qd = command_guard.velocity.copy()
                    q_target = np.clip(cmd.q, lo, hi)
                    tgt = target_all.copy()
                    tgt[arm_ids] = q_target
                    vel = np.zeros(len(dof_names))
                    if cmd.qd is not None:
                        vel[arm_ids] = cmd.qd
                    arm.set_dof_position_targets(tgt[None].astype(np.float32), row)
                    arm.set_dof_velocity_targets(vel[None].astype(np.float32), row)
                    if tissue_factor > 0:  # the tissue pushes on the tip during this physics step
                        force = tissue_force(tip, prev_tip, hand_now, path, tracker)
                        apply_tip_force(force, tip)
                        prev_tip = tip.copy()
                    if embedded:
                        yield
                    else:
                        SimulationManager.step(steps=1)
                    k += 1
                    q_all_now, qd_all, rot, tip, grip_q = read_state()
                    if args.transfer_approach:
                        hand_inverse = np.linalg.inv(hand_now)
                        tip_in_hand = hand_inverse[:3, :3] @ tip + hand_inverse[:3, 3]
                        measured_depth = -field(tip_in_hand)
                        if measured_depth > spec.band_high:
                            reason = "aborted_measured_depth_cap"
                            tracker.stats["depth_max"] = max(tracker.stats["depth_max"],
                                                             1000 * measured_depth)
                            print(f"[runner] stroke {stroke_no}: measured tip depth "
                                  f"{1000 * measured_depth:.4f} mm exceeded the {1000 * spec.band_high:g} mm cap at "
                                  f"{k * dt:.2f} s.", flush=True)
                            break
                    if view is not None:  # trace: the tip projected onto the skin, drawn 0.4 mm outside it
                        n_w = hand_now[:3, :3] @ path.normal[tracker.idx]
                        view.tick(k * dt, tip + (0.0004 - tracker.height) * n_w)
                    if k % 2 == 0:  # 20 ms tick
                        tracker.tick()
                        tracker.update(tip, rot, hand_now)
                        tracker.accumulate()
                        now = time.perf_counter()
                        hand_from_world = np.linalg.inv(hand_now)
                        tip_h = hand_from_world[:3, :3] @ tip + hand_from_world[:3, 3]
                        logger.step(k * dt, tracker, tip, tip_h, grip_q,
                                    (hand_now[:3, 3], matrix_to_quat_wxyz(hand_now[:3, :3])),
                                    q_all_now[arm_ids], qd_all[arm_ids], q_target, 1000 * (now - tick_t0),
                                    tick_compute, tick_filter, "+".join(tick_flags), ctrl_progress,
                                    float(np.linalg.norm(force)) if tissue_factor > 0 else None)
                        tick_t0, tick_compute, tick_flags, tick_filter = now, None, [], False
                        if tracker.done():
                            reason = "stroke_done"
                        elif tracker.ticks >= int(round(episode_seconds / 0.02)):
                            reason = "time_out"
                duration = k * dt
                if view is not None:
                    view.end_episode()
                logger.end(tracker, reason, duration, duration if reason == "stroke_done" else None,
                           time.perf_counter() - ep_t0, args.notes)
                s = tracker.stats
                print(f"[runner] {path.name} start {sid}: {reason} at {duration:.2f} s, progress "
                      f"{(tracker.idx - tracker.start_idx) / path.last:.3f}, RMS err "
                      f"{math.sqrt(s['err_sq'] / max(1, s['steps'])):.3f} mm, max depth {s['depth_max']:.4f} mm, "
                      f"in band {100 * s['in_band'] / max(1, s['steps']):.1f} %, max bevel {s['bevel_max']:.2f} deg, "
                      f"wall {time.perf_counter() - ep_t0:.1f} s", flush=True)
    if cleanup is None:
        logger.close()
    if view is not None:
        view.close()
    print(f"[runner] done in {time.perf_counter() - total_t0:.1f} s -> {args.out}", flush=True)
    args.out.with_suffix(".done").write_text(f"{time.perf_counter() - total_t0:.1f} s\n", encoding="utf-8")
    if not embedded:
        app_utils.stop()


if __name__ == "__main__":
    main()
