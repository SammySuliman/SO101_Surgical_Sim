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
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "util"))


def parse():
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
    # PPO
    p.add_argument("--policy", type=Path)
    p.add_argument("--safety", action="store_true")
    p.add_argument("--action-scale", type=float, default=0.0058)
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
    p.add_argument("--physics-settings", choices=("isaaclab", "scene"), default="isaaclab",
                   help="PhysX scene solver settings: Isaac Lab's PhysxCfg defaults (as PPO trained) or the scene "
                        "USD's unauthored defaults (external forces once per step: noisy TGS joint velocities)")
    return p.parse_args()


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


def main():
    args = parse()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    import numpy as np
    import omni.physics.tensors as tensors
    import omni.usd
    from pxr import Gf, UsdGeom

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.simulation_manager import SimulationManager

    from common import (DEFAULT_JOINT_POS, DEPTH_SPECS, EPISODE_S, JOINTS, TARGET_SPEED_M_S, TIP_OFFSET, HandMotion,
                        StrokeTracker, load_strokes, matrix_to_quat_wxyz, quat_wxyz_to_matrix)
    from controllers import HoldController, MPCCController, PPOController
    from eval_logger import EvalLogger

    shape = args.shape or ("mix_c" if args.scenario == "S3" else "stage_a_path")
    strokes = load_strokes(shape)
    spec = DEPTH_SPECS[args.depth]
    hand_to_world0 = strokes[0].hand_to_world

    stage_utils.open_stage(str(REPO / "so101_surgical_sim.usd"))
    while stage_utils.is_stage_loading():
        app.update()
    stage = omni.usd.get_context().get_stage()
    hand_prim = stage.GetPrimAtPath("/World/HandFrame")
    hand_xform = UsdGeom.Xformable(hand_prim)
    hand_xform.ClearXformOpOrder()
    for name in hand_prim.GetPropertyNames():
        if name.startswith("xformOp:"):
            hand_prim.RemoveProperty(name)
    hand_op = hand_xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)

    def set_hand(m):
        hand_op.Set(Gf.Matrix4d(m.T.tolist()))

    set_hand(hand_to_world0)

    from so101_kinematics import ROBOT_PATH, SO101Kinematics

    model = SO101Kinematics.from_stage(stage)
    geometry_file = HERE / "geometry" / "scene_geometry.npz"
    if not geometry_file.is_file():  # E4: what eval/analyze.py needs to recompute exact-SDF depths post hoc
        import check_contour_surface
        from scalpel_depth import tool_triangles_in_tip

        geometry_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(geometry_file, hand_triangles=check_contour_surface.hand_triangles_in_frame(stage),
                 tool_triangles_tip=tool_triangles_in_tip(stage, model), tip_to_gripper=model.tip_to_gripper,
                 joint_limits_rad=model.joint_limits_rad)
        print(f"[runner] wrote {geometry_file}", flush=True)
    if args.physics_settings == "isaaclab":
        align_physics_scene(stage)
    SimulationManager.setup_simulation(dt=1.0 / args.physics_hz, device="cpu")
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
    il_order = arm_ids + [grip_id]  # Isaac Lab's joint order for this robot (joint_pos_rel / joint_vel_rel)
    gripper_link = list(meta.link_names).index("gripper")
    row = np.array([0], dtype=np.uint32)
    stiffness = arm.get_dof_stiffnesses()[0].astype(float)
    print(f"[runner] physics dt {dt} s; dofs {dof_names}; stiffness {np.round(stiffness, 3)}; damping "
          f"{np.round(arm.get_dof_dampings()[0], 5)}", flush=True)

    # controller-specific setup
    field = tool_vertices = urdf = None
    if args.controller == "mpcc" and not args.no_depth:
        import check_contour_surface
        from hand_signed_distance import HandSignedDistance
        from scalpel_depth import tool_triangles_in_tip

        field = HandSignedDistance(check_contour_surface.hand_triangles_in_frame(stage))
        tool_vertices = np.unique(tool_triangles_in_tip(stage, model).reshape(-1, 3), axis=0)
    if args.controller == "ppo":
        from blade_frame import URDFModel

        urdf = URDFModel()
        if args.policy is None or not args.policy.is_file():
            raise SystemExit("--policy <exported policy.pt> is required for --controller ppo")

    motion = HandMotion.load(args.hand_motion) if args.scenario == "S4" else None
    starts_file = HERE / "starts" / f"{shape}_s2.npz"
    meta_row = {"controller": args.controller + ("_safe" if args.safety else "")
                + ("_track" if args.controller == "mpcc" and args.mpcc_hand_motion == "track" else ""),
                "scenario": args.scenario}
    logger = EvalLogger(args.out, meta_row)
    run_info = dict(vars(args), shape=shape, physics_dt=dt, policy=str(args.policy) if args.policy else None,
                    out=str(args.out), hand_motion=str(args.hand_motion) if motion else None)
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

    total_t0 = time.perf_counter()
    for stroke_no in args.strokes:
        path = strokes[stroke_no - 1]
        tracker = StrokeTracker(path, spec)
        # starts for this stroke
        if args.scenario == "S2":
            data = np.load(starts_file)
            all_starts = data["joints"][stroke_no - 1]
            a, b = (0, len(all_starts)) if args.starts is None else (int(x) for x in args.starts.split(":"))
            start_list = [(str(i), all_starts[i]) for i in range(a, min(b, len(all_starts)))]
        else:
            start_list = [("exact", path.joints[0])]
        controller = None
        if args.controller == "mpcc":
            from so101_mpcc_stroke import OpenStroke, StrokeMPCC

            depth_m = 0.0 if (args.depth == "A" and args.depth_a_target == "surface") else spec.target
            ref = OpenStroke(path.surface, path.normal, path.heading, path.joints, depth_m)
            seed_err = ref.refine_seed(model, hand_to_world0)
            lim = path.limits_deg or {"bevel_deg": 10.0, "edge_yaw_deg": 10.0, "lean_deg": 30.0}
            blade = None if args.no_blade else dict(mount=path.mount, bevel=math.radians(lim["bevel_deg"]),
                                                    edge_yaw=math.radians(lim["edge_yaw_deg"]),
                                                    lean=math.radians(lim["lean_deg"]))
            opt = StrokeMPCC(model, ref, field, tool_vertices, cap_m=spec.band_high,
                             band_low_m=spec.band_low if not args.no_depth else None, horizon=args.horizon,
                             stroke_seconds=ref.length / TARGET_SPEED_M_S, qdot_max=args.qdot_max,
                             rate_factor=args.rate_factor, w_lag=args.w_lag, w_posture=args.w_posture,
                             w_input=args.w_input, w_progress=args.w_progress, w_band=args.w_band, blade=blade)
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
            print(f"[runner] MPCC stroke {stroke_no}: length {1000 * ref.length:.2f} mm, T {ref.length / TARGET_SPEED_M_S:.2f} s, "
                  f"seed IK error {1000 * seed_err:.4f} mm, depth target {1000 * depth_m:.4f} mm", flush=True)
        elif args.controller == "hold":
            controller = HoldController()
        else:
            controller = PPOController(args.policy, tracker, dt, scale=args.action_scale, safety=args.safety,
                                       urdf_model=urdf, joint_limits=model.joint_limits_rad)
        for start_id, q_start in start_list:
            for repeat in range(args.repeats):
                sid = start_id if args.repeats == 1 else f"{start_id}.{repeat}"
                # --- reset (shared) ---
                set_hand(hand_to_world0)
                q_all = arm.get_dof_positions().copy()
                q_all[0, arm_ids] = q_start
                q_all[0, grip_id] = DEFAULT_JOINT_POS["gripper"]
                arm.set_dof_positions(q_all, row)
                arm.set_dof_velocities(np.zeros_like(q_all), row)
                sim.update_articulations_kinematic()
                tau = arm.get_gravity_compensation_forces()[0].astype(float)
                target_all = q_all[0] + tau / np.maximum(stiffness, 1e-6)
                arm.set_dof_position_targets(target_all[None].astype(np.float32), row)
                arm.set_dof_velocity_targets(np.zeros_like(q_all), row)
                q_target = target_all[arm_ids].copy()
                # settle (both controllers): hold these targets for --settle s before the episode clock starts.
                # PhysX gives the arm a deterministic ~1.5 mrad shoulder-lift kick on the first step after a
                # reset (CPU and GPU alike, whatever the write order), ringing for ~0.5 s (tip ~1 mm, depth
                # spike ~0.26 mm); the episode starts from the settled state, like MPCCSession's warm-up.
                for _ in range(int(round(args.settle / dt))):
                    arm.set_dof_position_targets(target_all[None].astype(np.float32), row)
                    SimulationManager.step(steps=1)
                tracker.reset()
                q_all_now, qd_all, rot, tip, grip_q = read_state()
                tracker.update(tip, rot, hand_to_world0)
                if args.controller == "mpcc":
                    # nominal = the start joints, so the first command equals the hold target (no step)
                    controller.reset(np.asarray(q_start, dtype=float), (tau / np.maximum(stiffness, 1e-6))[arm_ids],
                                     hand_to_world0)
                else:  # PPO, hold
                    controller.reset(q_target)
                logger.begin(tracker, sid)
                k, reason, tick_compute, tick_flags, tick_filter, ctrl_progress = 0, None, None, [], False, None
                need_gravity = args.controller == "mpcc" and args.mpcc_gravity == "ff"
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
                    q_target = np.clip(cmd.q, lo, hi)
                    tgt = target_all.copy()
                    tgt[arm_ids] = q_target
                    vel = np.zeros(len(dof_names))
                    if cmd.qd is not None:
                        vel[arm_ids] = cmd.qd
                    arm.set_dof_position_targets(tgt[None].astype(np.float32), row)
                    arm.set_dof_velocity_targets(vel[None].astype(np.float32), row)
                    SimulationManager.step(steps=1)
                    k += 1
                    q_all_now, qd_all, rot, tip, grip_q = read_state()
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
                                    tick_compute, tick_filter, "+".join(tick_flags), ctrl_progress)
                        tick_t0, tick_compute, tick_flags, tick_filter = now, None, [], False
                        if tracker.done():
                            reason = "stroke_done"
                        elif tracker.ticks >= int(round(EPISODE_S / 0.02)):
                            reason = "time_out"
                duration = k * dt
                logger.end(tracker, reason, duration, duration if reason == "stroke_done" else None,
                           time.perf_counter() - ep_t0, args.notes)
                s = tracker.stats
                print(f"[runner] {path.name} start {sid}: {reason} at {duration:.2f} s, progress "
                      f"{(tracker.idx - tracker.start_idx) / path.last:.3f}, RMS err "
                      f"{math.sqrt(s['err_sq'] / max(1, s['steps'])):.3f} mm, max depth {s['depth_max']:.4f} mm, "
                      f"in band {100 * s['in_band'] / max(1, s['steps']):.1f} %, max bevel {s['bevel_max']:.2f} deg, "
                      f"wall {time.perf_counter() - ep_t0:.1f} s", flush=True)
    logger.close()
    print(f"[runner] done in {time.perf_counter() - total_t0:.1f} s -> {args.out}", flush=True)
    args.out.with_suffix(".done").write_text(f"{time.perf_counter() - total_t0:.1f} s\n", encoding="utf-8")
    app_utils.stop()
    app.close()


if __name__ == "__main__":
    main()
