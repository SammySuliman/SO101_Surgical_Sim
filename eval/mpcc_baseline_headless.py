"""Run the team's original closed-loop MPCC lap (util/run_mpcc_in_isaac.py) headless, unchanged (E11, M2, M11).

The Script Editor runner's own MPCCSession class does all the work: this script only replaces the Script
Editor and the timeline callback with a standalone Isaac Sim app that opens the scene, sets the HandFrame
pose, runs CPU PhysX at the requested rate and calls ``session.step(dt)`` after every physics step, exactly
like the runner's POST_PHYSICS_STEP callback. Nothing in util/ is modified.

    C:/so101/IsaacLab/.venv/Scripts/python.exe eval/mpcc_baseline_headless.py --pose old --out results/mpcc_baseline
    ... --pose planner   (M2: the planner's placement; the runner then tries to relocate its closed-loop seed)

--pose old      HandFrame = translate(0, -0.21, 0.0299) m, the scene on origin/main (9a006cc), where the
                baseline lap and util/mpcc_data/contour_drag_clearance_seed.csv were made
--pose planner  util/mpcc_data/placement_current.json (the integration scene's own HandFrame)
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UTIL = REPO / "util"
OLD_POSE = ((1, 0, 0, 0.0), (0, 1, 0, -0.21), (0, 0, 1, 0.0299), (0, 0, 0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pose", choices=("old", "planner"), default="old")
    parser.add_argument("--hz", type=float, default=60.0, help="physics rate (the runner insists on 60)")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "mpcc_baseline")
    args = parser.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    import numpy as np
    import omni.physics.tensors as tensors
    import omni.usd
    from pxr import Gf, UsdGeom

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.simulation_manager import SimulationManager

    # the runner module without its last lines (which launch the Script Editor coroutine)
    runner_file = UTIL / "run_mpcc_in_isaac.py"
    source = runner_file.read_text(encoding="utf-8")
    source = source[:source.rindex("from omni.kit.async_engine import run_coroutine")]
    ns = {"__file__": str(runner_file), "__name__": "run_mpcc_in_isaac_headless"}
    exec(compile(source, str(runner_file), "exec"), ns)

    stage_utils.open_stage(str(REPO / "so101_surgical_sim.usd"))
    while stage_utils.is_stage_loading():
        app.update()
    stage = omni.usd.get_context().get_stage()
    hand = stage.GetPrimAtPath("/World/HandFrame")
    if args.pose == "old":
        matrix = np.array(OLD_POSE, dtype=float)
        xform = UsdGeom.Xformable(hand)
        xform.ClearXformOpOrder()
        for name in hand.GetPropertyNames():
            if name.startswith("xformOp:"):
                hand.RemoveProperty(name)
        xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(matrix.T.tolist()))
    else:
        sys.path.insert(0, str(UTIL))
        import apply_placement

        matrix = apply_placement.apply_to_stage(stage, UTIL / "mpcc_data" / "placement_current.json")
    print(f"[baseline] HandFrame ({args.pose}):\n{np.round(matrix, 6)}", flush=True)

    SimulationManager.setup_simulation(dt=1.0 / args.hz, device="cpu")
    app_utils.play()
    app.update()
    dt = SimulationManager.get_physics_dt()
    sim = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id(), backend="physx")
    sim.set_subspace_roots("/")
    arm = sim.create_articulation_view(str(ns["ROBOT_PATH"].AppendChild("root_joint")))

    data = ns["DATA"]
    contour = ns["ContourReference"].from_json(data / "surface_path_drag_refit.json")
    seed = ns["load_joint_seed"](data / "contour_drag_clearance_seed.csv")
    field = ns["HandSignedDistance"](ns["check_contour_surface"].hand_triangles_in_frame(stage))
    cap = ns["MAX_DEPTH_MM"] / 1000 if ns["ENABLE_DEPTH_CAP"] else None
    model = ns["SO101Kinematics"].from_stage(stage)
    hand_to_world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(hand)).T.copy()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.pose}_pose_{int(round(args.hz))}hz"
    status = "started"
    t_start = time.perf_counter()
    try:
        relocation = ns["seed_relocation"]
        error = relocation.seed_tracking_error(model, contour, seed, hand_to_world, np.linspace(0, 1, 17)).max()
        print(f"[baseline] seed tracking error at this pose: {1000 * error:.4f} mm", flush=True)
        if error > 1e-5:  # the runner's own branch (start() in run_mpcc_in_isaac.py)
            print("[baseline] the runner would relocate its joint seed; running regenerate_seed", flush=True)
            monitor = (ns["ScalpelDepthMonitor"](field.nearest.triangles, ns["tool_triangles_in_tip"](stage, model))
                       if cap is not None else None)
            t0 = time.perf_counter()
            seed = relocation.regenerate_seed(model, contour, seed, hand_to_world, field, monitor, cap,
                                              ns["LAP_SECONDS"])
            print(f"[baseline] relocated seed in {time.perf_counter() - t0:.1f} s", flush=True)
        session = ns["MPCCSession"](stage, arm, contour, seed, field, cap, print)
        session.initialize_pose()
        sim.update_articulations_kinematic()
        steps, done = 0, False
        limit = int((ns["LAP_SECONDS"] + 9.0 + 30.0) / dt)  # lap + warm-up + generous slack
        while not done and steps < limit:
            SimulationManager.step(steps=1)
            steps += 1
            done = session.step(dt)
        status = "completed one lap" if done else f"stopped after {steps} steps"
    except Exception as exc:  # the runner's own checks raise (depth rejected, no progress, solve failed, ...)
        traceback.print_exc()
        status = f"error: {exc}"
        session = locals().get("session")
    wall = time.perf_counter() - t_start
    if session is not None:
        path = args.out / f"mpcc_run_{tag}.csv"
        session.save(path)
        h = np.array([r[:4] + (r[5],) for r in session.history], dtype=float)  # time, s, err, signed, solver ms
        if len(h):
            solves = h[:, 4][np.r_[True, np.diff(h[:, 4]) != 0] & (h[:, 4] > 0)]
            summary = (f"status: {status}\nphysics dt: {dt:.6f} s\nwall time: {wall:.1f} s\n"
                       f"logged steps: {len(h)} (sim time {h[-1, 0]:.2f} s after the 9 s warm-up)\n"
                       f"final progress s: {h[-1, 1]:.5f}\n"
                       f"tip contour error mm: RMS {np.sqrt(np.mean(h[:, 2] ** 2)):.4f}, mean {h[:, 2].mean():.4f}, "
                       f"max {h[:, 2].max():.4f}\n"
                       f"tip signed distance mm: min {h[:, 3].min():+.4f} (deepest), max {h[:, 3].max():+.4f}; "
                       f"peak depth {max(0.0, -h[:, 3].min()):.4f} mm (cap {1000 * cap if cap else float('nan'):.4f})\n"
                       f"solver ms over {len(solves)} solves: mean {solves.mean():.1f}, median {np.median(solves):.1f}, "
                       f"p95 {np.percentile(solves, 95):.1f}, max {solves.max():.1f}\n")
        else:
            summary = f"status: {status}\nno logged steps\n"
        (args.out / f"summary_{tag}.txt").write_text(summary, encoding="utf-8")
        print(f"[baseline] {path}\n{summary}", flush=True)
    else:
        (args.out / f"summary_{tag}.txt").write_text(f"status: {status}\nwall time: {wall:.1f} s\n", encoding="utf-8")
        print(f"[baseline] {status}", flush=True)
    app_utils.stop()
    app.close()


if __name__ == "__main__":
    main()
