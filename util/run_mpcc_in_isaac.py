"""Run one stationary-hand SO-101 MPCC lap from Isaac Sim's Script Editor."""

import builtins
import csv
from importlib import invalidate_caches, reload
from datetime import datetime
from pathlib import Path
import sys
from tempfile import gettempdir
from types import ModuleType
import time
import traceback

import numpy as np
from pxr import UsdGeom
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

def find_util_folder():
    script_file = globals().get("__file__")
    if script_file:
        candidate = Path(script_file).resolve().parent
        if (candidate / "so101_mpcc.py").is_file():
            return candidate

    # Kit Script Editor may execute the tab as a temporary file.
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    stage_file = stage.GetRootLayer().realPath if stage else ""
    if stage_file:
        candidate = Path(stage_file).resolve().parent / "util"
        if (candidate / "so101_mpcc.py").is_file():
            return candidate
    raise RuntimeError("Open the saved SO-101 scene from the project containing this util folder.")


FILES = find_util_folder()
DATA = FILES / "mpcc_data"
sys.path.insert(0, str(FILES))
invalidate_caches()

import check_contour_surface

# Script Editor keeps imported modules alive across runs.
if not hasattr(check_contour_surface, "hand_triangles_in_frame"):
    reload(check_contour_surface)
from contour_reference import ContourReference
from hand_signed_distance import DEFAULT_MAX_DEPTH_M, HandSignedDistance

from scalpel_depth import ScalpelDepthMonitor, tool_triangles_in_tip
from so101_kinematics import JOINT_NAMES, ROBOT_PATH, SO101Kinematics
from so101_mpcc import SO101MPCC

# Load the new helper from disk even if Kit cached an older util directory listing.
seed_source = FILES / "relocate_joint_seed.py"
if not seed_source.is_file():
    raise RuntimeError(f"Missing MPCC helper alongside the runner: {seed_source}")
seed_relocation = ModuleType("relocate_joint_seed")
seed_relocation.__file__ = str(seed_source)
exec(compile(seed_source.read_bytes(), str(seed_source), "exec"), vars(seed_relocation))

ENABLE_DEPTH_CAP = True
MAX_DEPTH_MM = 1000 * DEFAULT_MAX_DEPTH_M
LAP_SECONDS = 30.0
HORIZON = 4
CONTROL_STEPS = 6
SESSION_KEY = "_so101_mpcc_session"


def load_joint_seed(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    expected = ["s", *(f"{name}_rad" for name in JOINT_NAMES)]
    with path.open(newline="") as stream:
        header = next(csv.reader(stream))
    if (header != expected or data.ndim != 2 or data.shape[1] != 6
            or not np.isfinite(data).all() or data[0, 0] != 0 or data[-1, 0] != 1
            or np.any(np.diff(data[:, 0]) <= 0) or not np.array_equal(data[0, 1:], data[-1, 1:])):
        raise ValueError("Expected a closed SO-101 joint seed with progress from 0 to 1.")
    return CubicSpline(data[:, 0], data[:, 1:], axis=0, bc_type="periodic")


class MPCCSession:
    def __init__(self, stage, arm, contour, seed, field, depth_cap, report):
        self.stage, self.arm, self.contour, self.seed, self.field = stage, arm, contour, seed, field
        self.report = report
        self.depth_cap = depth_cap
        self.model = SO101Kinematics.from_stage(stage)
        self.hand = stage.GetPrimAtPath("/World/HandFrame")
        if not self.hand:
            raise ValueError("HandFrame is missing.")
        self.hand_from_world = self.read_hand_transform()
        self.prepared_hand_from_world = self.hand_from_world.copy()
        start_tip = self.hand_from_world @ self.model.tip_pose(seed(0))
        if np.linalg.norm(start_tip[:3, 3] - contour.position(0)) > 0.00025:
            raise ValueError("The fixed starting pose does not match this HandFrame and contour.")
        triangles = tool_triangles_in_tip(stage, self.model) if depth_cap is not None else None
        self.monitor = (ScalpelDepthMonitor(field.nearest.triangles, triangles)
                        if depth_cap is not None else None)
        vertices = np.unique(triangles.reshape(-1, 3), axis=0) if self.monitor else None
        self.optimizer = SO101MPCC(self.model, contour, seed, field if self.monitor else None,
                                   vertices, depth_cap, HORIZON, LAP_SECONDS)
        meta = arm.shared_metatype
        self.joints = [list(meta.dof_names).index(name) for name in JOINT_NAMES]
        self.gripper = list(meta.link_names).index("gripper")
        self.row = np.array([0], dtype=np.uint32)
        self.target = arm.get_dof_position_targets().copy()
        self.target_velocity = arm.get_dof_velocity_targets().copy()
        self.correction = np.zeros(5)
        self.nominal = seed(0)
        self.time = 0.
        self.warmup = 0.
        self.s = self.s1 = 0.
        self.q0 = self.q1 = self.nominal.copy()
        self.segment_tick = CONTROL_STEPS
        self.history = []
        self.solver_ms = 0.

    def read_hand_transform(self):
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(self.hand)
        return np.asarray(matrix.GetInverse()).T.copy()

    def initialize_pose(self):
        """Simulation-only initialization at the checked starting pose."""
        q = self.arm.get_dof_positions().copy()
        q[0, self.joints] = self.nominal
        self.arm.set_dof_positions(q, self.row)
        self.arm.set_dof_velocities(np.zeros_like(q), self.row)
        self.send(self.nominal, np.zeros(5))

    def send(self, q, velocity):
        lo, hi = self.model.joint_limits_rad.T
        self.target[0, self.joints] = np.clip(q, lo, hi)
        self.target_velocity[0, self.joints] = velocity
        self.arm.set_dof_position_targets(self.target, self.row)
        self.arm.set_dof_velocity_targets(self.target_velocity, self.row)

    def tip_to_hand(self):
        pose = self.arm.get_link_transforms()[0, self.gripper]
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        transform[:3, 3] = pose[:3]
        return self.hand_from_world @ transform @ self.model.tip_to_gripper

    def step(self, dt):
        """Run after a physics step and send targets for the following step."""
        if not np.isclose(dt, 1/60, rtol=1e-3):
            raise RuntimeError(f"This draft expects 60 Hz physics. Measured dt was {dt:g} s.")
        hand_from_world = self.read_hand_transform()
        if not np.allclose(hand_from_world, self.prepared_hand_from_world, atol=1e-8, rtol=0):
            raise RuntimeError("HandFrame moved during the run. Stop and rerun to prepare a new joint seed.")
        measured = self.arm.get_dof_positions()[0, self.joints].copy()
        if self.warmup < 9.0:
            if self.warmup >= 3.0:
                self.correction = np.clip(self.correction + 0.04*(self.nominal-measured), -.025, .025)
            self.send(self.nominal + self.correction, np.zeros(5))
            self.warmup += dt
            return False

        self.hand_from_world = hand_from_world
        tip = self.tip_to_hand()
        signed = self.field(tip[:3, 3])
        fraction = min(self.segment_tick / CONTROL_STEPS, 1.)
        progress = self.s + fraction*(self.s1-self.s)
        error = np.linalg.norm(tip[:3, 3]-self.contour.position(progress))
        body_ok = self.monitor is None or self.monitor.allows(tip, self.depth_cap)
        self.history.append((self.time, progress, 1000*error, 1000*signed,
                             "" if self.monitor is None else int(body_ok), self.solver_ms))
        if self.monitor is not None and (signed < -self.depth_cap or not body_ok):
            raise RuntimeError(f"Measured depth check rejected progress s={progress:.5f} "
                               f"(tip signed distance {signed*1000:+.4f} mm).")
        if self.segment_tick == CONTROL_STEPS:
            if self.s1 >= 1 - 1e-8:
                return True
            if abs(progress - round(progress, 1)) < 0.002:
                self.report(f"SO-101 MPCC progress: {progress:.1%}")
            self.s = self.s1
            self.q0 = self.nominal.copy()
            started = time.perf_counter()
            self.q1, self.s1 = self.optimizer.solve(measured, self.s, self.hand_from_world,
                                                    CONTROL_STEPS*dt)
            self.solver_ms = 1000*(time.perf_counter()-started)
            if self.s1 - self.s < 1e-7:
                raise RuntimeError("The MPCC solve made no forward progress.")
            if self.monitor is not None:
                command_tip = self.hand_from_world @ self.model.tip_pose(self.q1)
                if (self.field(command_tip[:3, 3]) < -self.depth_cap
                        or not self.monitor.allows(command_tip, self.depth_cap)):
                    raise RuntimeError(f"Predicted command rejected by full mesh guard at s={self.s1:.5f}.")
            self.segment_tick = 0

        self.correction = np.clip(self.correction + 0.04*(self.nominal-measured), -.025, .025)
        self.segment_tick += 1
        fraction = self.segment_tick / CONTROL_STEPS
        progress = self.s + fraction*(self.s1-self.s)
        base = self.seed(progress)
        offset0 = self.q0 - self.seed(self.s)
        offset1 = self.q1 - self.seed(self.s1)
        self.nominal = base + (1-fraction)*offset0 + fraction*offset1
        velocity = (self.seed(progress, 1)*(self.s1-self.s) + offset1-offset0)/(CONTROL_STEPS*dt)
        self.send(self.nominal + self.correction, velocity)
        self.time += dt
        return False

    def save(self, path):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_s", "progress", "tip_error_mm", "tip_signed_distance_mm",
                             "body_cap_pass", "solver_time_ms"))
            writer.writerows(self.history)


async def start():
    import omni.kit.app
    import omni.physics.tensors as tensors
    import omni.timeline
    import omni.usd
    from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
    from omni.kit.async_engine import run_coroutine

    previous = getattr(builtins, SESSION_KEY, None)
    if previous is not None:
        previous()
    usd_context = omni.usd.get_context()
    stage = usd_context.get_stage()
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing() or stage is None or not stage.GetPrimAtPath(ROBOT_PATH):
        raise RuntimeError("Open the SO-101 surgical stage, press Play, then run this script.")
    if not np.isclose(SimulationManager.get_physics_dt(), 1/60, rtol=1e-3):
        raise RuntimeError("Set the Isaac Sim physics scene to 60 Hz before running this draft.")
    root = Path(stage.GetRootLayer().realPath)
    if not root.is_file():
        raise RuntimeError("Use the saved surgical USD scene.")
    app = omni.kit.app.get_app()
    for _ in range(300):
        if usd_context.get_stage() != stage or not timeline.is_playing():
            raise RuntimeError("Play the SO-101 stage until physics initializes.")
        if SimulationManager.get_physics_simulation_view() is not None:
            break
        await app.next_update_async()
    else:
        raise RuntimeError("Isaac Sim did not initialize physics. Press Stop, then Play and rerun.")

    # Use the GUI's initialized NumPy view when available. Any new view must
    # name the active USD context explicitly because Kit's default ID can be unset.
    sim = SimulationManager.get_physics_sim_view() if SimulationManager.get_backend() == "numpy" else None
    if sim is None:
        if SimulationManager.is_gpu_dynamics_enabled():
            raise RuntimeError("This draft uses CPU PhysX tensors. Disable GPU Dynamics and restart Play.")
        sim = tensors.create_simulation_view("numpy", stage_id=usd_context.get_stage_id(), backend="physx")
        sim.set_subspace_roots("/")
    arm = sim.create_articulation_view(str(ROBOT_PATH.AppendChild("root_joint")))
    if arm.count != 1:
        raise RuntimeError("The SO-101 physics articulation is unavailable.")
    contour = ContourReference.from_json(DATA / "surface_path_drag_refit.json")
    seed = load_joint_seed(DATA / "contour_drag_clearance_seed.csv")
    field = HandSignedDistance(check_contour_surface.hand_triangles_in_frame(stage))
    cap = MAX_DEPTH_MM / 1000 if ENABLE_DEPTH_CAP else None
    if cap is not None and (not np.isfinite(cap) or cap < 0):
        raise ValueError("MAX_DEPTH_MM must be a finite nonnegative number.")
    model = SO101Kinematics.from_stage(stage)
    hand = stage.GetPrimAtPath("/World/HandFrame")
    hand_to_world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(hand)).T.copy()
    if seed_relocation.seed_tracking_error(model, contour, seed, hand_to_world, np.linspace(0, 1, 17)).max() > 1e-5:
        print("Preparing a new joint trajectory for the current HandFrame. The arm will wait.")
        monitor = (ScalpelDepthMonitor(field.nearest.triangles, tool_triangles_in_tip(stage, model))
                   if cap is not None else None)
        seed = seed_relocation.regenerate_seed(model, contour, seed, hand_to_world, field, monitor, cap, LAP_SECONDS)
        log_folder = Path(gettempdir()) / "so101_mpcc_runs"
        log_folder.mkdir(exist_ok=True)
        seed_file = log_folder / f"relocated_seed_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        np.savetxt(seed_file, np.column_stack((seed.x, seed(seed.x))), delimiter=",",
                   header="s," + ",".join(f"{name}_rad" for name in JOINT_NAMES), comments="")
        print(f"SO-101 relocated joint seed: {seed_file}")
    session = MPCCSession(stage, arm, contour, seed, field, cap, print)
    session.initialize_pose()
    sim.update_articulations_kinematic()
    active = True
    callback_ids = []

    def stop(pause=False):
        nonlocal active, sim
        if not active:
            return
        active = False
        for callback_id in callback_ids:
            SimulationManager.deregister_callback(callback_id)
        sim = None
        if getattr(builtins, SESSION_KEY, None) is stop:
            delattr(builtins, SESSION_KEY)
        if pause:
            timeline.pause()
        log_folder = Path(gettempdir()) / "so101_mpcc_runs"
        log_folder.mkdir(exist_ok=True)
        path = log_folder / f"mpcc_run_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        session.save(path)
        print(f"SO-101 MPCC log: {path}")

    async def finish(pause):
        await omni.kit.app.get_app().next_update_async()
        stop(pause=pause)

    finishing = False
    def on_step(dt, context):
        nonlocal finishing
        if not active or finishing:
            return
        try:
            if stage != omni.usd.get_context().get_stage():
                raise RuntimeError("The stage changed during the run.")
            finishing = session.step(dt)
            if finishing:
                print("SO-101 MPCC completed one lap.")
        except Exception:
            traceback.print_exc()
            finishing = True
        if finishing:
            run_coroutine(finish(pause=True))

    def on_timeline_stop(event):
        run_coroutine(finish(pause=False))

    callback_ids.append(SimulationManager.register_callback(on_step, IsaacEvents.POST_PHYSICS_STEP))
    callback_ids.append(SimulationManager.register_callback(on_timeline_stop, IsaacEvents.TIMELINE_STOP))
    setattr(builtins, SESSION_KEY, stop)
    print("SO-101 MPCC armed. Initializing at the loop start for 9 simulation seconds.")
    print("Use Pause to suspend or Stop to end and save the run.")


async def launch():
    try:
        await start()
    except Exception:
        traceback.print_exc()


from omni.kit.async_engine import run_coroutine

run_coroutine(launch())
