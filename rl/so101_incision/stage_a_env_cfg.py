"""Stage A: SO-101 traces the incision contour 2 mm above the skin (no contact, no hand collision)."""

import os

try:  # Isaac Lab 3.1+ renamed isaaclab_physx to isaaclab_isaacsim
    from isaaclab_isaacsim.physics import PhysxCfg
except ImportError:
    from isaaclab_physx.physics import PhysxCfg

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.utils import PresetCfg

from . import mdp

from isaaclab_assets.robots.so101 import SO101_HIGH_PD_CFG  # isort: skip

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


@configclass
class StageASceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = replace(
        SO101_HIGH_PD_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=replace(SO101_HIGH_PD_CFG.spawn, variants={"Robot": "robot", "Sensor": "sensors", "Physics": "physx"}),
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    # visual reference only; added in play_mode so training physics stays unchanged
    ground: AssetBaseCfg | None = None


@configclass
class ActionsCfg:
    arm = base_mdp.RelativeJointPositionActionCfg(asset_name="robot", joint_names=ARM, scale=0.005,
                                                  preserve_order=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel)
        path = ObsTerm(func=mdp.path_obs)
        actions = ObsTerm(func=base_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_on_contour = EventTerm(func=mdp.reset_on_contour, mode="reset")


@configclass
class RewardsCfg:
    progress = RewTerm(func=mdp.progress, weight=1.0, params={"sigma": 0.003})
    tracking = RewTerm(func=mdp.tracking, weight=1.0, params={"sigma": 0.002})
    too_low = RewTerm(func=mdp.too_low, weight=-0.5, params={"floor": 0.001})
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.01)
    joint_vel = RewTerm(func=base_mdp.joint_vel_l2, weight=-0.001)
    failed = RewTerm(func=base_mdp.is_terminated_term, weight=-20.0,
                     params={"term_keys": ["off_path", "below_skin"]})
    laps = RewTerm(func=mdp.laps_metric, weight=0.0)  # logging only


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    off_path = DoneTerm(func=mdp.off_path, params={"limit": 0.015})
    # warm start is on the skin (height ~0), so allow 1 mm of depth before ending the episode
    below_skin = DoneTerm(func=mdp.below_skin, params={"depth": 0.001})


@configclass
class StageAPhysicsCfg(PresetCfg):
    isaacsim_physx: PhysxCfg = PhysxCfg()
    default = isaacsim_physx


@configclass
class SO101IncisionStageAEnvCfg(ManagerBasedRLEnvCfg):
    scene: StageASceneCfg = StageASceneCfg(num_envs=2048, env_spacing=1.0, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    sim: SimulationCfg = SimulationCfg(physics=StageAPhysicsCfg(), dt=0.01)

    def __post_init__(self):
        self.decimation = 2  # 100 Hz sim -> 50 Hz control
        self.episode_length_s = 10.0
        self.sim.render_interval = self.decimation
        # camera close to the hand: HandFrame is at (0, -0.21, 0.03) in the robot base frame
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.25, -0.45, 0.30), lookat=(0.0, -0.20, 0.05))
        # STAGE_VIEW=1: open a Kit window during training that follows env 0 (slower; off by default)
        if os.environ.get("STAGE_VIEW"):
            from isaaclab_visualizers.kit import KitVisualizerCfg

            self.sim.visualizer_cfgs = [
                KitVisualizerCfg(eye=(0.45, -0.45, 0.35), lookat=(0.0, 0.0, 0.08), origin_type="env",
                                 origin_env_index=0, max_visible_envs=4)
            ]
        # STAGE_VIEW=1: open a Kit window during training that follows env 0 (slower; off by default)
        if os.environ.get("STAGE_VIEW"):
            from isaaclab_visualizers.kit import KitVisualizerCfg

            self.sim.visualizer_cfgs = [
                KitVisualizerCfg(eye=(0.45, -0.45, 0.35), lookat=(0.0, 0.0, 0.08), origin_type="env",
                                 origin_env_index=0, max_visible_envs=4)
            ]

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 1
        # ground plane 5 mm below the robot base so the video has a visual reference
        self.scene.ground = AssetBaseCfg(
            prim_path="/World/ground",
            spawn=sim_utils.GroundPlaneCfg(),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.005)),
        )
        # Video frames come from a headless Kit visualizer. Its eye/lookat are WORLD coordinates
        # unless origin_type="env", and env 0 is not at the world origin when num_envs > 1.
        # Set STAGE_A_CAM=close for the close-up of the hand once the far view shows the robot.
        from isaaclab_visualizers.kit import KitVisualizerCfg

        if os.environ.get("STAGE_A_CAM") == "close":
            eye, lookat = (0.45, -0.45, 0.35), (0.0, 0.0, 0.08)  # medium shot centred on the robot
        else:
            eye, lookat = (1.5, -1.5, 1.2), (0.0, 0.0, 0.0)
        self.sim.visualizer_cfgs = [
            KitVisualizerCfg(headless=True, eye=eye, lookat=lookat, origin_type="env", origin_env_index=0)
        ]
