"""Stage A, two strokes, placed hand: trace each apex-to-apex stroke 2 mm above the skin,
blade square to the skin and edge leading.

The hand sits where util/plan_placement.py put it (util/mpcc_data/placement_current.json, baked into
rl/stage_a_path.npz). One episode = one stroke; reset at apex A of stroke 1 or 2 with the planner's
joints. The original stage-A task (stage_a_env_cfg.py) is unchanged.
"""

import os

from isaaclab_physx.physics import PhysxCfg

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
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

from . import mdp_two_stroke as mdp
from . import safety_two_stroke as safety
from . import tissue_two_stroke as tissue
from . import visuals_two_stroke as visuals
from .actions_two_stroke import arm_action_cfg
from .robot_cfg import robot_name, selected_robot_cfg

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

CONTROL_DT = 0.02  # 100 Hz physics, decimation 2
PATH_SPACING_M = 0.00018  # rl/make_stage_a_path.py SPACING
TARGET_SPEED_M_S = 0.003  # progress is rewarded up to this tip speed (3 mm/s)
BEVEL_LIMIT_DEG = 10.0  # agreed limit; the penalty is 1 at this angle
BEVEL_TERMINATE_DEG = 15.0
EDGE_TERMINATE_DEG = 45.0


@configclass
class TwoStrokeSceneCfg(InteractiveSceneCfg):
    # P1: the Isaac Sim scene's SO-101 (authored drives, gravity on) by default; STAGE_A2_ROBOT=idealized
    # gives the gravity-off stiff-PD robot PPO v3 was first trained on (see robot_cfg.py)
    robot: ArticulationCfg = replace(selected_robot_cfg(), prim_path="{ENV_REGEX_NS}/Robot")
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    hand: AssetBaseCfg | None = None  # visual hand, added in play mode (see play_mode)


@configclass
class ActionsCfg:
    # 0.06 rad/step (3.4 deg). At 3 mm/s the 16 training shapes need up to 3.5 deg/step at their fastest
    # point (1.9-3.5 deg/step peak per shape, measured on the planner joints at 0.18 mm spacing).
    # 0.03 covered none of those peaks: the policy had to run ahead to pre-rotate the wrist, and once
    # running ahead was limited to 3 mm it sank into the skin at ~85% of the held-out shape's stroke 1
    # (peak 2.9 deg/step). 0.01 was too small even on average.
    # Realistic robot: the action is accumulated on the previous joint target instead of the measured joint
    # position, with the scale (0.0058 rad/step) matched to the joint change this action produced on the
    # idealized robot (STAGE_A2_ACTION, actions_two_stroke.py); the idealized robot keeps the v3 action.
    arm = arm_action_cfg(base_mdp.RelativeJointPositionActionCfg(asset_name="robot", joint_names=ARM, scale=0.06,
                                                                 preserve_order=True), robot_name())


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
    # realistic robot: start at rest under gravity (joint targets offset by tau_g / k, see mdp_two_stroke.py)
    reset_at_stroke_start = EventTerm(func=mdp.reset_at_stroke_start, mode="reset",
                                      params={"start_fraction_max": 0.0, "start_noise": True,
                                              "hold_gravity": robot_name() == "realistic"})
    draw: EventTerm | None = None  # play mode only: stand-in scalpel, path and reference (visuals_two_stroke.py)
    tissue: EventTerm | None = None  # tissue tasks only: per-episode tissue factor (tissue_two_stroke.py)


@configclass
class RewardsCfg:
    # progress weight 3: at the target speed (1/3 index per step) it pays about as much as tracking
    progress = RewTerm(func=mdp.progress, weight=3.0,
                       params={"sigma": 0.003, "max_indices_per_step": TARGET_SPEED_M_S * CONTROL_DT / PATH_SPACING_M})
    # track the MOVING reference (3 mm/s), not the nearest path point, so hovering at apex A does not pay
    tracking = RewTerm(func=mdp.tracking_ref, weight=1.0, params={"sigma": 0.003})
    too_low = RewTerm(func=mdp.too_low, weight=-0.5, params={"floor": 0.001})
    # -1.5 (was -0.5): worst bevel per episode was 10.5-11 deg against the 10 deg limit
    bevel = RewTerm(func=mdp.bevel_penalty, weight=-1.5, params={"scale_deg": BEVEL_LIMIT_DEG})
    edge = RewTerm(func=mdp.edge_penalty, weight=-0.5, params={"scale_deg": 10.0})
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.01)
    joint_vel = RewTerm(func=base_mdp.joint_vel_l2, weight=-0.001)
    # one-off terms: Isaac Lab multiplies every reward by the step dt (0.02 s), so weight = bonus / dt
    success = RewTerm(func=mdp.success, weight=20.0 / CONTROL_DT)  # +20 once per completed stroke
    failed = RewTerm(func=base_mdp.is_terminated_term, weight=-5.0 / CONTROL_DT,  # -5 once
                     params={"term_keys": ["off_path", "below_skin", "bevel_exceeded", "edge_lost", "fell_behind", "ran_ahead"]})
    past_end: RewTerm | None = None  # generalization tasks only (see _gen_obs)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    stroke_done = DoneTerm(func=mdp.stroke_done)
    # 3 mm (was 15 mm): on an unseen shape the policy left the path by up to 11 mm and cut across to the
    # end of the stroke, which still counted as a completed stroke
    off_path = DoneTerm(func=mdp.off_path, params={"limit": 0.003})
    # reset joints put the tip on the skin (height 0); allow 1 mm before ending the episode
    below_skin = DoneTerm(func=mdp.below_skin, params={"depth": 0.001})
    bevel_exceeded = DoneTerm(func=mdp.bevel_exceeded, params={"limit_deg": BEVEL_TERMINATE_DEG})
    edge_lost = DoneTerm(func=mdp.edge_lost, params={"limit_deg": EDGE_TERMINATE_DEG})
    # more than ~10 mm (55 indices) behind the 3 mm/s reference
    fell_behind = DoneTerm(func=mdp.fell_behind, params={"limit": 55})
    # more than ~5 mm (28 indices) ahead of the reference: racing for the completion bonus is a failure
    ran_ahead = DoneTerm(func=mdp.ran_ahead, params={"limit": 17})  # ~3 mm (was 28, ~5 mm)


@configclass
class CurriculumCfg:
    # logging only: per-episode stroke fraction, completion, bevel and lag (Curriculum/episode_stats/*)
    episode_stats = CurrTerm(func=mdp.episode_stats)
    tissue_ramp: CurrTerm | None = None  # tissue tasks only: fade the tissue force in (tissue_two_stroke.py)


@configclass
class TwoStrokePhysicsCfg(PresetCfg):
    isaacsim_physx: PhysxCfg = PhysxCfg()
    default = isaacsim_physx


@configclass
class SO101IncisionStageATwoStrokeEnvCfg(ManagerBasedRLEnvCfg):
    scene: TwoStrokeSceneCfg = TwoStrokeSceneCfg(num_envs=2048, env_spacing=1.0, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    sim: SimulationCfg = SimulationCfg(physics=TwoStrokePhysicsCfg(), dt=0.01)

    def __post_init__(self):
        self.decimation = 2  # 100 Hz sim -> 50 Hz control
        # a 45.8 mm stroke at 3 mm/s takes ~15 s
        self.episode_length_s = 20.0
        self.sim.render_interval = self.decimation
        # the placed hand is around (0.03, -0.34, 0.08) in the robot base frame
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.30, -0.60, 0.35), lookat=(0.03, -0.34, 0.08))
        # stage E: depth safety filter on the policy's actions (STAGE_A2_SAFETY=1), in play/eval and, for the
        # filter-trained variant, in training too. Set here, before the tissue tasks wrap the action, so the
        # tissue action inherits the filter's process_actions.
        if os.environ.get("STAGE_A2_SAFETY", "0") == "1":
            self.actions.arm = safety.safe_action_cfg(self.actions.arm, cap=mdp.DEPTH_CAP)

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 4
        # Optional: close the jaw on the scalpel handle (looks only), e.g. STAGE_A2_PLAY_GRIPPER=-0.035.
        # Off by default: closing it to -0.035 rad made PhysX throw the arm off the path within 2 steps.
        # start offset (on by default, as in training); STAGE_A2_START_NOISE=0 starts exactly on the path
        if os.environ.get("STAGE_A2_START_NOISE", "1") == "0":
            self.events.reset_at_stroke_start.params["start_noise"] = False
        # evaluation run (STAGE_A2_EVAL=1): only completion or time-out ends an episode; everything else
        # (off path, too deep, bevel, ...) is recorded (STAGE_A2_CSV) instead of cutting the run short
        if os.environ.get("STAGE_A2_EVAL", "0") == "1":
            for name in ("off_path", "below_skin", "bevel_exceeded", "edge_lost", "fell_behind", "ran_ahead"):
                setattr(self.terminations, name, None)
            self.rewards.failed = None
        jaw = os.environ.get("STAGE_A2_PLAY_GRIPPER", "none")
        if jaw.strip().lower() != "none":
            self.events.reset_at_stroke_start.params["gripper_rad"] = float(jaw)
        # drawing only (no physics); redrawn every step
        self.events.draw = EventTerm(func=visuals.draw, mode="interval", interval_range_s=(0.0, 0.0),
                                     is_global_time=True)
        hand_usd = os.environ.get("STAGE_A2_HAND_USD", str(mdp.hand_asset_for_path()))
        if os.path.isfile(hand_usd):
            self.scene.hand = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Hand", spawn=sim_utils.UsdFileCfg(usd_path=hand_usd))


# --- stage B: target on the skin, 0.0944 mm depth cap -------------------------------------------------------


@configclass
class StageBRewardsCfg(RewardsCfg):
    too_low = None  # stage A kept the tip 1 mm above the skin; stage B aims at the skin itself
    # mm deeper than the 0.0944 mm cap: 1 mm too deep costs 5x what perfect tracking earns
    depth = RewTerm(func=mdp.depth_over_cap, weight=-5.0, params={"cap": mdp.DEPTH_CAP})
    # sub-millimetre tracking: the 3 mm-wide tracking term barely changes over 0.1 mm
    tracking_fine = RewTerm(func=mdp.tracking_ref, weight=1.0, params={"sigma": 0.0003})


@configclass
class StageBCurriculumCfg(CurriculumCfg):
    # lower the target from 2 mm above the skin to the skin over the first 100k steps (~4200 iterations),
    # then hold it; logged as Curriculum/lower_target/target_height_mm
    lower_target = CurrTerm(func=mdp.lower_target,
                            params={"start_mm": 2.0, "end_mm": 0.0, "start_step": 0, "end_step": 100_000})


@configclass
class SO101IncisionStageBEnvCfg(SO101IncisionStageATwoStrokeEnvCfg):
    """Stage B: the stage-A task with the target lowered onto the skin (curriculum) and a depth cap.

    Same observations and actions as stage A, so a stage-A checkpoint can be fine-tuned (--resume).
    Depth = how far the tip is below the skin along the path normal (geometric, no tissue model)."""

    rewards: StageBRewardsCfg = StageBRewardsCfg()
    curriculum: StageBCurriculumCfg = StageBCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.below_skin.params["depth"] = 0.0005  # training hard limit: 0.5 mm into the skin

    def play_mode(self):
        super().play_mode()
        # play and evaluate at the final target height (STAGE_B_TARGET_MM overrides, e.g. 0.5)
        final = float(os.environ.get("STAGE_B_TARGET_MM", self.curriculum.lower_target.params["end_mm"]))
        self.curriculum.lower_target.params.update(start_mm=final, end_mm=final)


# --- stage B band: cut 0 to 0.0944 mm into the skin, aiming at the middle of the band ---------------------------

BAND_MM = (0.0, 1000 * mdp.DEPTH_CAP)  # depth band into the skin [mm]; the top is the cap


@configclass
class StageBBandRewardsCfg(StageBRewardsCfg):
    # 1 while the tip is 0..0.0944 mm into the skin; halves about every 0.035 mm outside the band
    band = RewTerm(func=mdp.band_reward, weight=1.0, params={"sigma": 0.00005})


@configclass
class StageBBandCurriculumCfg(CurriculumCfg):
    # continue from the stage-B model (target on the skin) and lower the target to the middle of the band,
    # 0.0472 mm into the skin, over the first 30k steps (~1250 iterations)
    lower_target = CurrTerm(func=mdp.lower_target,
                            params={"start_mm": 0.0, "end_mm": -sum(BAND_MM) / 2, "start_step": 0,
                                    "end_step": 30_000, "band_low_mm": BAND_MM[0], "band_high_mm": BAND_MM[1]})


@configclass
class SO101IncisionStageBBandEnvCfg(SO101IncisionStageBEnvCfg):
    """Stage B band: the target goes 0.0472 mm into the skin and the policy is rewarded for keeping the tip
    inside the 0..0.0944 mm band (actually cutting, never deeper than the cap). Same observations and
    actions as stage B, so it fine-tunes the stage-B model (--resume)."""

    rewards: StageBBandRewardsCfg = StageBBandRewardsCfg()
    curriculum: StageBBandCurriculumCfg = StageBBandCurriculumCfg()



# --- stage B deep: the 0.5-1.5 mm band from the original plan (target 1.0 mm into the skin) -------------------

DEEP_BAND_MM = (0.5, 1.5)  # depth band into the skin [mm]; the top (1.5 mm) is the cap


@configclass
class StageBDeepRewardsCfg(StageBBandRewardsCfg):
    # -5 per mm deeper than the 1.5 mm cap
    depth = RewTerm(func=mdp.depth_over_cap, weight=-5.0, params={"cap": DEEP_BAND_MM[1] / 1000})
    # band 10x wider than the 0.0944 mm one, so the fall-off outside it is 5x wider too (0.25 mm)
    band = RewTerm(func=mdp.band_reward, weight=1.0, params={"sigma": 0.00025})


@configclass
class StageBDeepCurriculumCfg(CurriculumCfg):
    # continue from the band model (target 0.047 mm deep) and lower the target to 1.0 mm deep over the first
    # 30k steps (~1250 iterations)
    lower_target = CurrTerm(func=mdp.lower_target,
                            params={"start_mm": -0.0472, "end_mm": -sum(DEEP_BAND_MM) / 2, "start_step": 0,
                                    "end_step": 30_000, "band_low_mm": DEEP_BAND_MM[0],
                                    "band_high_mm": DEEP_BAND_MM[1]})


@configclass
class SO101IncisionStageBDeepEnvCfg(SO101IncisionStageBBandEnvCfg):
    """Stage B deep: the 0.5-1.5 mm band of the original project plan, aiming 1.0 mm into the skin. Same
    observations and actions as the band task, so it fine-tunes the band model (--resume). Depth is still
    geometric (no tissue model)."""

    rewards: StageBDeepRewardsCfg = StageBDeepRewardsCfg()
    curriculum: StageBDeepCurriculumCfg = StageBDeepCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.below_skin.params["depth"] = 0.0025  # training hard limit: 1 mm past the cap


# --- stage C, tissue (*-Tissue-*): resistive force on the scalpel + whole-scalpel depth rule ----------------------
# The shared tissue model (scalpel_tissue.py / tissue_params.json) acts on the tool tip at every physics substep,
# exactly as in the evaluation runner, with a per-episode random tissue factor; the depth penalty covers the whole
# scalpel (the shared stand-in: tip, blade, handle), the rule MPCC's depth rows use. Same observations and actions
# as the band / deep tasks, so these fine-tune rl/checkpoints/v3_realistic/{band,deep}/model_*.pt (--checkpoint).
# The target depth is already reached, so the lower_target curriculum holds it; the tissue fades in instead.

TISSUE_RAMP_STEPS = 30_000  # ~1250 iterations


def _tissue(cfg, band_mm):
    cfg.actions.arm = tissue.tissue_action_cfg(cfg.actions.arm)
    cfg.events.tissue = EventTerm(func=tissue.randomize_tissue, mode="reset")
    cfg.curriculum.tissue_ramp = CurrTerm(func=tissue.tissue_ramp, params={"end_step": TISSUE_RAMP_STEPS})
    final = -sum(band_mm) / 2
    cfg.curriculum.lower_target.params.update(start_mm=final, end_mm=final)
    cfg.rewards.depth = RewTerm(func=mdp.body_depth_over_cap, weight=-5.0, params={"cap": band_mm[1] / 1000})


def _tissue_play(cfg):
    # evaluation and play: the nominal tissue (factor 1), at full strength from the first step
    cfg.events.tissue.params["fixed"] = float(os.environ.get("STAGE_A2_TISSUE_FACTOR", "1.0"))
    cfg.curriculum.tissue_ramp.params["end_step"] = 0


@configclass
class SO101IncisionStageBBandTissueEnvCfg(SO101IncisionStageBBandEnvCfg):
    """Depth A (0-0.0944 mm) with tissue resistance; fine-tunes the band model."""

    def __post_init__(self):
        super().__post_init__()
        _tissue(self, BAND_MM)

    def play_mode(self):
        super().play_mode()
        _tissue_play(self)


@configclass
class SO101IncisionStageBDeepTissueEnvCfg(SO101IncisionStageBDeepEnvCfg):
    """Depth B (0.5-1.5 mm) with tissue resistance; fine-tunes the deep model."""

    def __post_init__(self):
        super().__post_init__()
        _tissue(self, DEEP_BAND_MM)

    def play_mode(self):
        super().play_mode()
        _tissue_play(self)


# --- generalization (*-Gen-*): ~15 mm lookahead plus the travel heading ahead ------------------------------------
# A different observation size, so these tasks train from scratch (stage A) in their own experiment folder
# (so101_incision_gen) and their stage B / band runs --resume from there.


def _gen_obs(cfg):
    cfg.observations.policy.path.params = {"lookahead": mdp.LOOKAHEAD_GEN, "heading_ahead": mdp.HEADING_AHEAD_GEN}
    # -2 per mm beyond the end of the stroke: on mix_c the band model ran 2.6-4 mm past the end of stroke 1
    cfg.rewards.past_end = RewTerm(func=mdp.past_end, weight=-2.0)


@configclass
class SO101IncisionStageAGenEnvCfg(SO101IncisionStageATwoStrokeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _gen_obs(self)


@configclass
class SO101IncisionStageBGenEnvCfg(SO101IncisionStageBEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _gen_obs(self)


@configclass
class SO101IncisionStageBBandGenEnvCfg(SO101IncisionStageBBandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _gen_obs(self)
