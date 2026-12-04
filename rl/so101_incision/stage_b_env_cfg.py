"""Stage B: SO-101 traces the incision contour inside a depth band below the skin, at a capped speed.

Changes from stage A:
- target path is DEPTH_BAND's middle below the skin (instead of 2 mm above it)
- progress (speed smoothed over ~0.1 s) is rewarded only up to TARGET_SPEED; above 1.5x it is penalized
- depth outside DEPTH_BAND is penalized; deeper than DEPTH_BAND[1] + 1 mm ends the episode
- actions are clipped to [-1, 1] (agent config) and the action-rate penalty is 5x higher
- 15 s episodes, so one full lap (91.6 mm) fits at the target speed
Depth is geometric (distance to the skin surface along its normal); the hand has no collision.
"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import isaaclab.envs.mdp as base_mdp

from . import mdp
from .stage_a_env_cfg import ObservationsCfg, SO101IncisionStageAEnvCfg

# Depth band [m below the skin]. TODO agree with the OC pair: RL plan 0.5-1.5 mm vs repo cap 0.0944 mm.
DEPTH_BAND = (0.0005, 0.0015)
TARGET_SPEED = 0.0075  # tip speed along the path [m/s]; one lap = 91.6 mm -> ~12 s


@configclass
class StageBObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        speed = ObsTerm(func=mdp.speed_obs, params={"speed": TARGET_SPEED})

    policy: PolicyCfg = PolicyCfg()


@configclass
class StageBRewardsCfg:
    progress = RewTerm(func=mdp.progress_capped, weight=1.0, params={"speed": TARGET_SPEED, "sigma": 0.003})
    # penalize only above 1.5x the target: a penalty right at the target made the first policy settle at ~0.5x
    overspeed = RewTerm(func=mdp.overspeed, weight=-0.5, params={"speed": TARGET_SPEED, "slack": 1.5})
    tracking = RewTerm(func=mdp.tracking, weight=1.0, params={"sigma": 0.002})
    depth_band = RewTerm(func=mdp.depth_band, weight=-0.5, params={"lo": DEPTH_BAND[0], "hi": DEPTH_BAND[1]})
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.05)
    joint_vel = RewTerm(func=base_mdp.joint_vel_l2, weight=-0.001)
    failed = RewTerm(func=base_mdp.is_terminated_term, weight=-20.0,
                     params={"term_keys": ["off_path", "too_deep"]})
    laps = RewTerm(func=mdp.laps_metric, weight=0.0)  # logging only


@configclass
class StageBTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    off_path = DoneTerm(func=mdp.off_path, params={"limit": 0.015})
    too_deep = DoneTerm(func=mdp.below_skin, params={"depth": DEPTH_BAND[1] + 0.001})


@configclass
class SO101IncisionStageBEnvCfg(SO101IncisionStageAEnvCfg):
    observations: StageBObservationsCfg = StageBObservationsCfg()
    rewards: StageBRewardsCfg = StageBRewardsCfg()
    terminations: StageBTerminationsCfg = StageBTerminationsCfg()
    path_lift: float = -sum(DEPTH_BAND) / 2  # target path: middle of the band, below the skin

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 15.0
        # Clipped action (1) x scale x PD gains (kp/kd = 400/80 = 5 /s) caps each joint's speed.
        # Stage A's scale 0.005 gave 0.025 rad/s, which limited the tip to ~4 mm/s (first stage-B runs).
        self.actions.arm.scale = 0.025
