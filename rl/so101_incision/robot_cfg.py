"""SO-101 robot configurations for the two-stroke tasks (P1: realistic robot).

``STAGE_A2_ROBOT`` picks the robot (default ``realistic``):

* ``realistic`` -> :data:`SO101_SCENE_CFG`: the exact robot USD that the Isaac Sim validation scene
  (``so101_surgical_sim.usd``, prim ``/World/so101_new_calib``) loads, NVIDIA's
  ``Isaac/6.2/Isaac/Robots/RobotStudio/so101_new_calib/so101_new_calib.usd`` with its default variants
  (Robot, Sensors, PhysX). Everything physical is left as authored in that USD: the joint drives
  (stiffness, damping, max force), the joint velocity limits, the joint limits, the articulation solver
  settings (32 position / 1 velocity iterations, self-collisions on) and gravity (on). The validation
  scene authors nothing over these, so training and validation simulate the same arm.
* ``idealized`` -> isaaclab_assets ``SO101_HIGH_PD_CFG``: gravity off, stiff PD (400/80), 10 N m. PPO
  version 3 was first trained on it (the preliminary report's Table II). Kept for the idealized-vs-
  realistic ablation.

Note: isaaclab_assets ``SO101_CFG`` is NOT the scene's robot. It loads a different asset
(``Robots_Multiphysics/RobotStudio/so101_new_calib_SysID``) whose PhysX drives differ (e.g.
shoulder_lift stiffness 0.834 vs 2.622 N m/deg, max force 3.35 vs 10 N m) and overrides the solver to
8/0 iterations without self-collisions. ``rl/check_robot_drives.py`` prints the values PhysX uses.

Both configurations share ``SO101_CFG``'s initial joint positions. They are the defaults that
``joint_pos_rel`` in the observation is measured from, so a policy port must use the same ones
(:data:`DEFAULT_JOINT_POS`).
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_assets.robots.so101 import SO101_CFG, SO101_HIGH_PD_CFG  # isort: skip

# the payload of /World/so101_new_calib in so101_surgical_sim.usd (Isaac Sim 6.2 asset server)
SCENE_ROBOT_USD = f"{ISAAC_NUCLEUS_DIR}/Robots/RobotStudio/so101_new_calib/so101_new_calib.usd"
# the variant selections the scene gets by default (the scene authors none)
SCENE_ROBOT_VARIANTS = {"Robot": "Robot", "Sensor": "Sensors", "Physics": "PhysX"}

# joint_pos_rel in the observation is relative to these (SO101_CFG's initial state, unchanged since v3)
DEFAULT_JOINT_POS = dict(SO101_CFG.init_state.joint_pos)

SO101_SCENE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=SCENE_ROBOT_USD,
        variants=SCENE_ROBOT_VARIANTS,
        # rigid_props / articulation_props left None: keep the USD's authored values (gravity on,
        # 32/1 solver iterations, self-collisions on), exactly as in the validation scene
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos=DEFAULT_JOINT_POS),
    actuators={
        # None = take stiffness, damping, effort and velocity limits from the USD joint drives
        "usd": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None),
    },
    # as in SO101_HIGH_PD_CFG (the v3 baseline); only affects soft-limit terms, which these tasks don't use
    soft_joint_pos_limit_factor=1.0,
)

# the idealized robot, with the variant selection the v3 task always used
SO101_IDEALIZED_CFG = replace(
    SO101_HIGH_PD_CFG,
    spawn=replace(SO101_HIGH_PD_CFG.spawn, variants={"Robot": "robot", "Sensor": "sensors", "Physics": "physx"}),
)

ROBOTS = {"realistic": SO101_SCENE_CFG, "idealized": SO101_IDEALIZED_CFG}


def robot_name() -> str:
    name = os.environ.get("STAGE_A2_ROBOT", "realistic").strip().lower()
    if name not in ROBOTS:
        raise ValueError(f"STAGE_A2_ROBOT={name!r}: expected one of {sorted(ROBOTS)}")
    return name


def selected_robot_cfg() -> ArticulationCfg:
    """The robot chosen by STAGE_A2_ROBOT (default: realistic)."""
    return ROBOTS[robot_name()]
