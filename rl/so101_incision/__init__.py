"""SO-101 scalpel incision tasks (term project).

IsaacContrib-Incision-StageA-SO101: original stage A (one continuous lap, original hand pose, legacy data).
IsaacContrib-Incision-StageA-TwoStroke-SO101: placed hand, two apex-to-apex strokes, blade square, edge leading.
IsaacContrib-Incision-StageB-SO101: the two-stroke task with the target lowered onto the skin and a 0.0944 mm depth cap.
IsaacContrib-Incision-StageB-Band-SO101: stage B aiming 0.0472 mm into the skin, rewarded for staying in the 0-0.0944 mm band.
"""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacContrib-Incision-StageA-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_env_cfg:SO101IncisionStageAEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StageAPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Incision-StageA-TwoStroke-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_two_stroke_env_cfg:SO101IncisionStageATwoStrokeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StageATwoStrokePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Incision-StageB-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_two_stroke_env_cfg:SO101IncisionStageBEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StageBPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Incision-StageB-Band-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_two_stroke_env_cfg:SO101IncisionStageBBandEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StageBBandPPORunnerCfg",
    },
)
