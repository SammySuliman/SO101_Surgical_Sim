"""SO-101 scalpel incision tasks (term project). Stage A: trace the contour 2 mm above the skin."""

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
