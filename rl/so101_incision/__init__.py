"""SO-101 scalpel incision tasks (term project).

IsaacContrib-Incision-StageA-SO101: original stage A (one continuous lap, original hand pose, legacy data).
IsaacContrib-Incision-StageA-TwoStroke-SO101: placed hand, two apex-to-apex strokes, blade square, edge leading.
IsaacContrib-Incision-StageB-SO101: the two-stroke task with the target lowered onto the skin and a 0.0944 mm depth cap.
IsaacContrib-Incision-StageB-Band-SO101: stage B aiming 0.0472 mm into the skin, rewarded for staying in the 0-0.0944 mm band.
IsaacContrib-Incision-StageB-Deep-SO101: the 0.5-1.5 mm band of the original plan (target 1.0 mm deep).
IsaacContrib-Incision-StageB-{Band,Deep}-Tissue-SO101: stage C, the band / deep tasks with tissue resistance on the
    scalpel and the whole-scalpel depth rule (tissue_two_stroke.py, scalpel_tissue.py); fine-tune the band / deep models.
*-Gen-*: the same three tasks with a ~15 mm lookahead and the heading ahead (own experiment folder so101_incision_gen).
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

gym.register(
    id="IsaacContrib-Incision-StageA-Gen-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_two_stroke_env_cfg:SO101IncisionStageAGenEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:GenStageAPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Incision-StageB-Gen-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_two_stroke_env_cfg:SO101IncisionStageBGenEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:GenStageBPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Incision-StageB-Band-Gen-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_two_stroke_env_cfg:SO101IncisionStageBBandGenEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:GenStageBBandPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Incision-StageB-Deep-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_two_stroke_env_cfg:SO101IncisionStageBDeepEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StageBBandPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Incision-StageB-Band-Tissue-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_two_stroke_env_cfg:SO101IncisionStageBBandTissueEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StageBBandPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Incision-StageB-Deep-Tissue-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage_a_two_stroke_env_cfg:SO101IncisionStageBDeepTissueEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StageBBandPPORunnerCfg",
    },
)
