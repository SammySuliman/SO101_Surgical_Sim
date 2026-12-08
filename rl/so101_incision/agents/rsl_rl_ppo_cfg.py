from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class StageAPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "so101_incision_stage_a"
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class StageATwoStrokePPORunnerCfg(StageAPPORunnerCfg):
    max_iterations = 3000
    experiment_name = "so101_incision_stage_a_two_stroke"


@configclass
class StageBPPORunnerCfg(StageATwoStrokePPORunnerCfg):
    # same experiment folder as the two-stroke stage A, so --resume continues from the latest stage-A model
    max_iterations = 8000


@configclass
class StageBBandPPORunnerCfg(StageATwoStrokePPORunnerCfg):
    # same experiment folder, so --resume continues from the latest stage-B model
    max_iterations = 5000


# generalization tasks (*-Gen-*): their own folder, since the observation is larger
@configclass
class GenStageAPPORunnerCfg(StageATwoStrokePPORunnerCfg):
    max_iterations = 8000
    experiment_name = "so101_incision_gen"


@configclass
class GenStageBPPORunnerCfg(GenStageAPPORunnerCfg):
    max_iterations = 8000


@configclass
class GenStageBBandPPORunnerCfg(GenStageAPPORunnerCfg):
    max_iterations = 5000
