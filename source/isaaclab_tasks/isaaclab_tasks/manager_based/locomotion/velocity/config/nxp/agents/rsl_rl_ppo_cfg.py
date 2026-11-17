# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    L2C2Cfg,
    LinVelEstimatorCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

from isaaclab_tasks.manager_based.locomotion.velocity.mdp.symmetry import nxp


@configclass
class NXPRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    experiment_name = "nxp_v1_rough"
    empirical_normalization = False
    # clip raw actions: they are fed back as the `last_action` observation and can otherwise grow without bound
    clip_actions = 10.0
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )

    lin_vel_estimator = LinVelEstimatorCfg(
        output_dim=3,
        hidden_dims=[256, 128, 64],
        learning_rate=1.0e-4,
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(use_data_augmentation=True, data_augmentation_func=nxp.compute_symmetric_states),
    )
    l2c2 = L2C2Cfg(
        sigma=1.0,
        lambda_under=0.01,
        lambda_upper=1.0,
        beta=0.1,
    )

    obs_groups = {
        "actor": [
            "estimated_lin_vel",
            "proprioceptive",
        ],
        "critic": [
            "lin_vel",
            "proprioceptive",
            "height_scan",
        ],
    }


@configclass
class NXPFlatPPORunnerCfg(NXPRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 5000
        self.experiment_name = "nxp_v1_flat"
        self.policy.actor_hidden_dims = [512, 256, 128]
        self.policy.critic_hidden_dims = [512, 256, 128]

        self.obs_groups = {
            "actor": ["estimated_lin_vel", "proprioceptive"],
            "critic": ["lin_vel", "proprioceptive"],
        }
