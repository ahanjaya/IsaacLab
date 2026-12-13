# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.nxp.agents.rsl_rl_ppo_cfg import (
    NXPFlatPPORunnerCfg,
    NXPRoughPPORunnerCfg,
)


@configclass
class NXPLocoManipRoughPPORunnerCfg(NXPRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 50000
        self.experiment_name = "nxp_v1_loco_manip_rough"


@configclass
class NXPLocoManipFlatPPORunnerCfg(NXPFlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 10000
        self.save_interval = 500
        self.experiment_name = "nxp_v1_loco_manip_flat"
