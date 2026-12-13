# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Loco-manipulation (walking + bimanual end-effector tracking) for the NXP humanoid on flat terrain."""

from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.nxp.flat_env_cfg import NXPFlatEnvCfg, NXPFlatEnvCfg_PLAY

from .rough_env_cfg import add_loco_manip_play_terms, add_loco_manip_terms


@configclass
class NXPLocoManipFlatEnvCfg(NXPFlatEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        add_loco_manip_terms(self)


@configclass
class NXPLocoManipFlatEnvCfg_PLAY(NXPFlatEnvCfg_PLAY):
    def __post_init__(self):
        # post init of parent (smaller scene, no pushes/corruption, gamepad teleop)
        super().__post_init__()
        add_loco_manip_terms(self)
        add_loco_manip_play_terms(self)
