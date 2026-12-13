# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Loco-manipulation (walking + bimanual end-effector tracking) for the NXP humanoid on rough terrain.

Combines the hardware-proven NXP locomotion tasks with the hardware-proven NXP reach task (:class:`NXPReachEnvCfg`):
the robot, actuators, gait rewards, events, terrain and polynomial relative joint action are inherited from the
locomotion task, while the reachable end-effector pose commands, observations and tracking rewards are taken from the
reach task. :func:`add_loco_manip_terms` and :func:`add_loco_manip_play_terms` are shared with the flat variant.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
import isaaclab_tasks.manager_based.manipulation.reach.mdp as manipulation_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.nxp.rough_env_cfg import (
    NXPRoughEnvCfg,
    NXPRoughEnvCfg_PLAY,
)
from isaaclab_tasks.manager_based.manipulation.reach.config.nxp.joint_pos_env_cfg import (
    NXP_LEFT_ARM_JOINT_NAMES,
    NXP_RIGHT_ARM_JOINT_NAMES,
)

NXP_ARM_JOINT_NAMES = NXP_LEFT_ARM_JOINT_NAMES + NXP_RIGHT_ARM_JOINT_NAMES

# The reach workspace is defined in the root frame of the fixed-base upper body (base_link), which lies 0.1 m below
# the torso. The root of the full humanoid is pelvis_link, which coincides with torso_link, so the same workspace is
# shifted down by 0.1 m here.
NXP_LEFT_EE_WORKSPACE = manipulation_mdp.ReachablePoseCommandCfg.Ranges(
    pos_x=(0.2, 0.4), pos_y=(0.1, 0.5), pos_z=(-0.05, 0.4)
)
NXP_RIGHT_EE_WORKSPACE = manipulation_mdp.ReachablePoseCommandCfg.Ranges(
    pos_x=(0.2, 0.4), pos_y=(-0.5, -0.1), pos_z=(-0.05, 0.4)
)

EE_COMMAND_NAMES = ["left_ee_pose", "right_ee_pose"]


def add_loco_manip_terms(cfg: NXPRoughEnvCfg):
    """Add the end-effector tracking commands, observations, rewards and events to an NXP locomotion config."""
    # Commands
    # stand still more often, manipulation while standing is the most common use case
    # (only for the uniform generator: the grid adaptive curriculum and the gamepad manage standing themselves)
    if type(cfg.commands.base_velocity) is mdp.UniformVelocityCommandCfg:
        cfg.commands.base_velocity.rel_standing_envs = 0.2
    # targets are sampled from the arm forward kinematics, so every target is reachable by the 5-DOF arm
    for side, joint_names, workspace in (
        ("left", NXP_LEFT_ARM_JOINT_NAMES, NXP_LEFT_EE_WORKSPACE),
        ("right", NXP_RIGHT_ARM_JOINT_NAMES, NXP_RIGHT_EE_WORKSPACE),
    ):
        setattr(
            cfg.commands,
            f"{side}_ee_pose",
            manipulation_mdp.ReachablePoseCommandCfg(
                asset_name="robot",
                body_name=f"{side}_ee_link",
                joint_names=joint_names,
                resampling_time_range=(4.0, 4.0),
                debug_vis=True,
                ranges=workspace,
            ),
        )

    # Observations (appended after the locomotion terms; mirrored in the NXP symmetry function)
    proprio = cfg.observations.proprioceptive
    for side in ("left", "right"):
        setattr(
            proprio,
            f"{side}_ee_pose",
            ObsTerm(
                func=manipulation_mdp.body_pose_b,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=f"{side}_ee_link")},
            ),
        )
    for side in ("left", "right"):
        setattr(
            proprio,
            f"{side}_ee_pose_command",
            ObsTerm(func=mdp.generated_commands, params={"command_name": f"{side}_ee_pose"}),
        )

    # Rewards
    # the arms are commanded now, so they must not be pulled back to the default posture
    cfg.rewards.joint_deviation_arms = None
    # EE tracking uses only positive, bounded kernels: an unbounded negative error penalty makes surviving costlier
    # than the termination penalty (rewards are scaled by dt), which teaches the policy to fall over immediately.
    # The coarse kernel gives a gradient from far away (the arms start ~0.4 m / ~1.8 rad off target).
    for side in ("left", "right"):
        ee_cfg = SceneEntityCfg("robot", body_names=f"{side}_ee_link")
        command_name = f"{side}_ee_pose"
        setattr(
            cfg.rewards,
            f"{side}_ee_pos_tracking",
            RewTerm(
                func=manipulation_mdp.position_command_error_tanh,
                weight=0.5,
                params={"asset_cfg": ee_cfg, "std": 0.3, "command_name": command_name},
            ),
        )
        setattr(
            cfg.rewards,
            f"{side}_ee_pos_tracking_fine_grained",
            RewTerm(
                func=manipulation_mdp.position_command_error_tanh,
                weight=0.5,
                params={"asset_cfg": ee_cfg, "std": 0.1, "command_name": command_name},
            ),
        )
        setattr(
            cfg.rewards,
            f"{side}_ee_orientation_tracking",
            RewTerm(
                func=manipulation_mdp.orientation_command_error_tanh,
                weight=0.25,
                params={"asset_cfg": ee_cfg, "std": 1.0, "command_name": command_name},
            ),
        )
    arm_cfg = SceneEntityCfg("robot", joint_names=NXP_ARM_JOINT_NAMES)
    cfg.rewards.arm_joint_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-0.001, params={"asset_cfg": arm_cfg})

    # Events
    # the identified arm actuator gains are uncertain (large left/right differences on identical joints)
    cfg.events.randomize_arm_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=NXP_ARM_JOINT_NAMES),
            "stiffness_distribution_params": (0.75, 1.25),
            "damping_distribution_params": (0.75, 1.25),
            "operation": "scale",
            "distribution": "uniform",
        },
    )


def add_loco_manip_play_terms(cfg: NXPRoughEnvCfg):
    """Adjust a loco-manipulation config (built on an NXP locomotion play config) for play."""
    cfg.events.randomize_arm_actuator_gains = None
    # fewer envs means fewer forward kinematics samples per batch, so use a smaller reachable pose table
    for name in EE_COMMAND_NAMES:
        getattr(cfg.commands, name).num_samples = 2000

    if not isinstance(cfg.commands.base_velocity, mdp.Se2GamepadVelocityCommandCfg):
        return
    # press the gamepad resample button ("Y") to sample new end-effector targets
    cfg.commands.base_velocity.resample_button = "Y"
    cfg.events.gamepad_resample_ee = EventTerm(
        func=mdp.gamepad_resample_commands,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={"command_name": "base_velocity", "command_names": EE_COMMAND_NAMES},
    )


@configclass
class NXPLocoManipRoughEnvCfg(NXPRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        add_loco_manip_terms(self)


@configclass
class NXPLocoManipRoughEnvCfg_PLAY(NXPRoughEnvCfg_PLAY):
    def __post_init__(self):
        # post init of parent (smaller scene, no pushes/corruption, gamepad teleop)
        super().__post_init__()
        add_loco_manip_terms(self)
        add_loco_manip_play_terms(self)
