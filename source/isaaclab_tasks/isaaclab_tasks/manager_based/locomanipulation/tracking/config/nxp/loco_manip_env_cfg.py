# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Loco-manipulation (walking + bimanual end-effector tracking) for the NXP humanoid.

Combines the hardware-proven NXP flat locomotion task (:class:`NXPFlatEnvCfg`) with the hardware-proven NXP reach
task (:class:`NXPReachEnvCfg`): the robot, actuators, gait rewards, events and polynomial relative joint action are
inherited from the locomotion task, while the reachable end-effector pose commands, observations and tracking rewards
are taken from the reach task.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
import isaaclab_tasks.manager_based.manipulation.reach.mdp as manipulation_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.nxp.flat_env_cfg import NXPFlatEnvCfg
from isaaclab_tasks.manager_based.manipulation.reach.config.nxp.joint_pos_env_cfg import (
    NXP_LEFT_ARM_JOINT_NAMES,
    NXP_RIGHT_ARM_JOINT_NAMES,
)

# The reach workspace is defined in the root frame of the fixed-base upper body (base_link), which lies 0.1 m below
# the torso. The root of the full humanoid is pelvis_link, which coincides with torso_link, so the same workspace is
# shifted down by 0.1 m here.
NXP_LEFT_EE_WORKSPACE = manipulation_mdp.ReachablePoseCommandCfg.Ranges(
    pos_x=(0.2, 0.4), pos_y=(0.1, 0.5), pos_z=(-0.05, 0.4)
)
NXP_RIGHT_EE_WORKSPACE = manipulation_mdp.ReachablePoseCommandCfg.Ranges(
    pos_x=(0.2, 0.4), pos_y=(-0.5, -0.1), pos_z=(-0.05, 0.4)
)


@configclass
class NXPLocoManipEnvCfg(NXPFlatEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Commands
        # stand still more often, manipulation while standing is the most common use case
        self.commands.base_velocity.rel_standing_envs = 0.2
        # targets are sampled from the arm forward kinematics, so every target is reachable by the 5-DOF arm
        self.commands.left_ee_pose = manipulation_mdp.ReachablePoseCommandCfg(
            asset_name="robot",
            body_name="left_ee_link",
            joint_names=NXP_LEFT_ARM_JOINT_NAMES,
            resampling_time_range=(4.0, 4.0),
            debug_vis=True,
            ranges=NXP_LEFT_EE_WORKSPACE,
        )
        self.commands.right_ee_pose = manipulation_mdp.ReachablePoseCommandCfg(
            asset_name="robot",
            body_name="right_ee_link",
            joint_names=NXP_RIGHT_ARM_JOINT_NAMES,
            resampling_time_range=(4.0, 4.0),
            debug_vis=True,
            ranges=NXP_RIGHT_EE_WORKSPACE,
        )

        # Observations (appended after the locomotion terms; mirrored in the NXP symmetry function)
        proprio = self.observations.proprioceptive
        proprio.left_ee_pose = ObsTerm(
            func=manipulation_mdp.body_pose_b, params={"asset_cfg": SceneEntityCfg("robot", body_names="left_ee_link")}
        )
        proprio.right_ee_pose = ObsTerm(
            func=manipulation_mdp.body_pose_b,
            params={"asset_cfg": SceneEntityCfg("robot", body_names="right_ee_link")},
        )
        proprio.left_ee_pose_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "left_ee_pose"})
        proprio.right_ee_pose_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "right_ee_pose"})

        # Rewards
        # the arms are commanded now, so they must not be pulled back to the default posture
        self.rewards.joint_deviation_arms = None
        # EE tracking uses only positive, bounded kernels: an unbounded negative error penalty makes surviving costlier
        # than the termination penalty (rewards are scaled by dt), which teaches the policy to fall over immediately.
        # The coarse kernel gives a gradient from far away (the arms start ~0.4 m / ~1.8 rad off target).
        for side in ("left", "right"):
            ee_cfg = SceneEntityCfg("robot", body_names=f"{side}_ee_link")
            command_name = f"{side}_ee_pose"
            setattr(
                self.rewards,
                f"{side}_ee_pos_tracking",
                RewTerm(
                    func=manipulation_mdp.position_command_error_tanh,
                    weight=0.5,
                    params={"asset_cfg": ee_cfg, "std": 0.3, "command_name": command_name},
                ),
            )
            setattr(
                self.rewards,
                f"{side}_ee_pos_tracking_fine_grained",
                RewTerm(
                    func=manipulation_mdp.position_command_error_tanh,
                    weight=0.5,
                    params={"asset_cfg": ee_cfg, "std": 0.1, "command_name": command_name},
                ),
            )
            setattr(
                self.rewards,
                f"{side}_ee_orientation_tracking",
                RewTerm(
                    func=manipulation_mdp.orientation_command_error_tanh,
                    weight=0.25,
                    params={"asset_cfg": ee_cfg, "std": 1.0, "command_name": command_name},
                ),
            )
        arm_cfg = SceneEntityCfg("robot", joint_names=NXP_LEFT_ARM_JOINT_NAMES + NXP_RIGHT_ARM_JOINT_NAMES)
        self.rewards.arm_joint_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-0.001, params={"asset_cfg": arm_cfg})

        # Events
        # the identified arm actuator gains are uncertain (large left/right differences on identical joints)
        self.events.randomize_arm_actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": arm_cfg,
                "stiffness_distribution_params": (0.75, 1.25),
                "damping_distribution_params": (0.75, 1.25),
                "operation": "scale",
                "distribution": "uniform",
            },
        )


@configclass
class NXPLocoManipEnvCfg_PLAY(NXPLocoManipEnvCfg):
    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.randomize_arm_actuator_gains = None

        # disable randomization for play
        self.observations.proprioceptive.enable_corruption = False

        # fewer envs means fewer forward kinematics samples per batch, so use a smaller reachable pose table
        self.commands.left_ee_pose.num_samples = 2000
        self.commands.right_ee_pose.num_samples = 2000

        # commands
        self.use_teleop = True
        if not self.use_teleop:
            return

        self.scene.num_envs = 1
        self.episode_length_s = 2000.0
        self.commands.base_velocity = mdp.Se2GamepadVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(0.0, 0.0),  # No automatic resampling for teleop
            rel_standing_envs=0.0,  # No standing environments for teleop
            rel_heading_envs=1.0,
            heading_command=False,  # Use direct angular velocity from gamepad
            debug_vis=True,
            gamepad_sensitivity=(0.5, 0.5, 0.5),  # Sensitivity for vx, vy, omega_z
            dead_zone=0.01,
            swap_stick_dpad=False,  # this Xbox controller reports D-pad and left stick swapped
            invert_axes=(False, True, True),  # Invert y and z axes for correct direction
            resample_button="Y",
            ranges=mdp.Se2GamepadVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)
            ),
        )

        # press the gamepad reset button (cfg.reset_button, default "B") to reset the environment
        self.terminations.gamepad_reset = DoneTerm(
            func=mdp.gamepad_reset, params={"command_name": "base_velocity"}, time_out=True
        )

        # press the gamepad push button (cfg.push_button, default "X") to push the robot; polled every step
        self.events.gamepad_push = EventTerm(
            func=mdp.gamepad_push,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            is_global_time=True,
            params={"command_name": "base_velocity", "velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
        )

        # press the gamepad resample button (cfg.resample_button, "Y") to sample new end-effector targets
        self.events.gamepad_resample_ee = EventTerm(
            func=mdp.gamepad_resample_commands,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            is_global_time=True,
            params={"command_name": "base_velocity", "command_names": ["left_ee_pose", "right_ee_pose"]},
        )
