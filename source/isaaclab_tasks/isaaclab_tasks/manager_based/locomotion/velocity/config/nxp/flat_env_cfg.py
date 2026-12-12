# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from .rough_env_cfg import NXPRoughEnvCfg


@configclass
class NXPFlatEnvCfg(NXPRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        # no height scan
        self.observations.height_scan = None
        self.scene.height_scanner = None

        # enable domain randomization
        self.observations.proprioceptive.enable_corruption = True
        self.observations.lin_vel.enable_corruption = True

        # no terrain curriculum
        self.curriculum.terrain_levels = None

        # Rewards
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.dof_torques_l2.weight = -2.5e-5
        self.rewards.feet_air_time.weight = 0.5
        self.rewards.flat_orientation_l2.weight = -5.0
        self.rewards.ang_vel_xy_l2.weight = -0.2
        self.rewards.base_roll_l1.weight = -2.0
        self.rewards.base_pitch_l1.weight = -2.0
        # flat terrain: measure height in world frame, there is no height scanner
        self.rewards.base_height_l2.weight = -10.0
        self.rewards.base_height_l2.params["sensor_cfg"] = None
        # self.rewards.feet_swing_height.params["sensor_cfg"] = None
        # self.rewards.feet_swing_height.params["overshoot_weight"] = 1.0
        self.rewards.feet_flat.params["sensor_cfg"] = None


class NXPFlatEnvCfg_PLAY(NXPFlatEnvCfg):
    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # disable randomization for play
        self.observations.proprioceptive.enable_corruption = False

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
            invert_axes=(
                False,
                True,
                True,
            ),  # Invert y and z axes for correct direction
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
