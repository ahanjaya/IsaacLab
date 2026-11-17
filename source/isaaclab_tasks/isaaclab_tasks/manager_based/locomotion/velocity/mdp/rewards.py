# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to define rewards for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.RewardTermCfg` object to
specify the reward function and its parameters.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.envs import mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def base_orientation_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize non-flat base orientation using an L1 kernel on the projected gravity xy-components.

    Unlike the L2 variant, the gradient does not vanish for small tilts, so it also suppresses the
    small persistent lean the policy would otherwise use to accelerate.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(asset.data.projected_gravity_b[:, :2]), dim=1)


def base_roll_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize sideways lean of the base using an L1 kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.abs(asset.data.projected_gravity_b[:, 1])


def base_pitch_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize forward/backward lean of the base using an L1 kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.abs(asset.data.projected_gravity_b[:, 0])


def base_pitch_cmd_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    backward_lean: float = 0.05,
    vel_ref: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize deviation of the base pitch from a command-dependent target using an L1 kernel.

    The target is upright for forward/standing commands and leans forward by up to ``backward_lean`` rad
    for backward commands, scaled linearly with the backward speed up to ``vel_ref`` (m/s).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    vx_cmd = env.command_manager.get_command(command_name)[:, 0]
    # forward lean (nose down) gives positive projected gravity x in the base frame
    target = math.sin(backward_lean) * torch.clamp(-vx_cmd / vel_ref, 0.0, 1.0)
    return torch.abs(asset.data.projected_gravity_b[:, 0] - target)


def feet_air_time(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_air_time_berkeley(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold_min: float,
    threshold_max: float,
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    # negative reward for small steps
    air_time = (last_air_time - threshold_min) * first_contact
    # no reward for large steps
    air_time = torch.clamp(air_time, max=threshold_max - threshold_min)
    reward = torch.sum(air_time, dim=1)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_air_time_positive_biped(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize feet sliding.

    This function penalizes the agent for sliding its feet on the ground. The reward is computed as the
    norm of the linear velocity of the feet multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the feet are in contact with the ground.
    """
    # Penalize feet sliding
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]

    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def _terrain_height_at(
    env: ManagerBasedRLEnv, xy: torch.Tensor, sensor_cfg: SceneEntityCfg | None, radius: float = 0.0
) -> torch.Tensor:
    """Terrain height at points ``xy`` (N, P, 2): highest height-scanner hit within ``radius``, else the nearest.

    Without a scanner the terrain is at z = 0. Points without any valid ray hit get z = 0.
    """
    if sensor_cfg is None:
        return torch.zeros_like(xy[..., 0])
    sensor: RayCaster = env.scene[sensor_cfg.name]
    hits = sensor.data.ray_hits_w  # (N, R, 3), missed rays are inf
    valid = torch.isfinite(hits).all(dim=-1)
    dist = torch.cdist(xy, torch.nan_to_num(hits[..., :2], posinf=1e6, neginf=-1e6))
    dist = dist.masked_fill(~valid.unsqueeze(1), float("inf"))  # (N, P, R)
    near = (dist <= dist.min(dim=-1, keepdim=True).values.clamp(min=radius)) & valid.unsqueeze(1)
    hits_z = torch.nan_to_num(hits[..., 2], posinf=0.0, neginf=0.0).unsqueeze(1).expand_as(dist)
    z = torch.where(near, hits_z, -torch.inf).max(dim=-1).values
    return torch.where(torch.isfinite(z), z, torch.zeros_like(z))


class feet_swing_peak_height(ManagerTermBase):
    """Penalize the error between each foot's swing peak sole clearance and ``target_height`` at touchdown.

    Only the highest point of each swing is used, so standing on the toes or keeping the foot high in
    stance does not change the reward. Every foot has the same target, so the swing height is symmetric.

    Params:
        command_name: Velocity command, no penalty for zero commands.
        target_height: Desired peak sole clearance (m).
        foot_offset: Height of the foot body origin above the sole when standing flat (m).
        asset_cfg: Robot with the foot bodies.
        contact_sensor_cfg: Contact sensor with the same foot bodies, in the same order.
        sensor_cfg: Height scanner for the terrain height. If None, the terrain is at z = 0.
        foot_radius: The terrain under a foot is the highest scanner hit within this radius (m).
        overshoot_weight: Scale of the penalty for a peak above the target. Use 0 on stairs, where
            the clearance measured against the lower step is legitimately higher than the target.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        num_feet = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids].shape[1]
        self.swing_peak = torch.zeros(env.num_envs, num_feet, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.swing_peak[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        target_height: float,
        foot_offset: float,
        asset_cfg: SceneEntityCfg,
        contact_sensor_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg | None = None,
        foot_radius: float = 0.1,
        overshoot_weight: float = 1.0,
    ) -> torch.Tensor:
        asset: RigidObject = env.scene[asset_cfg.name]
        contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
        foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
        terrain_z = _terrain_height_at(env, foot_pos[..., :2], sensor_cfg, radius=foot_radius)
        clearance = foot_pos[..., 2] - terrain_z - foot_offset

        in_air = contact_sensor.data.current_air_time[:, contact_sensor_cfg.body_ids] > 0.0
        first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, contact_sensor_cfg.body_ids]
        self.swing_peak = torch.where(in_air, torch.maximum(self.swing_peak, clearance), self.swing_peak)

        peak_error = torch.clamp(target_height - self.swing_peak, min=0.0) + overshoot_weight * torch.clamp(
            self.swing_peak - target_height, min=0.0
        )
        error = torch.sum(peak_error * first_contact, dim=1)
        self.swing_peak = torch.where(in_air, self.swing_peak, torch.zeros_like(self.swing_peak))
        return error * (torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1)


def feet_flat_contact(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    contact_sensor_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg | None = None,
    delta: float = 0.1,
    max_slope: float = 0.6,
) -> torch.Tensor:
    """Penalize the tilt of the feet relative to the terrain surface while in contact (tiptoe/heel stance).

    The terrain normal under each foot is estimated from central differences of the height scanner hits
    ``delta`` (m) apart. Where the slope exceeds ``max_slope`` (e.g. across a stair edge) the estimate is not
    meaningful and the foot is not penalized. Without a scanner the terrain is flat.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time[:, contact_sensor_cfg.body_ids] > 0.0
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids]  # (N, F, 3)
    foot_quat = asset.data.body_quat_w[:, asset_cfg.body_ids]  # (N, F, 4)
    num_envs, num_feet = foot_pos.shape[:2]

    offsets = torch.tensor([[delta, 0.0], [-delta, 0.0], [0.0, delta], [0.0, -delta]], device=foot_pos.device)
    points = (foot_pos[..., :2].unsqueeze(2) + offsets).view(num_envs, num_feet * 4, 2)
    h = _terrain_height_at(env, points, sensor_cfg).view(num_envs, num_feet, 4)
    slope_x = (h[..., 0] - h[..., 1]) / (2.0 * delta)
    slope_y = (h[..., 2] - h[..., 3]) / (2.0 * delta)
    normal = torch.nn.functional.normalize(torch.stack([-slope_x, -slope_y, torch.ones_like(slope_x)], dim=-1), dim=-1)
    usable = torch.sqrt(slope_x**2 + slope_y**2) <= max_slope

    foot_up = quat_apply(foot_quat, torch.tensor([0.0, 0.0, 1.0], device=foot_pos.device).expand_as(foot_pos))
    tilt = torch.norm(torch.cross(foot_up, normal, dim=-1), dim=-1)  # sin of the angle to the terrain normal
    return torch.sum(tilt * in_contact * usable, dim=1)


def track_lin_vel_xy_yaw_frame_exp(
    env, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) in the gravity aligned
    robot frame using an exponential kernel.
    """
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) in world frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def stand_still_joint_deviation_l1(
    env, command_name: str, command_threshold: float = 0.06, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize offsets from the default joint positions when the command is very small."""
    command = env.command_manager.get_command(command_name)
    # Penalize motion when command is nearly zero.
    return mdp.joint_deviation_l1(env, asset_cfg) * (torch.norm(command[:, :2], dim=1) < command_threshold)
