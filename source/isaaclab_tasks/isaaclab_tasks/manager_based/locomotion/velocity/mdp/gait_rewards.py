# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Humanoid gait-shaping rewards (stop-to-default-pose, swing clearance, cadence, feet geometry, upper body).

Ported from the PIONH whole-body slope config. Conventions:

* Foot terms expect ``body_names=[left_foot, right_foot]`` with ``preserve_order=True``.
* Left/right joint pairs (hip roll/pitch, knees, shoulders) expect ``[left, right]`` with ``preserve_order=True``.
* Heights are measured above the local ground plane, fitted through the ``height_scanner`` hits when the
  scene has one; without a scanner the ground is the flat floor at the env origin.
* Iteration-based ramps follow ``env.common_step_counter`` (restarts at 0 on ``--resume``) and assume
  :data:`STEPS_PER_ITER` env steps per PPO iteration (= ``num_steps_per_env`` of the runner).
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = [
    "STEPS_PER_ITER",
    "command_motion_weight",
    "command_stop_weight",
    "actual_stop_weight",
    "stop_pose_weight",
    "joint_deviation_l1_slope",
    "clean_base_height_l2",
    "soft_foot_landing_penalty",
    "excessive_air_time_penalty",
    "standing_double_support_penalty",
    "standing_ang_vel_xy_penalty",
    "base_roll_rate_l2",
    "base_roll_angle_l1",
    "standing_flat_orientation_penalty",
    "standing_joint_velocity_penalty",
    "stop_default_pose_penalty",
    "stand_base_velocity_penalty",
    "stand_foot_motion_penalty",
    "motion_weighted_feet_air_time_positive_biped",
    "stance_feet_tilt_penalty",
    "lin_vel_overspeed_penalty",
    "feet_too_wide_penalty",
    "feet_width_l1_penalty",
    "feet_signed_lateral_separation_penalty",
    "stop_pose_l1_penalty",
    "stop_width_l1_penalty",
    "stop_stance_width_penalty",
    "feet_yaw_alignment_penalty",
    "command_aware_hip_yaw_deviation_l1",
    "swing_knee_flexion_reward",
    "foot_height_difference_reward",
    "foot_clearance_velocity_penalty",
    "gait_symmetry_penalty",
    "swing_duration_penalty",
    "swing_foot_clearance_penalty",
    "swing_foot_toe_down_penalty",
    "stance_knee_default_penalty",
    "stance_ankle_pitch_default_penalty",
    "arm_swing_reward",
    "stuck_stance_penalty",
    "joint_deviation_excess_l2",
    "arm_asymmetry_penalty",
    "applied_torque_l2",
    "torso_tilt_excess_penalty",
    "joint_acc_l2_cur",
    "action_l2_w",
    "action_rate_l2_w",
    "action_rate_l2_joints_w",
    "action_second_diff_l2",
    "hip_roll_lean_penalty",
    "hip_pitch_offset_asym_penalty",
]

##
# Tunables shared by the gating helpers.
##

STEPS_PER_ITER = 24
"""Env steps per PPO iteration (must equal ``num_steps_per_env`` of the runner)."""

# stop intent (command) / at-rest (actual motion) blend
STOP_CMD_LINEAR_FULL = 0.12  # m/s
STOP_CMD_YAW_FULL = 0.20  # rad/s
STOP_ACTUAL_LINEAR_FULL = 0.15  # m/s
STOP_ACTUAL_YAW_FULL = 0.20  # rad/s
STOP_POSE_MIN_MOVING_WEIGHT = 0.35
# a leaning body is "not at rest", so recovery steps after a push are free
REST_TILT_GATE = True
REST_TILT_START_DEG = 2.5
REST_TILT_FULL_DEG = 5.0
# standing step penalties only act once the base is really at rest
PUSH_RECOVERY_FREE_STEPS = True
# the linear zero-command stop terms only act once the base is at rest
STOP_L1_ONLY_AT_REST = True
# a swing shorter than this is a twitch, not a step
STUCK_MIN_SWING_S = 0.15
# smoothness penalty curriculum: START_SCALE at RAMP[0] -> 1.0 at RAMP[1] (iterations)
SMOOTH_PENALTY_START_SCALE = 0.2
SMOOTH_PENALTY_RAMP_ITERS = (500, 4000)
# extra default-pose tolerance per rad of local ground slope: joint suffix -> (x |pitch|, x |roll|)
SLOPE_TOL_COEF = {
    "ankle_pitch_joint": (1.0, 0.0),
    "knee_joint": (0.5, 0.0),
    "hip_pitch_joint": (0.5, 0.0),
    "ankle_roll_joint": (0.0, 1.0),
    "hip_roll_joint": (0.0, 1.0),
}


##
# Generic helpers.
##


def _smoothstep01(x: torch.Tensor) -> torch.Tensor:
    """C1-continuous 0..1 blend."""
    x = torch.clamp(x, min=0.0, max=1.0)
    return x * x * (3.0 - 2.0 * x)


def _ramp_factor(step: int, start: int, end: int) -> float:
    if end <= start:
        return 1.0 if step >= start else 0.0
    return min(max((step - start) / (end - start), 0.0), 1.0)


def _turn_relax_scale(env, command_name: str, relax_start: float, relax_full: float, turning_scale: float):
    """1 without a yaw command, ``turning_scale`` once |wz_cmd| >= relax_full."""
    yaw_cmd = torch.abs(env.command_manager.get_command(command_name)[:, 2])
    turn_alpha = torch.clamp((yaw_cmd - relax_start) / (relax_full - relax_start), min=0.0, max=1.0)
    return 1.0 - turn_alpha * (1.0 - turning_scale)


def _body_y_axis_w(quat_w: torch.Tensor) -> torch.Tensor:
    qw, qx, qy, qz = quat_w[:, 0], quat_w[:, 1], quat_w[:, 2], quat_w[:, 3]
    return torch.stack((2.0 * (qx * qy - qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qw * qx)), dim=1)


def _feet_lateral_separation(asset, body_ids) -> torch.Tensor:
    """Signed (left - right) foot spacing along the base y axis [m]."""
    foot_pos_w = asset.data.body_pos_w[:, body_ids, :]
    return torch.sum((foot_pos_w[:, 0, :] - foot_pos_w[:, 1, :]) * _body_y_axis_w(asset.data.root_quat_w), dim=1)


##
# Local ground plane from the height scanner.
##


def _ground_plane(env):
    """Least-squares plane z = a*dx + b*dy + c through the height-scanner hits (dx, dy relative to the base).

    Returns a, b, c (N,) and the base position (N, 3). Without a scanner: flat floor at the env origin.
    Cached per env step (it is used by many terms).
    """
    step = int(env.common_step_counter)
    cache = getattr(env, "_ground_plane_cache", None)
    if cache is not None and cache[0] == step:
        return cache[1]
    asset = env.scene["robot"]
    base = asset.data.root_pos_w
    z0 = env.scene.env_origins[:, 2]
    sensor = env.scene.sensors.get("height_scanner", None)
    if sensor is None:
        zero = torch.zeros_like(z0)
        out = (zero, zero, z0, base)
    else:
        hits = sensor.data.ray_hits_w  # (N, R, 3), inf = miss
        valid = torch.isfinite(hits).all(dim=-1)
        w = valid.to(hits.dtype)
        h = torch.where(valid.unsqueeze(-1), hits, torch.zeros_like(hits))
        A = torch.stack(((h[..., 0] - base[:, 0:1]) * w, (h[..., 1] - base[:, 1:2]) * w, w), dim=-1)  # (N, R, 3)
        At = A.transpose(1, 2)
        eye = torch.eye(3, device=hits.device, dtype=hits.dtype).unsqueeze(0)
        sol = torch.linalg.solve(At @ A + 1.0e-6 * eye, At @ (h[..., 2] * w).unsqueeze(-1)).squeeze(-1)
        a, b, c = sol[:, 0].clamp(-1.0, 1.0), sol[:, 1].clamp(-1.0, 1.0), sol[:, 2]
        ok = valid.sum(dim=1) >= 6
        out = (torch.where(ok, a, 0.0), torch.where(ok, b, 0.0), torch.where(ok, c, z0), base)
    env._ground_plane_cache = (step, out)
    return out


def _ground_z_at(env, xy_w: torch.Tensor) -> torch.Tensor:
    """Ground height under world points xy_w (N, K, 2) -> (N, K)."""
    a, b, c, base = _ground_plane(env)
    return (
        c.unsqueeze(1) + a.unsqueeze(1) * (xy_w[..., 0] - base[:, 0:1]) + b.unsqueeze(1) * (xy_w[..., 1] - base[:, 1:2])
    )


def _ground_normal(env) -> torch.Tensor:
    """Unit ground normal (N, 3), world frame."""
    a, b, _, _ = _ground_plane(env)
    n = torch.stack((-a, -b, torch.ones_like(a)), dim=1)
    return n / torch.linalg.vector_norm(n, dim=1, keepdim=True)


def _terrain_slope_body(env):
    """(pitch, roll) of the ground [rad] in the robot's yaw frame.

    pitch > 0: ground rises ahead (uphill). roll > 0: ground rises to the robot's left (+y).
    """
    a, b, _, _ = _ground_plane(env)
    q = env.scene["robot"].data.root_quat_w
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx, fy = 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz)  # body x axis, world xy
    nrm = torch.clamp(torch.sqrt(fx * fx + fy * fy), min=1.0e-6)
    fx, fy = fx / nrm, fy / nrm
    return torch.atan(a * fx + b * fy), torch.atan(a * (-fy) + b * fx)


def _foot_height_above_ground(env, asset, body_ids) -> torch.Tensor:
    """z of the given bodies above the local ground plane (N, K)."""
    p = asset.data.body_pos_w[:, body_ids, :]
    return p[..., 2] - _ground_z_at(env, p[..., :2])


_SLOPE_COEF_CACHE: dict = {}


def _slope_extra_tol(env, asset, joint_ids) -> torch.Tensor:
    """Extra per-joint tolerance [rad] from the local slope (N, J); zero on flat ground."""
    if isinstance(joint_ids, slice):
        joint_ids = list(range(asset.num_joints))[joint_ids]
    names = tuple(asset.joint_names[int(i)] for i in joint_ids)
    key = (names, str(env.device))
    if key not in _SLOPE_COEF_CACHE:
        coef = []
        for n in names:
            c = (0.0, 0.0)
            for k, v in SLOPE_TOL_COEF.items():
                if n.endswith(k):
                    c = v
            coef.append(c)
        _SLOPE_COEF_CACHE[key] = torch.tensor(coef, device=env.device, dtype=torch.float32)  # (J, 2)
    coef = _SLOPE_COEF_CACHE[key]
    pitch, roll = _terrain_slope_body(env)
    return torch.abs(pitch).unsqueeze(1) * coef[:, 0] + torch.abs(roll).unsqueeze(1) * coef[:, 1]


##
# Stop / standing gating.
##


def command_motion_weight(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """0 at zero command, 1 once the locomotion command reaches the full band."""
    command = env.command_manager.get_command(command_name)
    linear_alpha = torch.linalg.vector_norm(command[:, :2], dim=1) / STOP_CMD_LINEAR_FULL
    yaw_alpha = torch.abs(command[:, 2]) / STOP_CMD_YAW_FULL
    return _smoothstep01(torch.maximum(linear_alpha, yaw_alpha))


def command_stop_weight(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """1 at zero command, smoothly decays to 0 as the command magnitude grows."""
    return 1.0 - command_motion_weight(env, command_name=command_name)


def actual_stop_weight(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """1 when the robot is nearly physically stopped (and upright), 0 while moving fast or leaning."""
    asset = env.scene[asset_cfg.name]
    linear_alpha = torch.linalg.vector_norm(asset.data.root_lin_vel_b[:, :2], dim=1) / STOP_ACTUAL_LINEAR_FULL
    yaw_alpha = torch.abs(asset.data.root_ang_vel_b[:, 2]) / STOP_ACTUAL_YAW_FULL
    w = 1.0 - _smoothstep01(torch.maximum(linear_alpha, yaw_alpha))
    if REST_TILT_GATE:
        g = asset.data.projected_gravity_b
        tilt_deg = torch.rad2deg(torch.atan2(torch.linalg.vector_norm(g[:, :2], dim=1), -g[:, 2]))
        tilt_alpha = (tilt_deg - REST_TILT_START_DEG) / max(REST_TILT_FULL_DEG - REST_TILT_START_DEG, 1.0e-6)
        w = w * (1.0 - _smoothstep01(tilt_alpha))
    return w


def stop_pose_weight(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Blend used by the stop/standing posture rewards.

    The command decides the stop intent, the actual velocity decides how far the robot has settled, so a
    non-zero command never blocks the start even when the actual speed is still low.
    """
    settled = actual_stop_weight(env, asset_cfg=asset_cfg)
    settling_gain = STOP_POSE_MIN_MOVING_WEIGHT + (1.0 - STOP_POSE_MIN_MOVING_WEIGHT) * settled
    return command_stop_weight(env, command_name=command_name) * settling_gain


def _zero_cmd_rest_weight(env, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """stop_pose_weight at zero command only (with STOP_L1_ONLY_AT_REST: only once the base is at rest)."""
    if STOP_L1_ONLY_AT_REST:
        w = command_stop_weight(env, command_name=command_name) * actual_stop_weight(env, asset_cfg=asset_cfg)
    else:
        w = stop_pose_weight(env, command_name=command_name, asset_cfg=asset_cfg)
    return w * (1.0 - command_motion_weight(env, command_name=command_name))


def _vy_alpha(env, command_name: str, vy_fade: float) -> torch.Tensor:
    """0 without a lateral command, 1 once |vy_cmd| >= vy_fade (smoothstep)."""
    vy = torch.abs(env.command_manager.get_command(command_name)[:, 1])
    return _smoothstep01(vy / max(vy_fade, 1.0e-6))


##
# Base / posture.
##


def joint_deviation_l1_slope(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """joint_deviation_l1, but the deviation a slope needs is free (identical to the original on flat)."""
    asset = env.scene[asset_cfg.name]
    d = torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids])
    return torch.sum(torch.clamp(d - _slope_extra_tol(env, asset, asset_cfg.joint_ids), min=0.0), dim=1)


def clean_base_height_l2(env: ManagerBasedRLEnv, target_height: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Squared error of the root height above the LOCAL ground."""
    asset = env.scene[asset_cfg.name]
    _, _, ground_z, _ = _ground_plane(env)
    return torch.square(asset.data.root_pos_w[:, 2] - ground_z - target_height)


def base_roll_rate_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Square of the base roll rate (body-frame x angular velocity)."""
    return torch.square(env.scene[asset_cfg.name].data.root_ang_vel_b[:, 0])


def base_roll_angle_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """|projected gravity y| = |sin(roll)| of the base."""
    return torch.abs(env.scene[asset_cfg.name].data.projected_gravity_b[:, 1])


def torso_tilt_excess_penalty(
    env: ManagerBasedRLEnv, tolerance: float, scale: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Squared body roll/pitch beyond a free band (always active), against "lean first, step later"."""
    g_xy = torch.linalg.vector_norm(env.scene[asset_cfg.name].data.projected_gravity_b[:, :2], dim=1)
    return torch.square(torch.clamp(g_xy - tolerance, min=0.0) / scale)


def lin_vel_overspeed_penalty(env: ManagerBasedRLEnv, command_name: str, margin: float, min_cmd: float) -> torch.Tensor:
    """Sum over x / y of max(sign(cmd) * v_body - |cmd| - margin, 0) for the commanded axes [m/s]."""
    v = env.scene["robot"].data.root_lin_vel_b[:, :2]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    active = (torch.abs(cmd) > min_cmd).float()
    excess = torch.clamp(torch.sign(cmd) * v - torch.abs(cmd) - margin, min=0.0)
    return torch.sum(active * excess, dim=1)


##
# Stop -> default pose.
##


def standing_double_support_penalty(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """As stopping progresses, require both feet to settle onto the ground."""
    if PUSH_RECOVERY_FREE_STEPS:
        stop_weight = command_stop_weight(env, command_name=command_name) * actual_stop_weight(env)
    else:
        stop_weight = stop_pose_weight(env, command_name=command_name)
    contact_time = env.scene[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids]
    both_feet_contact = torch.all(contact_time > 0.0, dim=1)
    return (~both_feet_contact).float() * stop_weight


def standing_ang_vel_xy_penalty(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Suppress residual roll/pitch rocking while settling to stand."""
    asset = env.scene[asset_cfg.name]
    penalty = torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)
    return penalty * stop_pose_weight(env, command_name=command_name, asset_cfg=asset_cfg)


def standing_flat_orientation_penalty(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Extra upright objective during the stop-to-stand transition."""
    penalty = mdp.flat_orientation_l2(env, asset_cfg=asset_cfg)
    return penalty * stop_pose_weight(env, command_name=command_name, asset_cfg=asset_cfg)


def standing_joint_velocity_penalty(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Make the legs settle instead of continuing to step."""
    asset = env.scene[asset_cfg.name]
    penalty = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    return penalty * stop_pose_weight(env, command_name=command_name, asset_cfg=asset_cfg)


def stop_default_pose_penalty(
    env: ManagerBasedRLEnv, command_name: str, joint_tolerance: tuple[float, ...], asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Squared deviation from the default pose beyond a per-joint tolerance band, while stopping.

    ``joint_tolerance`` follows the order of ``asset_cfg.joint_names`` (use ``preserve_order=True``).
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    default_pos = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    tolerance = torch.as_tensor(joint_tolerance, device=joint_pos.device, dtype=joint_pos.dtype).unsqueeze(0)
    tolerance = tolerance + _slope_extra_tol(env, asset, asset_cfg.joint_ids)
    excess = torch.clamp(torch.abs(joint_pos - default_pos) - tolerance, min=0.0)
    return torch.sum(torch.square(excess), dim=1) * stop_pose_weight(
        env, command_name=command_name, asset_cfg=asset_cfg
    )


def stop_pose_l1_penalty(
    env: ManagerBasedRLEnv, command_name: str, joint_tolerance: tuple[float, ...], asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """LINEAR version of :func:`stop_default_pose_penalty`, zero command (and at rest) only."""
    asset = env.scene[asset_cfg.name]
    jp = asset.data.joint_pos[:, asset_cfg.joint_ids]
    dp = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    tol = torch.as_tensor(joint_tolerance, device=jp.device, dtype=jp.dtype).unsqueeze(0)
    tol = tol + _slope_extra_tol(env, asset, asset_cfg.joint_ids)
    pen = torch.sum(torch.clamp(torch.abs(jp - dp) - tol, min=0.0), dim=1)
    return pen * _zero_cmd_rest_weight(env, command_name, asset_cfg)


def stand_base_velocity_penalty(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """With no command the base must come to rest (xy speed^2 + 0.5 yaw rate^2)."""
    asset = env.scene[asset_cfg.name]
    v = asset.data.root_lin_vel_b[:, :2]
    wz = asset.data.root_ang_vel_b[:, 2]
    pen = torch.sum(torch.square(v), dim=1) + 0.5 * torch.square(wz)
    return pen * (1.0 - command_motion_weight(env, command_name=command_name))


def stand_foot_motion_penalty(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg, max_speed: float
) -> torch.Tensor:
    """With no command the feet should stay put: foot horizontal speed^2, capped at max_speed."""
    asset = env.scene[asset_cfg.name]
    v = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    speed = torch.clamp(torch.linalg.vector_norm(v, dim=-1), max=max_speed)
    gate = 1.0 - command_motion_weight(env, command_name=command_name)
    if PUSH_RECOVERY_FREE_STEPS:
        gate = gate * actual_stop_weight(env, asset_cfg=SceneEntityCfg(asset_cfg.name))
    return torch.sum(torch.square(speed), dim=1) * gate


def stop_stance_width_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_separation: float,
    tolerance: float,
    error_scale: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Keep the zero-command stance width near the default-pose width (squared)."""
    asset = env.scene[asset_cfg.name]
    sep = _feet_lateral_separation(asset, asset_cfg.body_ids)
    excess = torch.clamp(torch.abs(sep - target_separation) - tolerance, min=0.0) / error_scale
    return torch.square(excess) * stop_pose_weight(env, command_name=command_name, asset_cfg=asset_cfg)


def stop_width_l1_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_separation: float,
    tolerance: float,
    error_scale: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """LINEAR stance-width error at zero command (and at rest)."""
    asset = env.scene[asset_cfg.name]
    sep = _feet_lateral_separation(asset, asset_cfg.body_ids)
    excess = torch.clamp(torch.abs(sep - target_separation) - tolerance, min=0.0) / error_scale
    return excess * _zero_cmd_rest_weight(env, command_name, asset_cfg)


##
# Feet geometry.
##


def feet_too_wide_penalty(
    env: ManagerBasedRLEnv,
    max_separation: float,
    scale: float,
    asset_cfg: SceneEntityCfg,
    side_relax: float = 0.0,
    vy_fade: float = 0.10,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """((foot spacing - max) / scale)^2 when wider than max; max grows by side_relax under a lateral command."""
    sep = _feet_lateral_separation(env.scene[asset_cfg.name], asset_cfg.body_ids)
    max_sep = max_separation + side_relax * _vy_alpha(env, command_name, vy_fade)
    return torch.square(torch.clamp(sep - max_sep, min=0.0) / scale)


def feet_width_l1_penalty(
    env: ManagerBasedRLEnv,
    min_separation: float,
    scale: float,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    vy_fade: float = 0.0,
) -> torch.Tensor:
    """LINEAR penalty when the feet are closer than min_separation, faded out by the lateral command."""
    sep = _feet_lateral_separation(env.scene[asset_cfg.name], asset_cfg.body_ids)
    pen = torch.clamp(min_separation - sep, min=0.0) / scale
    if vy_fade > 0.0:
        pen = pen * (1.0 - _vy_alpha(env, command_name, vy_fade))
    return pen


def feet_signed_lateral_separation_penalty(
    env: ManagerBasedRLEnv,
    min_separation: float,
    asset_cfg: SceneEntityCfg,
    side_relax: float = 0.0,
    vy_fade: float = 0.10,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Squared shortfall below min_separation (anti feet-crossing); min shrinks by side_relax when side-stepping."""
    sep = _feet_lateral_separation(env.scene[asset_cfg.name], asset_cfg.body_ids)
    min_sep = min_separation - side_relax * _vy_alpha(env, command_name, vy_fade)
    return torch.square(torch.clamp(min_sep - sep, min=0.0) / min_separation)


def feet_yaw_alignment_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    relax_start: float,
    relax_full: float,
    turning_scale: float,
    asset_cfg: SceneEntityCfg,
    toe_out_deadband_deg: float = 2.0,
    toe_in_deadband_deg: float = 1.0,
    toe_in_weight_scale: float = 3.0,
) -> torch.Tensor:
    """Linear foot heading error w.r.t. the base beyond separate toe-in / toe-out bands, relaxed while turning.

    Requires the foot-link x axis to point forward.
    """
    asset = env.scene[asset_cfg.name]
    fq = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
    fw, fx, fy, fz = fq[..., 0], fq[..., 1], fq[..., 2], fq[..., 3]
    foot_fwd = torch.stack((1.0 - 2.0 * (fy * fy + fz * fz), 2.0 * (fx * fy + fw * fz)), dim=-1)
    foot_fwd = foot_fwd / torch.clamp(torch.norm(foot_fwd, dim=-1, keepdim=True), min=1.0e-6)
    rq = asset.data.root_quat_w
    rw, rx, ry, rz = rq[:, 0], rq[:, 1], rq[:, 2], rq[:, 3]
    root_fwd = torch.stack((1.0 - 2.0 * (ry * ry + rz * rz), 2.0 * (rx * ry + rw * rz)), dim=-1)
    root_fwd = (root_fwd / torch.clamp(torch.norm(root_fwd, dim=-1, keepdim=True), min=1.0e-6)).unsqueeze(1)
    cos_a = torch.sum(foot_fwd * root_fwd, dim=-1)
    sin_a = root_fwd[..., 0] * foot_fwd[..., 1] - root_fwd[..., 1] * foot_fwd[..., 0]
    angle = torch.atan2(sin_a, cos_a)  # + = toes rotated to the LEFT of the body
    # feet order [left, right]: left toe-in = angle < 0, right toe-in = angle > 0
    toe_in = angle * torch.tensor([-1.0, 1.0], device=angle.device)
    penalty = torch.sum(
        toe_in_weight_scale * torch.clamp(toe_in - math.radians(toe_in_deadband_deg), min=0.0)
        + torch.clamp(-toe_in - math.radians(toe_out_deadband_deg), min=0.0),
        dim=1,
    )
    return penalty * _turn_relax_scale(env, command_name, relax_start, relax_full, turning_scale)


def stance_feet_tilt_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """1 - cos(foot tilt w.r.t. the ground normal), only while that foot is in stance (foot-link z axis = up)."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    foot_up = torch.stack(
        (2.0 * (qx * qz + qw * qy), 2.0 * (qy * qz - qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)), dim=-1
    )
    up_z = torch.clamp(torch.sum(foot_up * _ground_normal(env).unsqueeze(1), dim=-1), min=-1.0, max=1.0)
    contact_time = env.scene[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids]
    return torch.sum((1.0 - up_z) * (contact_time > 0.0).float(), dim=1)


##
# Swing / cadence / clearance.
##


def motion_weighted_feet_air_time_positive_biped(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """feet_air_time_positive_biped with the hard low-command gate replaced by :func:`command_motion_weight`."""
    contact_sensor = env.scene[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    return torch.clamp(reward, max=threshold) * command_motion_weight(env, command_name=command_name)


def excessive_air_time_penalty(env: ManagerBasedRLEnv, max_air_time: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize an overlong swing only while the opposite foot supports."""
    contact_sensor = env.scene[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    in_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    opposite_contact = torch.flip(in_contact, dims=[1])
    return torch.sum(torch.clamp(air_time - max_air_time, min=0.0) * opposite_contact.float(), dim=1)


def swing_knee_flexion_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_angle: float,
    min_air_time: float,
    max_air_time: float,
    sigma: float,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    flexion_signs: tuple[float, ...] | None = None,
) -> torch.Tensor:
    """Reward the swing-knee flexion ``sign * q`` near target_angle, faded out at zero command.

    ``flexion_signs`` (one per knee, e.g. ``(-1.0, 1.0)`` when the left knee bends negative) maps the joint
    angle to a positive flexion; ``None`` means every knee bends positive.
    """
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene[sensor_cfg.name]
    knee_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    if flexion_signs is not None:
        knee_pos = knee_pos * torch.tensor(flexion_signs, device=knee_pos.device, dtype=knee_pos.dtype)
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    in_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    opposite_contact = torch.flip(in_contact, dims=[1])
    swing_mask = ((air_time > min_air_time) & (air_time < max_air_time) & opposite_contact).float()
    knee_reward = torch.exp(-(((knee_pos - target_angle) / sigma) ** 2))
    return torch.sum(knee_reward * swing_mask, dim=1) * command_motion_weight(env, command_name=command_name)


def foot_height_difference_reward(
    env: ManagerBasedRLEnv, command_name: str, target: float, asset_cfg: SceneEntityCfg, track_std: float = 0.25
) -> torch.Tensor:
    """|z_left - z_right| / target (clamped to 1) x velocity-tracking quality, gated by the command.

    Contact-free, so it cannot be dodged by sliding the feet.
    """
    asset = env.scene[asset_cfg.name]
    z = _foot_height_above_ground(env, asset, asset_cfg.body_ids)
    diff = torch.abs(z[:, 0] - z[:, 1])
    cmd = env.command_manager.get_command(command_name)
    vel_err = torch.sum(torch.square(cmd[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
    track = torch.exp(-vel_err / (track_std**2))
    return torch.clamp(diff / target, max=1.0) * track * command_motion_weight(env, command_name=command_name)


def foot_clearance_velocity_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_height: float,
    foot_height_offset: float,
    tanh_mult: float,
    asset_cfg: SceneEntityCfg,
    upper_tol: float = 1.0e3,
    ramp_start_step: int = 0,
    ramp_end_step: int = 0,
) -> torch.Tensor:
    """Contact-free, two-sided clearance: a horizontally moving foot must be at target_height (+ upper_tol).

    Scaled by a 0 -> 1 ramp over env.common_step_counter in [ramp_start_step, ramp_end_step].
    """
    asset = env.scene[asset_cfg.name]
    z = _foot_height_above_ground(env, asset, asset_cfg.body_ids) - foot_height_offset
    v_xy = torch.linalg.vector_norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2)
    too_low = torch.clamp(target_height - z, min=0.0)
    too_high = torch.clamp(z - (target_height + upper_tol), min=0.0)
    err = torch.square((too_low + too_high) / target_height)
    pen = torch.sum(err * torch.tanh(tanh_mult * v_xy), dim=1)
    ramp = _ramp_factor(int(env.common_step_counter), ramp_start_step, ramp_end_step)
    return ramp * pen * command_motion_weight(env, command_name=command_name)


def gait_symmetry_penalty(
    env: ManagerBasedRLEnv, command_name: str, norm_time: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Different last swing / stance durations of the two feet (limping), normalized by norm_time."""
    cs = env.scene[sensor_cfg.name]
    air = cs.data.last_air_time[:, sensor_cfg.body_ids]
    con = cs.data.last_contact_time[:, sensor_cfg.body_ids]
    # wait until both feet completed at least one swing and one stance
    valid = ((air > 0.0).all(dim=1) & (con > 0.0).all(dim=1)).float()
    asym = (torch.abs(air[:, 0] - air[:, 1]) + torch.abs(con[:, 0] - con[:, 1])) / norm_time
    return asym * valid * command_motion_weight(env, command_name=command_name)


def swing_duration_penalty(
    env: ManagerBasedRLEnv, command_name: str, target_time: float, tolerance: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Cadence: at touchdown, linear |last swing time - target_time| beyond tolerance (normalized)."""
    contact_sensor = env.scene[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    err = torch.clamp(torch.abs(last_air - target_time) - tolerance, min=0.0) / target_time
    return torch.sum(err * first_contact.float(), dim=1) * command_motion_weight(env, command_name=command_name)


def swing_foot_clearance_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_height: float,
    foot_height_offset: float,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    min_air_time: float = 0.0,
    max_air_time: float = 1.0e3,
    while_pushed: bool = False,
) -> torch.Tensor:
    """Squared shortfall of a swing foot below target_height inside the air-time window (anti foot drag).

    ``foot_height_offset`` is the height of the foot-link origin above the sole. ``while_pushed`` also
    enables the term at zero command while the base is still moving, so recovery steps lift the foot.
    """
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene[sensor_cfg.name]
    foot_z = _foot_height_above_ground(env, asset, asset_cfg.body_ids) - foot_height_offset
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    swing_mask = ((contact_time <= 0.0) & (air_time > min_air_time) & (air_time < max_air_time)).float()
    shortfall = torch.clamp(target_height - foot_z, min=0.0) / max(target_height, 1.0e-6)
    penalty = torch.sum(torch.square(shortfall) * swing_mask, dim=1)
    gate = command_motion_weight(env, command_name=command_name)
    if while_pushed:
        gate = torch.maximum(gate, 1.0 - actual_stop_weight(env))
    return penalty * gate


def swing_foot_toe_down_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    tolerance: float,
    scale: float,
    toe_down_sign: float,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Squared toe-down pitch of a swing foot beyond tolerance (anti toe stab).

    Uses the foot-link x axis projected on the ground normal; ``toe_down_sign = +1`` when the x axis
    points forward.
    """
    asset = env.scene[asset_cfg.name]
    q = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    foot_x = torch.stack(
        (1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz), 2.0 * (qx * qz - qw * qy)), dim=-1
    )
    forward_z = torch.sum(foot_x * _ground_normal(env).unsqueeze(1), dim=-1)
    toe_down = torch.clamp(-toe_down_sign * forward_z - tolerance, min=0.0) / max(scale, 1.0e-6)
    contact_time = env.scene[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids]
    penalty = torch.sum(torch.square(toe_down) * (contact_time <= 0.0).float(), dim=1)
    return penalty * command_motion_weight(env, command_name=command_name)


def soft_foot_landing_penalty(
    env: ManagerBasedRLEnv,
    ground_height_threshold: float,
    max_downward_speed: float,
    asset_cfg: SceneEntityCfg,
    foot_height_offset: float = 0.0,
) -> torch.Tensor:
    """Squared (normalized) downward foot speed beyond max_downward_speed, close to the ground.

    ``foot_height_offset`` is the height of the foot-link origin above the sole.
    """
    asset = env.scene[asset_cfg.name]
    foot_height = _foot_height_above_ground(env, asset, asset_cfg.body_ids) - foot_height_offset
    downward_speed = torch.clamp(-asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2], min=0.0)
    excess_speed = torch.clamp(downward_speed - max_downward_speed, min=0.0)
    near_ground = (foot_height < ground_height_threshold).float()
    normalized_excess = excess_speed / max(max_downward_speed, 1.0e-6)
    return torch.sum(torch.square(normalized_excess) * near_ground, dim=1)


def stuck_stance_penalty(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, max_stance_time: float
) -> torch.Tensor:
    """Under a command: both feet planted longer than max_stance_time, or a last swing shorter than
    :data:`STUCK_MIN_SWING_S` (twitching resets the contact timer without a real step)."""
    contact_sensor = env.scene[sensor_cfg.name]
    t = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    last_air = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    both_planted = (t > max_stance_time).all(dim=1)
    twitching = (last_air < STUCK_MIN_SWING_S).any(dim=1) & (t > 0.0).all(dim=1)
    return command_motion_weight(env, command_name) * (both_planted | twitching).float()


##
# Leg joint shaping.
##


def command_aware_hip_yaw_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    relax_start: float,
    relax_full: float,
    turning_scale: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Keep hip yaw near default while walking straight; relax during turns."""
    asset = env.scene[asset_cfg.name]
    deviation = torch.sum(
        torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]),
        dim=1,
    )
    return deviation * _turn_relax_scale(env, command_name, relax_start, relax_full, turning_scale)


def _stance_joint_default_penalty(env, tolerance: float, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    deviation = torch.abs(
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    penalty = torch.clamp(deviation - tolerance - _slope_extra_tol(env, asset, asset_cfg.joint_ids), min=0.0)
    stance_mask = (env.scene[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.0).float()
    return torch.sum(penalty * stance_mask, dim=1)


def stance_knee_default_penalty(
    env: ManagerBasedRLEnv, tolerance: float, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Keep the stance knee near default (beyond tolerance); the swing knee is free."""
    return _stance_joint_default_penalty(env, tolerance, asset_cfg, sensor_cfg)


def stance_ankle_pitch_default_penalty(
    env: ManagerBasedRLEnv, tolerance: float, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Keep the stance ankle pitch near default (beyond tolerance)."""
    return _stance_joint_default_penalty(env, tolerance, asset_cfg, sensor_cfg)


def hip_roll_lean_penalty(
    env: ManagerBasedRLEnv, command_name: str, tol: float, scale: float, tau_s: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Low-passed common-mode hip roll (both legs leaning to one side), linear beyond tol, under a command.

    Joints ``[left_hip_roll, right_hip_roll]`` with mirrored axes (a symmetric pose has dqL + dqR = 0).
    """
    asset = env.scene[asset_cfg.name]
    cm = torch.sum(
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids], dim=1
    )
    if not hasattr(env, "_hip_roll_cm_avg") or env._hip_roll_cm_avg.shape != cm.shape:
        env._hip_roll_cm_avg = cm.clone()
    alpha = min(1.0, env.step_dt / tau_s)
    fresh = env.episode_length_buf <= 1
    avg = torch.where(fresh, cm, env._hip_roll_cm_avg + alpha * (cm - env._hip_roll_cm_avg))
    env._hip_roll_cm_avg = avg.detach()
    excess = torch.clamp(torch.abs(avg) - tol, min=0.0) / scale
    return excess * command_motion_weight(env, command_name=command_name)


def hip_pitch_offset_asym_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    tol: float,
    scale: float,
    tau_s: float,
    turning_scale: float,
    asset_cfg: SceneEntityCfg,
    relax_start: float = 0.02,
    relax_full: float = 0.15,
) -> torch.Tensor:
    """Slow (two-stage low-pass) mirrored hip-pitch offset difference (one foot always ahead), linear beyond tol.

    Joints ``[left_hip_pitch, right_hip_pitch]`` with mirrored axes. Relaxed while turning.
    """
    asset = env.scene[asset_cfg.name]
    off = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    diff = off[:, 0] + off[:, 1]  # dL - dR with the mirrored dR = -(qR - q0R)
    if not hasattr(env, "_hp_asym_lp1") or env._hp_asym_lp1.shape != diff.shape:
        env._hp_asym_lp1 = torch.zeros_like(diff)
        env._hp_asym_lp2 = torch.zeros_like(diff)
    alpha = min(1.0, env.step_dt / tau_s)
    fresh = env.episode_length_buf <= 1
    lp1 = torch.where(fresh, torch.zeros_like(diff), env._hp_asym_lp1 + alpha * (diff - env._hp_asym_lp1))
    lp2 = torch.where(fresh, torch.zeros_like(diff), env._hp_asym_lp2 + alpha * (lp1 - env._hp_asym_lp2))
    env._hp_asym_lp1 = lp1.detach()
    env._hp_asym_lp2 = lp2.detach()
    excess = torch.clamp(torch.abs(lp2) - tol, min=0.0) / scale
    return (
        excess
        * command_motion_weight(env, command_name=command_name)
        * _turn_relax_scale(env, command_name, relax_start, relax_full, turning_scale)
    )


##
# Upper body.
##


def arm_swing_reward(
    env: ManagerBasedRLEnv,
    hip_cfg: SceneEntityCfg,
    arm_cfg: SceneEntityCfg,
    arm_clip: float,
    hip_clip: float,
    min_speed: float,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Contralateral arm swing from joint VELOCITIES (held poses earn nothing).

    ``hip_cfg`` = [left_hip_pitch, right_hip_pitch], ``arm_cfg`` = [left_shoulder_pitch, right_shoulder_pitch],
    with mirrored axes where left +q moves the limb forward and right +q moves it backward.
    """
    asset = env.scene[hip_cfg.name]
    hip_v = asset.data.joint_vel[:, hip_cfg.joint_ids]
    arm_v = asset.data.joint_vel[:, arm_cfg.joint_ids]
    hip_fwd_v_diff = (-hip_v[:, 1]) - hip_v[:, 0]  # right leg forward vel minus left
    arm_fwd_v_diff = arm_v[:, 0] - (-arm_v[:, 1])  # left arm forward vel minus right
    r = (torch.clamp(arm_fwd_v_diff, -arm_clip, arm_clip) / arm_clip) * (
        torch.clamp(hip_fwd_v_diff, -hip_clip, hip_clip) / hip_clip
    )
    gate = (torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > min_speed).float()
    return r * gate


def joint_deviation_excess_l2(env: ManagerBasedRLEnv, tolerance: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Squared joint deviation from default beyond a free band."""
    asset = env.scene[asset_cfg.name]
    off = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(torch.clamp(torch.abs(off) - tolerance, min=0.0)), dim=1)


def arm_asymmetry_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """(|offset_left| - |offset_right|)^2 per mirror pair (anti one-arm counterweight).

    Joints must be ordered ``[left x n, right x n]`` (use ``preserve_order=True``).
    """
    asset = env.scene[asset_cfg.name]
    off = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    n = off.shape[1] // 2
    return torch.sum(torch.square(torch.abs(off[:, :n]) - torch.abs(off[:, n:])), dim=1)


def applied_torque_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sum of applied joint torque^2 over the given joints."""
    return torch.sum(torch.square(env.scene[asset_cfg.name].data.applied_torque[:, asset_cfg.joint_ids]), dim=1)


##
# Action smoothness (per-action weights + smoothness curriculum).
##


def _smooth_penalty_scale(env) -> float:
    f = _ramp_factor(
        int(env.common_step_counter),
        SMOOTH_PENALTY_RAMP_ITERS[0] * STEPS_PER_ITER,
        SMOOTH_PENALTY_RAMP_ITERS[1] * STEPS_PER_ITER,
    )
    return SMOOTH_PENALTY_START_SCALE + (1.0 - SMOOTH_PENALTY_START_SCALE) * f


def _action_joint_names(env) -> list[str]:
    """Joint name of every action dimension (concatenated over the action terms; '' if not a joint action)."""
    names = getattr(env, "_action_joint_names_cache", None)
    if names is None:
        names = []
        am = env.action_manager
        for term_name in am.active_terms:
            term = am.get_term(term_name)
            term_names = list(getattr(term, "_joint_names", []))
            if len(term_names) != term.action_dim:
                term_names = [""] * term.action_dim
            names.extend(term_names)
        env._action_joint_names_cache = names
    return names


_ACTION_WEIGHT_CACHE: dict = {}


def _action_weights(env, joint_weights: dict[str, float] | None) -> torch.Tensor | None:
    """Per-action weight from {joint-name regex: weight} (first match wins, default 1). None -> no weighting."""
    if not joint_weights:
        return None
    key = (id(env), tuple(joint_weights.items()))
    if key not in _ACTION_WEIGHT_CACHE:
        w = []
        for name in _action_joint_names(env):
            w.append(next((v for k, v in joint_weights.items() if re.fullmatch(k, name)), 1.0))
        _ACTION_WEIGHT_CACHE[key] = torch.tensor(w, device=env.device)
    return _ACTION_WEIGHT_CACHE[key]


def _action_ids(env, joint_names: list[str]) -> list[int]:
    names = _action_joint_names(env)
    ids = [i for i, n in enumerate(names) if any(re.fullmatch(p, n) for p in joint_names)]
    if not ids:
        raise ValueError(f"No action matches the joint names {joint_names}. Action joints: {names}")
    return ids


def joint_acc_l2_cur(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """joint_acc_l2 x smoothness curriculum."""
    return mdp.joint_acc_l2(env, asset_cfg=asset_cfg) * _smooth_penalty_scale(env)


def action_l2_w(env: ManagerBasedRLEnv, joint_weights: dict[str, float] | None = None) -> torch.Tensor:
    """action_l2 with optional per-action weights."""
    sq = torch.square(env.action_manager.action)
    w = _action_weights(env, joint_weights)
    return torch.sum(sq if w is None else sq * w, dim=1)


def action_rate_l2_w(env: ManagerBasedRLEnv, joint_weights: dict[str, float] | None = None) -> torch.Tensor:
    """action_rate_l2 with optional per-action weights x smoothness curriculum."""
    sq = torch.square(env.action_manager.action - env.action_manager.prev_action)
    w = _action_weights(env, joint_weights)
    return torch.sum(sq if w is None else sq * w, dim=1) * _smooth_penalty_scale(env)


def action_rate_l2_joints_w(
    env: ManagerBasedRLEnv, joint_names: list[str], joint_weights: dict[str, float] | None = None
) -> torch.Tensor:
    """First action difference over the actions of the given joints (regex), x smoothness curriculum."""
    ids = _action_ids(env, joint_names)
    sq = torch.square(env.action_manager.action[:, ids] - env.action_manager.prev_action[:, ids])
    w = _action_weights(env, joint_weights)
    return torch.sum(sq if w is None else sq * w[ids], dim=1) * _smooth_penalty_scale(env)


def action_second_diff_l2(env: ManagerBasedRLEnv, joint_weights: dict[str, float] | None = None) -> torch.Tensor:
    """Sum of squares of a_t - 2 a_(t-1) + a_(t-2) (optionally weighted per action) x smoothness curriculum."""
    a = env.action_manager.action
    p = env.action_manager.prev_action
    if not hasattr(env, "_prev_prev_action"):
        env._prev_prev_action = torch.zeros_like(a)
    # first step after a reset: the action manager zeroed a_(t-1), so a_(t-2) is 0 too
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    pp = torch.where(fresh, torch.zeros_like(a), env._prev_prev_action)
    sq = torch.square(a - 2.0 * p + pp)
    w = _action_weights(env, joint_weights)
    val = torch.sum(sq if w is None else sq * w, dim=1)
    env._prev_prev_action = p.clone()
    return val * _smooth_penalty_scale(env)
