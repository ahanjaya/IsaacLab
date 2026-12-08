# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import copy
import math
from typing import Literal

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg as SceneEntity
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    EventCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

##
# Pre-defined configs
##
from isaaclab_assets import NXP_V1_HUMANOID_CFG  # isort: skip

# Joint names for NXP humanoid
NXP_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]

# The elbows are closed-loop (nonlinear) joints; fitted 5th order polynomial (highest degree first) for the left elbow:
# y = p(x) = 0.145x^5 - 0.5295x^4 + 0.6947x^3 - 0.2563x^2 + 1.032x - 0.0062,
# mapping the linear command x to the elbow angle y. The scaled action is applied as a delta in x.
# The right elbow is mirrored, so it uses -p(-x) (the even-degree coefficients flip sign).
NXP_LEFT_ELBOW_POLY_COEFFS = [0.145, -0.5295, 0.6947, -0.2563, 1.032, -0.0062]
NXP_RIGHT_ELBOW_POLY_COEFFS = [0.145, 0.5295, 0.6947, 0.2563, 1.032, 0.0062]
NXP_ELBOW_POLY_COEFFS = {
    "left_elbow_joint": NXP_LEFT_ELBOW_POLY_COEFFS,
    "right_elbow_joint": NXP_RIGHT_ELBOW_POLY_COEFFS,
}
NXP_ELBOW_JOINT_NAMES = list(NXP_ELBOW_POLY_COEFFS.keys())

# GAC (Grid Adaptive Config)
NXP_GAC_CFG = mdp.GridAdaptiveConfig()

##
# Reward joint / body groups (gait-shaping rewards ported from the PIONH whole-body slope config)
##

# legs in [left x 5, right x 5] order, matching NXP_STOP_POSE_TOLERANCE
NXP_LEG_JOINTS = [
    f"{side}_{j}_joint"
    for side in ("left", "right")
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch")
]
NXP_ANKLE_ROLL_JOINTS = ["left_ankle_roll_joint", "right_ankle_roll_joint"]
NXP_ARM_JOINT_TYPES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw")
# [left x 5, right x 5]: mirror pairs i <-> i + 5
NXP_ARM_JOINTS = [f"{side}_{j}_joint" for side in ("left", "right") for j in NXP_ARM_JOINT_TYPES]
NXP_FEET = ["left_feet_link", "right_feet_link"]
NXP_FEET_CFG = SceneEntity("robot", body_names=NXP_FEET, preserve_order=True)
NXP_FEET_CONTACT_CFG = SceneEntity("contact_forces", body_names=NXP_FEET, preserve_order=True)

##
# Gait / geometry knobs
##

# cadence: steps per second (both feet together); the swing lasts GAIT_SWING_FRACTION of a step
GAIT_STEP_FREQ_HZ = 3.5
GAIT_SWING_FRACTION = 0.80
GAIT_SWING_TIME = GAIT_SWING_FRACTION / GAIT_STEP_FREQ_HZ
GAIT_SWING_TOL = 0.02  # s, free band around the target swing time
# sole height the swing foot should reach, and the free band above it
FOOT_LIFT_HEIGHT = 0.06
FOOT_LIFT_TOL = 0.01
# knee flexion rewarded during the swing; NXP knees are mirrored (the left knee bends negative)
SWING_KNEE_TARGET = 0.72
NXP_KNEE_FLEXION_SIGNS = (-1.0, 1.0)
# measured at the default standing pose: the feet_link origin is 0.080 m above the sole,
# the feet are 0.270 m apart (base y axis) and the pelvis stands at ~0.745 m
FOOT_HEIGHT_OFFSET = 0.080
STANCE_WIDTH = 0.270
BASE_HEIGHT_TARGET = 0.75
# walking foot-spacing band: crossing guard / linear minimum / maximum, relaxed under a lateral command
FEET_MIN_SEPARATION = STANCE_WIDTH - 0.06
FEET_WIDTH_MIN = STANCE_WIDTH - 0.02
FEET_MAX_SEPARATION = STANCE_WIDTH + 0.02
FEET_WIDTH_VY_FADE = 0.10
FEET_SIDE_MAX_RELAX = 0.12
FEET_SIDE_MIN_RELAX = 0.04
# turning relaxes the yaw shaping between these |wz_cmd| [rad/s]
TURN_RELAX_START = 0.02
TURN_RELAX_FULL = 0.15
# default-pose tolerance per leg joint (NXP_LEG_JOINTS order)
NXP_STOP_POSE_TOLERANCE = (0.04, 0.02, 0.06, 0.05, 0.04) * 2
# iteration window over which the contact-free foot clearance ramps in
FOOT_CLEARANCE_VEL_RAMP_ITERS = (1500, 3000)
# action penalties of the joints outside legs + shoulder pitch are scaled down
NXP_ACTION_PENALTY_WEIGHTS = {
    f".*_{j}_joint": 0.25 for j in ("ankle_roll", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw")
}
# upper-body shaping per joint type: (L1 dev weight, free band [rad], squared excess weight, joint vel weight)
NXP_UPPER_SHAPING = {
    "shoulder_pitch": (0.20, 0.12, 5.0, 0.002),
    "shoulder_roll": (0.50, 0.04, 10.0, 0.005),
    "shoulder_yaw": (0.50, 0.04, 10.0, 0.005),
    "elbow": (0.30, 0.10, 5.0, 0.003),
    "wrist_yaw": (1.00, 0.03, 10.0, 0.010),
}


@configclass
class NXPActions(ActionsCfg):
    """Action specifications for the MDP."""

    joint_pos = mdp.PolynomialRelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=NXP_JOINT_NAMES,
        scale=0.05,
        preserve_order=True,
        use_zero_offset=True,
        polynomial_joint_names=NXP_ELBOW_JOINT_NAMES,
        polynomial_coefficients=NXP_ELBOW_POLY_COEFFS,
    )


@configclass
class NXPRewards(RewardsCfg):
    """Reward terms for the MDP (gait shaping ported from the PIONH whole-body slope config)."""

    # -- task / safety
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-1000.0)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=3.0, params={"command_name": "base_velocity", "std": 0.25}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=3.0, params={"command_name": "base_velocity", "std": 0.25}
    )
    lin_vel_overspeed = RewTerm(
        func=mdp.lin_vel_overspeed_penalty,
        weight=-4.0,
        params={"command_name": "base_velocity", "margin": 0.05, "min_cmd": 0.05},
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntity("robot", joint_names=[".*_ankle.*"] + NXP_ARM_JOINTS)},
    )
    ankle_torque_saturation = RewTerm(
        func=mdp.applied_torque_limits,
        weight=-0.002,
        params={"asset_cfg": SceneEntity("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )

    # -- base motion / orientation
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)
    base_height_l2 = RewTerm(
        func=mdp.clean_base_height_l2,
        weight=-2.0,
        params={"target_height": BASE_HEIGHT_TARGET, "asset_cfg": SceneEntity("robot")},
    )
    base_roll_rate = RewTerm(func=mdp.base_roll_rate_l2, weight=-1.0)
    base_roll_angle = RewTerm(func=mdp.base_roll_angle_l1, weight=-3.0)
    torso_tilt_excess = RewTerm(
        func=mdp.torso_tilt_excess_penalty, weight=-3.0, params={"tolerance": 0.03, "scale": 0.10}
    )

    # -- action smoothness (smoothness terms ramp in with the iteration curriculum)
    action_l2 = RewTerm(func=mdp.action_l2_w, weight=-0.001, params={"joint_weights": NXP_ACTION_PENALTY_WEIGHTS})
    action_rate_l2 = RewTerm(
        func=mdp.action_rate_l2_w, weight=-0.15, params={"joint_weights": NXP_ACTION_PENALTY_WEIGHTS}
    )
    action_smooth = RewTerm(
        func=mdp.action_second_diff_l2, weight=-0.30, params={"joint_weights": NXP_ACTION_PENALTY_WEIGHTS}
    )
    ankle_action_rate = RewTerm(
        func=mdp.action_rate_l2_joints_w,
        weight=-0.30,
        params={
            "joint_names": [".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            "joint_weights": NXP_ACTION_PENALTY_WEIGHTS,
        },
    )
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2_cur, weight=-8.0e-6)

    # -- stop -> default pose
    standing_double_support = RewTerm(
        func=mdp.standing_double_support_penalty,
        weight=-1.5,
        params={"command_name": "base_velocity", "sensor_cfg": NXP_FEET_CONTACT_CFG},
    )
    standing_ang_vel_xy = RewTerm(
        func=mdp.standing_ang_vel_xy_penalty, weight=-0.5, params={"command_name": "base_velocity"}
    )
    standing_flat_orientation = RewTerm(
        func=mdp.standing_flat_orientation_penalty, weight=-2.0, params={"command_name": "base_velocity"}
    )
    standing_joint_velocity = RewTerm(
        func=mdp.standing_joint_velocity_penalty,
        weight=-0.03,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntity("robot", joint_names=NXP_LEG_JOINTS, preserve_order=True),
        },
    )
    stop_default_pose = RewTerm(
        func=mdp.stop_default_pose_penalty,
        weight=-6.0,
        params={
            "command_name": "base_velocity",
            "joint_tolerance": NXP_STOP_POSE_TOLERANCE,
            "asset_cfg": SceneEntity("robot", joint_names=NXP_LEG_JOINTS, preserve_order=True),
        },
    )
    stop_pose_l1 = RewTerm(
        func=mdp.stop_pose_l1_penalty,
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "joint_tolerance": NXP_STOP_POSE_TOLERANCE + (0.02, 0.02),
            "asset_cfg": SceneEntity("robot", joint_names=NXP_LEG_JOINTS + NXP_ANKLE_ROLL_JOINTS, preserve_order=True),
        },
    )
    upper_stop_default_pose = RewTerm(
        func=mdp.stop_default_pose_penalty,
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "joint_tolerance": (0.05,) * len(NXP_ARM_JOINTS) + (0.03, 0.03),
            "asset_cfg": SceneEntity("robot", joint_names=NXP_ARM_JOINTS + NXP_ANKLE_ROLL_JOINTS, preserve_order=True),
        },
    )
    stand_base_velocity = RewTerm(
        func=mdp.stand_base_velocity_penalty,
        weight=-2.0,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntity("robot")},
    )
    stand_foot_motion = RewTerm(
        func=mdp.stand_foot_motion_penalty,
        weight=-0.3,
        params={"command_name": "base_velocity", "asset_cfg": NXP_FEET_CFG, "max_speed": 1.0},
    )
    stop_stance_width = RewTerm(
        func=mdp.stop_stance_width_penalty,
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "target_separation": STANCE_WIDTH,
            "tolerance": 0.015,
            "error_scale": 0.10,
            "asset_cfg": NXP_FEET_CFG,
        },
    )
    stop_width_l1 = RewTerm(
        func=mdp.stop_width_l1_penalty,
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "target_separation": STANCE_WIDTH,
            "tolerance": 0.015,
            "error_scale": 0.10,
            "asset_cfg": NXP_FEET_CFG,
        },
    )

    # -- gait: air time, cadence, symmetry, clearance
    feet_air_time = RewTerm(
        func=mdp.motion_weighted_feet_air_time_positive_biped,
        weight=1.2,
        params={"command_name": "base_velocity", "threshold": GAIT_SWING_TIME, "sensor_cfg": NXP_FEET_CONTACT_CFG},
    )
    excessive_air_time = RewTerm(
        func=mdp.excessive_air_time_penalty,
        weight=-0.5,
        params={"max_air_time": GAIT_SWING_TIME + 0.05, "sensor_cfg": NXP_FEET_CONTACT_CFG},
    )
    swing_duration = RewTerm(
        func=mdp.swing_duration_penalty,
        weight=-2.5,
        params={
            "command_name": "base_velocity",
            "target_time": GAIT_SWING_TIME,
            "tolerance": GAIT_SWING_TOL,
            "sensor_cfg": NXP_FEET_CONTACT_CFG,
        },
    )
    gait_symmetry = RewTerm(
        func=mdp.gait_symmetry_penalty,
        weight=-1.5,
        params={"command_name": "base_velocity", "norm_time": GAIT_SWING_TIME, "sensor_cfg": NXP_FEET_CONTACT_CFG},
    )
    stuck_stance = RewTerm(
        func=mdp.stuck_stance_penalty,
        weight=-2.0,
        params={"command_name": "base_velocity", "sensor_cfg": NXP_FEET_CONTACT_CFG, "max_stance_time": 0.25},
    )
    foot_lift_diff = RewTerm(
        func=mdp.foot_height_difference_reward,
        weight=3.0,
        params={"command_name": "base_velocity", "target": FOOT_LIFT_HEIGHT, "asset_cfg": NXP_FEET_CFG},
    )
    foot_clearance_vel = RewTerm(
        func=mdp.foot_clearance_velocity_penalty,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "target_height": FOOT_LIFT_HEIGHT,
            "foot_height_offset": FOOT_HEIGHT_OFFSET,
            "tanh_mult": 2.0,
            "upper_tol": FOOT_LIFT_TOL,
            "ramp_start_step": FOOT_CLEARANCE_VEL_RAMP_ITERS[0] * mdp.STEPS_PER_ITER,
            "ramp_end_step": FOOT_CLEARANCE_VEL_RAMP_ITERS[1] * mdp.STEPS_PER_ITER,
            "asset_cfg": NXP_FEET_CFG,
        },
    )
    swing_foot_clearance = RewTerm(
        func=mdp.swing_foot_clearance_penalty,
        weight=-2.5,
        params={
            "command_name": "base_velocity",
            "target_height": FOOT_LIFT_HEIGHT,
            "foot_height_offset": FOOT_HEIGHT_OFFSET,
            "min_air_time": 0.08,
            "max_air_time": GAIT_SWING_TIME - 0.10,
            "while_pushed": True,
            "asset_cfg": NXP_FEET_CFG,
            "sensor_cfg": NXP_FEET_CONTACT_CFG,
        },
    )
    swing_foot_toe_down = RewTerm(
        func=mdp.swing_foot_toe_down_penalty,
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "tolerance": 0.05,
            "scale": 0.20,
            "toe_down_sign": 1.0,
            "asset_cfg": NXP_FEET_CFG,
            "sensor_cfg": NXP_FEET_CONTACT_CFG,
        },
    )
    # same term mirrored: toes pointing up in swing -> heel-first landing instead of a flat-foot touchdown
    swing_foot_toe_up = RewTerm(
        func=mdp.swing_foot_toe_down_penalty,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "tolerance": 0.08,
            "scale": 0.20,
            "toe_down_sign": -1.0,
            "asset_cfg": NXP_FEET_CFG,
            "sensor_cfg": NXP_FEET_CONTACT_CFG,
        },
    )
    soft_foot_landing = RewTerm(
        func=mdp.soft_foot_landing_penalty,
        weight=-0.5,
        params={
            "ground_height_threshold": 0.04,
            "max_downward_speed": 0.30,
            "foot_height_offset": FOOT_HEIGHT_OFFSET,
            "asset_cfg": NXP_FEET_CFG,
        },
    )
    swing_knee_flexion = RewTerm(
        func=mdp.swing_knee_flexion_reward,
        weight=1.2,
        params={
            "command_name": "base_velocity",
            "target_angle": SWING_KNEE_TARGET,
            "min_air_time": 0.02,
            "max_air_time": GAIT_SWING_TIME + 0.05,
            "sigma": 0.20,
            "flexion_signs": NXP_KNEE_FLEXION_SIGNS,
            "asset_cfg": SceneEntity("robot", joint_names=["left_knee_joint", "right_knee_joint"], preserve_order=True),
            "sensor_cfg": NXP_FEET_CONTACT_CFG,
        },
    )

    # -- feet geometry
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.8,
        params={
            "sensor_cfg": SceneEntity("contact_forces", body_names=".*_feet_link"),
            "asset_cfg": SceneEntity("robot", body_names=".*_feet_link"),
        },
    )
    # 1 - cos(tilt) ~ tilt^2 / 2 is tiny for small tilts, so the weight must be large (5 deg -> ~0.11 per foot)
    stance_feet_flat = RewTerm(
        func=mdp.stance_feet_tilt_penalty,
        weight=-30.0,
        params={"asset_cfg": NXP_FEET_CFG, "sensor_cfg": NXP_FEET_CONTACT_CFG},
    )
    feet_too_wide = RewTerm(
        func=mdp.feet_too_wide_penalty,
        weight=-3.0,
        params={
            "max_separation": FEET_MAX_SEPARATION,
            "scale": 0.05,
            "side_relax": FEET_SIDE_MAX_RELAX,
            "vy_fade": FEET_WIDTH_VY_FADE,
            "asset_cfg": NXP_FEET_CFG,
        },
    )
    feet_width_l1 = RewTerm(
        func=mdp.feet_width_l1_penalty,
        weight=-3.0,
        params={
            "min_separation": FEET_WIDTH_MIN,
            "scale": 0.10,
            "command_name": "base_velocity",
            "vy_fade": FEET_WIDTH_VY_FADE,
            "asset_cfg": NXP_FEET_CFG,
        },
    )
    feet_lateral_separation = RewTerm(
        func=mdp.feet_signed_lateral_separation_penalty,
        weight=-15.0,
        params={
            "min_separation": FEET_MIN_SEPARATION,
            "side_relax": FEET_SIDE_MIN_RELAX,
            "vy_fade": FEET_WIDTH_VY_FADE,
            "asset_cfg": NXP_FEET_CFG,
        },
    )
    feet_yaw_alignment = RewTerm(
        func=mdp.feet_yaw_alignment_penalty,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "relax_start": TURN_RELAX_START,
            "relax_full": TURN_RELAX_FULL,
            "turning_scale": 0.10,
            "toe_out_deadband_deg": 2.0,
            "toe_in_deadband_deg": 1.0,
            "toe_in_weight_scale": 3.0,
            "asset_cfg": NXP_FEET_CFG,
        },
    )

    # -- leg joints
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1_slope,
        weight=-0.8,
        params={"asset_cfg": SceneEntity("robot", joint_names=[".*_hip_roll_joint"])},
    )
    joint_deviation_pitch = RewTerm(
        func=mdp.joint_deviation_l1_slope,
        weight=-0.1,
        params={"asset_cfg": SceneEntity("robot", joint_names=[".*_hip_pitch_joint"])},
    )
    joint_deviation_yaw = RewTerm(
        func=mdp.command_aware_hip_yaw_deviation_l1,
        weight=-0.8,
        params={
            "command_name": "base_velocity",
            "relax_start": TURN_RELAX_START,
            "relax_full": TURN_RELAX_FULL,
            "turning_scale": 0.10,
            "asset_cfg": SceneEntity(
                "robot", joint_names=["left_hip_yaw_joint", "right_hip_yaw_joint"], preserve_order=True
            ),
        },
    )
    knee_default_range = RewTerm(
        func=mdp.stance_knee_default_penalty,
        weight=-1.2,
        params={
            "tolerance": 0.08,
            "asset_cfg": SceneEntity("robot", joint_names=["left_knee_joint", "right_knee_joint"], preserve_order=True),
            "sensor_cfg": NXP_FEET_CONTACT_CFG,
        },
    )
    ankle_pitch_default_range = RewTerm(
        func=mdp.stance_ankle_pitch_default_penalty,
        weight=-2.0,
        params={
            "tolerance": 0.06,
            "asset_cfg": SceneEntity(
                "robot", joint_names=["left_ankle_pitch_joint", "right_ankle_pitch_joint"], preserve_order=True
            ),
            "sensor_cfg": NXP_FEET_CONTACT_CFG,
        },
    )
    ankle_roll_dev = RewTerm(
        func=mdp.joint_deviation_l1_slope,
        weight=-0.5,
        params={"asset_cfg": SceneEntity("robot", joint_names=NXP_ANKLE_ROLL_JOINTS, preserve_order=True)},
    )
    hip_roll_lean = RewTerm(
        func=mdp.hip_roll_lean_penalty,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "tol": 0.06,
            "scale": 0.05,
            "tau_s": 0.6,
            "asset_cfg": SceneEntity(
                "robot", joint_names=["left_hip_roll_joint", "right_hip_roll_joint"], preserve_order=True
            ),
        },
    )
    hip_pitch_asym = RewTerm(
        func=mdp.hip_pitch_offset_asym_penalty,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "tol": 0.035,
            "scale": 0.05,
            "tau_s": 0.8,
            "turning_scale": 0.3,
            "relax_start": TURN_RELAX_START,
            "relax_full": TURN_RELAX_FULL,
            "asset_cfg": SceneEntity(
                "robot", joint_names=["left_hip_pitch_joint", "right_hip_pitch_joint"], preserve_order=True
            ),
        },
    )

    # -- upper body (per-joint-type dev / excess / vel terms are added in NXPRoughEnvCfg.__post_init__)
    arm_asym = RewTerm(
        func=mdp.arm_asymmetry_penalty,
        weight=-0.5,
        params={"asset_cfg": SceneEntity("robot", joint_names=NXP_ARM_JOINTS, preserve_order=True)},
    )
    upper_torque = RewTerm(
        func=mdp.applied_torque_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntity("robot", joint_names=NXP_ARM_JOINTS, preserve_order=True)},
    )
    arm_swing = RewTerm(
        func=mdp.arm_swing_reward,
        weight=0.3,
        params={
            "hip_cfg": SceneEntity(
                "robot", joint_names=["left_hip_pitch_joint", "right_hip_pitch_joint"], preserve_order=True
            ),
            "arm_cfg": SceneEntity(
                "robot", joint_names=["left_shoulder_pitch_joint", "right_shoulder_pitch_joint"], preserve_order=True
            ),
            "arm_clip": 0.8,
            "hip_clip": 1.0,
            "min_speed": 0.10,
        },
    )


@configclass
class NXPObervations:
    """Observation specifications for the MDP."""

    @configclass
    class ProprioceptiveCfg(ObsGroup):
        """Observations for proprioceptive group."""

        # observation terms (order preserved)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class LinVelCfg(ObsGroup):
        """Observations for lin_vel group."""

        # observation terms (order preserved)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class EstimatedLinVelCfg(ObsGroup):
        """Observations for estimated_lin_vel group."""

        # observation terms (order preserved)
        estimated_lin_vel = ObsTerm(func=mdp.estimated_lin_vel)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class HeightScanCfg(ObsGroup):
        """Observations for height_scan group."""

        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntity("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    proprioceptive: ProprioceptiveCfg = ProprioceptiveCfg()
    lin_vel: LinVelCfg = LinVelCfg()
    estimated_lin_vel: EstimatedLinVelCfg = EstimatedLinVelCfg()
    height_scan: HeightScanCfg = HeightScanCfg()


@configclass
class NXPEvent(EventCfg):
    """Randomization configurations for the MDP."""

    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntity("robot", body_names=".*"),
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.6, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntity("robot", body_names="base"),
            "mass_distribution_params": (-10.0, 10.0),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntity("robot", body_names="base"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)},
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntity("robot", body_names="base"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


UNIFORM_VEL_CMD_CFG = mdp.UniformVelocityCommandCfg(
    asset_name="robot",
    # short resampling + many exact-zero commands: walk -> stop transitions are seen often
    resampling_time_range=(2.0, 5.0),
    rel_standing_envs=0.35,
    # direct yaw-rate commands (heading control almost never produces a zero yaw command)
    rel_heading_envs=0.0,
    heading_command=False,
    heading_control_stiffness=0.5,
    debug_vis=True,
    ranges=mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
    ),
)

GAC_VEL_CMD_CFG = mdp.GridAdaptiveVelocityCommandCfg(
    asset_name="robot",
    resampling_time_range=(10.0, 10.0),
    debug_vis=True,
    gac_config=NXP_GAC_CFG,
    lin_vel_xy_std=0.5,
    ang_vel_z_std=0.5,
    ranges=mdp.GridAdaptiveVelocityCommandCfg.Ranges(
        lin_vel_x=NXP_GAC_CFG.limit_x_range, lin_vel_y=(-0.5, 0.5), ang_vel_z=NXP_GAC_CFG.limit_w_range
    ),
)

NXP_VEL_CMD_CFGS = {
    "uniform": UNIFORM_VEL_CMD_CFG,
    "gac": GAC_VEL_CMD_CFG,
}


@configclass
class NXPCommands:
    """Command specifications for the MDP."""

    base_velocity: mdp.UniformVelocityCommandCfg = NXP_VEL_CMD_CFGS


@configclass
class NXPRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    actions: NXPActions = NXPActions()
    rewards: NXPRewards = NXPRewards()
    events: NXPEvent = NXPEvent()
    commands: NXPCommands = NXPCommands()
    observations: NXPObervations = NXPObervations()

    """Velocity command generator: ``"uniform"`` or ``"gac"`` (grid adaptive curriculum)."""
    command_type: Literal["uniform", "gac"] = "uniform"

    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # Command generator
        self.commands.base_velocity = copy.deepcopy(NXP_VEL_CMD_CFGS[self.command_type])
        # Scene
        self.scene.robot = NXP_V1_HUMANOID_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/pelvis_link"

        track_lin_vel_xy_std = 0.25
        track_ang_vel_z_std = 0.25

        # Commands
        if self.command_type == "gac":
            self.commands.base_velocity.lin_vel_xy_std = track_lin_vel_xy_std
            self.commands.base_velocity.ang_vel_z_std = track_ang_vel_z_std

            # lin_vel_x / ang_vel_z are sampled from the GAC grid, not from `ranges`
            self.commands.base_velocity.gac_config.linvel_thresh = 0.75
            self.commands.base_velocity.gac_config.angvel_thresh = 0.75

        # Observation
        self.observations.proprioceptive.joint_pos.params["asset_cfg"] = SceneEntity(
            "robot", joint_names=NXP_JOINT_NAMES, preserve_order=True
        )
        self.observations.proprioceptive.joint_pos.noise = Unoise(n_min=-0.05, n_max=0.05)
        self.observations.proprioceptive.joint_vel.params["asset_cfg"] = SceneEntity(
            "robot", joint_names=NXP_JOINT_NAMES, preserve_order=True
        )

        # Randomization
        # startup
        self.events.add_base_mass.params["asset_cfg"].body_names = ["torso_link"]
        self.events.base_com.params["asset_cfg"].body_names = ["torso_link"]
        # reset
        self.events.base_external_force_torque.params["asset_cfg"].body_names = ["pelvis_link"]
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        # interval
        self.events.push_robot.interval_range_s = (5.0, 10.0)

        # Rewards
        self.rewards.track_lin_vel_xy_exp.params["std"] = track_lin_vel_xy_std
        self.rewards.track_ang_vel_z_exp.params["std"] = track_ang_vel_z_std
        # inherited terms that the gait-shaping reward set replaces
        self.rewards.ang_vel_xy_l2 = None
        self.rewards.dof_torques_l2 = None
        self.rewards.undesired_contacts = None
        # upper body: L1 pull to default, squared excess beyond a free band and joint velocity, per joint type
        for joint_type, (dev, tol, excess, vel) in NXP_UPPER_SHAPING.items():
            joints = SceneEntity(
                "robot", joint_names=[f"left_{joint_type}_joint", f"right_{joint_type}_joint"], preserve_order=True
            )
            setattr(
                self.rewards,
                f"upper_{joint_type}_dev",
                RewTerm(func=mdp.joint_deviation_l1, weight=-dev, params={"asset_cfg": joints}),
            )
            setattr(
                self.rewards,
                f"upper_{joint_type}_excess",
                RewTerm(
                    func=mdp.joint_deviation_excess_l2, weight=-excess, params={"tolerance": tol, "asset_cfg": joints}
                ),
            )
            setattr(
                self.rewards,
                f"upper_{joint_type}_vel",
                RewTerm(func=mdp.joint_vel_l2, weight=-vel, params={"asset_cfg": joints}),
            )

        # Commands: lin_vel_y is sampled from the ranges
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)

        # terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "torso_link"

        # reset envs whose simulation diverged, so exploded states never reach the PPO update
        self.terminations.joint_vel_diverged = DoneTerm(
            func=mdp.joint_vel_out_of_manual_limit, params={"max_velocity": 100.0}
        )


@configclass
class NXPRoughEnvCfg_PLAY(NXPRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.commands.base_velocity.ranges.lin_vel_x = (-0.0, 0.75)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)

        # disable randomization for play
        self.observations.proprioceptive.enable_corruption = False
        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None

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

        # spawn on a random terrain (type and level) on every reset, including the gamepad reset
        self.curriculum.terrain_levels = None
        self.curriculum.random_terrain = CurrTerm(func=mdp.random_terrain_origin)
