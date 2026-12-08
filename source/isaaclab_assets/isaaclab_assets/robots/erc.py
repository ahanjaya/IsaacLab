# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for ERC robots."""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets.articulation import ArticulationCfg

##
# Configuration
##
NXP_DIR = "source/isaaclab_assets/data/Robots/ERC/Humanoids"
# Full Size Configuration [URDF]
NXP_V1_HUMANOID_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(
            os.getcwd(),
            NXP_DIR,
            "nxp_v1_humanoid/nxp_v1_humanoid.usd",
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.85),
        joint_pos={
            "left_hip_pitch_joint": 0.1309,
            "right_hip_pitch_joint": -0.1309,
            "left_hip_roll_joint": -0.0174,
            "right_hip_roll_joint": 0.0174,
            "left_hip_yaw_joint": -0.0872,
            "right_hip_yaw_joint": 0.0872,
            "left_knee_joint": -0.1745,
            "right_knee_joint": 0.1745,
            "left_ankle_pitch_joint": 0.0872,
            "right_ankle_pitch_joint": -0.0872,
            "left_ankle_roll_joint": -0.0174,
            "right_ankle_roll_joint": 0.0174,
            "left_shoulder_pitch_joint": 0.0000,
            "right_shoulder_pitch_joint": 0.0000,
            "left_shoulder_roll_joint": -0.0436,
            "right_shoulder_roll_joint": 0.0436,
            "left_shoulder_yaw_joint": -0.1309,
            "right_shoulder_yaw_joint": 0.1309,
            "left_elbow_joint": 0.3490,
            "right_elbow_joint": -0.3490,
            "left_wrist_yaw_joint": 0.0000,
            "right_wrist_yaw_joint": 0.0000,
            "head_pan_joint": 0.0000,
            "head_tilt_joint": 0.0000,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "rs04": DCMotorCfg(
            joint_names_expr=[".*_hip_pitch_.*", ".*_hip_roll_.*", ".*_knee_.*"],
            saturation_effort=120.0,
            effort_limit=120.0,
            velocity_limit=17.48,
            stiffness={
                "left_hip_pitch_joint": 2999.3008,
                "right_hip_pitch_joint": 2868.4709,
                "left_hip_roll_joint": 2999.6914,
                "right_hip_roll_joint": 2999.5156,
                "left_knee_joint": 2765.7742,
                "right_knee_joint": 2050.3604,
            },  # P gain in Nm/rad
            damping={
                "left_hip_pitch_joint": 26.4761,
                "right_hip_pitch_joint": 24.3541,
                "left_hip_roll_joint": 26.5592,
                "right_hip_roll_joint": 27.3066,
                "left_knee_joint": 21.0791,
                "right_knee_joint": 17.3776,
            },  # D gain in Nm s/rad
            armature={
                "left_hip_pitch_joint": 0.0190,
                "right_hip_pitch_joint": 0.1451,
                "left_hip_roll_joint": 0.0002,
                "right_hip_roll_joint": 0.0003,
                "left_knee_joint": 0.0732,
                "right_knee_joint": 0.0012,
            },  # rotor inertia (kg m^2)
            friction={
                "left_hip_pitch_joint": 0.3223,
                "right_hip_pitch_joint": 0.0816,
                "left_hip_roll_joint": 0.0364,
                "right_hip_roll_joint": 0.0244,
                "left_knee_joint": 0.3169,
                "right_knee_joint": 0.4164,
            },  # static (Coulomb) friction coefficient (Nm)
            dynamic_friction={
                "left_hip_pitch_joint": 0.3223,
                "right_hip_pitch_joint": 0.0816,
                "left_hip_roll_joint": 0.0364,
                "right_hip_roll_joint": 0.0244,
                "left_knee_joint": 0.3169,
                "right_knee_joint": 0.4164,
            },  # dynamic friction coefficient (Nm); equal to static for Coulomb model
            viscous_friction={
                "left_hip_pitch_joint": 0.8402,
                "right_hip_pitch_joint": 4.2308,
                "left_hip_roll_joint": 0.0401,
                "right_hip_roll_joint": 0.0546,
                "left_knee_joint": 1.7192,
                "right_knee_joint": 0.1965,
            },  # viscous friction coefficient (Nm s/rad)
        ),
        "rs03": DCMotorCfg(
            joint_names_expr=[".*_hip_yaw_.*", ".*_ankle_pitch_.*"],
            saturation_effort=60.0,
            effort_limit=60.0,
            velocity_limit=18.85,
            stiffness={
                "left_hip_yaw_joint": 2995.5203,
                "right_hip_yaw_joint": 1175.4850,
                "left_ankle_pitch_joint": 2988.5149,
                "right_ankle_pitch_joint": 2986.5605,
            },  # P gain in Nm/rad
            damping={
                "left_hip_yaw_joint": 24.2691,
                "right_hip_yaw_joint": 13.0226,
                "left_ankle_pitch_joint": 18.5761,
                "right_ankle_pitch_joint": 22.9557,
            },  # D gain in Nm s/rad
            armature={
                "left_hip_yaw_joint": 0.1187,
                "right_hip_yaw_joint": 0.0164,
                "left_ankle_pitch_joint": 0.0523,
                "right_ankle_pitch_joint": 0.0688,
            },  # rotor inertia (kg m^2)
            friction={
                "left_hip_yaw_joint": 0.2930,
                "right_hip_yaw_joint": 0.0135,
                "left_ankle_pitch_joint": 0.4794,
                "right_ankle_pitch_joint": 0.4622,
            },  # static (Coulomb) friction coefficient (Nm)
            dynamic_friction={
                "left_hip_yaw_joint": 0.2930,
                "right_hip_yaw_joint": 0.0135,
                "left_ankle_pitch_joint": 0.4794,
                "right_ankle_pitch_joint": 0.4622,
            },  # dynamic friction coefficient (Nm); equal to static for Coulomb model
            viscous_friction={
                "left_hip_yaw_joint": 2.0633,
                "right_hip_yaw_joint": 0.2034,
                "left_ankle_pitch_joint": 5.9737,
                "right_ankle_pitch_joint": 1.8377,
            },  # viscous friction coefficient (Nm s/rad)
        ),
        "rs06": DCMotorCfg(
            joint_names_expr=[".*_ankle_roll.*"],
            saturation_effort=36.0,
            effort_limit=36.0,
            velocity_limit=50.0,
            stiffness={
                "left_ankle_roll_joint": 559.1575,
                "right_ankle_roll_joint": 884.7042,
            },  # P gain in Nm/rad
            damping={
                "left_ankle_roll_joint": 2.4334,
                "right_ankle_roll_joint": 3.3853,
            },  # D gain in Nm s/rad
            armature={
                "left_ankle_roll_joint": 0.0616,
                "right_ankle_roll_joint": 0.0103,
            },  # rotor inertia (kg m^2)
            friction={
                "left_ankle_roll_joint": 0.2368,
                "right_ankle_roll_joint": 0.3159,
            },  # static (Coulomb) friction coefficient (Nm)
            dynamic_friction={
                "left_ankle_roll_joint": 0.2368,
                "right_ankle_roll_joint": 0.3159,
            },  # dynamic friction coefficient (Nm); equal to static for Coulomb model
            viscous_friction={
                "left_ankle_roll_joint": 1.6721,
                "right_ankle_roll_joint": 2.6143,
            },  # viscous friction coefficient (Nm s/rad)
        ),
        "rs02": DCMotorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"],
            saturation_effort=17.0,
            effort_limit=17.0,
            velocity_limit=37.68,
            stiffness={
                "left_shoulder_pitch_joint": 222.121582,
                "right_shoulder_pitch_joint": 285.139221,
                "left_shoulder_roll_joint": 490.476776,
                "right_shoulder_roll_joint": 491.228821,
                "left_shoulder_yaw_joint": 498.726837,
                "right_shoulder_yaw_joint": 497.425354,
                "left_elbow_joint": 498.454926,
                "right_elbow_joint": 499.244324,
            },  # P gain in Nm/rad
            damping={
                "left_shoulder_pitch_joint": 1.196230,
                "right_shoulder_pitch_joint": 2.321509,
                "left_shoulder_roll_joint": 3.956753,
                "right_shoulder_roll_joint": 4.069930,
                "left_shoulder_yaw_joint": 1.769438,
                "right_shoulder_yaw_joint": 1.635402,
                "left_elbow_joint": 3.328801,
                "right_elbow_joint": 2.782490,
            },  # D gain in Nm s/rad
            armature={
                "left_shoulder_pitch_joint": 0.010347,
                "right_shoulder_pitch_joint": 0.016394,
                "left_shoulder_roll_joint": 0.009989,
                "right_shoulder_roll_joint": 0.017516,
                "left_shoulder_yaw_joint": 0.002867,
                "right_shoulder_yaw_joint": 0.020833,
                "left_elbow_joint": 0.108637,
                "right_elbow_joint": 0.084163,
            },  # rotor inertia (kg m^2)
            friction={
                "left_shoulder_pitch_joint": 0.286563,
                "right_shoulder_pitch_joint": 0.492618,
                "left_shoulder_roll_joint": 0.025404,
                "right_shoulder_roll_joint": 0.026012,
                "left_shoulder_yaw_joint": 0.488045,
                "right_shoulder_yaw_joint": 0.495313,
                "left_elbow_joint": 0.484832,
                "right_elbow_joint": 0.488344,
            },  # static (Coulomb) friction coefficient (Nm)
            dynamic_friction={
                "left_shoulder_pitch_joint": 0.286563,
                "right_shoulder_pitch_joint": 0.492618,
                "left_shoulder_roll_joint": 0.025404,
                "right_shoulder_roll_joint": 0.026012,
                "left_shoulder_yaw_joint": 0.488045,
                "right_shoulder_yaw_joint": 0.495313,
                "left_elbow_joint": 0.484832,
                "right_elbow_joint": 0.488344,
            },  # dynamic friction coefficient (Nm); equal to static for Coulomb model
            viscous_friction={
                "left_shoulder_pitch_joint": 0.919618,
                "right_shoulder_pitch_joint": 0.403605,
                "left_shoulder_roll_joint": 0.149416,
                "right_shoulder_roll_joint": 0.161509,
                "left_shoulder_yaw_joint": 2.833519,
                "right_shoulder_yaw_joint": 3.108745,
                "left_elbow_joint": 0.326940,
                "right_elbow_joint": 1.044234,
            },  # viscous friction coefficient (Nm s/rad)
        ),
        "rs05": DCMotorCfg(
            joint_names_expr=[".*_wrist_yaw_.*"],
            saturation_effort=5.5,
            effort_limit=5.5,
            velocity_limit=50.00,
            stiffness={
                "left_wrist_yaw_joint": 388.8442,
                "right_wrist_yaw_joint": 389.4861,
            },  # P gain in Nm/rad
            damping={
                "left_wrist_yaw_joint": 2.1758,
                "right_wrist_yaw_joint": 2.2008,
            },  # D gain in Nm s/rad
            armature={
                "left_wrist_yaw_joint": 0.0764,
                "right_wrist_yaw_joint": 0.0739,
            },  # rotor inertia (kg m^2)
            friction={
                "left_wrist_yaw_joint": 0.2435,
                "right_wrist_yaw_joint": 0.2578,
            },  # static (Coulomb) friction coefficient (Nm)
            dynamic_friction={
                "left_wrist_yaw_joint": 0.2435,
                "right_wrist_yaw_joint": 0.2578,
            },  # dynamic friction coefficient (Nm); equal to static for Coulomb model
            viscous_friction={
                "left_wrist_yaw_joint": 1.3637,
                "right_wrist_yaw_joint": 1.3517,
            },  # viscous friction coefficient (Nm s/rad)
        ),
        "rs00": DCMotorCfg(
            joint_names_expr=["head_.*"],
            saturation_effort=17.0,
            effort_limit=5.0,
            velocity_limit=27.22,
            stiffness=5.0,
            damping=0.1,
            armature=0.001,
        ),
    },
)

NXP_V1_UPPER_BODY_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(
            os.getcwd(),
            NXP_DIR,
            "nxp_v1_upper_body_humanoid/nxp_v1_upper_body_humanoid.usd",
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            # disable_gravity=False,
            # retain_accelerations=False,
            # linear_damping=0.0,
            # angular_damping=0.0,
            # max_linear_velocity=1000.0,
            # max_angular_velocity=1000.0,
            # max_depenetration_velocity=1.0,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=8,
            fix_root_link=True,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "left_shoulder_pitch_joint": 0.0,
            "right_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": -0.0436,
            "right_shoulder_roll_joint": 0.0436,
            "left_shoulder_yaw_joint": -0.1309,
            "right_shoulder_yaw_joint": 0.1309,
            "left_elbow_joint": 0.1745,
            "right_elbow_joint": -0.1745,
            "left_wrist_yaw_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "rs02": DCMotorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*"],
            saturation_effort=17.0,
            effort_limit=17.0,
            velocity_limit=37.68,
            stiffness={
                "left_shoulder_pitch_joint": 309.4360,
                "right_shoulder_pitch_joint": 261.8646,
                "left_shoulder_roll_joint": 461.0771,
                "right_shoulder_roll_joint": 480.4795,
                "left_shoulder_yaw_joint": 396.9220,
                "right_shoulder_yaw_joint": 384.2678,
                "left_elbow_joint": 401.1511,
                "right_elbow_joint": 416.4151,
            },  # P gain in Nm/rad
            damping={
                "left_shoulder_pitch_joint": 0.9994,
                "right_shoulder_pitch_joint": 0.5102,
                "left_shoulder_roll_joint": 4.0189,
                "right_shoulder_roll_joint": 4.2484,
                "left_shoulder_yaw_joint": 2.2435,
                "right_shoulder_yaw_joint": 2.0447,
                "left_elbow_joint": 2.5897,
                "right_elbow_joint": 2.6201,
            },  # D gain in Nm s/rad
            armature={
                "left_shoulder_pitch_joint": 0.0443,
                "right_shoulder_pitch_joint": 0.0421,
                "left_shoulder_roll_joint": 0.0016,
                "right_shoulder_roll_joint": 0.0015,
                "left_shoulder_yaw_joint": 0.1212,
                "right_shoulder_yaw_joint": 0.0273,
                "left_elbow_joint": 0.1364,
                "right_elbow_joint": 0.1363,
            },  # rotor inertia (kg m^2)
            friction={
                "left_shoulder_pitch_joint": 0.2572,
                "right_shoulder_pitch_joint": 0.2640,
                "left_shoulder_roll_joint": 0.2285,
                "right_shoulder_roll_joint": 0.2395,
                "left_shoulder_yaw_joint": 0.2350,
                "right_shoulder_yaw_joint": 0.2535,
                "left_elbow_joint": 0.2512,
                "right_elbow_joint": 0.2501,
            },  # static (Coulomb) friction coefficient (Nm)
            dynamic_friction={
                "left_shoulder_pitch_joint": 0.2572,
                "right_shoulder_pitch_joint": 0.2640,
                "left_shoulder_roll_joint": 0.2285,
                "right_shoulder_roll_joint": 0.2395,
                "left_shoulder_yaw_joint": 0.2350,
                "right_shoulder_yaw_joint": 0.2535,
                "left_elbow_joint": 0.2512,
                "right_elbow_joint": 0.2501,
            },  # dynamic friction coefficient (Nm); equal to static for Coulomb model
            viscous_friction={
                "left_shoulder_pitch_joint": 1.7251,
                "right_shoulder_pitch_joint": 1.7153,
                "left_shoulder_roll_joint": 0.1600,
                "right_shoulder_roll_joint": 0.1469,
                "left_shoulder_yaw_joint": 1.8878,
                "right_shoulder_yaw_joint": 1.9926,
                "left_elbow_joint": 1.0550,
                "right_elbow_joint": 1.0374,
            },  # viscous friction coefficient (Nm s/rad)
        ),
        "rs05": DCMotorCfg(
            joint_names_expr=[".*_wrist_yaw_.*"],
            saturation_effort=5.5,
            effort_limit=5.5,
            velocity_limit=50.00,
            stiffness={"left_wrist_yaw_joint": 388.8442, "right_wrist_yaw_joint": 389.4861},  # P gain in Nm/rad
            damping={"left_wrist_yaw_joint": 2.1758, "right_wrist_yaw_joint": 2.2008},  # D gain in Nm s/rad
            armature={"left_wrist_yaw_joint": 0.0764, "right_wrist_yaw_joint": 0.0739},  # rotor inertia (kg m^2)
            friction={
                "left_wrist_yaw_joint": 0.2435,
                "right_wrist_yaw_joint": 0.2578,
            },  # static (Coulomb) friction coefficient (Nm)
            dynamic_friction={
                "left_wrist_yaw_joint": 0.2435,
                "right_wrist_yaw_joint": 0.2578,
            },  # dynamic friction coefficient (Nm); equal to static for Coulomb model
            viscous_friction={
                "left_wrist_yaw_joint": 1.3637,
                "right_wrist_yaw_joint": 1.3517,
            },  # viscous friction coefficient (Nm s/rad)
        ),
        "rs00": DCMotorCfg(
            joint_names_expr=["head_.*"],
            saturation_effort=17.0,
            effort_limit=5.0,
            velocity_limit=27.22,
            stiffness=5.0,
            damping=0.1,
            armature=0.001,
        ),
    },
)
