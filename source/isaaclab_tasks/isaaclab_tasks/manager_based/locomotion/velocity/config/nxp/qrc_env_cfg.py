# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import copy
import os

from isaaclab.envs import ViewerCfg
from isaaclab.terrains import MeshFileTerrainCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

from .rough_env_cfg import NXPRoughEnvCfg_PLAY

from isaaclab_assets import ISAACLAB_ASSETS_DATA_DIR  # isort: skip

# QRC maps (``mesh.obj`` centered at the map origin, ~14 m x 14 m) in ``isaaclab_assets/data/Maps``
QRC_MAPS = [
    "qrc_flat_u",
    # "qrc_objects_v2",
    # "qrc_objects1",
    # "qrc_objects2_v2",
    # "qrc_objects3",
    # "qrc_objects4",
    # "qrc_objects5_v2",
    # "qrc_objects6",
    # "qrc_objects_mixed",
    # "qrc_pallets",
    # "qrc_objects_pyramid",
    # "qrc_pallets_gaps",
    # "sloped_qrc1",
    # "sloped_qrc2",
    # "sloped_qrc3",
    # "sloped_qrc5",
    # "sloped_qrc6",
]

# robot reset pose relative to the map center: x, y [m] and yaw [rad]
QRC_RESET_POSE = {"x": 3.0, "y": -6.0, "yaw": 3.14}

# one column per QRC map (curriculum mode assigns the sub-terrains to columns by proportion, not randomly)
QRC_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(15.0, 15.0),
    border_width=5.0,
    num_rows=1,
    num_cols=len(QRC_MAPS),
    curriculum=True,
    use_cache=False,
    sub_terrains={
        name: MeshFileTerrainCfg(file_path=os.path.join(ISAACLAB_ASSETS_DATA_DIR, "Maps", name, "mesh.obj"))
        for name in QRC_MAPS
    },
)


@configclass
class NXPQRCEnvCfg_PLAY(NXPRoughEnvCfg_PLAY):
    """Play on the QRC maps instead of the procedural rough terrain."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        self.scene.terrain.terrain_generator = copy.deepcopy(QRC_TERRAINS_CFG)

        # fixed reset pose (no randomization)
        self.events.reset_base.params["pose_range"] = {k: (v, v) for k, v in QRC_RESET_POSE.items()}

        # camera follows the robot; eye/lookat are offsets from the robot root (world-aligned)
        self.viewer = ViewerCfg(
            eye=(3.0, 3.0, 1.75), lookat=(0.0, 0.0, 0.0), origin_type="asset_root", asset_name="robot"
        )
