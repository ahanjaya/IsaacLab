# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right symmetry of the observation and action space for the NXP humanoid.

All NXP joint axes are mirrored such that the mirrored motion of a left joint is the negated angle of the
corresponding right joint (checked against the USD joint axes and the default joint positions), so mirroring
joint data swaps every ``left_*``/``right_*`` pair and negates it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states"]

# sign flips of (x, y, z) vectors under the x-z plane reflection
_POLAR = (1.0, -1.0, 1.0)  # positions, linear velocities, gravity
_AXIAL = (-1.0, 1.0, -1.0)  # angular velocities
_VEL_CMD = (1.0, -1.0, -1.0)  # (vx, vy, wz)

_VECTOR_TERMS = {
    "base_lin_vel": _POLAR,
    "estimated_lin_vel": _POLAR,
    "projected_gravity": _POLAR,
    "base_ang_vel": _AXIAL,
    "velocity_commands": _VEL_CMD,
}
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
# (x, y, z, qw, qx, qy, qz) poses in the root frame: mirroring R -> M R M with M = diag(1, -1, 1) negates qx and qz
_POSE = (1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0)
# left/right pose terms are mirrored and swapped with their counterpart
_POSE_PAIRS = {
    "left_ee_pose": "right_ee_pose",
    "right_ee_pose": "left_ee_pose",
    "left_ee_pose_command": "right_ee_pose_command",
    "right_ee_pose_command": "left_ee_pose_command",
}


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    """Augment observations and actions with their left-right mirrored copies (batch size doubles)."""
    unwrapped = env.unwrapped
    perm, sign = _joint_mirror(unwrapped)

    obs_aug = None
    if obs is not None:
        obs_aug = obs.repeat(2)
        batch_size = obs.batch_size[0]
        for group in obs.keys():
            obs_aug[group][batch_size:] = _mirror_group(unwrapped, group, obs[group], perm, sign)

    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, actions[:, perm] * sign])

    return obs_aug, actions_aug


def _joint_mirror(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Index permutation and sign that mirror joint data in the action term's joint order."""
    if not hasattr(env, "_nxp_joint_mirror"):
        names = env.action_manager.get_term("joint_pos")._joint_names
        swap = {"left_": "right_", "right_": "left_"}
        mirror_names = []
        for name in names:
            side = next(s for s in swap if name.startswith(s))
            mirror_names.append(swap[side] + name[len(side) :])
        perm = torch.tensor([names.index(n) for n in mirror_names], device=env.device)
        sign = -torch.ones(len(names), device=env.device)
        env._nxp_joint_mirror = (perm, sign)
    return env._nxp_joint_mirror


def _mirror_group(
    env: ManagerBasedRLEnv, group: str, data: torch.Tensor, perm: torch.Tensor, sign: torch.Tensor
) -> torch.Tensor:
    obs_manager = env.observation_manager
    out = data.clone()
    slices = {}
    start = 0
    for name, dims in zip(obs_manager.active_terms[group], obs_manager.group_obs_term_dim[group]):
        size = int(torch.tensor(dims).prod())
        slices[name] = slice(start, start + size)
        start += size
    for name, term_slice in slices.items():
        term = out[:, term_slice]
        size = term.shape[1]
        if name in _POSE_PAIRS:
            partner = _POSE_PAIRS[name]
            if partner not in slices:
                raise ValueError(f"Observation term '{name}' in group '{group}' has no counterpart '{partner}'.")
            flip = torch.tensor(_POSE, device=data.device)
            term[:] = (data[:, slices[partner]].view(-1, size // 7, 7) * flip).view(-1, size)
        elif name in _VECTOR_TERMS:
            flip = torch.tensor(_VECTOR_TERMS[name], device=data.device)
            term[:] = (term.view(-1, size // 3, 3) * flip).view(-1, size)
        elif name in _JOINT_TERMS:
            num_joints = len(perm)
            term[:] = (term.view(-1, size // num_joints, num_joints)[..., perm] * sign).view(-1, size)
        elif name == "height_scan":
            term[:] = _mirror_height_scan(env, term)
        else:
            raise ValueError(f"No left-right symmetry defined for observation term '{name}' in group '{group}'.")
    return out


def _mirror_height_scan(env: ManagerBasedRLEnv, scan: torch.Tensor) -> torch.Tensor:
    pattern = env.scene.sensors["height_scanner"].cfg.pattern_cfg
    if pattern.ordering != "xy":
        raise ValueError("Height-scan symmetry assumes a grid pattern with 'xy' ordering.")
    num_x = round(pattern.size[0] / pattern.resolution) + 1
    num_y = round(pattern.size[1] / pattern.resolution) + 1
    return scan.view(-1, num_y, num_x).flip(dims=[1]).reshape(-1, num_y * num_x)
