# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def joint_pos_target_l2_exp(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg, sigma: float = 0.2) -> torch.Tensor:
    """Penalize joint position deviation from a target value using an exponential reward."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.mean(torch.exp(-torch.square(joint_pos - target) / (2 * sigma**2)), dim=1)

def joint_pos_abs_target_exp(env, target, asset_cfg, sigma=0.5):
    """Reward absolute orientation (sum of joint chain)"""
    asset = env.scene[asset_cfg.name]
    # Get both joint angles
    joint_angles = asset.data.joint_pos[:, asset_cfg.joint_ids]
    # Sum them to get absolute angle
    absolute_angle = torch.sum(joint_angles, dim=1, keepdim=True)
    # Wrap to [-pi, pi]
    absolute_angle = wrap_to_pi(absolute_angle)
    # Compute exponential reward
    return torch.mean(torch.exp(-torch.square(absolute_angle - target) / (2 * sigma**2)), dim=1)