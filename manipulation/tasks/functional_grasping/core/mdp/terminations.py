"""Shared mdp terminations."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
import torch
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)


def object_out_of_bounds(
    env: ManagerBasedRLEnv,
    minimum_center_z_m: float,
    workspace_x_bounds_m: tuple[float, float],
    workspace_y_bounds_m: tuple[float, float],
) -> torch.Tensor:
    object_pos_e = (
        env.scene["object"].data.root_link_pose_w.torch[:, :3] - env.scene.env_origins
    )
    outside_x = (object_pos_e[:, 0] < workspace_x_bounds_m[0]) | (
        object_pos_e[:, 0] > workspace_x_bounds_m[1]
    )
    outside_y = (object_pos_e[:, 1] < workspace_y_bounds_m[0]) | (
        object_pos_e[:, 1] > workspace_y_bounds_m[1]
    )
    outside_workspace = (
        (object_pos_e[:, 2] < minimum_center_z_m) | outside_x | outside_y
    )
    return outside_workspace


def hand_table_overload(env: ManagerBasedRLEnv) -> torch.Tensor:
    tracker = get_task_state(env)
    tracker.sync_latest()
    return tracker.safety.severe_table_collision_latched


def hand_object_overload(env: ManagerBasedRLEnv) -> torch.Tensor:
    tracker = get_task_state(env)
    tracker.sync_latest()
    return tracker.safety.excessive_object_contact_latched


__all__ = ["hand_object_overload", "hand_table_overload", "object_out_of_bounds"]
