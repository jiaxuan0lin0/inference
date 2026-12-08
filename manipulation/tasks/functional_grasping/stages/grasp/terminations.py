"""Grasp success, workspace and force endings."""

from __future__ import annotations
from typing import TYPE_CHECKING
import torch
import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from manipulation.tasks.functional_grasping.core.mdp.terminations import (
    object_out_of_bounds,
    hand_table_overload,
    hand_object_overload,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def success(env: ManagerBasedRLEnv) -> torch.Tensor:
    tracker = get_task_state(env)
    tracker.sync_latest()
    return _success_latch(tracker)


def object_dropped(
    env: ManagerBasedRLEnv,
    minimum_center_z_m: float,
    workspace_x_bounds_m: tuple[float, float],
    workspace_y_bounds_m: tuple[float, float],
) -> torch.Tensor:
    """Terminate on post-grasp contact loss or an unrecoverable workspace exit."""

    tracker = get_task_state(env)
    tracker.sync_latest()
    outside = object_out_of_bounds(
        env, minimum_center_z_m, workspace_x_bounds_m, workspace_y_bounds_m
    )
    # Episode metrics report the workspace-exit part separately from the latch.
    tracker.object_out_of_bounds.copy_(outside)
    return tracker.lifecycle.drop_latched | outside


def _success_latch(tracker) -> torch.Tensor:
    """Apply current full-hold and safety gates to the physics-rate success latch."""
    latch = tracker.lifecycle.grasp_stable_latched
    latch = (
        latch
        & tracker.lifecycle.terminal_pose_eligible
        & ~tracker.lifecycle.drop_latched
    )
    latch &= tracker.current_success_eligible
    latch &= (
        tracker.lifecycle.success_hold_steps_count
        >= tracker.lifecycle.success_hold_threshold
    )
    overload = (
        tracker.safety.severe_table_collision_latched
        | tracker.safety.excessive_object_contact_latched
    )
    return latch & ~overload


@configclass
class GraspTerminationsCfg:
    """Standalone floating-hand termination configuration."""

    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    object_dropped = DoneTerm(
        func=object_dropped,
        params={
            # Table top is z=0. The center must be clearly below it before a
            # vertical failure is declared.
            "minimum_center_z_m": -0.02,
            # The table top's own footprint (scene_cfg: the 1.2 x 0.9 m top at
            # the environment origin, yawed 90 deg about z): an object center
            # outside it has left the table.
            "workspace_x_bounds_m": (-0.45, 0.45),
            "workspace_y_bounds_m": (-0.60, 0.60),
        },
    )
    hand_table_overload = DoneTerm(func=hand_table_overload)
    hand_object_overload = DoneTerm(func=hand_object_overload)

    success = DoneTerm(func=success)
