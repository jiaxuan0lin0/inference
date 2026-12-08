"""Contact certificate and safety endings."""

from __future__ import annotations

import torch
from isaaclab.envs.mdp import time_out
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass

from manipulation.tasks.functional_grasping.core.mdp.terminations import (
    hand_object_overload,
    hand_table_overload,
    object_out_of_bounds,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)


def _success_latch(tracker) -> torch.Tensor:
    if tracker.certificate is None:
        raise ValueError("Contact requires a certificate window.")
    latch = tracker.certificate.latched
    unsafe_contact = tracker.safety.severe_table_collision_latched | tracker.safety.excessive_object_contact_latched
    return latch & ~unsafe_contact


def success(env) -> torch.Tensor:
    tracker = get_task_state(env)
    tracker.sync_latest()
    return _success_latch(tracker)


@configclass
class ContactTerminationsCfg:
    time_out = DoneTerm(func=time_out, time_out=True)
    hand_table_overload = DoneTerm(func=hand_table_overload)
    hand_object_overload = DoneTerm(func=hand_object_overload)
    object_out_of_bounds = DoneTerm(
        func=object_out_of_bounds,
        params={"minimum_center_z_m": -0.02, "workspace_x_bounds_m": (-0.45, 0.45),
                "workspace_y_bounds_m": (-0.60, 0.60)},
    )
    success = DoneTerm(func=success)


__all__ = ["ContactTerminationsCfg", "success"]
