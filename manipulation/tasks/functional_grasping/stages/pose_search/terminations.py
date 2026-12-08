"""Pose-search endings and their safety precedence."""
from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.task_state.tracker import get_task_state
from manipulation.tasks.functional_grasping.core.mdp.terminations import (
    hand_table_overload, hand_object_overload, object_out_of_bounds)
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def success(env: ManagerBasedRLEnv) -> torch.Tensor:
    tracker = get_task_state(env)
    tracker.sync_latest()
    return _success_latch(tracker)

def _success_latch(tracker) -> torch.Tensor:
    latch = tracker.certificate.latched & ~tracker.search_state.contact_lost
    verification = tracker.verification
    if verification is not None:
        tracker.update_place_verification()
        latch = verification.success.clone()
    unsafe_contact = (tracker.safety.severe_table_collision_latched
                      | tracker.safety.excessive_object_contact_latched)
    return latch & ~unsafe_contact


def contact_lost(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The place search's failure (mdp/contact_place.py): possession S2 not reached within PLACE_S2_ACQUIRE_S of the
    reset, or once reached missing for the tracker's contact_place_s2_loss_ticks consecutive physics ticks."""

    tracker = get_task_state(env)
    tracker.sync_latest()
    if tracker.search_state is None:
        raise RuntimeError("The two-finger ending belongs to the place search (contact_place_enabled).")
    return tracker.search_state.contact_lost

def _place_verification(env: ManagerBasedRLEnv):
    tracker = get_task_state(env)
    verification = tracker.verification
    if verification is None:
        raise RuntimeError("The verification endings belong to the place search with contact_place_verify_s > 0.")
    tracker.update_place_verification()
    return verification

def verification_failed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The place search's frozen-command hold completed without the certificate at its last control step
    (mdp/place_verification.py): an ending of its own - no success, no failure penalty, the potential not kept."""

    return _place_verification(env).rejected.clone()

def search_time_out(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The place search's time-out with the frozen-command verification: the search budget (the episode's length less
    the hold) has run out outside a hold, or the episode's length itself; a hold never counts against the budget."""

    return _place_verification(env).time_out.clone()

@configclass
class PoseSearchTerminationsCfg:
    search_time_out = DoneTerm(func=search_time_out, time_out=True)
    hand_table_overload = DoneTerm(func=hand_table_overload)
    hand_object_overload = DoneTerm(func=hand_object_overload)
    object_out_of_bounds = DoneTerm(func=object_out_of_bounds, params={"minimum_center_z_m": -0.02,
        "workspace_x_bounds_m": (-0.45, 0.45), "workspace_y_bounds_m": (-0.60, 0.60)})
    success = DoneTerm(func=success)
    contact_lost = DoneTerm(func=contact_lost)
    verification_failed = DoneTerm(func=verification_failed)
