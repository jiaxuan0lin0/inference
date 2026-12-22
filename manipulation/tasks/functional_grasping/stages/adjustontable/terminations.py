"""AdjustOnTable success, workspace and force endings."""

from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from manipulation.tasks.functional_grasping.core.mdp.terminations import (
    hand_table_overload,
    hand_object_overload,
)
from manipulation.tasks.functional_grasping.core.newton.solver_health import fault_mask, solver_fault
from .out_of_bounds import MINIMUM_CENTER_Z_M, OUT_OF_BOUNDS_X_M, OUT_OF_BOUNDS_Y_M, ObjectOutOfBounds

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def success(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The ladder's final success (ladder.py, plan C 11-25): the strict row ("12") - the canonical final grasp held off
    the table for 0.2 s after C with fr3_link8 within 1 cm of the episode's H_abs - confirmed on this step. The episode
    climbs its arm's rows 0 -> 12 and goes on through every intermediate row; only the strict row (or a time-out or
    failure) ends it.

    This term, the last termination (AdjustOnTableTerminationsCfg: after the time-out, both overloads, the
    out-of-bounds term and the solver fault), forms the control boundary's ladder event once per step
    (task_state.ladder_step): it reads this step's failure and time-out bits and the step-start row's latches, advances
    the confirmed rows, binds the new row and writes the end-of-step snapshot every reader of the ending takes (the
    reward ``ladder_milestone``, the balanced tail, the target sampler, the pool, the episode metrics). Legal only: a
    failure step confirms nothing (11-22, user: "这几点没问题"); it still writes the snapshot. A final success on the
    time limit's own step is still also a time-out. A solver-faulted step is no success (its snapshot's readers leave
    the episode out, core/newton/solver_health.counted_episodes)."""
    tracker = get_task_state(env)
    tracker.sync_latest()
    # A solver-faulted step (the termination before this one) has no task outcome: never a success.
    return tracker.ladder_step() & ~fault_mask(env)


def episode_time_out(env: ManagerBasedRLEnv) -> torch.Tensor:
    """IsaacLab's time-out at the environment's horizon: every episode 15 s (user 11-25: "15s应该是完全可以完成的"; until
    11-25 stage 0's 10 s)."""
    return env.episode_length_buf >= env.max_episode_length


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
class AdjustOnTableTerminationsCfg:
    """The FR3-mounted hand's endings at the box table."""

    time_out = DoneTerm(func=episode_time_out, time_out=True)
    # The safety endings. No drop ending (the user 11-28, LIFT_SUPPORT.md 0.5; 11-27 to 11-28 the lift phase's slip / no-
    # contact ending): a dropped object may be regrasped, a put-back returns the episode to row 11 (lift.py).
    hand_table_overload = DoneTerm(func=hand_table_overload)
    hand_object_overload = DoneTerm(func=hand_object_overload)

    # The out-of-bounds failure and its causes (out_of_bounds.py): the object's centre 5 mm below the table top (z = 0)
    # at any tick (the user 11-30; 2 cm at the control step until then),
    # or outside the table's footprint expanded by 0.20 m on every side (the user 11-27: a held object near or over the
    # edge no longer ends the episode; until 11-27 the footprint itself).
    object_out_of_bounds = DoneTerm(
        func=ObjectOutOfBounds,
        params={
            "minimum_center_z_m": MINIMUM_CENTER_Z_M,
            "workspace_x_bounds_m": OUT_OF_BOUNDS_X_M,
            "workspace_y_bounds_m": OUT_OF_BOUNDS_Y_M,
        },
    )
    # A non-finite physics state or dropped constraint rows (core/newton/solver_health.py): a discard (user 12-20) - the
    # environment ends and is reset, the endings before this term are dropped for it, PPO leaves the episode's steps in
    # the rollout out of its losses, its episode counted by no statistic. Neither a failure nor a
    # time-out (no task outcome); after the failures and the time-out (it drops them), before ``success``, whose ladder
    # event reads the endings before it.
    solver_fault = DoneTerm(func=solver_fault)

    success = DoneTerm(func=success)
