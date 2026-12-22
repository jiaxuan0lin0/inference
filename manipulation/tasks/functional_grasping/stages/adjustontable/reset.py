"""The FR3 arm starts from the v6 arm start table (core/mdp/arm_reset.py, near or hover), the ladder target sampler
(core/mdp/reset.LadderTargetSampling), each episode's ladder start (task_state.start_ladder) and the continuation pool's
reset plan."""
from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass
from manipulation.tasks.functional_grasping.core.scene.friction import friction_event
from manipulation.tasks.functional_grasping.core.scene.object_density import object_density_event
from ...core.mdp.arm_reset import ARM_TABLE_HEIGHT_DR_M, ArmMountedResetMixin
from ...core.mdp.settled_wrap import SettledWrapReset
from ...core.scene.arm_friction import arm_friction_event
from ...core.scene.pad_stiffness import pad_stiffness_event
from ...core.scene.pd_gains import pd_gain_event
from ...core.newton.solver_health import SolverHealthEvent, faulted
from ...core.sensing.contact_sensing import request_contact_forces
from ...core.mdp.reset import OBJECT_YAW_RANGE_RAD, LadderTargetSampling
from ...core.task_state.tracker import get_task_state
from .ladder import START_SOURCE_NATIVE_HOVER, START_SOURCE_NATIVE_NEAR, START_SOURCE_POOL

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from ...core.mdp.reset import ResetStart

class AdjustOnTableReset(LadderTargetSampling, ArmMountedResetMixin, SettledWrapReset):
    """The FR3-mounted hand's starts (core/mdp/arm_reset.py): per reset the start type (near with WRAP_START_SHARE),
    then a near start - the object and the hand at a composite cell of the arm start table, the arm at its palm's IK
    solution - or a hover start - the object in a hover cell, the arm at a drawn hover palm pose (else home).
    The targets are drawn by the ladder target sampler (LadderTargetSampling: the ended episodes' ladder snapshot,
    queued at the reset - _record_target_outcomes, before any write - and applied at the update boundary). After the
    last physics write every reset episode starts its ladder (task_state.start_ladder: h = h0 = the start's top
    row from the simulator's forward kinematics, the rows up to it passed unpaid, the current row's tensors, a new rise
    dH; the ended episode's snapshot ``ladder.ended_*`` stays until the next event); the continuation pool plans which
    of them it restores (its restore rebinds those after
    its own write)."""

    def _init_stage(self, cfg, env, targets, dtype):
        super()._init_stage(cfg, env, targets, dtype)
        self.continuation_pool = None

    def _near_capable_slots(self) -> torch.Tensor:
        """The unified start pool's near items: the slots with a pair usable in some physics bin (the arm start table's
        near weights)."""
        return (self._arm_starts.near_weight > 0).any(0)

    def _ladder_row_labels(self, env) -> tuple[str, ...]:
        """The task state's ladder layout's row labels (its configuration's ``ladder_layout``; the term is built before
        the task state): the ladder target sampler's K rows. The runner checks them against the live task state's."""
        from .ladder import ladder_layout
        from .task_state import course_tolerance_bounds

        cfg = env.cfg.actions.task_state
        return ladder_layout(cfg.ladder_layout, course_tolerance_bounds(cfg)).labels()

    def _monitor_counts(self, env_ids: torch.Tensor) -> torch.Tensor:
        """The SAPG per-block and start-kind monitors count native episodes only (plan B A15 (2)): a continuation-pool
        restore's episode (the ended snapshot's start source) is neither a near nor a hover start of its block's noise
        from a fresh start. An episode the solver fault ended has no outcome (core/newton/solver_health.py)."""
        native = get_task_state(self._env).ladder.ended_source[env_ids] != START_SOURCE_POOL
        return native & ~faulted(self._env, env_ids)


    def _after_write(
        self, env: ManagerBasedEnv, env_ids: torch.Tensor, start: ResetStart
    ) -> None:
        tracker = get_task_state(env)
        # The lift command's grasp height z_grasp (core/mdp/arm_reset.py; H_abs = z_grasp + the episode's dH,
        # lift.LiftState), every episode; a continuation-pool restore replaces it with the stored one's.
        tracker.lift.grasp_height[env_ids] = start.grasp_height
        replay = self.continuation_pool
        if replay is not None:
            replay.plan_reset(env_ids, self._target_ids[start.slots])
        source = torch.where(self.contact_start[env_ids], START_SOURCE_NATIVE_NEAR, START_SOURCE_NATIVE_HOVER)
        tracker.start_ladder(env_ids, source)


@configclass
class AdjustOnTableEventsCfg:
    reset_scene = EventTermCfg(func=AdjustOnTableReset, mode="reset", params={
        "object_yaw_range_rad": OBJECT_YAW_RANGE_RAD,
        # Bound together with the scene and the arm tables by ensure_configured_targets.
        "target_set_path": None, "selected_target_ids": (),
        "update_statistics": True, "failure_weighted_target_sampling": False,
        # The arm's home start (core/mdp/arm_reset.py) replaces the floating hand's palm-pose hover rule: no hand xy
        # offset or tilt (the joint noise moves the palm); the clearance stays the settled-pose reset's parameter. The
        # arm start cells (core/mdp/arm_starts.py) place the object - orientation, yaw and position - so there is no
        # separate xy offset or rest-pose share.
        "object_xy_offset_m": 0.0, "hand_xy_offset_m": 0.0,
        "hand_height_range_m": (0., 0.), "hand_tilt_limit_rad": 0.0,
        "dataset_rest_pose_share": 0.0, "hand_object_clearance_m": .06,
        "settled_pose_bank_path": None, "arm_start_table_path": None,
        "arm_grasp_height_table_path": None,
        # The near start rows per (target, level) of the top-row cap (core/mdp/arm_starts.py read_near_start_rows;
        # user 12-21); required, the launch passes it.
        "near_start_row_table_path": None,
        # The table top's height relative to the FR3 base, +- this per episode (user 11-20; playback: 0).
        "table_height_dr_m": ARM_TABLE_HEIGHT_DR_M,
    })
    # Domain randomization at startup (user 11-19: on in every run): one object mass per environment, uniform in its
    # object's range (core/scene/object_density.py, user 11-20); hand pad / shell, object and table friction levels per
    # environment (core/scene/friction.py); (user 11-20) the arm drive's K / D and the hand's Kp / Kd per environment and
    # joint, x U[0.8, 1.2] (core/scene/pd_gains.py). A continuation-pool restore installs the stored episode's draws
    # (core/scene/physics_draws.py).
    object_density = object_density_event()
    friction = friction_event()
    pd_gains = pd_gain_event()
    # (user 11-20) the FR3's residual joint friction per environment and arm joint, Coulomb, J1-J4 U(0, 1.2) N m and
    # J5-J7 U(0, 0.8) N m, fixed for the run (core/scene/arm_friction.py).
    arm_friction = arm_friction_event()
    # (user 12-18) the fingertip pads' contact stiffness per environment, one factor for the five pads, log-uniform in
    # [0.5, 2] around the nominal 5800 N/m, damping fixed (core/scene/pad_stiffness.py).
    pad_stiffness = pad_stiffness_event()
    # MJWarp's per-row contact forces for the task's contact sensing (core/sensing/contact_sensing.py), requested before the
    # first simulation reset.
    contact_forces = EventTermCfg(func=request_contact_forces, mode="prestartup")
    # The physics step's health counters (overflow bits, solver iterations, capacity peaks; core/newton/solver_health.py),
    # sampled inside the captured step and read once per update.
    solver_health = EventTermCfg(func=SolverHealthEvent, mode="startup")
