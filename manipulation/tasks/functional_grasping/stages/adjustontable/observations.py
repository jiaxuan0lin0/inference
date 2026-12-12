"""AdjustOnTable policy progress and privileged critic observations."""

from __future__ import annotations
import math
from typing import TYPE_CHECKING
import torch
from isaaclab.managers import (
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
)
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import axis_angle_from_quat, subtract_frame_transforms
from manipulation.tasks.functional_grasping.core.mdp.observations import (
    GOAL_PROGRESS_DIM,
    GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M,
    ArmProprioceptionObservation,
    GoalErrorMagnitudeObservation,
    GoalErrorObservation,
    ObjectPoseInBaseObservation,
    ObjectPoseInPalmObservation,
    TargetConditionObservation,
    FeedforwardCommandObservationCfg,
    PolicyBlockObservationCfg,
    encode_stage_progress,
    hand_stage_progress_from_error,
)
from manipulation.tasks.functional_grasping.core.mdp.hand_object_geometry import (
    HandJointReadingObservationCfg,
    HandObjectGeometryObservationCfg,
)
from manipulation.tasks.functional_grasping.core.mdp.object_shape import ObjectShapeObservationCfg
from manipulation.tasks.functional_grasping.core.mdp.split_observations import (
    HandSplitObservationCfg,
    SplitTeacherObservationCfg,
)
from manipulation.tasks.functional_grasping.core.mdp.final_band_progress import FinalBandPoseProgressCfg
from manipulation.tasks.functional_grasping.core.mdp.command_chain_observations import CommandChainObservationCfg
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import SensorContextObservationCfg
from manipulation.tasks.functional_grasping.core.scene.physics_context import PhysicsContextCfg
from manipulation.tasks.functional_grasping.core.mdp.observations import true_policy_group
from .contact_memory import CRITIC_COLUMNS
from .course.tolerances import COURSE_REFERENCE_POSITION_M, COURSE_REFERENCE_ROTATION_RAD
from .lift import CRITIC_COLUMNS as LIFT_CRITIC_COLUMNS, remaining_height_column
from .best_progress import CRITIC_COLUMNS as BEST_PROGRESS_COLUMNS, best_progress_of

# The reference-reachable closeness's length [m] (the critic's ladder_context column 1 / (1 + D* / l) of the effective
# reference depth D*, the depth rows', the switch's and the start scan's quantity; the seated depth D_s from 11-27 to
# 11-30, the live D before).
REACH_CLOSENESS_LENGTH_M = 0.05
# The object clearance column's scale [m] (min(clearance, l) / l; the user 11-27: the table phase's guidance is frozen
# above 1 cm, table_support.py).
CLEARANCE_SCALE_M = 0.02


def reach_closeness(depth_m: torch.Tensor) -> torch.Tensor:
    """1 / (1 + D / l), 0 where D is not finite (the critic's ladder_context column)."""
    value = 1.0 / (1.0 + depth_m * (1.0 / REACH_CLOSENESS_LENGTH_M))
    return torch.where(torch.isfinite(depth_m), value, torch.zeros_like(value))


def clearance_column(clearance_m: torch.Tensor) -> torch.Tensor:
    """min(clearance, l) / l, 0 where the clearance is not finite (the critic's ladder_context column)."""
    value = clearance_m.clamp_max(CLEARANCE_SCALE_M) * (1.0 / CLEARANCE_SCALE_M)
    return torch.where(torch.isfinite(clearance_m), value, torch.zeros_like(value))

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

GRASP_CRITIC_CONTEXT_DIM = 3


GRASP_CRITIC_CONTEXT_KEY = "grasp_critic_context"
LADDER_CONTEXT_KEY = "ladder_context"


def reference_progress_from_error(
    error: torch.Tensor,
    reference_error: float,
    final_tolerance: float,
    minimum_span: float,
    latched: torch.Tensor,
) -> torch.Tensor:
    """Model-1400 progress from the course's constant reference error to the final tolerance."""
    span = max(reference_error - final_tolerance, minimum_span)
    raw = (reference_error - error) / span
    return torch.where(latched, encode_stage_progress(raw), torch.zeros_like(raw))


class ReferenceProgressObservation(GoalErrorMagnitudeObservation):
    """The critic's goal progress (the goal_progress group, core/mdp/observations.GOAL_PROGRESS_KEY): the palm's
    distance and angle to the final target as progress from the course's constant reference errors to the final
    tolerance, zero before the prelift latch. Not an actor input (the user 12-08): a fixed rescale of the goal error magnitude's
    distance and angle."""

    feature_dim = GOAL_PROGRESS_DIM
    COLUMNS = ("reference_position_progress", "reference_rotation_progress")
    MINIMUM_POSITION_SPAN_M = 1.0e-3
    MINIMUM_ROTATION_SPAN_RAD = math.radians(1.0)

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        """``measured``: from the estimator's object pose and the delayed palm (core/sensing/sensor_model.py); the
        course's constant reference errors (tolerances.COURSE_REFERENCE_*) and the task state's prelift latch."""
        tracker = self._tracker
        palm_pose, object_pose = self.poses(measured)
        palm_position, palm_quaternion = subtract_frame_transforms(
            object_pose[:, :3],
            object_pose[:, 3:7],
            palm_pose[:, :3],
            palm_pose[:, 3:7],
        )
        pos_error, error_quaternion = subtract_frame_transforms(
            palm_position,
            palm_quaternion,
            tracker.final_target_palm_position_object,
            tracker.final_target_palm_quaternion_object,
        )
        distance = torch.linalg.vector_norm(pos_error, dim=-1, keepdim=True)
        theta = torch.linalg.vector_norm(
            axis_angle_from_quat(error_quaternion), dim=-1, keepdim=True
        )
        bounds = tracker._course_tolerance_bounds
        latched = tracker.lifecycle.prelift_latched.unsqueeze(-1)
        return torch.cat(
            (
                reference_progress_from_error(
                    distance,
                    COURSE_REFERENCE_POSITION_M,
                    bounds.final_position_m,
                    self.MINIMUM_POSITION_SPAN_M,
                    latched,
                ),
                reference_progress_from_error(
                    theta,
                    COURSE_REFERENCE_ROTATION_RAD,
                    bounds.final_rotation_rad,
                    self.MINIMUM_ROTATION_SPAN_RAD,
                    latched,
                ),
            ),
            dim=-1,
        )


class FinalBandNodeProgress(ManagerTermBase):
    COLUMNS = ("node_way", "node_angle")
    """The critic's hand progress against the final band (the group final_band_hand_progress; exp/way-potential-20261122:
    the worst gate node's way and angle against the final node limits - 2 cm / PAD_FINAL_ROTATION_RAD, 25 deg since schema
    70, 10 deg 11-24 until then; until then the final palm
    limits - from their values at the episode's first valid tick, hand_nodes.FinalBandNodeReference; until 11-22
    core/mdp/final_band_progress.FinalBandHandProgress, the
    joint RMS and worst joint against the final hand band)."""

    feature_dim = 2

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        tracker = self._tracker
        tracker.sync_latest()
        tracker.refresh_target_cache()
        way, angle = tracker.target_node_way_max_m, tracker.target_node_angle_max_rad
        reference = tracker.final_band_nodes
        live = reference.observe(way, angle)
        bounds = tracker._course_tolerance_bounds
        position, rotation = bounds.final_node_position_m, bounds.final_node_rotation_rad
        columns = torch.stack((
            hand_stage_progress_from_error(way, torch.full_like(way, position),
                                           (reference.reset_way_m - position).clamp_min(0.0)),
            hand_stage_progress_from_error(angle, torch.full_like(angle, rotation),
                                           (reference.reset_angle_rad - rotation).clamp_min(0.0)),
        ), dim=-1)
        keep = live[:, None] & torch.isfinite(columns)
        return torch.where(keep, columns, torch.zeros_like(columns))


@configclass
class FinalBandNodeProgressCfg(ObsGroup):
    progress = ObsTerm(func=FinalBandNodeProgress)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


def contact_force_encoding(force_n: torch.Tensor, scale_n: float) -> torch.Tensor:
    """F / (F + F_s) in [0, 1): 0 without contact, 1/2 at the scale force, towards 1 for larger forces."""
    if not scale_n > 0.0:
        raise ValueError("The contact force encoding needs a positive scale force.")
    force_n = force_n.clamp_min(0.0)
    return force_n / (force_n + scale_n)


class AdjustOnTableCriticContextObservation(ManagerTermBase):
    # The table column is the largest per-body force over the hand AND the FR3 arm/bracket bodies (one table rule,
    # arm_contacts.py); the object column the hand bodies' (arm/bracket-object contacts are allowed).
    COLUMNS = (
        "remaining_time_fraction",
        "hand_table_body_max_force_over_allowance",
        "hand_object_force_over_sustained_limit",
    )
    """AdjustOnTable critic's context (user 10-13), what its rewards and endings depend on beyond the progress columns: the
    remaining-time fraction (T - t) / T, 1 after the reset and 0 at the time-out (a true ending with its own penalty;
    a pool restore restarts the clock), then over the control step that just ended (every physics tick) the largest
    normal-force resultant on any single hand body against the table and the object. The table peak retains the
    detection force as its encoding scale; the object peak uses the sustained overload force. Both are encoded by
    contact_force_encoding. Without them the critic cannot tell an early
    state from one about to time out, nor a pressing or squeezing hand from a light touch at the same pose. The actor
    does not read them (no real counterpart)."""

    feature_dim = GRASP_CRITIC_CONTEXT_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        if self._tracker.cfg.hand_object_sustained_limit_n is None:
            raise ValueError(
                "The AdjustOnTable critic context scales the hand/object force by hand_object_sustained_limit_n."
            )

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        tracker = self._tracker
        tracker.sync_latest()
        safety, cfg = tracker.safety, tracker.cfg
        # The environment's horizon (every episode 15 s).
        length = float(env.max_episode_length)
        remaining = (
            length - env.episode_length_buf.to(safety.step_table_force_max_n.dtype)
        ) / length
        return torch.stack(
            (
                remaining,
                contact_force_encoding(
                    safety.step_table_force_max_n, cfg.hand_table_allowance_n
                ),
                contact_force_encoding(
                    safety.step_object_force_max_n, cfg.hand_object_sustained_limit_n
                ),
            ),
            dim=-1,
        )


@configclass
class AdjustOnTableCriticContextObservationCfg(ObsGroup):
    context = ObsTerm(func=AdjustOnTableCriticContextObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


class ContactStageContext(ManagerTermBase):
    """The success hold's progress over its 0.2 s (raw; until 12-02 also C0's clock at row 11; until 11-27
    also the hold column's follower, gone with the potentials). The row-determined columns are the ladder_context's."""

    COLUMNS = ("success_hold_fraction",)
    feature_dim = len(COLUMNS)

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env):
        tracker = self._tracker
        tracker.sync_latest()
        lifecycle = tracker.lifecycle
        count = lifecycle.success_hold_steps_count.to(torch.float32)
        return (count / lifecycle.success_hold_threshold).clamp(max=1.0)[:, None]


class BestProgressGap(ManagerTermBase):
    """The critic's view of the best-so-far ledger (best_progress.py; raw; Codex round 1, item 7): per quantity its
    regress behind the episode best at the latest control step (q - B lower-better, B - q higher-better; 0 where the
    best is pending, the gate closed or the value not finite), the best B itself (0 when pending) and whether B is set
    (one bit per finger family, arm 3) - the reward pays only beyond the best, which the state alone does not tell; a
    frozen quantity (off the table) shows its current value in its regress slot, the pending touchdown credit being B
    minus it (best_progress.py); then the seated exposures x_thumb .. x_pinky and x_p of the finger weights
    (seated_exposure.py; arm 3: the value of each finger's progress) and last the finger mask's five reference-finger
    bits (11-28), the hold-break claw-back's state (the height's origin, armed bit and funded level; 11-30; until
    12-02 also the reachability level's origin) and the frontier's latch (the episode entered the final tolerance at
    the frontier: the finger quantities two-way from then on; 12-07). best_progress.CRITIC_COLUMNS. The
    ledger's settled buffer (reading it initializes nothing). The actor does not read it."""

    COLUMNS = BEST_PROGRESS_COLUMNS
    feature_dim = len(COLUMNS)

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._ledger = best_progress_of(env)

    def __call__(self, env):
        return self._ledger.critic


# The critic's ladder columns (PLAN_D 2.10; plan C's seven replaced): h / K, the deepest row d the latest interval met /
# K, its count c_d / 12 (on the lift rows the current lift row's cumulative count: the row t below, the user 12-11),
# and B3's stage progress (2a03b80b core/mdp/observations.stage_progress_from_error) toward the
# target row t = min(d + 1, K) - the palm position and rotation, then the pad gate and the pad way / angle progress (zero
# where t has no pad gate: B3's course_hand_progress gate semantics; the palm columns likewise where t has no palm gate,
# layout T's phase-A rows), the effective depth D*'s progress toward t's D* limit (zero where t judges no D*: ladder B;
# layout T, the user 11-30: ladder A's rows through the same target-row progress), the reachability closeness 1 / (1 + D*
# / 5 cm) of the effective reference depth (the depth rows' and the switch's quantity; the user 11-30;
# the live D from 11-30, the seated D_s from 11-27, the live D until then) and the object's clearance min(gap, 2 cm) / 2
# cm (the user 11-27: the table phase's guidance freezes above 1 cm; the lift context's object_off_table column is the
# force contact), then h_max / K, the highest row the episode reached (the user 11-28), the switch flag (h at or beyond the switch: ladder B; the user 11-30 wants it explicit) and the object's
# support at the latest boundary (ladder.LadderState.step_supported: layout T's arm keeps the support rule).
LADDER_CONTEXT_COLUMNS = ("confirmed_fraction", "deepest_met_fraction", "deepest_count_progress",
                          "palm_position_progress", "palm_rotation_progress", "pad_gate", "pad_way_progress",
                          "pad_angle_progress", "depth_progress", "reference_reach", "object_clearance",
                          "highest_row_fraction", "switched", "object_supported")


def ladder_context_columns(layout) -> tuple[str, ...]:
    """The ladder context's column names (the same for both layouts; ``layout`` kept for the contract's call)."""
    del layout
    return LADDER_CONTEXT_COLUMNS


class LadderContext(ManagerTermBase):
    """The critic's view of the ladder (ladder.py; raw, outside the running normalizer; PLAN_D 2.10): h / K, d / K,
    c_d / 12 (ladder.LadderState.d / c_d: the deepest hold row above h whose interval qualified at the latest boundary
    and its count where it counts - the parallel segments' progress, decision 9; on the lift rows, d = h at the final
    hold or above, the count of the current lift row t = d + 1 - its cumulative count, lift_context's - over t's hold,
    the user 12-11), and the target row t = min(d + 1, K)'s
    stage progress p = encode(1 + (tol_t - e) / width_t) (B3's stage_progress_from_error) of the palm position (the
    configured palm metric's error), the palm rotation, the worst pad way and the worst pad angle against the row's
    limits (the row table's numbers; row 0's are the s = 0 point 0.20 m / pi) at the row's widths
    (ladder.LadderTable.progress_width: the previous row's limit minus this row's; row 0 the s = 0 to band 1 step; arm
    A's 8.1 band 8's width; the rows after the final hold width 0, the column 1 - B3's zero-width branch); the pad
    columns carry t's pad gate and read 0 where it is off, the palm columns where t has no palm gate (layout T's ladder-A
    rows); then the effective depth D*'s progress against t's D* limit and width (ladder.LadderTable.depth_width; 0 where
    t judges no D*); a column whose error is not finite reads 0. Last the reachability closeness 1 / (1 + D* / l) of the
    effective reference depth (reach_closeness; 0 for a non-finite D*) and the object's clearance min(gap, 2 cm) / 2 cm
    (clearance_column; the latest tick's, a start's at its pose), the highest row reached h_max / K
    (ladder.LadderState.h_max), the switch flag (h at or beyond the switch row: ladder B), last the
    object's support at the latest boundary (ladder.LadderState.step_supported). c_d counts in units of its row's hold
    (every row's 0.2 s; until 11-30 8.1's 1 s: REACH_HOLD_MULTIPLE holds).
    The counts of the rows h + 1 .. d - 1 are not shown (the user's decision; PLAN_D 2.10's residual). The errors are
    the target metrics' cache, refreshed by the policy group's goal error earlier in the same observation pass. The
    actor does not read it."""

    COLUMNS = LADDER_CONTEXT_COLUMNS
    feature_dim = len(LADDER_CONTEXT_COLUMNS)

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env):
        from manipulation.tasks.functional_grasping.core.mdp.observations import stage_progress_from_error

        tracker = self._tracker
        tracker.sync_latest()
        ladder, table = tracker.ladder, tracker._ladder_table
        K = ladder.K
        # The target row t's progress limits, pad gate and widths (ladder.progress_tables).
        t = (ladder.d + 1).clamp_max(K)
        r = t - 1
        dtype = tracker.target_position_error_m.dtype
        limits = table.progress_limits[r].to(dtype)
        widths = table.progress_width[r].to(dtype)

        def progress(error, column):
            return stage_progress_from_error(error, limits[:, column], widths[:, column])

        def finite(value, ok):
            return torch.where(ok & torch.isfinite(value), value, torch.zeros_like(value))

        position, rotation = tracker.target_position_error_m, tracker.target_rotation_error_rad
        way, angle = tracker.target_node_way_max_m, tracker.target_node_angle_max_rad
        depth = tracker.target_effective_depth_m
        # c_d's row: d's, on the lift rows the current lift row t (ladder.advance_reference).
        counted = torch.where(ladder.d >= table.lift_row - 1, t, ladder.d.clamp_min(1))
        hold = ladder.hold_steps * table.hold_multiple[counted - 1]
        gate = table.progress_pad_gate[r]
        palm = table.palm_gate[r]
        depth_gate = table.depth_gate[r]
        depth_progress = stage_progress_from_error(depth, table.depth_m[r].to(dtype), table.depth_width[r].to(dtype))
        return torch.stack((
            ladder.h.to(dtype) / K, ladder.d.to(dtype) / K, ladder.c_d.to(dtype) / hold.to(dtype),
            finite(progress(position, 0), palm & torch.isfinite(position)),
            finite(progress(rotation, 1), palm & torch.isfinite(rotation)), gate.to(dtype),
            finite(progress(way, 2), gate & torch.isfinite(way)),
            finite(progress(angle, 3), gate & torch.isfinite(angle)),
            finite(depth_progress, depth_gate & torch.isfinite(depth)),
            reach_closeness(depth).to(dtype),
            clearance_column(tracker.object_clearance_m).to(dtype), ladder.h_max.to(dtype) / K,
            (ladder.h >= table.reach_row).to(dtype), ladder.step_supported.to(dtype)), -1).to(torch.float32)


FALL_CLAWBACK_CONTEXT_KEY = "fall_clawback_context"
# The claw-back balance's unit (arm B, the user 11-30; Codex, logs/analysis/fall_clawback_20261130): S / 100.
FALL_CLAWBACK_BALANCE_SCALE = 100.0


class FallClawbackContext(ManagerTermBase):
    """The critic's view of the claw-back (rewards.FallClawback, arm B): one raw column, the signed balance S / 100 of
    the reward the episode earned since its start or restore (a failure ending takes back max(S, 0)); 0 in the arms
    without the claw-back. Signed: two states at -12 and 0 owe different amounts after the same +7.5 (Codex). A
    post-LSTM bypass group (runner_cfg: the value head reads it directly, the burn-in never replays a donor's balance).
    The actor does not read it."""

    COLUMNS = ("fall_clawback_balance",)
    feature_dim = 1

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env):
        return (self._tracker.fall_clawback_balance / FALL_CLAWBACK_BALANCE_SCALE).unsqueeze(-1)


class ContactMemoryContext(ManagerTermBase):
    """The critic's view of the contact memory (contact_memory.py): current physical S2, qualified, the S2 run's share
    of the hold and the gap's share of the grace. The actor does not read it."""

    COLUMNS = CRITIC_COLUMNS
    feature_dim = len(CRITIC_COLUMNS)

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env):
        tracker = self._tracker
        tracker.sync_latest()
        return tracker.contact_memory.observation(tracker.current_possession)


LIFT_COMMAND_KEY = "lift_command"
LIFT_CONTEXT_KEY = "lift_context"


class LiftCommand(ManagerTermBase):
    """The actor's lift input (lift.py), one column: the object's remaining height to the target T over the full rise,
    (T - z_obj) / LIFT_FULL_RISE_M (30 cm) clamped to [-1, 2] (lift.remaining_height_column).

    T is the episode's robot base height + the drawn H ~ U(LIFT_TARGET_HEIGHT_RANGE_M), fixed from the start (the user
    11-30: "用基座高度这样相对固定"; user 11-20: "比如要抬起5cm，这个5肯定从一开始输入吧，不可能中途切换的啊"; until 11-30 the start
    height + dH until C, then z_obj(C) + dH). ``measured``: z_obj the object height the actor observes (the
    estimator's pose,
    core/sensing/sensor_model.py object_pose_w(measured): its sensing error enters only this subtraction); else the
    simulated height (task_state.lift_object_height_m; the critic's true copy lift_command_true), the one the rules
    judge. Until 11-28 the object's target height above the robot base over 1 m, re-anchored once after C on the actor's
    own noisy height (its error at C locked into the command); until 11-26 H_abs of link8, z_ee and the clipped
    remaining rise.

    The column passes the model's running normalizer (runner_cfg.normalized_columns): raw it is uncentred, and the
    optimizer trained such a column's weights as copies of the bias (the earlier H_abs column: cos 0.93 / 0.96 with the
    bias drift)."""

    COLUMNS = ("object_remaining_height_over_full",)
    feature_dim = 1
    # The column the measured copy changes: the remaining height from the actor's measured object height.
    MEASURED_COLUMNS = [[0, 1]]

    def __init__(self, cfg, env):
        from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model

        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        self._sensors = get_sensor_model(env)
        self._kernel = None

    def __call__(self, env, measured: bool = True):
        tracker = self._tracker
        target = tracker.lift.height_target
        # The estimator's reading of this observation (computed once per recorded tick, as the policy group reads it;
        # no extra launch), or the simulated height.
        height = self._sensors.object_pose_w(True)[:, 2] if measured else tracker.lift_object_height_m
        if target.is_cuda:
            # One launch (lift_kernel.LiftCommandKernel); the same float32 operations as torch_columns().
            if self._kernel is None:
                from .lift_kernel import LiftCommandKernel

                self._kernel = LiftCommandKernel(target.device, target.shape[0])
            return self._kernel(target, height)
        return self.torch_columns(target, height)

    @staticmethod
    def torch_columns(target: torch.Tensor, object_height: torch.Tensor) -> torch.Tensor:
        """The column in torch (off CUDA; the kernel's reference): ``target`` T and ``object_height`` the object's
        height the copy reads, (N,) world z [m]."""
        return remaining_height_column(target, object_height)[:, None]


class LiftContext(ManagerTermBase):
    """The critic's view of the lift (lift.py, CRITIC_COLUMNS): the episode's rise dH over the full rise, the object's
    remaining height to T over the full rise (at its simulated height, task_state.lift_object_height_m), the carried
    weight share, object off the table, the current lift row's cumulative count over its 12 intervals - an ordinary
    lift row's and row 12's in their own columns (ladder.LadderState.lift_count; the rows pay on them, the user 12-11) -,
    the object's slip in the palm frame since the lift started (task_state.lift_slip_m), the return / drop charge's
    LIFTED latch (12-07). The actor does not read it. Until 12-02 also C and P's window, removed with them; until 12-11
    the consecutive window runs, the put-back's run and (that day only) the object centre's drift over the hold
    radius."""

    COLUMNS = LIFT_CRITIC_COLUMNS
    feature_dim = len(LIFT_CRITIC_COLUMNS)

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env):
        tracker = self._tracker
        tracker.sync_latest()
        return tracker.lift.observation(tracker.lift_object_height_m, tracker.lift_slip_m(), tracker.ladder.lift_count())


@configclass
class LiftCommandCfg(ObsGroup):
    command = ObsTerm(func=LiftCommand)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class LiftContextCfg(ObsGroup):
    context = ObsTerm(func=LiftContext)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ContactStageContextCfg(ObsGroup):
    context = ObsTerm(func=ContactStageContext)
    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class BestProgressGapCfg(ObsGroup):
    gap = ObsTerm(func=BestProgressGap)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class LadderContextCfg(ObsGroup):
    context = ObsTerm(func=LadderContext)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ContactMemoryContextCfg(ObsGroup):
    context = ObsTerm(func=ContactMemoryContext)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class FallClawbackContextCfg(ObsGroup):
    context = ObsTerm(func=FallClawbackContext)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ArmPolicyObservationCfg(ObsGroup):
    """The FR3-mounted hand's policy group: its state block (arm proprioception, the object in the palm and in the FR3
    base frame), then the shared tail (goal error, target condition, magnitudes). The delivered object pose's age and
    the reference progress are not actor inputs (the user 12-08); the critic reads the age in ``sensor_context`` and the
    progress in ``goal_progress``."""

    proprioception = ObsTerm(func=ArmProprioceptionObservation)
    object_pose_in_palm = ObsTerm(func=ObjectPoseInPalmObservation)
    object_pose_in_base = ObsTerm(func=ObjectPoseInBaseObservation)
    goal_error = ObsTerm(func=GoalErrorObservation)
    target_condition = ObsTerm(func=TargetConditionObservation)
    goal_error_magnitude = ObsTerm(func=GoalErrorMagnitudeObservation,
                                   params={"pos_reference_scale_m": GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M})

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class GoalProgressCfg(ObsGroup):
    """The critic's reference progress of the simulated state (ReferenceProgressObservation)."""

    progress = ObsTerm(func=ReferenceProgressObservation, params={"measured": False})

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class AdjustOnTableObservationsCfg:
    """AdjustOnTable's actor reads the policy group (and the feed-forward command); its critic also the ladder's band, the
    final-band progress, the contact and lift state and the context (remaining time, hand/table and hand/object
    forces)."""

    policy: ArmPolicyObservationCfg = ArmPolicyObservationCfg()
    # The critic's reference progress (simulated state; not an actor input since 12-08).
    goal_progress: GoalProgressCfg = GoalProgressCfg()
    feedforward_command: FeedforwardCommandObservationCfg = (
        FeedforwardCommandObservationCfg()
    )
    grasp_critic_context: AdjustOnTableCriticContextObservationCfg = (
        AdjustOnTableCriticContextObservationCfg()
    )

    contact_stage_context: ContactStageContextCfg = ContactStageContextCfg()
    # The ladder's active band (critic only, raw).
    ladder_context: LadderContextCfg = LadderContextCfg()
    contact_memory_context: ContactMemoryContextCfg = ContactMemoryContextCfg()
    # Arm B's claw-back balance (critic only, raw, post-LSTM; 0 in the other arms).
    fall_clawback_context: FallClawbackContextCfg = FallClawbackContextCfg()
    # The best-so-far ledger's per-quantity regress behind the best (critic only, raw; best_progress.py).
    best_progress_gap: BestProgressGapCfg = BestProgressGapCfg()
    # The Contact critic's progress against the final band (palm and worst finger node), every episode.
    final_band_pose_progress: FinalBandPoseProgressCfg = FinalBandPoseProgressCfg()
    final_band_hand_progress: FinalBandNodeProgressCfg = FinalBandNodeProgressCfg()
    # The lift (lift.py): the actor's lift command (the remaining height to T) and the critic's context.
    lift_command: LiftCommandCfg = LiftCommandCfg()
    lift_context: LiftContextCfg = LiftContextCfg()
    # The objects' geometry (2026-11-18, in place of the trainable PointNet++): the frozen object shape (actor and
    # critic) and the actor's per-step hand-object token snapshot (read by its attention readout).
    object_shape: ObjectShapeObservationCfg = ObjectShapeObservationCfg()
    hand_object_geometry: HandObjectGeometryObservationCfg = HandObjectGeometryObservationCfg()
    # The critic's copy of the measured hand joint angles the geometry's forward kinematics reads, unclamped.
    hand_joint_reading: HandJointReadingObservationCfg = HandJointReadingObservationCfg()
    # D2 (core/mdp/split_observations.py): the split head's real-readable state and its teacher's simulated label.
    hand_split: HandSplitObservationCfg = HandSplitObservationCfg()
    split_teacher: SplitTeacherObservationCfg = SplitTeacherObservationCfg()
    # The PPO bounds loss's stored command-chain state (core/mdp/command_chain_observations.py; never a model input).
    command_chain: CommandChainObservationCfg = CommandChainObservationCfg()
    policy_block: PolicyBlockObservationCfg = PolicyBlockObservationCfg()
    # The critic's simulated-state copies of the actor's measured groups, the episode's sensing draws and the
    # environment's randomized physics (core/sensing/sensor_model.py, core/scene/physics_context.py).
    policy_true: ArmPolicyObservationCfg = ArmPolicyObservationCfg()
    lift_command_true: LiftCommandCfg = LiftCommandCfg()
    sensor_context: SensorContextObservationCfg = SensorContextObservationCfg()
    physics_context: PhysicsContextCfg = PhysicsContextCfg()
    # The critic's hand-object token snapshot of the simulated state (core/mdp/hand_object_geometry.py), read by the
    # critic's own attention readout.
    hand_object_geometry_true: HandObjectGeometryObservationCfg = HandObjectGeometryObservationCfg()

    def __post_init__(self) -> None:
        self.policy_true = true_policy_group(self.policy)
        self.lift_command_true = true_policy_group(self.lift_command)
        self.hand_object_geometry_true = true_policy_group(self.hand_object_geometry)
