"""Grasp policy progress and privileged critic observations."""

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
from manipulation.tasks.functional_grasping.core.mdp.object_shape import ObjectShapeObservationCfg
from manipulation.tasks.functional_grasping.core.mdp.observations import true_policy_group
from manipulation.tasks.functional_grasping.core.scene.physics_context import PHYSICS_CONTEXT_DIM, PhysicsContextCfg
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import (
    SENSOR_CONTEXT_DIM,
    SensorContextObservationCfg,
)
from manipulation.tasks.functional_grasping.core.mdp.observations import (
    GOAL_PROGRESS_DIM,
    GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M,
    POLICY_OBSERVATION_DIM,
    GoalErrorMagnitudeObservation,
    PolicyObservationCfg,
    FeedforwardCommandObservationCfg,
    encode_stage_progress,
    stage_progress_from_error,
    hand_stage_progress_from_error,
)
from manipulation.tasks.functional_grasping.core.mdp.final_band_progress import (
    POSE_PROGRESS_DIM,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)
from .course.tolerances import hand_course_band_width

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

COURSE_POSE_PROGRESS_KEY = "course_pose_progress"


COURSE_HAND_PROGRESS_DIM = 3


COURSE_HAND_PROGRESS_KEY = "course_hand_progress"


GRASP_CRITIC_CONTEXT_DIM = 3


GRASP_CRITIC_CONTEXT_KEY = "grasp_critic_context"


GRASP_CRITIC_OBSERVATION_DIM = (
    POLICY_OBSERVATION_DIM
    + GOAL_PROGRESS_DIM
    + POSE_PROGRESS_DIM
    + COURSE_HAND_PROGRESS_DIM
    + GRASP_CRITIC_CONTEXT_DIM
    + SENSOR_CONTEXT_DIM
    + PHYSICS_CONTEXT_DIM
)


def reference_progress_from_error(
    error: torch.Tensor,
    reference_error: torch.Tensor,
    final_tolerance: float,
    minimum_span: float,
    latched: torch.Tensor,
) -> torch.Tensor:
    """Encode progress from a supplied reference error to the final tolerance."""
    span = torch.clamp_min(reference_error - final_tolerance, minimum_span)
    raw = (reference_error - error) / span
    return torch.where(latched, encode_stage_progress(raw), torch.zeros_like(raw))


class ReferenceProgressObservation(GoalErrorMagnitudeObservation):
    """Fixed 0.2 m / pi progress channels, enabled after prelift: the critic's goal progress (the goal_progress group),
    not an actor input since 12-08 (a fixed rescale of the goal error magnitude's distance and angle)."""

    feature_dim = GOAL_PROGRESS_DIM
    COLUMNS = ("reference_position_progress", "reference_rotation_progress")
    REFERENCE_POSITION_M = 0.2
    REFERENCE_ROTATION_RAD = math.pi
    MINIMUM_POSITION_SPAN_M = 1.0e-3
    MINIMUM_ROTATION_SPAN_RAD = math.radians(1.0)

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        """``measured``: from the estimator's object pose and the delayed palm (core/sensing/sensor_model.py); the
        episode's reference errors and the prelift latch are the task state's."""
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
                    torch.full_like(distance, self.REFERENCE_POSITION_M),
                    bounds.final_position_m,
                    self.MINIMUM_POSITION_SPAN_M,
                    latched,
                ),
                reference_progress_from_error(
                    theta,
                    torch.full_like(theta, self.REFERENCE_ROTATION_RAD),
                    bounds.final_rotation_rad,
                    self.MINIMUM_ROTATION_SPAN_RAD,
                    latched,
                ),
            ),
            dim=-1,
        )


class CoursePoseProgress(GoalErrorMagnitudeObservation):
    COLUMNS = ("position", "rotation")
    """Grasp critic's local progress, using each episode's frozen actual interval."""

    feature_dim = POSE_PROGRESS_DIM

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        del env
        tracker = self._tracker
        palm_pose = self._robot.data.body_link_pose_w.torch[:, self._palm_body_id]
        object_pose = self._object.data.root_link_pose_w.torch
        palm_position, palm_quaternion = subtract_frame_transforms(
            object_pose[:, :3], object_pose[:, 3:7], palm_pose[:, :3], palm_pose[:, 3:7]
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
        fraction_width = tracker.episode_course_level_fraction_width.unsqueeze(-1)
        # Reuse the exact reference excess used by the success tolerance math.
        pos_width = fraction_width * (
            tracker.episode_reference_position_error_m.unsqueeze(-1)
            - bounds.final_position_m
        ).clamp_min(0.0)
        rot_width = fraction_width * (
            tracker.episode_reference_rotation_error_rad.unsqueeze(-1)
            - bounds.final_rotation_rad
        ).clamp_min(0.0)
        return torch.cat(
            (
                stage_progress_from_error(
                    distance,
                    tracker.episode_position_tolerance_m.unsqueeze(-1),
                    pos_width,
                ),
                stage_progress_from_error(
                    theta,
                    tracker.episode_rotation_tolerance_rad.unsqueeze(-1),
                    rot_width,
                ),
            ),
            dim=-1,
        )


class CourseHandProgress(ManagerTermBase):
    COLUMNS = ("gate", "hand_rms", "hand_worst_joint")
    """Critic-only hand gate, RMS progress, and worst joint-band progress.

    All curriculum inputs belong to the episode, including the actual interval
    start. The first hand interval begins at the fitted stage-8 baseline. The
    worst joint channel equals max-error progress for today's shared joint cap,
    and also respects historical nonuniform joint bands.
    """

    feature_dim = COURSE_HAND_PROGRESS_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        tracker = self._tracker
        tracker.sync_latest()
        tracker.refresh_target_cache()
        level = tracker.episode_course_lambda
        entry = 8
        enabled = level > (entry - 1) / 9.0
        end = ((9.0 * level - (entry - 1)) / (10 - entry)).clamp(0.0, 1.0)
        start = (
            (10.0 * tracker.episode_course_level_start_fraction - entry) / (10 - entry)
        ).clamp(0.0, 1.0)
        bounds = tracker._course_tolerance_bounds
        # How much the interval shrinks each band on the run's hand curve (the success bands' own math).
        rms_width = hand_course_band_width(
            bounds.final_hand_rms_rad,
            tracker.episode_hand_reference_rms_rad,
            start,
            end,
            bounds.hand_curve,
        )
        joint_width = hand_course_band_width(
            tracker._final_hand_joint_tolerance_rad,
            tracker.episode_hand_reference_joint_rad,
            start.unsqueeze(-1),
            end.unsqueeze(-1),
            bounds.hand_curve,
        )
        rms_progress = hand_stage_progress_from_error(
            tracker.target_hand_rms_error_rad,
            tracker.episode_hand_rms_tolerance_rad,
            rms_width,
        )
        joint_progress = hand_stage_progress_from_error(
            tracker.target_hand_abs_error_rad,
            tracker.episode_hand_joint_tolerance_rad,
            joint_width,
        ).amin(dim=-1)
        zero = torch.zeros_like(level)
        return torch.stack(
            (
                enabled.to(level.dtype),
                torch.where(enabled, rms_progress, zero),
                torch.where(enabled, joint_progress, zero),
            ),
            dim=-1,
        )


def contact_force_encoding(force_n: torch.Tensor, scale_n: float) -> torch.Tensor:
    """F / (F + F_s) in [0, 1): 0 without contact, 1/2 at the scale force, towards 1 for larger forces."""
    if not scale_n > 0.0:
        raise ValueError("The contact force encoding needs a positive scale force.")
    force_n = force_n.clamp_min(0.0)
    return force_n / (force_n + scale_n)


class GraspCriticContextObservation(ManagerTermBase):
    COLUMNS = (
        "remaining_time_fraction",
        "hand_table_body_max_force_over_allowance",
        "hand_object_force_over_sustained_limit",
    )
    """Grasp critic's context (user 10-13), what its rewards and endings depend on beyond the progress columns: the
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
                "The Grasp critic context scales the hand/object force by hand_object_sustained_limit_n."
            )

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        tracker = self._tracker
        tracker.sync_latest()
        safety, cfg = tracker.safety, tracker.cfg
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
class CoursePoseProgressCfg(ObsGroup):
    progress = ObsTerm(func=CoursePoseProgress)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class CourseHandProgressCfg(ObsGroup):
    progress = ObsTerm(func=CourseHandProgress)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class GraspCriticContextObservationCfg(ObsGroup):
    context = ObsTerm(func=GraspCriticContextObservation)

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
class GraspObservationsCfg:
    """Grasp's actor reads the policy group (and the feed-forward command); its critic also the reference, pose and
    hand progress and the context (remaining time, hand/table and hand/object forces)."""

    policy: PolicyObservationCfg = PolicyObservationCfg(
        goal_error_magnitude=ObsTerm(
            func=GoalErrorMagnitudeObservation,
            params={"pos_reference_scale_m": GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M},
        ),
    )
    # The critic's reference progress of the simulated state (not an actor input since 12-08).
    goal_progress: GoalProgressCfg = GoalProgressCfg()
    feedforward_command: FeedforwardCommandObservationCfg = (
        FeedforwardCommandObservationCfg()
    )
    course_pose_progress: CoursePoseProgressCfg = CoursePoseProgressCfg()
    course_hand_progress: CourseHandProgressCfg = CourseHandProgressCfg()
    grasp_critic_context: GraspCriticContextObservationCfg = (
        GraspCriticContextObservationCfg()
    )
    # The frozen object shape (core/mdp/object_shape.py), actor and critic.
    object_shape: ObjectShapeObservationCfg = ObjectShapeObservationCfg()
    # The critic's simulated-state copy of the policy group, the episode's sensing draws and the environment's
    # randomized physics (core/sensing/sensor_model.py, core/scene/physics_context.py).
    policy_true: PolicyObservationCfg = PolicyObservationCfg()
    sensor_context: SensorContextObservationCfg = SensorContextObservationCfg()
    physics_context: PhysicsContextCfg = PhysicsContextCfg()

    def __post_init__(self) -> None:
        self.policy_true = true_policy_group(self.policy)
