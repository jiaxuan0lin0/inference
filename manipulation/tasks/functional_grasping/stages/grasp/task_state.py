from __future__ import annotations
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    TaskStateTracker,
    TaskStateCfg,
)
from manipulation.tasks.functional_grasping.stages.grasp.lifecycle import GraspLifecycle
import math
from collections.abc import Sequence
import torch
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import axis_angle_from_quat
from isaaclab.utils.math import subtract_frame_transforms
from manipulation.robots import SHARPA_JOINT_NAMES
from manipulation.robots import SHARPA_PALM_BODY_NAME
from manipulation.tasks.functional_grasping.core.constants import POST_LIFT_CLEARANCE_M
from manipulation.tasks.functional_grasping.core.sensing.object_clearance import (
    object_table_recovery_costs,
)
from manipulation.tasks.functional_grasping.core.control.joint_index import (
    select_joints,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    normalized_target_pose_cost_components,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    quaternion_geodesic_error_rad,
)
from manipulation.tasks.functional_grasping.stages.grasp.course.tolerances import (
    CourseToleranceBounds,
)
from manipulation.tasks.functional_grasping.stages.grasp.course.tolerances import (
    curriculum_stage_from_level,
)
from manipulation.tasks.functional_grasping.stages.grasp.course.tolerances import (
    interpolate_course_tolerances,
)
from manipulation.tasks.functional_grasping.stages.grasp.potential import (
    endpoint_margin,
)
from manipulation.tasks.functional_grasping.stages.grasp.potential import (
    postlift_potential_components,
)
from manipulation.tasks.functional_grasping.stages.grasp.potential import (
    validated_endpoint_margin_rate,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    duration_to_physics_steps,
)

DROP_GRACE_TIME_S = 0.15
LIFT_BLEND_START_HEIGHT_M = 0.01
LIFT_BLEND_FULL_HEIGHT_M = 0.1
PRELIFT_HEIGHT_M = LIFT_BLEND_START_HEIGHT_M
PRELIFT_HOLD_S = 0.05
POST_LIFT_OBJECT_TABLE_CONTACT_COST_RATE = 1.0
HAND_REWARD_SCALE_RAD: tuple[float, ...] = (0.2,) * 22
HAND_BAND_MAX_WEIGHT = 0.25
TARGET_CONTACT_COST_RATE = 0.0
TARGET_POSE_COST_RATE = 0.1
HAND_BAND_COST_RATE = 0.05
POST_LIFT_CLEARANCE_COST_RATE = 1.0
SUCCESS_HOLD_S = 0.2
FINAL_CERTIFICATE_HOLD_S = 0.2
INITIAL_POSITION_TOLERANCE_M = 0.08
INITIAL_ROTATION_TOLERANCE_RAD = math.radians(70.0)
INITIAL_HAND_RMS_TOLERANCE_RAD = 0.25
INITIAL_HAND_JOINT_TOLERANCE_RAD: tuple[float, ...] = (0.5,) * 22


def course_tolerance_bounds(cfg) -> CourseToleranceBounds:
    return CourseToleranceBounds(
        loose_position_m=cfg.initial_position_tolerance_m,
        final_position_m=cfg.final_position_tolerance_m,
        loose_rotation_rad=cfg.initial_rotation_tolerance_rad,
        final_rotation_rad=cfg.final_rotation_tolerance_rad,
        loose_hand_rms_rad=cfg.initial_hand_rms_tolerance_rad,
        final_hand_rms_rad=cfg.final_hand_rms_tolerance_rad,
        loose_hand_joint_rad=cfg.initial_hand_joint_tolerance_rad,
        final_hand_joint_rad=cfg.final_hand_joint_tolerance_rad,
        hand_curve="linear",
    )


def minimum_lift_height_reached(
    relative_object_height: torch.Tensor, minimum_height_m: float
) -> torch.Tensor:
    if minimum_height_m <= 0.0:
        raise ValueError("minimum_height_m must be positive.")
    return relative_object_height >= minimum_height_m


def saturating_lift_height_quality(
    relative_object_height: torch.Tensor, full_quality_height_m: float
) -> torch.Tensor:
    if full_quality_height_m <= 0.0:
        raise ValueError("full_quality_height_m must be positive.")
    return torch.clamp(relative_object_height / full_quality_height_m, min=0.0, max=1.0)


def validate_grasp_task_state_cfg(cfg: GraspTaskStateCfg):
    validated_endpoint_margin_rate(cfg.promotion_margin_rate)
    if (
        not math.isfinite(cfg.target_contact_cost_rate)
        or cfg.target_contact_cost_rate < 0.0
    ):
        raise ValueError("target_contact_cost_rate must be finite and non-negative.")
    if not math.isfinite(cfg.target_pose_cost_rate) or cfg.target_pose_cost_rate < 0.0:
        raise ValueError("target_pose_cost_rate must be finite and non-negative.")
    if (
        not math.isfinite(cfg.post_lift_clearance_cost_rate)
        or cfg.post_lift_clearance_cost_rate < 0.0
    ):
        raise ValueError(
            "post_lift_clearance_cost_rate must be finite and non-negative."
        )
    for name in ("hand_band_cost_rate", "hand_band_max_weight"):
        value = getattr(cfg, name)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative.")
    for name in ("post_lift_clearance_m",):
        if not math.isfinite(getattr(cfg, name)) or getattr(cfg, name) <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if cfg.post_lift_clearance_m > cfg.prelift_clearance_m:
        raise ValueError("post_lift_clearance_m cannot exceed prelift_clearance_m.")
    if (
        not math.isfinite(cfg.post_lift_object_table_contact_cost_rate)
        or cfg.post_lift_object_table_contact_cost_rate < 0.0
    ):
        raise ValueError(
            "post_lift_object_table_contact_cost_rate must be finite and non-negative."
        )
    positive_scalars = {
        "initial_position_tolerance_m": cfg.initial_position_tolerance_m,
        "initial_rotation_tolerance_rad": cfg.initial_rotation_tolerance_rad,
        "initial_hand_rms_tolerance_rad": cfg.initial_hand_rms_tolerance_rad,
        "success_hold_s": cfg.success_hold_s,
        "lift_blend_full_height_m": cfg.lift_blend_full_height_m,
        "prelift_height_m": cfg.prelift_height_m,
        "prelift_hold_s": cfg.prelift_hold_s,
    }
    for name, value in positive_scalars.items():
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if (
        not cfg.prelift_height_m
        <= LIFT_BLEND_START_HEIGHT_M
        < cfg.lift_blend_full_height_m
    ):
        raise ValueError(
            f"Strict target height thresholds must satisfy prelift <= {LIFT_BLEND_START_HEIGHT_M} m < blend_full."
        )
    if (
        cfg.initial_position_tolerance_m < cfg.final_position_tolerance_m
        or cfg.initial_rotation_tolerance_rad < cfg.final_rotation_tolerance_rad
        or cfg.initial_hand_rms_tolerance_rad < cfg.final_hand_rms_tolerance_rad
    ):
        raise ValueError(
            "Loose strict-target success tolerances must not be tighter than their final tolerances."
        )
    for name, values in (
        ("hand_reward_scale_rad", cfg.hand_reward_scale_rad),
        ("final_hand_joint_tolerance_rad", cfg.final_hand_joint_tolerance_rad),
        ("initial_hand_joint_tolerance_rad", cfg.initial_hand_joint_tolerance_rad),
    ):
        if len(values) != len(SHARPA_JOINT_NAMES):
            raise ValueError(
                f"{name} must contain one value per Sharpa joint ({len(SHARPA_JOINT_NAMES)} total)."
            )
        if any(
            (not math.isfinite(float(value)) or float(value) <= 0.0 for value in values)
        ):
            raise ValueError(f"{name} values must be finite and positive.")
    if any(
        (
            loose < final
            for loose, final in zip(
                cfg.initial_hand_joint_tolerance_rad,
                cfg.final_hand_joint_tolerance_rad,
                strict=True,
            )
        )
    ):
        raise ValueError(
            "Loose per-joint strict-target tolerances must not be tighter than final per-joint tolerances."
        )


class GraspTaskState(TaskStateTracker):
    def _init_final_targets(self, env, dtype):
        cfg = self.cfg
        self._grasp_palm_body_id = -1
        self._target_object_indices = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        self._final_target_palm_position_object = torch.empty(
            env.num_envs, 3, dtype=dtype, device=env.device
        )
        self._final_target_palm_quaternion_object = torch.empty(
            env.num_envs, 4, dtype=dtype, device=env.device
        )
        self._final_target_hand_q = torch.empty(
            env.num_envs, len(SHARPA_JOINT_NAMES), dtype=dtype, device=env.device
        )
        self._hand_reward_scale = torch.tensor(
            cfg.hand_reward_scale_rad, dtype=dtype, device=env.device
        )
        self._hand_joint_tolerance = torch.tensor(
            cfg.final_hand_joint_tolerance_rad, dtype=dtype, device=env.device
        )
        self._initial_hand_joint_tolerance = torch.tensor(
            cfg.initial_hand_joint_tolerance_rad, dtype=dtype, device=env.device
        )
        self._course_tolerance_bounds = course_tolerance_bounds(cfg)
        palm_body_ids, palm_body_names = self._robot.find_bodies(
            SHARPA_PALM_BODY_NAME, preserve_order=True
        )
        if len(palm_body_ids) != 1:
            raise RuntimeError(
                f"Expected one palm named {SHARPA_PALM_BODY_NAME!r}; found {palm_body_names}."
            )
        self._grasp_palm_body_id = palm_body_ids[0]
        self._target_object_indices.zero_()
        palm_position_catalog = torch.tensor(
            [target.palm_position_object_m for target in cfg.grasp_targets],
            dtype=dtype,
            device=env.device,
        )
        palm_quaternion_catalog = torch.tensor(
            [target.palm_quaternion_object_xyzw for target in cfg.grasp_targets],
            dtype=dtype,
            device=env.device,
        )
        palm_quaternion_catalog = palm_quaternion_catalog / torch.linalg.vector_norm(
            palm_quaternion_catalog, dim=-1, keepdim=True
        )
        hand_q_catalog = torch.tensor(
            [target.hand_q_rad for target in cfg.grasp_targets],
            dtype=dtype,
            device=env.device,
        )
        hard_hand_limits = self._robot.data.joint_pos_limits.torch[
            :, self._hand_joint_ids
        ]
        catalog_outside_hard_limits = (
            hand_q_catalog.unsqueeze(1) < hard_hand_limits[..., 0].unsqueeze(0)
        ) | (hand_q_catalog.unsqueeze(1) > hard_hand_limits[..., 1].unsqueeze(0))
        if torch.any(catalog_outside_hard_limits).item():
            raise ValueError(
                "A strict target catalog hand pose lies outside the robot's hard joint-position limits."
            )
        self._final_target_palm_position_object.copy_(
            palm_position_catalog.index_select(0, self._target_object_indices)
        )
        self._final_target_palm_quaternion_object.copy_(
            palm_quaternion_catalog.index_select(0, self._target_object_indices)
        )
        self._final_target_hand_q.copy_(
            hand_q_catalog.index_select(0, self._target_object_indices)
        )
        default_final_target = cfg.grasp_targets[0]
        default_final_position = torch.tensor(
            default_final_target.palm_position_object_m, dtype=dtype, device=env.device
        )
        default_final_quaternion = torch.tensor(
            default_final_target.palm_quaternion_object_xyzw,
            dtype=dtype,
            device=env.device,
        )
        default_final_quaternion /= torch.linalg.vector_norm(default_final_quaternion)
        default_final_hand_q = torch.tensor(
            default_final_target.hand_q_rad, dtype=dtype, device=env.device
        )
        self._fixed_final_target_palm_position_object = (
            default_final_position.unsqueeze(0).repeat(env.num_envs, 1)
        )
        self._fixed_final_target_palm_quaternion_object = (
            default_final_quaternion.unsqueeze(0).repeat(env.num_envs, 1)
        )
        self._fixed_final_target_hand_q = default_final_hand_q.unsqueeze(0).repeat(
            env.num_envs, 1
        )
        self._fixed_final_target_palm_position_object.copy_(
            self._final_target_palm_position_object
        )
        self._fixed_final_target_palm_quaternion_object.copy_(
            self._final_target_palm_quaternion_object
        )
        self._fixed_final_target_hand_q.copy_(self._final_target_hand_q)
        self._final_target_palm_position_object = (
            self._fixed_final_target_palm_position_object.clone()
        )
        self._final_target_palm_quaternion_object = (
            self._fixed_final_target_palm_quaternion_object.clone()
        )
        self._final_target_hand_q = self._fixed_final_target_hand_q.clone()

    def _init_stage(self, env, dtype):
        cfg = self.cfg
        validate_grasp_task_state_cfg(cfg)
        self.target_position_error_m = torch.zeros(
            env.num_envs, dtype=dtype, device=env.device
        )
        self.object_table_contact_after_prelift_time_s = torch.zeros_like(
            self.object_clearance_m
        )
        self.post_lift_object_table_contact = torch.zeros_like(
            self.object_table_contacting
        )
        self.post_lift_hand_table_contact = torch.zeros_like(
            self.object_table_contacting
        )
        self.next_tick_bonus_eligible = torch.ones_like(self.object_table_contacting)
        self.next_tick_bonus_paid = torch.zeros_like(self.object_table_contacting)
        self.next_tick_bonus_blocked = torch.zeros_like(self.object_table_contacting)
        self.airborne_time_s = torch.zeros_like(self.object_clearance_m)
        self.post_lift_time_s = torch.zeros_like(self.object_clearance_m)
        self.object_out_of_bounds = torch.zeros_like(self.object_table_contacting)
        self.possession_follower = torch.zeros_like(self.object_clearance_m)
        self.table_load_gate = torch.zeros_like(self.object_table_contacting)
        self.airborne_gate = torch.zeros_like(self.object_table_contacting)
        self.certificate_hold_record = torch.zeros_like(self.object_clearance_m)
        self.certificate_window_ticks = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        self.certificate_latched = torch.zeros_like(self.object_table_contacting)
        self.certificate_time_s = torch.zeros_like(self.object_clearance_m)
        self.certificate_max_drift_m = torch.zeros_like(self.object_clearance_m)
        self.certificate_max_drift_rad = torch.zeros_like(self.object_clearance_m)
        self._certificate_object_in_palm_position = torch.zeros(
            env.num_envs, 3, dtype=dtype, device=env.device
        )
        self._certificate_object_in_palm_quaternion = torch.zeros(
            env.num_envs, 4, dtype=dtype, device=env.device
        )
        self._certificate_object_in_palm_quaternion[:, 3] = 1.0
        self.target_pose_cost_start = torch.zeros_like(self.object_clearance_m)
        self._target_pose_cost_pending = torch.ones_like(self.object_table_contacting)
        self.certificate_candidate_ticks = torch.zeros_like(
            self.certificate_window_ticks
        )
        self.certificate_gate_blocked_ticks = torch.zeros(
            env.num_envs, 4, dtype=torch.long, device=env.device
        )
        self.certificate_best_target_pose_cost = torch.full_like(
            self.object_clearance_m, math.inf
        )
        self.certificate_certified_errors = torch.zeros(
            env.num_envs, 3, dtype=dtype, device=env.device
        )
        self.first_contact_latched = torch.zeros_like(self.object_table_contacting)
        self._target_hand_scale = torch.tensor(
            HAND_REWARD_SCALE_RAD, dtype=dtype, device=env.device
        )
        self.target_rotation_error_rad = torch.zeros_like(self.target_position_error_m)
        self.target_hand_rms_error_rad = torch.zeros_like(self.target_position_error_m)
        self.target_hand_max_error_rad = torch.zeros_like(self.target_position_error_m)
        self.target_quality = torch.zeros_like(self.target_position_error_m)
        self.target_cost = torch.zeros_like(self.target_position_error_m)
        self.hand_quality = torch.zeros_like(self.target_position_error_m)
        self.hand_cost = torch.zeros_like(self.target_position_error_m)
        self.episode_course_lambda = torch.zeros_like(self.target_position_error_m)
        self.episode_position_tolerance_m = torch.full_like(
            self.target_position_error_m, cfg.initial_position_tolerance_m
        )
        self.episode_rotation_tolerance_rad = torch.full_like(
            self.target_position_error_m, cfg.initial_rotation_tolerance_rad
        )
        self.episode_hand_rms_tolerance_rad = torch.full_like(
            self.target_position_error_m, cfg.initial_hand_rms_tolerance_rad
        )
        self.episode_hand_joint_tolerance_rad = (
            self._initial_hand_joint_tolerance.unsqueeze(0).repeat(env.num_envs, 1)
        )
        self._initialize_discrete_episode_state()
        self.goal_position_palm = torch.zeros(
            env.num_envs, 3, dtype=dtype, device=env.device
        )
        self.goal_rotation_vector_palm = torch.zeros_like(self.goal_position_palm)
        self.course_possession_follower = torch.zeros(env.num_envs, device=env.device)
        self.continuation_pool = None

    def _make_lifecycle(self, env):
        cfg = self.cfg
        return GraspLifecycle(
            num_envs=env.num_envs,
            device=env.device,
            touch_ready_steps=duration_to_physics_steps(
                cfg.touch_ready_time_s, env.physics_dt
            ),
            grasp_confirm_steps=duration_to_physics_steps(
                cfg.grasp_confirm_time_s, env.physics_dt
            ),
            grasp_stable_steps=duration_to_physics_steps(
                cfg.grasp_stable_time_s, env.physics_dt
            ),
            drop_grace_steps=duration_to_physics_steps(
                cfg.drop_grace_time_s, env.physics_dt
            ),
            pose_gate_release_steps=duration_to_physics_steps(
                cfg.pose_gate_release_time_s, env.physics_dt
            ),
            physics_dt=env.physics_dt,
            pose_reference_contact_cost_rate=cfg.pose_reference_contact_cost_rate,
            pose_reference_grasp_cost_rate=cfg.pose_reference_grasp_cost_rate,
            terminal_pose_quality_enter=cfg.terminal_pose_quality_enter,
            terminal_pose_quality_keep=cfg.terminal_pose_quality_keep,
            success_hold_steps=duration_to_physics_steps(
                cfg.success_hold_s, env.physics_dt
            ),
            prelift_hold_steps=duration_to_physics_steps(
                cfg.prelift_hold_s, env.physics_dt
            ),
            target_contact_cost_rate=cfg.target_contact_cost_rate,
            target_pose_cost_rate=cfg.target_pose_cost_rate,
            hand_band_cost_rate=cfg.hand_band_cost_rate,
            post_lift_clearance_cost_rate=cfg.post_lift_clearance_cost_rate,
            potential_discount=cfg.potential_discount,
        )

    def _after_object_reset_state(self, env, dtype):
        self._refresh_hold_thresholds()

    def set_episode_goal(
        self,
        env_ids: torch.Tensor | Sequence[int] | slice,
        *,
        hand_q: torch.Tensor | None = None,
        final_hand_q: torch.Tensor | None = None,
        palm_position_object_m: torch.Tensor | None = None,
        palm_quaternion_object_xyzw: torch.Tensor | None = None,
        goal_index: torch.Tensor | int = -1,
    ) -> None:
        super().set_episode_goal(
            env_ids,
            hand_q=hand_q,
            final_hand_q=final_hand_q,
            palm_position_object_m=palm_position_object_m,
            palm_quaternion_object_xyzw=palm_quaternion_object_xyzw,
            goal_index=goal_index,
        )
        self._reference_valid[env_ids] = False
        self._initial_pose_pending[env_ids] = True
        self._reference_lift_applied[env_ids] = False
        self._initial_capture_required = True
        self._hand_reference_valid[env_ids] = False
        self.episode_hand_reference_rms_rad[env_ids] = (
            self._course_tolerance_bounds.final_hand_rms_rad
        )
        self.episode_hand_reference_joint_rad[env_ids] = (
            self._final_hand_joint_tolerance_rad
        )

    def _initialize_discrete_episode_state(self) -> None:
        template = self.episode_course_lambda
        self.episode_course_level = torch.ones_like(template, dtype=torch.long)
        self.episode_course_level_start_fraction = torch.zeros_like(template)
        self.episode_course_level_fraction_width = torch.zeros_like(template)
        self._reference_valid = torch.zeros_like(template, dtype=torch.bool)
        self._initial_pose_pending = torch.ones_like(template, dtype=torch.bool)
        self._initial_capture_required = True
        self.episode_reference_position_error_m = torch.zeros_like(template)
        self.episode_reference_rotation_error_rad = torch.zeros_like(template)
        self._reference_lift_applied = torch.zeros_like(template, dtype=torch.bool)
        self.episode_initial_position_error_m = torch.zeros_like(template)
        self.episode_initial_rotation_error_rad = torch.zeros_like(template)
        self.final_pose_eligible = torch.zeros_like(template, dtype=torch.bool)
        self.final_hold_steps_count = torch.zeros_like(template, dtype=torch.long)
        self._final_hand_joint_tolerance_rad = template.new_tensor(
            self._course_tolerance_bounds.final_hand_joint_rad
        )
        self._hand_reference_valid = torch.zeros_like(template, dtype=torch.bool)
        self.episode_hand_reference_rms_rad = torch.full_like(
            template, self._course_tolerance_bounds.final_hand_rms_rad
        )
        self.episode_hand_reference_joint_rad = (
            self._final_hand_joint_tolerance_rad.repeat(template.numel(), 1)
        )
        self.target_hand_abs_error_rad = torch.zeros_like(
            self.episode_hand_reference_joint_rad
        )
        self.episode_next_course_lambda = torch.full_like(template, math.nan)
        self.episode_next_position_tolerance_m = torch.zeros_like(template)
        self.episode_next_rotation_tolerance_rad = torch.zeros_like(template)
        self.episode_next_hand_rms_tolerance_rad = torch.zeros_like(template)
        self.episode_next_hand_joint_tolerance_rad = torch.zeros_like(
            self.episode_hand_reference_joint_rad
        )
        self.episode_margin_hand_enabled = torch.zeros_like(template, dtype=torch.bool)
        self._episode_course_metrics = {
            name: torch.zeros_like(template)
            for name in (
                "curriculum_stage",
                "curriculum_lambda",
                "position_epsilon_m",
                "rotation_epsilon_rad",
                "hand_rms_epsilon_rad",
                "hand_max_epsilon_rad",
                "hand_joint_uniform_limit",
                "reference_position_error_m",
                "reference_rotation_error_rad",
                "initial_position_error_m",
                "initial_rotation_error_rad",
                "hand_success_required",
                "final_hand_rms_epsilon_rad",
                "hand_reference_rms_rad",
                "hand_reference_ready",
                "hand_reference_pending",
            )
        }

    def _set_reference_errors(self, env_ids, position_error, rotation_error) -> None:
        self.episode_reference_position_error_m[env_ids] = position_error
        self.episode_reference_rotation_error_rad[env_ids] = rotation_error
        self._reference_valid[env_ids] = True
        self._apply_course_tolerances(env_ids)

    def _apply_course_tolerances(self, env_ids) -> None:
        level = self.episode_course_lambda[env_ids]
        refs = {
            "reference_position_error_m": self.episode_reference_position_error_m[
                env_ids
            ],
            "reference_rotation_error_rad": self.episode_reference_rotation_error_rad[
                env_ids
            ],
        }
        refs.update(
            reference_hand_rms_rad=self.episode_hand_reference_rms_rad[env_ids],
            reference_hand_joint_rad=self.episode_hand_reference_joint_rad[env_ids],
        )
        tolerances = interpolate_course_tolerances(
            level, bounds=self._course_tolerance_bounds, hand_start_stage=8, **refs
        )
        self.episode_position_tolerance_m[env_ids] = tolerances.position_m
        self.episode_rotation_tolerance_rad[env_ids] = tolerances.rotation_rad
        self.episode_hand_rms_tolerance_rad[env_ids] = tolerances.hand_rms_rad
        self.episode_hand_joint_tolerance_rad[env_ids] = tolerances.hand_joint_rad
        self._apply_next_course_tolerances(env_ids, refs)

    def _apply_next_course_tolerances(self, env_ids, refs) -> None:
        next_level = self.episode_next_course_lambda[env_ids]
        available = torch.isfinite(next_level)
        tolerances = interpolate_course_tolerances(
            torch.where(available, next_level, torch.ones_like(next_level)),
            bounds=self._course_tolerance_bounds,
            hand_start_stage=8,
            **refs,
        )
        self.episode_next_position_tolerance_m[env_ids] = tolerances.position_m
        self.episode_next_rotation_tolerance_rad[env_ids] = tolerances.rotation_rad
        self.episode_next_hand_rms_tolerance_rad[env_ids] = tolerances.hand_rms_rad
        self.episode_next_hand_joint_tolerance_rad[env_ids] = tolerances.hand_joint_rad
        start_level = (8 - 1) / 9.0
        valid = self._hand_reference_valid[env_ids]
        next_hand = (next_level > start_level) | (8 == 8) & (
            next_level == start_level
        ) & valid
        self.episode_margin_hand_enabled[env_ids] = available & next_hand & valid

    def promotion_margin(
        self, env_ids=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = slice(None) if env_ids is None else env_ids
        errors = torch.cat(
            (
                self.target_position_error_m[ids, None],
                self.target_rotation_error_rad[ids, None],
                self.target_hand_rms_error_rad[ids, None],
                self.target_hand_abs_error_rad[ids],
            ),
            dim=-1,
        )
        current = torch.cat(
            (
                self.episode_position_tolerance_m[ids, None],
                self.episode_rotation_tolerance_rad[ids, None],
                self.episode_hand_rms_tolerance_rad[ids, None],
                self.episode_hand_joint_tolerance_rad[ids],
            ),
            dim=-1,
        )
        following = torch.cat(
            (
                self.episode_next_position_tolerance_m[ids, None],
                self.episode_next_rotation_tolerance_rad[ids, None],
                self.episode_next_hand_rms_tolerance_rad[ids, None],
                self.episode_next_hand_joint_tolerance_rad[ids],
            ),
            dim=-1,
        )
        available = torch.isfinite(self.episode_next_course_lambda[ids])
        hand = self.episode_margin_hand_enabled[ids]
        enabled = torch.cat(
            (
                available[:, None].expand(-1, 2),
                hand[:, None].expand(-1, errors.shape[-1] - 2),
            ),
            -1,
        )
        m, passed = endpoint_margin(errors, current, following, enabled)
        within = (errors <= following) | ~enabled
        held = torch.ones_like(passed)
        dimensions = torch.stack(
            (within[:, 0], within[:, 1], within[:, 2], within[:, 3:].all(-1), held), -1
        )
        return (m, passed, dimensions)

    def next_tick_bonus_met(self, env_ids=None, *, endpoint: bool) -> torch.Tensor:
        ids = slice(None) if env_ids is None else env_ids
        _, passed, _ = self.promotion_margin(env_ids)
        available = torch.isfinite(self.episode_next_course_lambda[ids])
        contact = False
        final = self.episode_course_lambda[ids] >= 1.0
        if endpoint:
            at_final = torch.ones_like(final)
        else:
            errors = torch.cat(
                (
                    self.target_position_error_m[ids, None],
                    self.target_rotation_error_rad[ids, None],
                    self.target_hand_rms_error_rad[ids, None],
                    self.target_hand_abs_error_rad[ids],
                ),
                dim=-1,
            )
            current = torch.cat(
                (
                    self.episode_position_tolerance_m[ids, None],
                    self.episode_rotation_tolerance_rad[ids, None],
                    self.episode_hand_rms_tolerance_rad[ids, None],
                    self.episode_hand_joint_tolerance_rad[ids],
                ),
                dim=-1,
            )
            at_final = (errors <= current).all(-1)
        return torch.where(final, at_final, available & passed)

    def postlift_potential(self, env_ids=None) -> torch.Tensor:
        ids = slice(None) if env_ids is None else env_ids
        potential = postlift_potential_components(
            self.target_position_error_m[ids],
            self.target_rotation_error_rad[ids],
            self.target_hand_rms_error_rad[ids],
            self.target_hand_max_error_rad[ids],
        )
        return potential

    def set_hand_course_start_level(self, stage: int) -> None:
        if isinstance(stage, bool) or not isinstance(stage, int):
            raise TypeError("Hand course start level must be the integer 8.")
        if stage != 8:
            raise ValueError("Hand course start level must be 8.")
        self._apply_course_tolerances(slice(None))

    def set_hand_course_reference(self, env_ids, rms, joints, valid) -> None:
        template = self.episode_hand_reference_rms_rad[env_ids]
        count = template.numel()
        width = self._final_hand_joint_tolerance_rad.numel()
        for name, value, shape in (
            ("rms", rms, (count,)),
            ("joints", joints, (count, width)),
        ):
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                raise TypeError(f"Hand reference {name} must be a floating tensor.")
            if tuple(value.shape) != shape:
                raise ValueError(f"Hand reference {name} must have shape {shape}.")
        if (
            not isinstance(valid, torch.Tensor)
            or valid.dtype != torch.bool
            or tuple(valid.shape) != (count,)
        ):
            raise ValueError(
                f"Hand reference valid must be a boolean tensor of shape {(count,)}."
            )
        rms = rms.to(device=template.device, dtype=template.dtype)
        joints = joints.to(device=template.device, dtype=template.dtype)
        valid = valid.to(device=template.device)
        finite = (
            torch.isfinite(rms)
            & (rms >= 0.0)
            & torch.isfinite(joints).all(dim=-1)
            & (joints >= 0.0).all(dim=-1)
        )
        if torch.any(valid & ~finite):
            raise ValueError(
                "Valid hand references must contain finite non-negative errors."
            )
        final_rms = self._course_tolerance_bounds.final_hand_rms_rad
        final_joint = self._final_hand_joint_tolerance_rad
        self.episode_hand_reference_rms_rad[env_ids] = torch.where(
            valid, rms.clamp_min(final_rms), final_rms
        )
        self.episode_hand_reference_joint_rad[env_ids] = torch.where(
            valid.unsqueeze(-1), torch.maximum(joints, final_joint), final_joint
        )
        self._hand_reference_valid[env_ids] = valid
        self._apply_course_tolerances(env_ids)

    def _snapshot_course_metrics(self) -> None:
        fields = {
            "curriculum_stage": 1.0 + 9.0 * self.episode_course_lambda,
            "curriculum_lambda": self.episode_course_lambda,
            "position_epsilon_m": self.episode_position_tolerance_m,
            "rotation_epsilon_rad": self.episode_rotation_tolerance_rad,
            "hand_rms_epsilon_rad": self.episode_hand_rms_tolerance_rad,
            "hand_max_epsilon_rad": self.episode_hand_joint_tolerance_rad[:, 0],
            "hand_joint_uniform_limit": torch.all(
                self.episode_hand_joint_tolerance_rad
                == self.episode_hand_joint_tolerance_rad[:, :1],
                dim=-1,
            ),
            "reference_position_error_m": self.episode_reference_position_error_m,
            "reference_rotation_error_rad": self.episode_reference_rotation_error_rad,
            "initial_position_error_m": self.episode_initial_position_error_m,
            "initial_rotation_error_rad": self.episode_initial_rotation_error_rad,
            "hand_reference_rms_rad": self.episode_hand_reference_rms_rad,
            "hand_reference_ready": self._hand_reference_valid,
        }
        for name, value in fields.items():
            self._episode_course_metrics[name].copy_(value)
        level = self.episode_course_lambda
        start_level = (8 - 1) / 9.0
        required = (level > start_level) | (8 == 8) & (
            level == start_level
        ) & self._hand_reference_valid
        self._episode_course_metrics["hand_success_required"].copy_(required)
        self._episode_course_metrics["hand_reference_pending"].copy_(
            required & (level < 1.0) & ~self._hand_reference_valid
        )
        self._episode_course_metrics["final_hand_rms_epsilon_rad"].fill_(
            self._course_tolerance_bounds.final_hand_rms_rad
        )

    def set_course(
        self,
        env_ids: torch.Tensor | Sequence[int] | slice,
        curriculum_level: torch.Tensor | float,
        next_level: torch.Tensor | None = None,
    ) -> None:
        selected = self.episode_course_lambda[env_ids]
        count = selected.numel()
        if isinstance(curriculum_level, bool):
            raise TypeError("curriculum_level must be a floating scalar or tensor.")
        level = torch.as_tensor(
            curriculum_level,
            dtype=self.episode_course_lambda.dtype,
            device=self._env.device,
        )
        if level.ndim == 0:
            level = level.expand(count)
        if tuple(level.shape) != (count,):
            raise ValueError(
                f"curriculum_level must have shape {(count,)}, got {tuple(level.shape)}."
            )
        contact_stage = False
        final_level = 1.0
        if not torch.isfinite(level).all() or torch.any(
            (level < 0.0) | (level > final_level + 1e-06)
        ):
            raise ValueError(
                f"curriculum_level values must be finite and in [0, {final_level:g}]."
            )
        stages = torch.where(
            level > 1.0,
            torch.full_like(level, 11, dtype=torch.long),
            curriculum_stage_from_level(level),
        )
        self.episode_course_lambda[env_ids] = level
        following = (
            torch.full_like(level, math.nan)
            if next_level is None
            else torch.as_tensor(
                next_level, dtype=level.dtype, device=level.device
            ).expand(count)
        )
        finite = torch.isfinite(following)
        if torch.any(
            finite & ((following <= level) | (following > final_level + 1e-06))
        ):
            raise ValueError(
                f"next_level must lie above curriculum_level and at most {final_level:g} (or be NaN)."
            )
        self.episode_next_course_lambda[env_ids] = following
        self.episode_course_level[env_ids] = stages
        self._apply_course_tolerances(env_ids)
        self._refresh_hold_thresholds()

    def refresh_target_cache(self) -> None:
        self._target_metrics()

    @property
    def success_hand_window_errors(self) -> torch.Tensor:
        return self.lifecycle.success_hand_window_errors

    @property
    def success_hand_window_valid(self) -> torch.Tensor:
        return self.lifecycle.success_hand_window_valid

    def _refresh_hold_thresholds(self) -> None:
        final_steps = duration_to_physics_steps(
            self.cfg.final_certificate_hold_s, self.lifecycle.physics_dt
        )
        self._final_hold_steps = final_steps
        self.lifecycle.success_hold_steps_by_env = torch.where(
            self.episode_course_lambda >= 1.0,
            final_steps,
            self.lifecycle.success_hold_steps,
        )

    def _update_fixed_final_hold(
        self, retaining_object, height_ready, table_clear
    ) -> None:
        on_table = False
        possession_free = False
        candidate = (
            self.final_pose_eligible
            & self.lifecycle.prelift_latched
            & self.lifecycle.physical_grasp_stable_latched
            & retaining_object
            & height_ready
            & table_clear
            & ~self.lifecycle.drop_latched
            & ~self.safety.severe_table_collision_latched
            & ~self.safety.excessive_object_contact_latched
        )
        self.final_hold_steps_count.copy_(
            torch.where(
                candidate,
                self.final_hold_steps_count + 1,
                torch.zeros_like(self.final_hold_steps_count),
            )
        )

    def _success_support(self) -> torch.Tensor:
        return self.airborne_ready & self.current_retaining_object

    @property
    def current_success_eligible(self) -> torch.Tensor:
        return (
            (
                self.lifecycle.success_hold_steps_count
                >= self.lifecycle.success_hold_threshold
            )
            & self.lifecycle.target_pose_eligible
            & self._success_support()
            & ~self.lifecycle.drop_latched
            & ~self.safety.severe_table_collision_latched
            & ~self.safety.excessive_object_contact_latched
        )

    @property
    def fixed_final_success(self) -> torch.Tensor:
        hold_steps = self._final_hold_steps
        eligible = (
            (self.final_hold_steps_count >= hold_steps)
            & self.final_pose_eligible
            & ~self.lifecycle.drop_latched
            & ~self.safety.severe_table_collision_latched
            & ~self.safety.excessive_object_contact_latched
        )
        eligible &= self.current_possession
        eligible &= self.airborne_ready
        return eligible

    def _target_metrics(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        object_pose_w = self._asset.data.root_link_pose_w.torch
        palm_pose_w = self._robot.data.body_link_pose_w.torch[
            :, self._grasp_palm_body_id
        ]
        hand_q = select_joints(
            self._robot.data.joint_pos.torch, self, "_hand_joint_ids"
        )
        target_position = self._final_target_palm_position_object
        target_quaternion = self._final_target_palm_quaternion_object
        target_hand_q = self._final_target_hand_q
        quaternion_norm_tolerance = 0.001
        object_quaternion_norm = torch.linalg.vector_norm(object_pose_w[:, 3:7], dim=-1)
        palm_quaternion_norm = torch.linalg.vector_norm(palm_pose_w[:, 3:7], dim=-1)
        live_state_valid = (
            torch.isfinite(object_pose_w).all(dim=-1)
            & torch.isfinite(palm_pose_w).all(dim=-1)
            & torch.isfinite(hand_q).all(dim=-1)
            & (torch.abs(object_quaternion_norm - 1.0) <= quaternion_norm_tolerance)
            & (torch.abs(palm_quaternion_norm - 1.0) <= quaternion_norm_tolerance)
        )
        palm_position_object, palm_quaternion_object = subtract_frame_transforms(
            object_pose_w[:, :3],
            object_pose_w[:, 3:7],
            palm_pose_w[:, :3],
            palm_pose_w[:, 3:7],
        )
        if self._initial_capture_required:
            initial_position = torch.linalg.vector_norm(
                palm_position_object - target_position, dim=-1
            )
            initial_rotation = quaternion_geodesic_error_rad(
                palm_quaternion_object,
                target_quaternion,
                validate_quaternion_values=False,
            )
            ready = self._initial_pose_pending & live_state_valid
            ready &= torch.isfinite(initial_position) & torch.isfinite(initial_rotation)
            self.episode_initial_position_error_m.copy_(
                torch.where(
                    ready, initial_position, self.episode_initial_position_error_m
                )
            )
            self.episode_initial_rotation_error_rad.copy_(
                torch.where(
                    ready, initial_rotation, self.episode_initial_rotation_error_rad
                )
            )
            fallback_ids = torch.nonzero(
                ready & ~self._reference_valid, as_tuple=False
            ).flatten()
            if fallback_ids.numel():
                fixed = None
                self._set_reference_errors(
                    fallback_ids,
                    initial_position[fallback_ids],
                    initial_rotation[fallback_ids],
                )
            self._initial_pose_pending &= ~ready
            self._initial_capture_required = bool(
                self._initial_pose_pending.any().item()
            )
        cost, hand_cost = normalized_target_pose_cost_components(
            palm_position_object,
            target_position,
            palm_quaternion_object,
            target_quaternion,
            hand_q,
            target_hand_q,
            self.episode_position_tolerance_m,
            self.episode_rotation_tolerance_rad,
            self._hand_reward_scale,
            hand_max_weight=self.cfg.hand_band_max_weight,
            validate_input_values=False,
            validate_quaternion_values=False,
        )
        raw_cost_cap = 1000000.0
        cost = torch.clamp(
            torch.nan_to_num(
                cost, nan=raw_cost_cap, posinf=raw_cost_cap, neginf=raw_cost_cap
            ),
            min=0.0,
            max=raw_cost_cap,
        )
        cost = torch.where(live_state_valid, cost, torch.full_like(cost, raw_cost_cap))
        quality = torch.where(
            live_state_valid, torch.reciprocal(1.0 + cost), torch.zeros_like(cost)
        )
        bounded_penalty_cost = 1.0 - quality
        hand_cost = torch.nan_to_num(
            hand_cost, nan=raw_cost_cap, posinf=raw_cost_cap, neginf=raw_cost_cap
        ).clamp(0.0, raw_cost_cap)
        hand_cost = torch.where(
            live_state_valid, hand_cost, torch.full_like(hand_cost, raw_cost_cap)
        )
        hand_quality = torch.where(
            live_state_valid,
            torch.reciprocal(1.0 + hand_cost),
            torch.zeros_like(hand_cost),
        )
        position_error = torch.linalg.vector_norm(
            palm_position_object - target_position, dim=-1
        )
        rotation_error = quaternion_geodesic_error_rad(
            palm_quaternion_object, target_quaternion, validate_quaternion_values=False
        )
        hand_abs_error = torch.abs(hand_q - target_hand_q)
        hand_rms_error = torch.sqrt(torch.mean(torch.square(hand_abs_error), dim=-1))
        hand_max_error = torch.amax(hand_abs_error, dim=-1)
        finite = (
            live_state_valid
            & torch.isfinite(position_error)
            & torch.isfinite(rotation_error)
            & torch.isfinite(hand_abs_error).all(dim=-1)
            & torch.isfinite(cost)
            & torch.isfinite(quality)
        )
        hand_eligible = (
            hand_rms_error <= self.episode_hand_rms_tolerance_rad
        ) & torch.all(hand_abs_error <= self.episode_hand_joint_tolerance_rad, dim=-1)
        bounds = self._course_tolerance_bounds
        final_hand = (hand_rms_error <= bounds.final_hand_rms_rad) & (
            hand_abs_error <= self._final_hand_joint_tolerance_rad
        ).all(dim=-1)
        self.final_pose_eligible.copy_(
            finite
            & (position_error <= bounds.final_position_m)
            & (rotation_error <= bounds.final_rotation_rad)
            & final_hand
        )
        level = self.episode_course_lambda
        calibrated = (
            self._hand_reference_valid
            & torch.isfinite(self.episode_hand_reference_rms_rad)
            & torch.isfinite(self.episode_hand_reference_joint_rad).all(dim=-1)
        )
        start_level = (8 - 1) / 9.0
        hand_required = (level > start_level) | (8 == 8) & (
            level == start_level
        ) & self._hand_reference_valid
        hand_eligible = ~hand_required | calibrated & hand_eligible
        hand_eligible = torch.where(level == 1.0, final_hand, hand_eligible)
        finite &= self._reference_valid
        eligible = (
            finite
            & (position_error <= self.episode_position_tolerance_m)
            & (rotation_error <= self.episode_rotation_tolerance_rad)
            & hand_eligible
        )
        goal_position_palm, goal_quaternion_palm = subtract_frame_transforms(
            palm_position_object,
            palm_quaternion_object,
            target_position,
            target_quaternion,
        )
        goal_rotation_vector_palm = axis_angle_from_quat(goal_quaternion_palm)
        goal_position_palm = torch.nan_to_num(
            goal_position_palm, nan=0.0, posinf=0.0, neginf=0.0
        )
        goal_rotation_vector_palm = torch.nan_to_num(
            goal_rotation_vector_palm, nan=0.0, posinf=0.0, neginf=0.0
        )
        self.target_position_error_m.copy_(position_error)
        self.target_rotation_error_rad.copy_(rotation_error)
        self.target_hand_rms_error_rad.copy_(hand_rms_error)
        self.target_hand_max_error_rad.copy_(hand_max_error)
        self.target_hand_abs_error_rad.copy_(hand_abs_error)
        self.target_quality.copy_(quality)
        self.target_cost.copy_(cost)
        self.hand_quality.copy_(hand_quality)
        self.hand_cost.copy_(hand_cost)
        self.goal_position_palm.copy_(goal_position_palm)
        self.goal_rotation_vector_palm.copy_(goal_rotation_vector_palm)
        return (quality, bounded_penalty_cost, eligible)

    def _after_partner_forces(self, object_body_forces_n):
        self.first_contact_latched |= (
            object_body_forces_n >= self.cfg.possession_finger_force_n
        ).any(dim=1) | self.safety.current_table_contacting

    def _tick(self, sample):
        possession = sample.possession
        thumb_touching = sample.thumb_touching
        other_finger_touching = sample.other_finger_touching
        relative_object_height = sample.relative_object_height_m
        (
            position_error,
            contact_pose_quality,
            lift_pose_quality,
            position_quality,
            pose_approach_quality,
            pose_reference_cost,
            pose_within_tolerance,
        ) = sample.reference
        target_quality = None
        target_cost = None
        post_lift_clearance_cost = None
        target_pose_eligible = None
        target_height_ready = None
        prelift_ready = None
        object_table_cost_rate = None
        table_clear = None
        target_quality, target_cost, target_pose_eligible = self._target_metrics()
        target_height_ready = minimum_lift_height_reached(
            relative_object_height, self.cfg.prelift_height_m
        )
        post_lift_clearance_cost = torch.clamp(
            (self.cfg.prelift_height_m - relative_object_height)
            / self.cfg.prelift_height_m,
            min=0.0,
            max=1.0,
        )
        table_clear = ~self.safety.current_table_contacting
        self._sample_object_clearance()
        target_height_ready = self.airborne_ready
        prelift_ready = self.prelift_airborne_ready
        table_clear = table_clear & ~self.object_table_contacting
        post_lift_clearance_cost, object_table_cost = object_table_recovery_costs(
            self.object_clearance_m,
            self.object_table_contact_force_n,
            clearance_floor_m=self.cfg.post_lift_clearance_m,
            possession_finger_force_n=self.cfg.object_table_contact_force_n,
        )
        object_table_cost_rate = (
            object_table_cost * self.cfg.post_lift_object_table_contact_cost_rate
        )
        lift_height_quality = saturating_lift_height_quality(
            relative_object_height, self.cfg.lift_blend_full_height_m
        )
        lift_height_quality = torch.where(
            ~self.object_table_contacting & ~self.safety.current_table_contacting,
            saturating_lift_height_quality(
                self.object_clearance_m, self.cfg.prelift_clearance_m
            ),
            torch.zeros_like(self.object_clearance_m),
        )
        live = ~(
            self.lifecycle.drop_latched
            | self.safety.severe_table_collision_latched
            | self.safety.excessive_object_contact_latched
        )
        if self.cfg.object_table_press_cost_rate > 0.0:
            self._charge_object_table_press(live)
        postlift = live & self.lifecycle.prelift_latched
        self.post_lift_time_s += postlift * self._env.physics_dt
        self.object_table_contact_after_prelift_time_s += (
            postlift & self.object_table_contacting
        ) * self._env.physics_dt
        self.post_lift_object_table_contact |= postlift & self.object_table_contacting
        self.post_lift_hand_table_contact |= (
            postlift & self.safety.current_table_contacting
        )
        self.airborne_time_s += (postlift & self.airborne_ready) * self._env.physics_dt
        postlift_potential = self.postlift_potential()
        self.lifecycle.update(
            establishing_grasp=possession,
            retaining_object=possession,
            pose_within_tolerance=pose_within_tolerance,
            halted=self.safety.severe_table_collision_latched
            | self.safety.excessive_object_contact_latched,
            thumb_touching=thumb_touching,
            other_finger_touching=other_finger_touching,
            far_from_reference=position_error > self.cfg.pose_gate_release_distance_m,
            contact_pose_quality=contact_pose_quality,
            lift_pose_quality=lift_pose_quality,
            terminal_pose_quality=lift_pose_quality,
            lift_progress_quality=lift_height_quality,
            position_approach_quality=position_quality,
            pose_approach_quality=pose_approach_quality,
            pose_reference_cost=pose_reference_cost,
            target_quality=target_quality,
            target_cost=target_cost,
            hand_quality=self.hand_quality,
            hand_cost=1.0 - self.hand_quality,
            post_lift_clearance_cost=post_lift_clearance_cost,
            target_pose_eligible=target_pose_eligible,
            target_height_ready=target_height_ready,
            prelift_ready=prelift_ready,
            object_table_cost_rate=object_table_cost_rate,
            table_clear=table_clear,
            target_hand_rms_error_rad=self.target_hand_rms_error_rad,
            target_hand_abs_error_rad=self.target_hand_abs_error_rad,
            postlift_potential=postlift_potential,
        )
        self._update_fixed_final_hold(possession, target_height_ready, table_clear)
        self._snapshot_course_metrics()

    def _stage_episode_metrics(self, ids, metrics):
        terminal_contacts = self.current_contact_signature[ids]
        terminal_thumb_contact = terminal_contacts[:, 0]
        terminal_any_two_support = self.current_possession[ids]
        metrics["Metrics/grasp/target_possession_finger_count"] = (
            terminal_contacts.sum(dim=1).float().mean()
        )
        metrics["Metrics/grasp/target_thumb_contact_rate"] = terminal_thumb_contact.to(
            torch.float32
        ).mean()
        metrics["Metrics/grasp/target_thumb_free_support_rate"] = (
            (terminal_any_two_support & ~terminal_thumb_contact)
            .to(torch.float32)
            .mean()
        )
        metrics["Metrics/grasp/target_prelift_reached_rate"] = (
            self.lifecycle.prelift_latched[ids].to(torch.float32).mean()
        )
        metrics["Metrics/grasp/target_best_prelift_hold_fraction"] = (
            self.lifecycle.best_prelift_hold_fraction[ids].mean()
        )
        metrics["Metrics/grasp/target_blend"] = self.lifecycle.target_blend[ids].mean()
        metrics["Metrics/grasp/position_tolerance_m"] = (
            self.episode_position_tolerance_m[ids].mean()
        )
        metrics["Metrics/grasp/rotation_tolerance_rad"] = (
            self.episode_rotation_tolerance_rad[ids].mean()
        )
        metrics["Metrics/grasp/hand_rms_tolerance_rad"] = (
            self.episode_hand_rms_tolerance_rad[ids].mean()
        )
        frozen = self._episode_course_metrics
        for metric, key in (
            ("Metrics/grasp/course_level", "curriculum_stage"),
            ("Metrics/grasp/position_tolerance_m", "position_epsilon_m"),
            ("Metrics/grasp/rotation_tolerance_rad", "rotation_epsilon_rad"),
            ("Metrics/grasp/hand_rms_tolerance_rad", "hand_rms_epsilon_rad"),
        ):
            metrics[metric] = frozen[key][ids].mean()
        metrics["Metrics/grasp/final_certificate_success_rate"] = (
            self.fixed_final_success[ids].float().mean()
        )
        metrics["Metrics/grasp/target_full_rate"] = (
            (self.lifecycle.target_blend[ids] >= 1.0 - 1e-06).to(torch.float32).mean()
        )
        metrics["Metrics/relative_object_height_m"] = (
            self._sampled_relative_object_height_m[ids].mean()
        )
        metrics["Metrics/grasp/target_position_error_m"] = self.target_position_error_m[
            ids
        ].mean()
        metrics["Metrics/grasp/target_rotation_error_rad"] = (
            self.target_rotation_error_rad[ids].mean()
        )
        metrics["Metrics/grasp/target_hand_rms_error_rad"] = (
            self.target_hand_rms_error_rad[ids].mean()
        )
        metrics["Metrics/grasp/target_hand_max_error_rad"] = (
            self.target_hand_max_error_rad[ids].mean()
        )
        metrics["Metrics/grasp/target_table_clear_rate"] = (
            (~self.safety.current_table_contacting[ids]).to(torch.float32).mean()
        )
        metrics["Metrics/grasp/best_target_quality"] = (
            self.lifecycle.best_target_quality[ids].mean()
        )
        metrics["Metrics/grasp/best_hand_quality"] = self.lifecycle.best_hand_quality[
            ids
        ].mean()
        metrics["Metrics/grasp/best_target_hold_fraction"] = (
            self.lifecycle.best_success_hold_fraction[ids].mean()
        )
        metrics["Metrics/object_out_of_bounds_rate"] = (
            self.object_out_of_bounds[ids].float().mean()
        )
        metrics.update(
            {
                "Metrics/object_clearance_m": self.object_clearance_m[ids].mean(),
                "Metrics/object_table_contact_force_n": self.object_table_contact_force_n[
                    ids
                ].mean(),
                "Metrics/object_table_contact_rate": self.object_table_contacting[ids]
                .float()
                .mean(),
                "Metrics/grasp/airborne_ready_rate": self.airborne_ready[ids]
                .float()
                .mean(),
                "Metrics/object_table_contact_after_prelift_time_s": self.object_table_contact_after_prelift_time_s[
                    ids
                ].mean(),
                "Metrics/grasp/post_lift_object_table_contact_rate": self.post_lift_object_table_contact[
                    ids
                ]
                .float()
                .mean(),
                "Metrics/grasp/post_lift_hand_table_contact_rate": self.post_lift_hand_table_contact[
                    ids
                ]
                .float()
                .mean(),
                "Metrics/grasp/airborne_time_s": self.airborne_time_s[ids].mean(),
                "Metrics/grasp/post_lift_time_s": self.post_lift_time_s[ids].mean(),
            }
        )
        target_values = {
            "position_error_m": self.target_position_error_m[ids],
            "rotation_error_rad": self.target_rotation_error_rad[ids],
            "hand_rms_error_rad": self.target_hand_rms_error_rad[ids],
            "hand_max_error_rad": self.target_hand_max_error_rad[ids],
            "fingertip_contact_rate": self.lifecycle.object_contact_latched[ids],
            "contact_ready_rate": self.lifecycle.contact_ready_latched[ids],
            "grasp_established_rate": self.lifecycle.grasp_established[ids],
            "physical_grasp_stable_rate": self.lifecycle.physical_grasp_stable_latched[
                ids
            ],
            "prelift_reached_rate": self.lifecycle.prelift_latched[ids],
            "best_prelift_hold_fraction": self.lifecycle.best_prelift_hold_fraction[
                ids
            ],
            "target_blend": self.lifecycle.target_blend[ids],
            "target_full_rate": self.lifecycle.target_blend[ids] >= 1.0 - 1e-06,
            "relative_object_height_m": self._sampled_relative_object_height_m[ids],
            "thumb_contact_rate": terminal_thumb_contact,
            "thumb_free_support_rate": terminal_any_two_support
            & ~terminal_thumb_contact,
            "drop_rate": self.lifecycle.drop_latched[ids],
            "out_of_bounds_rate": self.object_out_of_bounds[ids],
            "drop_and_out_of_bounds_rate": self.lifecycle.drop_latched[ids]
            & self.object_out_of_bounds[ids],
            "success_rate": self.lifecycle.grasp_stable_latched[ids],
            "post_lift_table_return_cost_integral": self.lifecycle.cumulative_target_cost[
                ids
            ],
            "best_se3_quality": self.lifecycle.best_target_quality[ids],
            "best_hand_quality": self.lifecycle.best_hand_quality[ids],
            "best_lift_quality": self.lifecycle.best_lift_quality[ids],
            "target_active_rate": self.lifecycle.target_active_latched[ids],
        }
        target_values.update(
            {
                "prelift_height_credit": self.lifecycle.best_lift_quality[ids],
                "prelift_hold_credit": self.lifecycle.best_prelift_hold_fraction[ids],
                "prelift_completion_credit": 2.0
                * self.lifecycle.prelift_latched[ids].to(torch.float32),
            }
        )
        target_values.update(
            {
                "object_clearance_m": self.object_clearance_m[ids],
                "object_table_contact_force_n": self.object_table_contact_force_n[ids],
                "object_table_contact_rate": self.object_table_contacting[ids],
                "airborne_ready_rate": self.airborne_ready[ids],
                "object_table_contact_after_prelift_time_s": self.object_table_contact_after_prelift_time_s[
                    ids
                ],
                "postcert_object_table_contact_rate": self.post_lift_object_table_contact[
                    ids
                ],
                "postcert_hand_table_contact_rate": self.post_lift_hand_table_contact[
                    ids
                ],
                "airborne_time_s": self.airborne_time_s[ids],
                "post_lift_time_s": self.post_lift_time_s[ids],
                "success_rate": self.current_success_eligible[ids],
            }
        )
        if self.cfg.object_table_press_cost_rate > 0.0:
            target_values["object_table_excess_impulse_Ns"] = (
                self.object_table_excess_impulse_n_s[ids]
            )
        if self.hand_over_limit_meter is not None:
            meter = self.hand_over_limit_meter
            target_values.update(
                {
                    "hand_over_limit_torque_J": meter.torque_cost_s[ids],
                    "hand_over_limit_torque_J_postlift": meter.torque_cost_postlift_s[
                        ids
                    ],
                    "hand_over_limit_range_J": meter.range_cost_s[ids],
                }
            )
        if self.hand_feedforward_fight_meter is not None:
            fight = self.hand_feedforward_fight_meter
            target_values.update(
                {
                    "hand_feedforward_fight_J_postlift": fight.cost_s[ids, 1],
                    "hand_feedforward_fight_seconds_postlift": fight.time_s[ids, 1],
                }
            )
        if self.lifecycle.potential_credit is not None:
            signed_credit = self.lifecycle.potential_credit.cumulative_reward
            target_values.update(
                {
                    "pose_potential_credit": signed_credit[ids, 0],
                    "hand_progress_credit": signed_credit[ids, 1],
                }
            )
        target_values.update(
            {name: value[ids] for name, value in self._episode_course_metrics.items()}
        )
        target_values["final_certificate_success_rate"] = self.fixed_final_success[ids]
        target_values["episode_steps"] = self._env.episode_length_buf[ids].to(
            torch.float32
        )
        target_values = {
            name: value.to(torch.float32) if value.dtype == torch.bool else value
            for name, value in target_values.items()
        }
        per_target = (self._episode_metrics_goal_index[ids], target_values)
        return per_target

    def _reset_stage(self, ids):
        self.course_possession_follower[ids] = 0.0
        for name in (
            "object_table_contact_after_prelift_time_s",
            "airborne_time_s",
            "post_lift_time_s",
            "post_lift_object_table_contact",
            "post_lift_hand_table_contact",
            "object_out_of_bounds",
            "_reference_lift_applied",
            "certificate_window_ticks",
            "certificate_latched",
            "certificate_time_s",
            "certificate_max_drift_m",
            "certificate_max_drift_rad",
            "target_pose_cost_start",
            "certificate_certified_errors",
            "first_contact_latched",
            "possession_follower",
            "table_load_gate",
            "airborne_gate",
            "certificate_hold_record",
        ):
            getattr(self, name)[ids] = 0
        self.certificate_best_target_pose_cost[ids] = math.inf
        self._target_pose_cost_pending[ids] = True
        self.next_tick_bonus_eligible[ids] = True
        self.next_tick_bonus_paid[ids] = False
        self.next_tick_bonus_blocked[ids] = False
        self.target_position_error_m[ids] = 0.0
        self.target_rotation_error_rad[ids] = 0.0
        self.target_hand_rms_error_rad[ids] = 0.0
        self.target_hand_max_error_rad[ids] = 0.0
        self.target_hand_abs_error_rad[ids] = 0.0
        self.target_quality[ids] = 0.0
        self.target_cost[ids] = 0.0
        self.hand_quality[ids] = 0.0
        self.hand_cost[ids] = 0.0
        self.goal_position_palm[ids] = 0.0
        self.goal_rotation_vector_palm[ids] = 0.0

    def _reset_course_state(self, ids):
        self.final_hold_steps_count[ids] = 0
        self.final_pose_eligible[ids] = False
        self._initial_pose_pending[ids] = True
        self._initial_capture_required = True
        for value in self._episode_course_metrics.values():
            value[ids] = 0.0

    def goal_pose_error(self):
        self.sync_latest()
        self.refresh_target_cache()
        return (self.goal_position_palm, self.goal_rotation_vector_palm)


@configclass
class GraspTaskStateCfg(TaskStateCfg):
    class_type: type[GraspTaskState] = GraspTaskState
    drop_grace_time_s: float = DROP_GRACE_TIME_S
    post_lift_clearance_m: float = POST_LIFT_CLEARANCE_M
    post_lift_object_table_contact_cost_rate: float = (
        POST_LIFT_OBJECT_TABLE_CONTACT_COST_RATE
    )
    hand_reward_scale_rad: tuple[float, ...] = HAND_REWARD_SCALE_RAD
    initial_position_tolerance_m: float = INITIAL_POSITION_TOLERANCE_M
    initial_rotation_tolerance_rad: float = INITIAL_ROTATION_TOLERANCE_RAD
    initial_hand_rms_tolerance_rad: float = INITIAL_HAND_RMS_TOLERANCE_RAD
    initial_hand_joint_tolerance_rad: tuple[float, ...] = (
        INITIAL_HAND_JOINT_TOLERANCE_RAD
    )
    success_hold_s: float = SUCCESS_HOLD_S
    final_certificate_hold_s: float = FINAL_CERTIFICATE_HOLD_S
    promotion_margin_rate: float = 0.5
    lift_blend_full_height_m: float = LIFT_BLEND_FULL_HEIGHT_M
    prelift_height_m: float = PRELIFT_HEIGHT_M
    prelift_hold_s: float = PRELIFT_HOLD_S
    target_contact_cost_rate: float = TARGET_CONTACT_COST_RATE
    target_pose_cost_rate: float = TARGET_POSE_COST_RATE
    hand_band_cost_rate: float = HAND_BAND_COST_RATE
    hand_band_max_weight: float = HAND_BAND_MAX_WEIGHT
    post_lift_clearance_cost_rate: float = POST_LIFT_CLEARANCE_COST_RATE


__all__ = [
    "GraspTaskState",
    "GraspTaskStateCfg",
    "course_tolerance_bounds",
    "minimum_lift_height_reached",
    "saturating_lift_height_quality",
    "validate_grasp_task_state_cfg",
]
