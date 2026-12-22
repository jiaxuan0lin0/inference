from __future__ import annotations
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    TaskStateTracker,
    TaskStateCfg,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.lifecycle import AdjustOnTableLifecycle
import math
from collections.abc import Sequence
import torch
from manipulation.tensor_checks import require
from manipulation.tensor_rows import fill_rows, row_index
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import axis_angle_from_quat
from isaaclab.utils.math import subtract_frame_transforms
from manipulation.robots import SHARPA_JOINT_NAMES
from manipulation.robots import SHARPA_PALM_BODY_NAME
from manipulation.tasks.functional_grasping.core.constants import POST_LIFT_CLEARANCE_M, TABLE_FORCE_EXCESS_CAP_N
from manipulation.tasks.functional_grasping.core.kernels.warp_math import f32
from manipulation.robots.fr3_sharpa_geometry import FR3_FLANGE_BODY_NAME
from manipulation.tasks.functional_grasping.core.sensing.object_clearance import (
    box_table_clearance,
    hull_table_clearance,
    object_table_recovery_costs,
)
from manipulation.tasks.functional_grasping.core.kernels.launch import KernelLaunch
from manipulation.tasks.functional_grasping.core.control.joint_index import (
    select_joints,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    normalized_target_pose_cost_components,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    quaternion_geodesic_error_rad,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.course.tolerances import (
    PALM_FINAL_POSITION_M,
    PALM_FINAL_ROTATION_RAD,
    CourseToleranceBounds,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.course.tolerances import final_stage_mask
from manipulation.tasks.functional_grasping.stages.adjustontable.lift import (
    EVENT_COLUMNS as LIFT_EVENT_COLUMNS,
    LIFT_CARRY_WINDOW_S,
    LIFT_EVENT_WINDOW_S,
    LIFT_HEIGHT_BAND_M,
    SET_DOWN_WINDOW_S,
    LiftState,
)
from manipulation.tasks.functional_grasping.core.sensing.possession import POSSESSION_MIN_FINGERS
from manipulation.tasks.functional_grasping.core.sensing.reference_direction import (
    REFERENCE_SIDE_CONE_RAD,
    REFERENCE_SIDE_OFFSET_M,
    direction_scores,
    rotate_inverse_xyzw,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.hand_nodes import FINGERS as FINGER_NAMES
from manipulation.tasks.functional_grasping.stages.adjustontable.contact_memory import ContactMemory
from manipulation.tasks.functional_grasping.stages.adjustontable.hand_nodes import (
    HAND_NODE_WAY_TABLE_PATH, HAND_NODES_PATH, HAND_TIP_WAY_TABLE_PATH, NODE_COUNT)
from manipulation.tasks.functional_grasping.stages.adjustontable.hand_rope import (
    DETOUR_WEIGHT,
    NOISE_STD,
    NORMALISATION,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.object_sdf import OBJECT_SDF_PATH
from manipulation.tasks.functional_grasping.stages.adjustontable.reference_depth import (effective_depth_reference,
                                                                                    live_depth_reference,
                                                                                    seated_depth_reference)
from manipulation.tasks.functional_grasping.stages.adjustontable.ladder import (
    LADDER_LAYOUT_NAMES,
    RESTING_ALLOWANCE_M,
    START_SOURCE_POOL,
    LadderState,
    LadderStepInputs,
    advance_reference,
    holding_palm_band,
    ladder_layout,
    start_top,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.table_support import (
    SUPPORT_F32,
    object_supported_reference,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.palm_points import (
    PALM_POINTS_M,
    PalmPointError,
    validated_palm_points,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.start_kernel import BIND_ROW, START_TAIL
from manipulation.tasks.functional_grasping.core.mdp.potential import failure_terminations
from manipulation.tasks.functional_grasping.core.mdp.balanced_failure import policy_blocks
from manipulation.tasks.functional_grasping.core.mdp.start_bins import START_BINS
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    duration_to_physics_steps,
    reference_finger_table,
)
from .arm_contacts import ArmContactMonitor, arm_contact_rows
from .table_force_cost import TableForceExcess
from .safety_tick import SafetyTick
from .start_window import NOT_HELD_CHECK_S, NOT_HELD_RUN_S, START_WINDOW_S, StartWindowLog
from manipulation.tasks.functional_grasping.core.task_state.final_band import FinalBandReference

DROP_GRACE_TIME_S = 0.15
# Rise bands of the per-target lift metrics (name, above, up to) [m]; both lift stages draw their height from 1-15 cm.
LIFT_RISE_BANDS_M = (("20_25cm", 0.0, 0.25), ("25_30cm", 0.25, 0.30), ("30_35cm", 0.30, math.inf))
# Possession semantics of the success gates (core tracker reference_possession_of): recorded in the stage contract.
from manipulation.tasks.functional_grasping.core.task_state.tracker import (  # noqa: E402
    POSSESSION_SEMANTICS,
)
# exp/side-lift-20261115 (logs/analysis/grasp_certificate_20261114/MERGE_SPEC.md change 2; the side branch's 46ee625 on
# the lift contract): a gate's witnesses are SIDE-REALIZED reference fingers (accepted and side-matched load >= the
# possession threshold, core/sensing/reference_direction.py) instead of loaded ones at the band levels the task state's
# possession_semantics names (side_witness_levels of the active band's level; POSSESSION_SEMANTICS, the identity gates
# v2 everywhere, the plain rules):
# - reference_side_realized_gates_v1: every band;
# - reference_side_realized_final_gates_v1 (the AOT default): bands 11 and 12; bands 1-10 keep the identity gates (the
#   levels of user 11-20's "我觉得8.1得启用，但是0不能启用" that remain).
# At such a band every gate that reads reference possession (current_reference_possession / reference_possession_of:
# the contact-required completion's success support and success hold - the success hold record and the critic's
# success-hold fraction at the lift rows -, the fixed final success, the pool's stored-state gate) counts two
# side-realized reference fingers. A pool gate takes the witnesses of the band it judges. Rewards, the lifecycle's
# physical S2, the contact memory and pool admission keep physical S2. Until 12-02 the direction condition (C0, the
# success hold, the airborne hold) counted them too; the user removed it with C0, and the lift windows judge no contact.
SIDE_REALIZED_POSSESSION_SEMANTICS = "reference_side_realized_gates_v1"
SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS = "reference_side_realized_final_gates_v1"
POSSESSION_SEMANTICS_VALUES = (POSSESSION_SEMANTICS, SIDE_REALIZED_POSSESSION_SEMANTICS,
                               SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS)
# The band levels each semantics gates on the side (the stage contracts record it).
SIDE_WITNESS_LEVELS = {POSSESSION_SEMANTICS: "none", SIDE_REALIZED_POSSESSION_SEMANTICS: "every_band",
                       SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS: "bands_11_and_12"}


def side_witness_levels(semantics: str, level: torch.Tensor) -> torch.Tensor:
    """Whether a gate of an episode frozen at course ``level`` (any shape) counts side-realized witnesses under
    ``semantics`` (POSSESSION_SEMANTICS_VALUES): one mask over the frozen level, the values differ only in its levels."""
    if semantics == POSSESSION_SEMANTICS:
        return torch.zeros_like(level, dtype=torch.bool)
    if semantics == SIDE_REALIZED_POSSESSION_SEMANTICS:
        return torch.ones_like(level, dtype=torch.bool)
    if semantics == SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS:
        return final_stage_mask(level)
    raise ValueError(f"possession_semantics must be one of {POSSESSION_SEMANTICS_VALUES}, got {semantics!r}.")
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


def _live_state_valid(object_pose_w, palm_pose_w, hand_q, object_quaternion_norm, palm_quaternion_norm):
    """The target metrics' live-state mask: finite object / palm poses and hand joints, unit quaternions (1e-3)."""
    quaternion_norm_tolerance = 0.001
    return (
        torch.isfinite(object_pose_w).all(dim=-1)
        & torch.isfinite(palm_pose_w).all(dim=-1)
        & torch.isfinite(hand_q).all(dim=-1)
        & (torch.abs(object_quaternion_norm - 1.0) <= quaternion_norm_tolerance)
        & (torch.abs(palm_quaternion_norm - 1.0) <= quaternion_norm_tolerance)
    )


def validate_adjustontable_task_state_cfg(cfg: AdjustOnTableTaskStateCfg):
    from .best_progress import ARMS

    validated_palm_points(cfg.palm_points)
    if cfg.shaping_arm not in ARMS or ARMS[cfg.shaping_arm]["layout"] != cfg.ladder_layout:
        raise ValueError(f"shaping_arm {cfg.shaping_arm!r} must be one of {tuple(ARMS)} for ladder_layout "
                         f"{cfg.ladder_layout!r}.")
    if cfg.ladder_layout not in LADDER_LAYOUT_NAMES:
        raise ValueError(f"ladder_layout must be one of {LADDER_LAYOUT_NAMES}, got {cfg.ladder_layout!r}.")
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
    if cfg.possession_semantics not in POSSESSION_SEMANTICS_VALUES:
        raise ValueError(f"possession_semantics must be one of {POSSESSION_SEMANTICS_VALUES}.")
    # One success-hold clock for every band (bands 10 and 11 restart it): the success hold and the final certificate's
    # hold are the same 0.2 s.
    if cfg.success_hold_s != cfg.final_certificate_hold_s:
        raise ValueError("success_hold_s and final_certificate_hold_s must be the same duration.")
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


class AdjustOnTableTaskState(TaskStateTracker):
    """The table-top task with the in-episode row ladder (ladder.py, plan C 11-25): every episode climbs the K = 18 rows of
    layout T (the configuration's ``ladder_layout``) in one 15 s episode - ladder A: A0 the thumb's distal pad and
    another finger's distal pad loaded held 0.2 s (the user 11-30), its confirmation passing B0 and the B rows its
    interval meets (the user 12-02); ladder B: B0 reference S2 held 0.2 s, the phase-B rows' palm and pad bands with the
    hand loaded held 0.2 s, the final-hold row the on-table final grasp held 0.2 s with
    reference-finger possession; the lift and strict rows 12 qualifying control intervals each, counted over the episode,
    from B10's confirmation (lift.py, ladder.py; the strict row at the episode's height, its pass the success). The current row's tensors (episode_*) are bound at the episode start (start_ladder) and rebound
    where the row advances (ladder_step, at each control boundary inside the success termination). The palm position
    error is the configuration's ``palm_points`` metric (palm_points.py: the wrist, or the six-point m6)."""

    # The fused physics-tick kernels (built on first use on CUDA; _fused_tick_kernels False keeps the torch steps).
    _fixed_lift_tick_kernel = None
    _fixed_target_metrics_kernel = None
    _fixed_tick_kernels = None
    # The fused episode metrics at a reset (episode_metrics_kernel.py; built on first use on CUDA).
    _fixed_episode_metrics_kernel = None
    # The reference possession of the physics tick being processed (None outside _tick), and its identity-witness twin
    # (the loaded validated fingers whatever the semantics: the final hold's interval S2 and the contact-gated rows' old
    # hold record, Codex round 3 item 5).
    _tick_reference_possession = None
    _tick_identity_possession = None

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
        self._course_tolerance_bounds = course_tolerance_bounds(cfg)
        palm_body_ids, palm_body_names = self._robot.find_bodies(
            SHARPA_PALM_BODY_NAME, preserve_order=True
        )
        if len(palm_body_ids) != 1:
            raise RuntimeError(
                f"Expected one palm named {SHARPA_PALM_BODY_NAME!r}; found {palm_body_names}."
            )
        self._grasp_palm_body_id = palm_body_ids[0]
        # The end effector the lift measures: the FR3's fr3_link8 (lift.py).
        link8_ids, link8_names = self._robot.find_bodies(FR3_FLANGE_BODY_NAME, preserve_order=True)
        if len(link8_ids) != 1:
            raise RuntimeError(f"Expected one end effector named {FR3_FLANGE_BODY_NAME!r}; found {link8_names}.")
        self._end_effector_body_id = link8_ids[0]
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
        # Every target's hand pose within every environment's hard limits: per joint, within the largest lower and the
        # smallest upper limit over the environments (the same check as each (target, environment) pair, without the
        # (targets, environments, joints) broadcast).
        catalog_outside_hard_limits = (
            hand_q_catalog < hard_hand_limits[..., 0].amax(0)
        ) | (hand_q_catalog > hard_hand_limits[..., 1].amin(0))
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
        validate_adjustontable_task_state_cfg(cfg)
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
        self.airborne_time_s = torch.zeros_like(self.object_clearance_m)
        self.post_lift_time_s = torch.zeros_like(self.object_clearance_m)
        self.first_contact_latched = torch.zeros_like(self.object_table_contacting)
        self._target_hand_scale = torch.tensor(
            HAND_REWARD_SCALE_RAD, dtype=dtype, device=env.device
        )
        self.target_rotation_error_rad = torch.zeros_like(self.target_position_error_m)
        self.target_hand_rms_error_rad = torch.zeros_like(self.target_position_error_m)
        self.target_hand_max_error_rad = torch.zeros_like(self.target_position_error_m)
        # exp/way-potential-20261122, the finger-node hand term (hand_nodes.py): this tick's node free ways W_k and link
        # rotations theta_k (N, NODE_COUNT), their maxima (the gates' worst node) and the five finger chains' rope values
        # D_f (N, 5; hand_rope.py, NaN for an invalid chain) - written at every _target_metrics from the simulated state
        # (the node kernel, the rope value's query and composition); the tables are loaded on first use (hand_node_way).
        self.target_node_way_m = torch.zeros(env.num_envs, NODE_COUNT, dtype=dtype, device=env.device)
        self.target_node_angle_rad = torch.zeros_like(self.target_node_way_m)
        self.target_node_way_max_m = torch.zeros_like(self.target_position_error_m)
        self.target_node_angle_max_rad = torch.zeros_like(self.target_position_error_m)
        # The same worst gate node over the target's validated reference fingers only (the reach row's fine witness: the
        # user 11-28, rows 0 and ref judge only the contact fingers; hand_nodes.py, the same launch).
        self.target_chain_value_m = torch.zeros(env.num_envs, 5, dtype=dtype, device=env.device)
        # Xc = max_f (D_f - S_f), the finger chains' largest rope detour excess (the rope value's composition launch,
        # hand_rope.py; a log).
        self.target_node_excess_max_m = torch.zeros_like(self.target_position_error_m)
        # The reference hand's approach angle [rad] (reference_depth.py; the two-way approach excess, the user 12-02),
        # the node term's per tick.
        self.target_approach_angle_rad = torch.zeros_like(self.target_position_error_m)
        # The reference hand's signed height h above the table top (the node term) and its EFFECTIVE depth D* (per
        # physics tick, after the clearance sample; reference_depth.effective_depth: the live depth D = max(0, -h) where
        # the palm is within the holding band, else max(D, D_s - 1 mm) with the seated depth D_s = max(0, gap - h), gap
        # the object's clearance): the critic's reach closeness (the user 11-30; since 12-02 no row and no reward reads
        # it, the start scan computes its own at the start pose).
        self.target_reference_height_m = torch.zeros_like(self.target_position_error_m)
        self.target_effective_depth_m = torch.zeros_like(self.target_position_error_m)
        # A native start's six values (palm position / rotation, the pads' worst way / angle - the INTERVAL_COLUMNS
        # order -, the effective depth and the object's clearance at the reset pose), staged by start_ladder and
        # published by the tracker reset after the ending episode's metrics (_reset_stage).
        self._start_values = torch.zeros(env.num_envs, 6, dtype=self.target_position_error_m.dtype, device=env.device)
        self._start_values_pending = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.hand_nodes = None
        # A failure to build the node term, raised by hand_node_way (inside the stage-2 setup agreement).
        self._hand_node_failure = None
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
        # The five distal pads' own limits of the current row (ladder.LadderTable, bound with the palm's by bind_row):
        # every pad's way and link rotation against them where the row's pad gate is on.
        self.episode_node_position_tolerance_m = torch.full_like(
            self.target_position_error_m, cfg.initial_position_tolerance_m)
        self.episode_node_rotation_tolerance_rad = torch.full_like(
            self.target_position_error_m, cfg.initial_rotation_tolerance_rad)
        self._initialize_discrete_episode_state()
        # The current row's flags (ladder.LadderRow): palm / pad / contact gates of its hold, the finger part's shape
        # half, the memory coupling, the recall and K, and the recall / K length l [m].
        flag = lambda: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # noqa: E731
        self.episode_palm_gate, self.episode_pad_gate, self.episode_contact_gate = flag(), flag(), flag()
        self.episode_shape, self.episode_coupled, self.episode_recall, self.episode_kept = flag(), flag(), flag(), flag()
        self.episode_recall_length_m = torch.zeros_like(self.target_position_error_m)
        self.goal_position_palm = torch.zeros(
            env.num_envs, 3, dtype=dtype, device=env.device
        )
        self.goal_rotation_vector_palm = torch.zeros_like(self.goal_position_palm)
        self.continuation_pool = None
        # Shaping flag: the final stage's contact shaping (the lift and strict rows). Completion flag: the success hold
        # needs reference-finger possession - the row's completion_contact (the final-hold row and later) or its contact
        # gate (LadderTable.contact_gate: the load-gated rows - row 0, the finger rows, arm A's 8.1 - and the final hold;
        # appendix R2 (2), the old success hold record accrues there only with reference S2, unchanged by the user's
        # 11-29 switch of their ladder gate to the hand's load).
        self.episode_contact_required = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.episode_completion_contact = torch.zeros_like(self.episode_contact_required)
        self.contact_memory = ContactMemory(env.num_envs, env.device, env.physics_dt)
        # The carry and the object's height target and error at every row, the qualification and the set-down edge at the
        # lift rows (lift.py); like the contact memory a plain object, not a pool column.
        self.lift = LiftState(
            env.num_envs, env.device, env.physics_dt,
            hold_steps=duration_to_physics_steps(cfg.final_certificate_hold_s, env.physics_dt),
            # The carry window's physics ticks (lift.LIFT_CARRY_WINDOW_S: 12 at 240 Hz).
            carry_ticks=duration_to_physics_steps(LIFT_CARRY_WINDOW_S, env.physics_dt),
            control_ticks=duration_to_physics_steps(env.step_dt, env.physics_dt),
            # The set-down edge's window (lift.SET_DOWN_WINDOW_S: 12 ticks).
            set_down_window=duration_to_physics_steps(SET_DOWN_WINDOW_S, env.physics_dt),
            # The return / drop charge's runs (lift.LIFT_EVENT_WINDOW_S: 12 ticks).
            event_ticks=duration_to_physics_steps(LIFT_EVENT_WINDOW_S, env.physics_dt))
        # The in-episode row ladder (ladder.py): the arm's layout from this configuration's final bounds (the palm's
        # 2 cm / 10 deg, the pads' 2 cm / 25 deg), the per-environment state and the device row table; bind_row writes
        # the current row's tensors. A hold row holds for the success hold's 0.2 s in whole control intervals (12 at
        # 60 Hz).
        layout = self._ladder_layout = ladder_layout(cfg.ladder_layout, self._course_tolerance_bounds)
        # The effective depth's constants (ladder.HOLDING_PALM_BAND's palm limits, the resting allowance; float32).
        self.effective_depth_constants = (*(f32(limit) for limit in holding_palm_band(self._course_tolerance_bounds)),
                                          f32(RESTING_ALLOWANCE_M))
        # Whether the shaping arm keeps layout R's support rule (best_progress.ARMS; arm B drops it, the user 11-30): off,
        # the object reads supported at every tick and at the start, so no row, hold, window or guidance waits on it.
        from .best_progress import ARMS

        self.support_rule = bool(ARMS[cfg.shaping_arm]["support_rule"])
        # The claw-back's signed balance S (rewards.FallClawback: the reward the episode earned since its start or restore,
        # arm B; 0 in the arms without the claw-back) - the critic's fall_clawback_context column.
        self.fall_clawback_balance = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self.ladder = LadderState(env.num_envs, env.device, duration_to_physics_steps(cfg.success_hold_s, env.step_dt),
                                  layout)
        if not self.support_rule:
            # Supported from the first observation on, not only from the first control boundary (Codex round 2).
            self.ladder.step_supported.fill_(True)
        self._ladder_table = layout.table(env.device)
        # The palm position metric (palm_points.py): None for the wrist's distance, the six-point m6 launch otherwise;
        # the wrist's distance is kept for the logs either way.
        self._palm_point_error = PalmPointError(env.device) if cfg.palm_points == "six" else None
        # The wrist's distance of the latest target metrics: the palm position error itself on the wrist arm (the same
        # buffer), its own buffer on the six-point arm.
        self.target_wrist_position_error_m = (self.target_position_error_m if self._palm_point_error is None
                                              else torch.zeros_like(self.target_position_error_m))
        # The six-point m6 of the latest target metrics on both arms (the continuation pool's fifth stored error and the
        # logs; the palm position error itself on the six-point arm - the same buffer -, its own launch on the wrist arm).
        self._palm_six_point_error = self._palm_point_error or PalmPointError(env.device)
        self.target_palm6_error_m = (self.target_position_error_m if self._palm_point_error is not None
                                     else torch.zeros_like(self.target_position_error_m))
        # The contact memory's coupling log (5.2; ladder.LadderState.coupling_counts): the previous boundary's q per
        # environment.
        self.memory_q_previous = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # A0's pad reach records (best_progress.py, the thumb pad's and the nearest other pad's hull distance; -1
        # pending), mirrored by the ledger at every control step and install: a continuation-pool column (a restore
        # keeps the donor's), -1 at every reset.
        self.pad_reach_best = torch.full((env.num_envs, 2), -1.0, dtype=torch.float32, device=env.device)
        # The control boundary tick's reference possession (the old band's success latch reads it at the event; the
        # fused event kernel, ladder_kernel.py), and the event's fused launches (built on first use).
        self.boundary_reference_possession = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # The fixed-final certificate at the latest event (_fixed_final at the boundary state with that step's reference
        # possession): the ended episode's value its episode metrics read - the reset event binds the next
        # episode's band first (plan B A15 (3)). Written every control step, like the ladder's ended snapshot.
        self.ended_fixed_final = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.ended_fixed_final_alt = torch.zeros_like(self.ended_fixed_final)
        self._fixed_ladder_kernel = None
        # The ladder's TensorBoard summaries (ladder.LadderEpisodeLog; the runner binds it with the logger, none
        # without one).
        self.ladder_log = None
        # The episodes' charged RETURNs / DROPs by phase (lift.LiftEventLog; bound by the runner like the ladder's log).
        self.lift_event_log = None
        # The best-so-far ledger (best_progress.py; a plain object, built by the first best-so-far reward term or the
        # critic's gap observation).
        self.best_progress = None
        # The FR3's arm and bracket bodies (arm_contacts.py, rows of the contact sensing): their table forces join the
        # hand's table safety.
        self.arm_contacts = ArmContactMonitor(self.contact_sensing)
        # The table force cost's per-tick excess and the step's mean over the hand and arm/bracket bodies' table forces
        # (table_force_cost.py; the reward term table_force_excess_cost, its log in the runner).
        self.table_force_excess = TableForceExcess(env.num_envs, env.device, cfg.table_force_excess_cap_n,
                                                   duration_to_physics_steps(env.step_dt, env.physics_dt),
                                                   cfg.hand_table_instant_limit_n)
        # The first 0.5 s of each native episode per start kind (start_window.py; the runner logs it): fed after every
        # physics tick's safety update with the forces the safety judged, closed at the resets before the safety's.
        # The held-up starts per physics bin and SAPG block (start choice v8).
        self.start_window = StartWindowLog(
            env.num_envs, env.device, window_ticks=duration_to_physics_steps(START_WINDOW_S, env.physics_dt),
            table_limit_n=cfg.hand_table_allowance_n, gravity=env.cfg.sim.gravity[2],
            check_ticks=duration_to_physics_steps(NOT_HELD_CHECK_S, env.physics_dt),
            run_ticks=duration_to_physics_steps(NOT_HELD_RUN_S, env.physics_dt), bins=START_BINS,
            blocks=policy_blocks(env))
        # The physics step's health counters (core/newton/solver_health.py; its startup event term is built with the
        # event manager, before this) read with the contact sensing's health.
        self.contact_sensing.health_sources.append(env.solver_health_source)
        # Its source of the start kinds and the pool plan: the reset event term (core/mdp/arm_reset.py ``start_kind``,
        # its ``continuation_pool``), built before the action terms - resolved here once.
        self._start_window_term = env.event_manager.get_term_cfg("reset_scene").func
        if not isinstance(getattr(self._start_window_term, "start_kind", None), torch.Tensor):
            raise ValueError("The start window reads the reset_scene term's start_kind (core/mdp/arm_reset.py), which "
                             f"{type(self._start_window_term).__name__} does not provide.")
        # The latest tick's contact direction (core/sensing/reference_direction.py): per finger the accepted load, the
        # direction score c_f and its validity - B3's direction-aware recall reads them (best_progress.py); stored with
        # every continuation snapshot (the restored recall baseline). Until 12-02 also the direction condition and the
        # same-side rule R derived from them (C0's; removed by the user).
        self.current_finger_loads_n = torch.zeros(env.num_envs, 5, dtype=dtype, device=env.device)
        self.current_direction_score = torch.zeros_like(self.current_finger_loads_n)
        self.current_direction_valid = torch.zeros(env.num_envs, 5, dtype=torch.bool, device=env.device)
        # exp/side-lift-20261115: the latest tick's side-realized fingers (the palmar walk's side test, every arm) -
        # stored with every continuation snapshot next to the direction data, so a stored state's gate counts the same
        # witnesses as the live one (state_codec.stored_possession).
        self.current_side_realized = torch.zeros(env.num_envs, 5, dtype=torch.bool, device=env.device)
        # A0's condition of the latest tick (layout T, the user 11-30): the thumb's distal pad and at least one other
        # finger's distal pad each carrying the possession threshold of accepted object load (the palmar walk's
        # pad_contacts).
        self.current_pad_pair = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def _make_lifecycle(self, env):
        cfg = self.cfg
        return AdjustOnTableLifecycle(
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
        )

    def _after_object_reset_state(self, env, dtype):
        # The tick's safety readers in one launch (safety_tick.py; the safety exists from here on).
        self._safety_tick = SafetyTick(self.contact_sensing, self.safety, self.table_force_excess, self.start_window,
                                       self.first_contact_latched, self.cfg.possession_finger_force_n)
        # One success-hold threshold per environment for every band (0.2 s; the lifecycle kernel reads it per row).
        self._final_hold_steps = duration_to_physics_steps(self.cfg.final_certificate_hold_s, self.lifecycle.physics_dt)
        self.lifecycle.success_hold_steps_by_env = torch.full(
            (env.num_envs,), self._final_hold_steps, dtype=torch.long, device=env.device)
        # Contact's critic progress against the final band (core/mdp/final_band_progress.py), every episode.
        cfg = self.cfg
        self.final_band_reference = FinalBandReference(
            env.num_envs, env.device, position_epsilon_m=cfg.final_position_tolerance_m,
            rotation_epsilon_rad=cfg.final_rotation_tolerance_rad,
            hand_rms_epsilon_rad=cfg.final_hand_rms_tolerance_rad,
            hand_joint_epsilon_rad=cfg.final_hand_joint_tolerance_rad, dtype=dtype,
            # The six-point arm's critic reads the target metrics' cached m6 (Codex round 3 item 3), never a recompute.
            palm_position_error=(lambda: self.target_palm6_error_m) if self._palm_point_error is not None else None,
        )
        # The critic's final-band hand progress reads the worst node (observations.FinalBandNodeProgress): its errors
        # at the episode's first valid tick.
        from .hand_nodes import FinalBandNodeReference

        self.final_band_nodes = FinalBandNodeReference(env.num_envs, env.device, dtype=dtype)

    def _reset_after_lifecycle(self, ids) -> None:
        self._bind_contact_references()
        # The rope field's noise of the new episodes (native starts and the pool's restores: before the episode's
        # first values, hand_rope.HandRopeField.reset).
        term = self._node_term()
        if term is not None:
            term.reset(ids, self.target_chain_value_m.shape[0])
        self.final_band_reference.reset(ids)
        self.final_band_nodes.reset(ids)
        # Before the safety's reset (TaskStateTracker.reset): the ended windows read its latches. The reset event has
        # written the new episodes' start kinds (exp/fr3-tablenear-20261126), object poses and pool plan.
        term = self._start_window_term
        pool = term.continuation_pool
        self.start_window.reset(ids, term.start_kind, None if pool is None else pool.kind,
                                self._asset.data.root_link_pose_w.torch, self._asset.data.body_mass.torch,
                                self.safety.severe_table_collision_latched, self.safety.excessive_object_contact_latched,
                                term.start_held_up, term.native_start_bin, self._env.policy_block_ids)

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
        fill_rows(self._reference_valid, env_ids, False)
        fill_rows(self._initial_pose_pending, env_ids, True)
        fill_rows(self._reference_lift_applied, env_ids, False)

    def _initialize_discrete_episode_state(self) -> None:
        template = self.episode_course_lambda
        self.episode_course_level = torch.ones_like(template, dtype=torch.long)
        self._reference_valid = torch.zeros_like(template, dtype=torch.bool)
        self._initial_pose_pending = torch.ones_like(template, dtype=torch.bool)
        self._reference_lift_applied = torch.zeros_like(template, dtype=torch.bool)
        self.episode_initial_position_error_m = torch.zeros_like(template)
        self.episode_initial_rotation_error_rad = torch.zeros_like(template)
        self.final_pose_eligible = torch.zeros_like(template, dtype=torch.bool)
        # The final bands at the OTHER palm metric (the wrist's on the six-point arm, m6 on the wrist arm) and its
        # fixed-final hold: the same-start dual criterion of the evaluation (Codex round 3 item 4), never a gate.
        self.final_pose_eligible_alt = torch.zeros_like(template, dtype=torch.bool)
        self.final_hold_steps_count_alt = torch.zeros_like(template, dtype=torch.long)
        self.target_metrics_valid = torch.zeros_like(template, dtype=torch.bool)
        self.final_hold_steps_count = torch.zeros_like(template, dtype=torch.long)
        self.target_hand_abs_error_rad = template.new_zeros(
            (template.numel(), len(self._course_tolerance_bounds.final_hand_joint_rad))
        )


    def hand_node_way(self):
        """The finger-node term (hand_nodes.HandNodeWay: its way tables, the rope field and the objects' signed
        distance) for the rank's targets (the reset's TargetSet and selected targets - stage 2: this rank's own, so
        only its objects load - their reference joints, palm poses and grasps), built once on first use (_node_term)
        from the configured node file, way tables, rope field and signed-distance file (env.actions.task_state.
        hand_node_way_table_path / hand_tip_way_table_path / hand_rope_field_path / hand_rope_sdf_path; required). A
        failure to build it - a target the rope field lacks, an object without a grid, a file that does not load -
        is raised here at every call: the runner's build_stage_runtime calls this inside the stage-2 setup agreement, so
        such a rank fails there together with every other rank. Its first use is earlier (the observation manager's
        probe and the environment's first reset read the node buffers through _node_term), where a failure is only
        recorded and the node buffers hold no values (NaN) until that agreement raises it."""
        term = self._node_term()
        if self._hand_node_failure is not None:
            raise self._hand_node_failure
        return term

    def _node_term(self):
        """The finger-node term, built on first use; None once building it failed (the failure kept for
        hand_node_way)."""
        if self.hand_nodes is None and self._hand_node_failure is None:
            try:
                self.hand_nodes = self._build_hand_node_way()
            except Exception as error:     # raised at the setup agreement (hand_node_way)
                self._hand_node_failure = error
        return self.hand_nodes

    def _build_hand_node_way(self):
        from manipulation.tasks.functional_grasping.core.targets.target_set import load as load_target_set

        from .hand_nodes import HandNodeWay, load_hand_nodes

        cfg = self.cfg
        paths = (cfg.hand_node_way_table_path, cfg.hand_tip_way_table_path, cfg.hand_rope_field_path,
                 cfg.hand_rope_sdf_path)
        if not all(paths):
            raise ValueError("The finger-node hand term needs env.actions.task_state.hand_node_way_table_path (the "
                             "PP / MP nodes' way table), hand_tip_way_table_path (the fingertip way table), "
                             "hand_rope_field_path (the rope field's directory) and hand_rope_sdf_path (the objects' "
                             "signed distance).")
        params = self._env.cfg.events.reset_scene.params
        target_set = load_target_set(params["target_set_path"])
        targets = list(target_set.select(params["selected_target_ids"]))
        term = HandNodeWay(load_hand_nodes(cfg.hand_nodes_path), *paths[:2], targets, target_set.grasp_ids(),
                           self._robot, self.target_position_error_m.device, *paths[2:], target_set.digest,
                           target_set.metadata.get("parent_digest"), detour_weight=cfg.hand_rope_detour_weight,
                           normalisation=cfg.hand_rope_normalisation,
                           node_excess_weight=cfg.hand_rope_node_excess_weight, noise_std=cfg.hand_rope_noise_std)
        rope, sdf = term.rope, term.sdf
        print(f"[INFO] Finger-node hand term: {len(targets)} targets x {NODE_COUNT} nodes, "
              f"{term.data.numel() / 1e6:.0f} M way cells from {cfg.hand_node_way_table_path} and "
              f"{cfg.hand_tip_way_table_path}; rope field {rope.checks['name']} ({rope.checks['steps']} steps, noise "
              f"{rope.checks['uses_noise']}, noise std {rope.noise_std}) of {rope.object_count} objects from {cfg.hand_rope_field_path}; their "
              f"signed distance {sdf.nbytes / 2 ** 20:.1f} MiB from {cfg.hand_rope_sdf_path}.")
        return term

    def _refresh_hand_nodes(self, rows: torch.Tensor | None = None) -> None:
        """This tick's node term of every environment (three launches: hand_nodes.hand_node_terms, the rope value's
        fused query and composition, hand_rope.py), or of the environments ``rows`` only (HandNodeWay.rows): W_k,
        theta_k, their maxima, the chain values D_f, Xc and the reference depth into the target_node_* /
        target_chain_value_m buffers. A term that could not be built (its failure raises at the setup agreement,
        hand_node_way) leaves no values: NaN."""
        term = self._node_term()
        if term is None:
            for buffer in (self.target_node_way_m, self.target_node_angle_rad, self.target_node_way_max_m,
                           self.target_node_angle_max_rad, self.target_chain_value_m,
                           self.target_node_excess_max_m, self.target_approach_angle_rad,
                           self.target_reference_height_m):
                buffer.fill_(float("nan"))
            return
        if rows is None:
            term(self)
        else:
            term.rows(self, rows)

    # -- the in-episode row ladder (ladder.py) ---------------------------------------------------------------------
    def start_ladder(self, env_ids: torch.Tensor, source, donor_h: torch.Tensor | None = None) -> None:
        """Start the ladder of the new episodes ``env_ids`` (M,) int64 after their last physics write (the native reset's
        joint and root writes, or a restore's write and forward), before their first observation; nothing is paid.

        A native start (``donor_h`` None; ``source`` START_SOURCE_NATIVE_*): h = h0 = its scanned row (ladder.start_top;
        the user 11-30, as T5 since 12-07: the start pose by forward kinematics, no contact report, no hold, unpaid -
        reachable, its effective reference depth D* within 5 mm, the highest B row its palm and pad bands meet or the
        switch A10 (ladder A passed), otherwise A0, whose confirmation passes the depth rows its interval meets) with
        A0's start window open (A0 held from the first interval on passes unpaid) and the episode's
        lift command H is drawn (lift.LiftState.draw_rise). A continuation-pool restore (``source`` START_SOURCE_POOL,
        ``donor_h`` (M,) int64 the frame's donor h, 0 .. the final-hold row): h = h0 = donor_h - every row the donor
        passed stays passed, unpaid (the donor's continuation, appendix R2 (3)); the window closed - and the stored H
        stays. Either way every hold count is 0, the height target and the actor's command are the robot base's height
        + H (lift.LiftState.bind_targets, robot_base_height_m) and the current row's tensors are bound (bind_row)."""
        ids = row_index(env_ids)
        table = self._ladder_table
        if donor_h is None:
            errors, valid = self.start_errors(ids)
            # The object's support at t = 0 (the one geometric test, table_support.object_supported: the centre over
            # the footprint minus the edge band, not below the top; the user 11-30); every start with the support rule
            # off.
            supported = object_supported_reference(self.object_centre_xy(ids), self.object_centre_height(ids))
            if not self.support_rule:
                supported = torch.ones_like(supported)
            self.ladder.start(ids, start_top(errors, valid, supported, table), source)
            # The critic's first observation reads the start pose's support (Codex round 4 on the sibling line, #3).
            self.ladder.step_supported[ids] = supported
            # The start's values are the first critic observation's (an observation may read them before any
            # refresh: with measured sensing the actor's goal error does not refresh the target cache - Codex PLAN_D code
            # review 2, item 1). Staged here and published by the tracker reset, after the ending episode's metrics
            # read the buffers (review 3, item 1). A restore refreshes them itself (continuation_pool runtime).
            self._start_values[ids] = errors.to(self._start_values.dtype)
            fill_rows(self._start_values_pending, ids, True)
            self.lift.draw_rise(ids)
        else:
            if not (isinstance(source, int) and source == START_SOURCE_POOL):
                raise ValueError("A start with a donor's h is a continuation-pool restore (START_SOURCE_POOL).")
            h0 = donor_h.to(self.ladder.h.device, torch.long)
            require((h0 >= 0) & (h0 <= table.final_hold_row), ValueError,
                    "A restore's donor h lies in 0 .. the final-hold row.")
            self.ladder.start(ids, h0, source)
            fill_rows(self._start_values_pending, ids, False)
            # The critic's first observation reads the restored pose's support (the one geometric test).
            restored = object_supported_reference(self.object_centre_xy(ids), self.object_centre_height(ids))
            self.ladder.step_supported[ids] = restored if self.support_rule else torch.ones_like(restored)
        # The height target and the actor's command: the episode's base height + H (the user 11-30).
        self.lift.bind_targets(ids, self.robot_base_height_m(ids))
        self.bind_row(ids)

    def start_errors(self, env_ids) -> tuple[torch.Tensor, torch.Tensor]:
        """(errors (M, 6), valid (M,)) of the current simulator state of ``env_ids``: the palm position error [m]
        (the palm_points metric) and rotation [rad] against the episode's target, the five distal pads' worst way [m]
        and angle [rad] (the INTERVAL_COLUMNS order), the reference hand's effective depth D* [m] (the start scan's) and
        the object's clearance [m] at this pose (one node-kernel launch over these rows, hand_nodes.HandNodeWay.
        gate_errors, for the reference hand's height h; the catalog hull's support for the clearance,
        object_clearance_now - the tracker's own clearance is zeroed at a reset; D* reference_depth.effective_depth of
        the live depth D = max(0, -h) and the seated depth D_s = max(0, clearance - h)), and the live-state validity with finite palm errors - the target metrics'
        quantities (their reference capture aside) from the link poses the simulator's getters give after a joint write
        (computed on access): the critic's first observation reads them. The torch steps keep the gathers, transforms
        and reductions; one launch evaluates the rest (start_kernel.START_TAIL: the live-state mask, m6 on the six-point
        arm, the clearance of these rows, the depths and the stack - the torch steps' bits)."""
        ids = row_index(env_ids)
        object_pose = self._asset.data.root_link_pose_w.torch[ids]
        body_pose = self._robot.data.body_link_pose_w.torch[ids]
        palm_pose = body_pose[:, self._grasp_palm_body_id]
        hand_q = select_joints(self._robot.data.joint_pos.torch, self, "_hand_joint_ids")[ids]
        palm_position_object, palm_quaternion_object = subtract_frame_transforms(
            object_pose[:, :3], object_pose[:, 3:7], palm_pose[:, :3], palm_pose[:, 3:7])
        target_position = self._final_target_palm_position_object[ids]
        target_quaternion = self._final_target_palm_quaternion_object[ids]
        rotation = quaternion_geodesic_error_rad(palm_quaternion_object, target_quaternion,
                                                 validate_quaternion_values=False)
        six = self._palm_point_error is not None
        # The wrist's distance (the wrist arm's palm position error; unread on the six-point arm, whose m6 the launch
        # evaluates).
        wrist = rotation if six else torch.linalg.vector_norm(palm_position_object - target_position, dim=-1)
        term = self._node_term()
        if term is None:                    # its failure raises at the setup agreement (hand_node_way): no values
            way = angle = height = torch.full_like(rotation, float("nan"))
        else:
            way, angle, height = term.gate_errors(
                self.episode_goal_index[ids], body_pose, object_pose, self._env.scene.env_origins[ids],
                self.cfg.table_surface_height_m)
        # The object's clearance of these rows (object_clearance_now's value per row): the catalog hull's lowest point
        # offset (the launch adds the origin's height and subtracts the table top), or a box object's clearance.
        origins = self._env.scene.env_origins
        catalog = self._object_catalog
        if catalog is not None:
            clearance = catalog.lowest_point_offset_rows(ids, object_pose[:, 3:7]).to(object_pose.dtype)
        else:
            clearance = box_table_clearance(object_pose, origins[ids, 2] + self.cfg.table_surface_height_m,
                                            self.cfg.cube_half_extents_m)
        launch, _, points = self._start_kernels()
        errors = torch.empty(len(ids), 6, dtype=object_pose.dtype, device=object_pose.device)
        valid = torch.empty(len(ids), dtype=torch.bool, device=object_pose.device)
        holding_position, holding_rotation, allowance = self.effective_depth_constants
        launch(len(ids), (
            object_pose, body_pose, self._grasp_palm_body_id, hand_q,
            torch.linalg.vector_norm(object_pose[:, 3:7], dim=-1), torch.linalg.vector_norm(palm_pose[:, 3:7], dim=-1),
            f32(0.001), wrist, palm_position_object, palm_quaternion_object, target_position, target_quaternion, points,
            int(six), rotation, way.to(object_pose.dtype), angle.to(object_pose.dtype), height.to(object_pose.dtype),
            int(catalog is not None), clearance, ids, origins, f32(self.cfg.table_surface_height_m), f32(1.0e-12),
            holding_position, holding_rotation, allowance, errors, valid))
        return errors, valid

    def _start_kernels(self):
        """(START_TAIL, BIND_ROW launches, the palm points) of the episode start (start_kernel.py), built at first
        use on the task state's device."""
        kernels = self.__dict__.get("_start_kernel_launches")
        if kernels is None:
            device = self.ladder.h.device
            kernels = self._start_kernel_launches = (
                KernelLaunch(START_TAIL, device), KernelLaunch(BIND_ROW, device),
                torch.tensor(PALM_POINTS_M, dtype=torch.float32, device=device))
        return kernels

    def effective_depth_of(self, position, rotation, live, seated) -> torch.Tensor:
        """D* (reference_depth.effective_depth_reference) of the palm errors ``position`` / ``rotation`` and the depths
        ``live`` / ``seated``: the holding band of ladder.HOLDING_PALM_BAND, the resting allowance."""
        holding_position, holding_rotation, allowance = self.effective_depth_constants
        holding = (position <= holding_position) & (rotation <= holding_rotation)
        return effective_depth_reference(live, seated, holding, allowance)

    def _palm_position_error(self, position, quaternion, target_position, target_quaternion) -> torch.Tensor:
        """The palm position error of the configured metric (palm_points.py): the wrist origin's distance, or m6."""
        if self._palm_point_error is None:
            return torch.linalg.vector_norm(position - target_position, dim=-1)
        return self._palm_point_error(position, quaternion, target_position, target_quaternion).to(position.dtype)

    # The current row's per-environment tensors and the LadderTable column each one binds (bind_row, _bind_switched;
    # ladder_kernel.py writes the same at a switch). The completion flag is bound separately (completion | contact
    # gate: the rows with the load or the S2 gate, LadderTable.contact_gate).
    _ROW_BINDINGS = (("episode_course_lambda", "level"), ("episode_position_tolerance_m", "position_m"),
                     ("episode_rotation_tolerance_rad", "rotation_rad"),
                     ("episode_node_position_tolerance_m", "node_position_m"),
                     ("episode_node_rotation_tolerance_rad", "node_rotation_rad"),
                     ("episode_recall_length_m", "recall_length_m"),
                     ("episode_palm_gate", "palm_gate"), ("episode_pad_gate", "pad_gate"),
                     ("episode_contact_gate", "contact_gate"), ("episode_shape", "shape"), ("episode_coupled", "coupled"),
                     ("episode_recall", "recall"), ("episode_kept", "kept"),
                     ("episode_contact_required", "contact_required"))

    def bind_row(self, env_ids) -> None:
        """Bind the current row min(h + 1, K) of ``env_ids``: its regime level (only final_stage_mask and the side
        witnesses read it), its id (episode_course_level), the palm and pad limits, the finger-part weights, the gates
        and guidance flags, the recall / K length, the contact flags and the lift's active / strict flags
        (ladder.LadderTable). One launch (start_kernel.BIND_ROW)."""
        ids = row_index(env_ids)
        table = self._ladder_table
        self._start_kernels()[1](len(ids), (
            ids, self.ladder.h, table.K, *(getattr(table, column) for _, column in self._ROW_BINDINGS),
            table.completion_contact, table.lift_active, table.lift_strict,
            *(getattr(self, name) for name, _ in self._ROW_BINDINGS), self.episode_course_level,
            self.episode_completion_contact, self.lift.active, self.lift.strict))

    def _bind_switched(self, switched: torch.Tensor) -> None:
        """bind_row for the environments whose row advanced at this boundary (``switched`` (N,) bool; masked writes over
        every environment, no host read)."""
        r = self.ladder.band - 1
        table = self._ladder_table
        for name, column in self._ROW_BINDINGS:
            buffer = getattr(self, name)
            buffer.copy_(torch.where(switched, getattr(table, column)[r].to(buffer.dtype), buffer))
        self.episode_course_level.copy_(torch.where(switched, r + 1, self.episode_course_level))
        self.episode_completion_contact.copy_(torch.where(switched, table.completion_contact[r] | table.contact_gate[r],
                                                          self.episode_completion_contact))
        lift = self.lift
        lift.active.copy_(torch.where(switched, table.lift_active[r], lift.active))
        lift.strict.copy_(torch.where(switched, table.lift_strict[r], lift.strict))

    def _ladder_inputs(self, failed: torch.Tensor, timeout: torch.Tensor) -> LadderStepInputs:
        """The event's inputs at this control boundary (the boundary physics tick has been taken: sync_latest): the
        control interval the physics ticks accumulated (_accumulate_interval) and the lift's interval verdict."""
        lift, ladder = self.lift, self.ladder
        return LadderStepInputs(
            interval_max=ladder.interval_max.clone(), interval_clear=ladder.interval_clear.clone(),
            interval_loaded=ladder.interval_loaded.clone(), interval_loaded_any=ladder.interval_loaded_any.clone(),
            interval_supported=ladder.interval_supported.clone(), interval_contact=ladder.interval_contact.clone(),
            interval_pads=ladder.interval_pads.clone(),
            interval_hold=lift.interval_hold.clone(), lift_active=lift.active.clone(), failed=failed,
            timeout=timeout, s2_qualified_seen=self.contact_memory.ever_qualified.clone(),
            s2_full=self.contact_memory.s2_run >= self.contact_memory.hold_ticks,
            possession=self.current_possession.clone())

    def _ladder_kernel(self):
        kernel = self._fixed_ladder_kernel
        if kernel is None and self._fused_tick_kernels:
            from .ladder_kernel import LadderKernel

            kernel = self._fixed_ladder_kernel = LadderKernel(self)
        return kernel

    def ladder_step(self) -> torch.Tensor:
        """The control boundary's ladder event (once per control step, env.common_step_counter; ladder.py, PLAN_D 2.3):
        read this step's failure and time-out bits (the termination terms before ``success``) and the lift's interval
        verdict, advance the ladder (advance_reference: the counting set's counts and the current lift row's cumulative
        count, the deepest completed row or a lift row and its payment), bind the new row where it advanced, start the
        lift where it confirmed B10 (lift.LiftState.start_lift), pay the rows' spread (LadderState.pay_holds), write
        the end-of-step snapshot of every
        environment and log the memory coupling on the bound row (_log_memory_coupling). Returns the final success (the
        strict row confirmed on this step without a failure; the success termination). Reading it again in the same
        step changes nothing. On CUDA two launches (ladder_kernel.py), else the torch steps - the same values. (Until
        11-28 it also re-anchored the actor's height command after C on the object height the actor observes.)"""
        ladder = self.ladder
        env = self._env
        step = int(env.common_step_counter)
        if ladder.last_step != step:
            ladder.last_step = step
            self.sync_latest()
            failed = failure_terminations(env).to(torch.bool)
            timeout = env.termination_manager.get_term("time_out").to(torch.bool).contiguous()
            # The step's interval maxima for the best-so-far frontier's first entry (the event restarts them).
            ladder.step_interval_max.copy_(ladder.interval_max)
            kernel = self._ladder_kernel()
            if kernel is not None and kernel.applies(failed, timeout):
                switched = kernel.step(failed, timeout)
            else:
                kernel = None
                switched = self._ladder_step_reference(failed, timeout)
            # The payment, every row's total spread over its hold steps (row 12's ladder.STRICT_ROW_TOTAL since 11-27,
            # every paid row since 12-07) on the state after the event: the rows' own counts (a lift row's cumulative
            # count since 12-11), all of them where the row is paid, none on a failure step.
            ladder.pay_holds(failed)
            # The ended-episode snapshot of the fixed-final certificate (A15 (3)): the boundary tick's reference
            # possession is the episode's own row's (the switch rebinds the level after it).
            self.ended_fixed_final.copy_(self._fixed_final(self.boundary_reference_possession))
            self.ended_fixed_final_alt.copy_(self._fixed_final(self.boundary_reference_possession, alt=True))
            if kernel is not None:
                kernel.coupling_log()
            else:
                self._log_memory_coupling()
        return ladder.step_final

    def _ladder_step_reference(self, failed: torch.Tensor, timeout: torch.Tensor) -> torch.Tensor:
        """ladder_step's torch steps (ladder_kernel.py's reference): the event, the row binding and the clocks; returns
        the switched mask (the row changed)."""
        ladder, table = self.ladder, self._ladder_table
        inputs = self._ladder_inputs(failed, timeout)
        event = advance_reference(ladder.h, ladder.c, ladder.confirmed_mask, ladder.paid_mask, inputs, table,
                                  ladder.hold_steps, ladder.contact_window, ladder.lift_streak)
        ladder.record(event, inputs, table, self.episode_goal_index, self._env.episode_length_buf)
        lift = self.lift
        switched = ladder.step_delta_paid > 0
        lifting = lift.active.clone()
        self._bind_switched(switched)
        # B10's confirmation (a lift row bound from below: h reached the final-hold row, no failure) starts the lift: the
        # rise T - z_obj and the tilt reference at this boundary (lift.LiftState.start_lift). Until 12-02 the success-
        # hold clock restarted here for C0's own 0.2 s.
        palm = self._robot.data.body_link_pose_w.torch[:, self._grasp_palm_body_id]
        lift.start_lift(lift.active & ~lifting, self.lift_object_height_m, palm[:, 3:7])
        return switched

    def _log_memory_coupling(self) -> None:
        """The contact memory's coupling log of this boundary (plan C 5.2; ladder_kernel._memory_coupling_log), after the
        row binding: on the coupled rows (the bound row's flag; Codex PLAN_D code review 1, item 4) the q gains and
        losses since the previous boundary and the rows paid at those boundaries; then the previous q."""
        q, previous = self.contact_memory.qualified, self.memory_q_previous
        coupled = self.episode_coupled
        gained, lost = coupled & q & ~previous, coupled & ~q & previous
        paid = self.ladder.step_fresh_paid.to(torch.float64)
        values = torch.stack((gained.double(), lost.double(), torch.where(gained, paid, 0.0),
                              torch.where(lost, paid, 0.0)), -1)
        self.ladder.coupling += values
        previous.copy_(q)

    def require_reference_fingers(self) -> None:
        """PLAN_D D3: refuse a run whose selected targets lack POSSESSION_MIN_FINGERS validated reference fingers - the
        final hold's S2 gate (and the success after it) counts them, and reference possession falls back to physical
        S2 for an uncovered target (core/task_state/tracker.reference_possession_of). Once at start-up (one host read;
        contract.validate_adjustontable_training_configuration)."""
        params = self._env.cfg.events.reset_scene.params
        table, mask = reference_finger_table(self)
        ids = torch.tensor(list(params["selected_target_ids"]), dtype=torch.long, device=mask.device)
        slots, covered = table.slots(ids)
        short = ~covered | (mask[slots].sum(-1) < POSSESSION_MIN_FINGERS)
        if bool(short.any()):
            missing = ids[short].tolist()
            raise ValueError(f"{len(missing)} selected targets have fewer than {POSSESSION_MIN_FINGERS} validated "
                             f"reference fingers (the ladder's S2 gate needs them): {missing[:8]}")

    def refresh_target_cache(self, env_ids=None) -> None:
        """The target cache at the current state: every environment (the observation pass, after which the ledger's
        seed reads it), or only the environments ``env_ids`` (a restore: the rows its ladder start, seated depth and
        ledger install read before the observation pass refreshes every row; on CUDA the other rows stay as they are,
        and the ledger's cache flag is the observation pass's)."""
        if env_ids is not None:
            self._target_metrics(row_index(env_ids))
            return
        self._target_metrics()
        if self.best_progress is not None:
            self.best_progress.cache_refreshed()

    def refresh_seated(self, env_ids) -> None:
        """A restore's object clearance and the reference hand's effective depth D* at the restored pose (after its
        forward and refresh_target_cache, so the reference hand's height h is the pose's): the tick buffers that the
        critic's first observation reads before the episode's first physics tick (a native start publishes its staged
        values instead, _reset_stage). The clearance of the restored rows only (object_clearance_now's value per row: the
        catalog hull's support on these rows, one launch on CUDA); no host read."""
        ids = row_index(env_ids)
        pose = self._asset.data.root_link_pose_w.torch[ids]
        table_z = self._env.scene.env_origins[ids, 2] + self.cfg.table_surface_height_m
        catalog = self._object_catalog
        clearance = (hull_table_clearance(pose, table_z, catalog, rows=ids) if catalog is not None
                     else box_table_clearance(pose, table_z, self.cfg.cube_half_extents_m))
        self.object_clearance_m[ids] = clearance
        height = self.target_reference_height_m[ids]
        self.target_effective_depth_m[ids] = self.effective_depth_of(
            self.target_position_error_m[ids], self.target_rotation_error_rad[ids], live_depth_reference(height),
            seated_depth_reference(clearance, height))

    def _target_metrics_kernel(self):
        kernel = self._fixed_target_metrics_kernel
        if kernel is None and self._fused_tick_kernels and self.final_pose_eligible.is_cuda:
            from .target_metrics_kernel import TargetMetricsKernel

            kernel = self._fixed_target_metrics_kernel = TargetMetricsKernel(self)
        return kernel


    def _update_fixed_final_hold(self, retaining_object, height_ready) -> None:
        """The fixed final hold's tick count at the configured palm metric and at the other one (the dual criterion); the
        hand side may touch the table (the user 11-26: no hold judges it)."""
        candidate = (
            self.lifecycle.prelift_latched
            & retaining_object
            & height_ready
            & ~self.lifecycle.drop_latched
            & ~self.safety.severe_table_collision_latched
            & ~self.safety.excessive_object_contact_latched
        )
        for count, eligible in ((self.final_hold_steps_count, self.final_pose_eligible),
                                (self.final_hold_steps_count_alt, self.final_pose_eligible_alt)):
            count.copy_(torch.where(candidate & eligible, count + 1, torch.zeros_like(count)))

    def _success_support(self) -> torch.Tensor:
        # A completion that needs contact needs reference-finger possession (gates v2; the final-hold row and later, and
        # the contact rows: episode_completion_contact). The hand side's table contact is no condition (the user 11-26).
        return self.current_reference_possession | ~self.episode_completion_contact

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

    def _fixed_final(self, reference_possession: torch.Tensor, alt: bool = False) -> torch.Tensor:
        """The fixed-final certificate with the given reference possession: the final hold's count, the final bands, no
        drop or overload (the hand side may touch the table: the user 11-26); ``alt`` at the other palm metric (the dual
        criterion)."""
        count, final = ((self.final_hold_steps_count_alt, self.final_pose_eligible_alt) if alt
                        else (self.final_hold_steps_count, self.final_pose_eligible))
        eligible = (
            (count >= self._final_hold_steps)
            & final
            & ~self.lifecycle.drop_latched
            & ~self.safety.severe_table_collision_latched
            & ~self.safety.excessive_object_contact_latched
        )
        eligible &= reference_possession
        return eligible

    def _target_metrics(self, rows: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(quality, bounded penalty cost, eligible) of the current state, the tracker's target buffers written: every
        environment, or on CUDA only the environments ``rows`` (M,) int64 (the node term and the launch over those
        rows; only those rows of the returned tensors are written). The torch steps evaluate every environment."""
        hand_q = select_joints(
            self._robot.data.joint_pos.torch, self, "_hand_joint_ids"
        )
        kernel = self._target_metrics_kernel()
        if kernel is not None and kernel.applies(hand_q):
            # This state's finger nodes, then one launch (target_metrics_kernel.py: the steps below, the episode's
            # first valid state captured in it).
            self._refresh_hand_nodes(rows)
            return kernel(hand_q, rows)
        object_pose_w = self._asset.data.root_link_pose_w.torch
        palm_pose_w = self._robot.data.body_link_pose_w.torch[
            :, self._grasp_palm_body_id
        ]
        target_position = self._final_target_palm_position_object
        target_quaternion = self._final_target_palm_quaternion_object
        target_hand_q = self._final_target_hand_q
        object_quaternion_norm = torch.linalg.vector_norm(object_pose_w[:, 3:7], dim=-1)
        palm_quaternion_norm = torch.linalg.vector_norm(palm_pose_w[:, 3:7], dim=-1)
        live_state_valid = _live_state_valid(
            object_pose_w, palm_pose_w, hand_q, object_quaternion_norm, palm_quaternion_norm)
        palm_position_object, palm_quaternion_object = subtract_frame_transforms(
            object_pose_w[:, :3],
            object_pose_w[:, 3:7],
            palm_pose_w[:, :3],
            palm_pose_w[:, 3:7],
        )
        # The episode's first valid state (device-side: no host flag).
        initial_position = self._palm_position_error(palm_position_object, palm_quaternion_object,
                                                     target_position, target_quaternion)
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
        # The episode's first valid state is captured (its start errors above; the bands read the course's constant
        # references, so nothing else binds here - until 11-24 the per-episode reference errors, always 0.2 m / pi).
        self._reference_valid |= ready
        self._initial_pose_pending &= ~ready
        # The finger nodes of this state.
        self._refresh_hand_nodes()
        # The palm position errors (palm_points.py): the wrist's distance, and m6 (one launch; the six-point arm's target
        # quality reads it).
        wrist_error = torch.linalg.vector_norm(palm_position_object - target_position, dim=-1)
        six_error = self._palm_six_point_error(palm_position_object, palm_quaternion_object, target_position,
                                               target_quaternion)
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
            position_error_m=six_error if self._palm_point_error is not None else None,
        )
        # The configured metric is the gates' position, the other one the alternative final eligibility.
        six_error = six_error.to(wrist_error.dtype)
        position_error, other_error = ((six_error, wrist_error) if self._palm_point_error is not None
                                       else (wrist_error, six_error))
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
        # The hand gate of the rows with the pad gate (plan C): every gate node (the five distal pads,
        # hand_nodes.HAND_GATE_SEGMENTS) within the row's pad limits - the worst gate node's free way within the pad way
        # limit and its link rotation within the pad angle limit (NaN fails); the palm gate likewise where the row has
        # it. A row without a gate does not judge that part.
        way, angle = self.target_node_way_max_m, self.target_node_angle_max_rad
        hand_eligible = ~self.episode_pad_gate | ((way <= self.episode_node_position_tolerance_m)
                                                  & (angle <= self.episode_node_rotation_tolerance_rad))
        bounds = self._course_tolerance_bounds
        final_hand = (way <= bounds.final_node_position_m) & (angle <= bounds.final_node_rotation_rad)
        self.final_pose_eligible.copy_(
            finite
            & (position_error <= bounds.final_position_m)
            & (rotation_error <= bounds.final_rotation_rad)
            & final_hand
        )
        self.final_pose_eligible_alt.copy_(finite & torch.isfinite(other_error)
                                           & (other_error <= bounds.final_position_m)
                                           & (rotation_error <= bounds.final_rotation_rad) & final_hand)
        finite &= self._reference_valid
        # The full validity of this state's target metrics (the ladder's geometric bands read it; ladder.py).
        self.target_metrics_valid.copy_(finite)
        palm_eligible = ~self.episode_palm_gate | ((position_error <= self.episode_position_tolerance_m)
                                                   & (rotation_error <= self.episode_rotation_tolerance_rad))
        # The lift and strict rows bind the final bands (ladder.final_row; until 12-02 C0's preparation bands, the same
        # numbers, overrode them there).
        eligible = finite & palm_eligible & hand_eligible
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
        self.target_wrist_position_error_m.copy_(wrist_error)
        self.target_palm6_error_m.copy_(six_error)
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

    def _tick(self, sample):
        # Physical S2 drives the contact memory and the lifecycle; only the lifecycle's contact-required
        # success hold takes reference-finger possession (gates v2; the signature was sampled this tick). Until 12-02
        # from the band 11 on that possession also carried the direction condition and, before C, the same-side rule
        # (C0's; removed by the user).
        self._sample_contact_directions()
        # This tick's reference possession, read by the success gates below: its inputs (the
        # contact signature, the side-realized fingers just sampled, the band's level, the goal, physical S2) do not
        # change until the tick ends, so it is counted once and every read in the tick takes it
        # (current_reference_possession).
        self._tick_reference_possession, self._tick_identity_possession = self._tick_reference_possession_now()
        if getattr(self, "_endpoint_sample", False):
            self.boundary_reference_possession.copy_(self._tick_reference_possession)
        try:
            self._tick_after_contact(sample)
        finally:
            self._tick_reference_possession = None
            self._tick_identity_possession = None

    def _tick_reference_possession_now(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(reference_possession_at(episode_course_lambda), the identity-witness possession) of the latest physics tick:
        on CUDA one launch for both (tick_kernel.TickKernels.reference_possession), else the torch steps - the same bits
        either way. The identity one is the final hold's interval S2 and the contact-gated rows' old hold record
        (whatever possession_semantics; Codex round 3 item 5)."""
        kernels = self._tick_kernels()
        if kernels is not None and kernels.reference_possession_applies():
            return kernels.reference_possession()
        return (self.reference_possession_at(self.episode_course_lambda),
                self.reference_possession_of(self.current_contact_signature, self.episode_goal_index,
                                             self.current_possession))

    @property
    def current_identity_possession(self) -> torch.Tensor:
        """The identity-witness reference possession (the loaded validated fingers) of the latest physics tick: the
        tick's value inside a tick, else computed."""
        memo = self._tick_identity_possession
        if memo is not None:
            return memo
        return self.reference_possession_of(self.current_contact_signature, self.episode_goal_index,
                                            self.current_possession)

    def _tick_kernels(self):
        kernels = self._fixed_tick_kernels
        if kernels is None and self._fused_tick_kernels and self.post_lift_time_s.is_cuda:
            from .tick_kernel import TickKernels

            kernels = self._fixed_tick_kernels = TickKernels(self)
        return kernels

    def _fused_tick_after_contact(self, kernels, sample, possession, identity_possession) -> None:
        """The steps of _tick_after_contact with its small per-environment steps fused (tick_kernel.py): the same
        values in the same order (the dead intermediate values of the torch steps are not formed)."""
        reference = sample.reference
        success_gate = kernels.prologue(identity_possession, possession, self.current_identity_possession)
        target_quality, target_cost, target_pose_eligible = self._target_metrics()
        self._sample_object_clearance()
        inputs = kernels.support(reference.position_error_m)
        self.lifecycle.update(
            establishing_grasp=possession, retaining_object=possession,
            pose_within_tolerance=reference.pose_within_tolerance, halted=inputs["halted"],
            thumb_touching=sample.thumb_touching, other_finger_touching=sample.other_finger_touching,
            far_from_reference=inputs["far_from_reference"], contact_pose_quality=reference.contact_pose_quality,
            lift_pose_quality=reference.lift_pose_quality, terminal_pose_quality=reference.lift_pose_quality,
            lift_progress_quality=inputs["lift_progress_quality"],
            position_approach_quality=reference.position_approach_quality,
            pose_approach_quality=reference.pose_approach_quality, pose_reference_cost=reference.pose_reference_cost,
            target_quality=target_quality, target_cost=target_cost, hand_quality=self.hand_quality,
            hand_cost=inputs["hand_cost"], post_lift_clearance_cost=inputs["post_lift_clearance_cost"],
            target_pose_eligible=target_pose_eligible, target_height_ready=inputs["target_height_ready"],
            prelift_ready=self.prelift_airborne_ready, object_table_cost_rate=inputs["object_table_cost_rate"],
            contact_required=self.episode_completion_contact,
            success_possession=success_gate,
        )
        kernels.fixed_final_hold(possession, self.current_identity_possession)
        self._update_lift(possession)

    def _tick_after_contact(self, sample):
        possession = sample.possession
        identity_possession = self.current_reference_possession
        kernels = self._tick_kernels()
        if kernels is not None and kernels.applies(identity_possession, possession, sample.reference.position_error_m):
            self._fused_tick_after_contact(kernels, sample, possession, identity_possession)
            return
        # The contact rows' old hold record reads identity S2 (Codex round 3 item 5), the other rows the gate's witnesses.
        success_gate = torch.where(self.episode_contact_gate, self.current_identity_possession, identity_possession)
        # This tick's S2 and safety are sampled; the memory precedes this tick's potential. It runs at every row through
        # the whole episode (plan C 5.2: observed from row 0 on).
        self.contact_memory.update(
            s2=possession,
            safe=~(self.safety.severe_table_collision_latched | self.safety.excessive_object_contact_latched),
            running=~self.lifecycle.drop_latched)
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
        self._sample_object_clearance()
        target_height_ready = self.airborne_ready
        prelift_ready = self.prelift_airborne_ready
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
        target_height_ready = torch.ones_like(target_height_ready)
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
            contact_required=self.episode_completion_contact,
            success_possession=success_gate,
        )
        self._update_fixed_final_hold(possession, target_height_ready)
        self._accumulate_interval()
        self._update_lift(possession)

    def _accumulate_interval(self) -> None:
        """This physics tick's part of the ladder's control interval (ladder.LadderState.accumulate; the fused tick's
        fixed-final-hold launch writes the same): the tick's four target errors, their validity, the overload latches,
        the tick's hand load (the largest hand body object force - object_safety.py's reading - at the possession
        threshold: the load-gated rows, the user 11-29), the object's support (table_support.object_supported,
        geometric; layout R), its centre not below the top (the out-of-bounds fall rule), the tick's identity-witness
        reference possession (B0's and the final hold's S2 whatever possession_semantics) and its thumb-pad pair (A0's
        condition). Only a real tick counts - refresh_target_cache (observations, restores) does not. First the tick's
        effective depth D* (the depth rows' and the switch's interval column, the critic's reach closeness) from its
        live depth D and its seated depth D_s (the object's clearance sampled after the node term's h)."""
        self.target_effective_depth_m.copy_(self.effective_depth_of(
            self.target_position_error_m, self.target_rotation_error_rad,
            live_depth_reference(self.target_reference_height_m),
            seated_depth_reference(self.object_clearance_m, self.target_reference_height_m)))
        safety = self.safety
        loaded = safety.hand_object_peak_n >= self.cfg.possession_finger_force_n
        height = self.object_centre_height()
        geometric = object_supported_reference(self.object_centre_xy(), height)
        supported = geometric if self.support_rule else torch.ones_like(geometric)
        # The centre not more than SUPPORT_BELOW_TOP_M under the top (the out-of-bounds fall rule at every tick).
        above = height >= -SUPPORT_F32[4]
        self.ladder.accumulate(
            torch.stack((self.target_position_error_m, self.target_rotation_error_rad, self.target_node_way_max_m,
                         self.target_node_angle_max_rad, self.target_effective_depth_m), -1),
            self.target_metrics_valid,
            safety.severe_table_collision_latched | safety.excessive_object_contact_latched,
            loaded, self.current_identity_possession, supported, self.current_pad_pair, above)

    def robot_base_height_m(self, env_ids) -> torch.Tensor:
        """(M,) the robot base's (fr3_link0, the articulation's root) world height [m] after the start's write - the
        table-height draw moves it by -dh (core/mdp/arm_reset.py), a restore writes the stored episode's: the anchor of
        the lift target T (lift.LiftState.bind_targets)."""
        return self._robot.data.root_link_pose_w.torch[env_ids, 2]

    def object_centre_height(self, env_ids=None) -> torch.Tensor:
        """(N,) or (M,) the object's centre - its root link origin - height above the table top [m] (the support and the
        out-of-bounds fall rule, table_support.py)."""
        ids = slice(None) if env_ids is None else env_ids
        return ((self._asset.data.root_link_pose_w.torch[ids, 2] - self._env.scene.env_origins[ids, 2])
                - f32(self.cfg.table_surface_height_m))

    def object_centre_xy(self, env_ids=None) -> torch.Tensor:
        """(N, 2) or (M, 2) the object's centre - its root link origin - relative to the environment origins (the
        support's footprint test, table_support.py)."""
        ids = slice(None) if env_ids is None else env_ids
        return (self._asset.data.root_link_pose_w.torch[ids, :2] - self._env.scene.env_origins[ids, :2])

    def _record_episode_metrics(self, ids, counted: torch.Tensor) -> None:
        """The ending episodes' metrics (of the episodes ``counted``): the fused launches (episode_metrics_kernel.py,
        the mask on the device) where they apply - the training layout with the runner's per-target accumulator -, the
        torch steps otherwise."""
        kernel = self._fixed_episode_metrics_kernel
        if kernel is None and self._fused_tick_kernels and self.final_pose_eligible.is_cuda:
            from .episode_metrics_kernel import EpisodeMetricsKernel

            kernel = self._fixed_episode_metrics_kernel = EpisodeMetricsKernel(self)
        if kernel is not None and kernel.applies(ids):
            kernel(ids, counted)
            return
        super()._record_episode_metrics(ids, counted)

    def _ended_out_of_bounds(self, ids) -> torch.Tensor:
        """Episodes ending now by the object_out_of_bounds termination. The tracker's reset (the action manager's,
        inside the env's reset) runs after this step's terminations, so the term still holds the ending. Until 11-10
        the out-of-bounds metrics read a tracker flag nothing ever set (always 0, also in the per-target
        Safety/out_of_bounds_rate)."""
        manager = getattr(self._env, "termination_manager", None)
        if manager is None or "object_out_of_bounds" not in manager.active_terms:
            return torch.zeros_like(self.object_table_contacting[ids])
        return manager.get_term("object_out_of_bounds")[ids].to(torch.bool)

    def _stage_episode_metrics(self, ids, metrics):
        out_of_bounds = self._ended_out_of_bounds(ids)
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
        metrics["Metrics/grasp/final_certificate_success_rate"] = (
            self.ended_fixed_final[ids].float().mean()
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
        # The finger-node hand term at the ending (hand_nodes.py): the worst node's way and angle, H.
        metrics["Metrics/grasp/target_node_way_max_m"] = self.target_node_way_max_m[ids].mean()
        metrics["Metrics/grasp/target_node_angle_max_rad"] = self.target_node_angle_max_rad[ids].mean()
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
        metrics["Metrics/object_out_of_bounds_rate"] = out_of_bounds.float().mean()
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
            # The wrist's distance (the six-point arm's position error is m6; on the wrist arm the same value).
            "wrist_position_error_m": self.target_wrist_position_error_m[ids],
            "palm6_position_error_m": self.target_palm6_error_m[ids],
            "rotation_error_rad": self.target_rotation_error_rad[ids],
            "hand_rms_error_rad": self.target_hand_rms_error_rad[ids],
            "hand_max_error_rad": self.target_hand_max_error_rad[ids],
            # The finger-node hand term at the ending: the worst node's way / angle (the gate's), the mean way, the
            # chains' mean and largest rope value.
            "node_way_max_m": self.target_node_way_max_m[ids],
            "node_angle_max_rad": self.target_node_angle_max_rad[ids],
            "node_way_mean_m": self.target_node_way_m[ids].mean(-1),
            "chain_value_mean_m": self.target_chain_value_m[ids].mean(-1),
            "chain_value_max_m": self.target_chain_value_m[ids].amax(-1),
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
            "out_of_bounds_rate": out_of_bounds,
            "drop_and_out_of_bounds_rate": self.lifecycle.drop_latched[ids] & out_of_bounds,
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
        # The best-so-far shaping's payments of the episode per reward term (best_progress.py).
        if self.best_progress is not None:
            target_values.update(self.best_progress.episode_values(ids))
            # The record resets' reopened slack (best_progress.ResetSlackLog, bound by the runner).
            if self.best_progress.slack_log is not None:
                self.best_progress.slack_log.add(row_index(ids))
        # The episode's start errors (captured at its first valid state; not rebound before this reset's report).
        target_values["initial_position_error_m"] = self.episode_initial_position_error_m[ids]
        target_values["initial_rotation_error_rad"] = self.episode_initial_rotation_error_rad[ids]
        # Lift and drop bookkeeping is shared internally; it is not an AdjustOnTable milestone.
        irrelevant = ("prelift", "post_lift", "postcert", "airborne", "best_lift", "drop_")
        for name in tuple(metrics):
            if any(word in name for word in irrelevant):
                metrics.pop(name)
        target_values = {name: value for name, value in target_values.items()
                         if not any(word in name for word in irrelevant)}
        # The ending episode's final success: band 12 acknowledged without a failure on its last step (the success
        # termination; the ladder's snapshot).
        ended_success = self.ladder.ended_final[ids]
        target_values["success_rate"] = ended_success
        target_values["final_certificate_success_rate"] = self.ended_fixed_final[ids]
        # The same-start dual criterion (Codex round 3 item 4): the fixed-final certificate at each palm metric.
        metric, other = ("six", "wrist") if self._palm_point_error is not None else ("wrist", "six")
        target_values[f"final_certificate_{metric}_success_rate"] = self.ended_fixed_final[ids]
        target_values[f"final_certificate_{other}_success_rate"] = self.ended_fixed_final_alt[ids]
        # The lift (lift.py), of the episode that just ended: shares over all its target's episodes; times and rises are
        # 0 where the event did not happen (divide by the matching share). The contiguous diagnostic is the lift rows';
        # the carry, the lift-off and the height every row's.
        lift = self.lift
        if self.lift_event_log is not None:
            self.lift_event_log.add(row_index(ids))
        # The episode confirmed B10 (the ladder's snapshot: the reset has already bound the next episode's band).
        lifted = self.ladder.ended_h[ids] >= self._ladder_table.final_hold_row
        success = ended_success
        # The ended episode's last tick (the reset has rebound the object and the target for the next one).
        object_error = lift.height_error[ids]
        target_values.update({
            "lift_episode_rate": lifted,
            # The endpoint's pose / hand at the final bands.
            "final_bands_at_end_rate": self.final_pose_eligible[ids],
            # Every stage: the episode's first carry (the object off the table, held through the carry window).
            "lift_off_rate": lift.lifted_off[ids],
            "lift_success_rate": success,
            "lift_no_success_rate": lifted & ~success,
            # The final stage's rise dH above the grasp height (every episode draws one; only the final stage's hold
            # requires it).
            "lift_commanded_rise_m": torch.where(lifted, lift.episode_step_rise[ids],
                                                 torch.zeros_like(lift.episode_step_rise[ids])),
            # Every episode: the held object off the table through the carry window at the end.
            "lift_off_table_at_end_rate": lift.off_table_steps[ids] >= lift.carry_ticks,
            "lift_carried_share_at_end": lift.carried_share[ids],
            "lift_best_rise_m": lift.best_rise[ids],
            # The object centre's height error |z_obj - T| [m] at the ending tick (best_progress.py's quantity).
            "lift_height_error_at_end_m": lift.height_error[ids],
            # The old contiguous judge (the user 12-11, a diagnostic): the success with row 12's 12 qualifying intervals
            # consecutive.
            "lift_contiguous_success_rate": self.ladder.ended_final_contiguous[ids],
            # The episode's charged RETURNs and DROPs by phase (lift.py's return / drop charge; the user 12-07).
            **{f"lift_{name}": lift.events[ids, column] for column, name in enumerate(LIFT_EVENT_COLUMNS)},
            # B10's confirmation time and the success's time after it (0 where it did not happen).
            "lift_start_time_s": torch.where(lifted, lift.start_time_s[ids], torch.zeros_like(lift.time_s[ids])),
            "lift_success_after_start_s": torch.where(
                success & lifted, lift.time_s[ids] - lift.start_time_s[ids], torch.zeros_like(lift.time_s[ids])),
            "lift_max_tilt_rad": lift.max_tilt_rad[ids],
            # The end against the episode's height target (row 12's window needs it within the band): the object
            # centre's |z_obj - T| (PLAN_D addendum B 2); 0 before B10's confirmation.
            "lift_height_error_at_end_m": torch.where(lifted, object_error, torch.zeros_like(object_error)),
            "lift_height_band_at_end_rate": lifted & (object_error <= LIFT_HEIGHT_BAND_M),
        })
        # The final stage's episodes (every episode draws a height since 11-20): success by height band = success share /
        # episode share.
        rise = lift.episode_step_rise[ids]
        for name, low, high in LIFT_RISE_BANDS_M:
            band = (rise > low) & (rise <= high) & lifted
            target_values[f"lift_rise_{name}_episode_rate"] = band
            target_values[f"lift_rise_{name}_success_rate"] = band & success
        # exp/side-lift-20261115: the side-realized witnesses at the ending, every arm and stage (shares over the
        # target's episodes; fingers without reference rows read 0): per finger side-realized, two side-realized
        # reference fingers, a reference finger loaded on the wrong side.
        realized, wrong = (value[ids] for value in self.current_reference_side_loads)
        for finger, name in enumerate(FINGER_NAMES):
            target_values[f"side_realized_{name}_rate"] = realized[:, finger]
        target_values["side_two_witness_rate"] = realized.sum(-1) >= POSSESSION_MIN_FINGERS
        target_values["side_wrong_side_loaded_rate"] = wrong.any(-1)
        target_values["episode_steps"] = self._env.episode_length_buf[ids].to(
            torch.float32
        )
        # The ladder of the ended episode (ladder.EPISODE_METRIC_FIELDS, from the end-of-step snapshot: the reset event has
        # already started the next episode's ladder), and its summaries.
        target_values.update(self.ladder.episode_metrics(ids))
        if self.ladder_log is not None:
            self.ladder_log.add(row_index(ids))
        target_values = {
            name: value.to(torch.float32) if value.dtype == torch.bool else value
            for name, value in target_values.items()
        }
        per_target = (self._episode_metrics_goal_index[ids], target_values)
        return per_target

    def _reset_rows(self) -> list:
        """The stage's row fills of every reset and restore (the pool never stores the memory, the lift, the H
        samples or the logs: every window starts again from fresh physics); the best-so-far ledger pending until the
        episode's first values (a restore installs them after this reset); the course state. The palm errors staged
        by the episode start are published by _reset_stage after these fills."""
        best = [] if self.best_progress is None else self.best_progress.reset_rows()
        return [
            *self.contact_memory.reset_rows(), (self.memory_q_previous, False), (self.fall_clawback_balance, 0.0),
            *best, *self.lift.reset_rows(),
            *((getattr(self, name), 0) for name in (
                "current_finger_loads_n", "current_direction_score", "current_direction_valid",
                "current_side_realized", "current_pad_pair", "object_table_contact_after_prelift_time_s",
                "airborne_time_s", "post_lift_time_s", "post_lift_object_table_contact",
                "post_lift_hand_table_contact", "_reference_lift_applied", "first_contact_latched")),
            (self.pad_reach_best, -1.0),
            *((getattr(self, name), 0.0) for name in (
                "target_hand_rms_error_rad", "target_hand_max_error_rad", "target_hand_abs_error_rad",
                "target_node_way_m", "target_node_angle_rad", "target_chain_value_m", "target_quality",
                "target_cost", "hand_quality", "hand_cost", "goal_position_palm", "goal_rotation_vector_palm")),
            (self.final_hold_steps_count, 0), (self.final_hold_steps_count_alt, 0), (self.final_pose_eligible, False),
            (self.final_pose_eligible_alt, False), (self.target_metrics_valid, False),
            (self.boundary_reference_possession, False), (self._initial_pose_pending, True),
        ]

    def _reset_stage(self, ids):
        if self.best_progress is not None:
            self.best_progress.restart()
        # The palm errors, the pads' worst way / angle, the effective depth and the object's clearance: a native start's
        # staged values (start_ladder; the critic's first ladder_context reads them; the
        # clearance after the core reset's zero), published now that the ending episode's metrics are recorded; a
        # restore's own refreshed values stay (refresh_seated).
        rows = row_index(ids)
        pending = self._start_values_pending[rows]
        for column, buffer in enumerate((self.target_position_error_m, self.target_rotation_error_rad,
                                         self.target_node_way_max_m, self.target_node_angle_max_rad,
                                         self.target_effective_depth_m, self.object_clearance_m)):
            buffer[rows] = torch.where(pending, self._start_values[rows, column].to(buffer.dtype), buffer[rows])
        fill_rows(self._start_values_pending, rows, False)

    def goal_pose_error(self):
        self.sync_latest()
        self.refresh_target_cache()
        return (self.goal_position_palm, self.goal_rotation_vector_palm)

    def _make_safety(self, env, cfg):
        """The stage's contact safety (object_safety.py; the user 11-27): core's table part, the smoothed total
        hand-and-arm object force backstop as the only hand/object ending, the per-body soft cost and the trigger
        diagnostics."""
        from manipulation.tasks.functional_grasping.core.scene.scene_cfg import ARM_CONTACT_SENSOR_NAMES

        from .object_safety import AdjustOnTableContactSafety

        hand = tuple(cfg.hand_contact_sensor_names)
        return AdjustOnTableContactSafety(
            hand_body_names=hand, table_body_names=hand + tuple(ARM_CONTACT_SENSOR_NAMES),
            arm_object_total=self.arm_contacts.object_total,
            backstop_force_n=cfg.hand_object_backstop_force_n, backstop_ema_alpha=cfg.hand_object_backstop_ema_alpha,
            soft_force_n=cfg.hand_object_soft_force_n, soft_cost_rate=cfg.hand_object_soft_cost_rate,
            soft_max_cost_rate=cfg.hand_object_soft_max_cost_rate,
            num_envs=env.num_envs, device=env.device, physics_dt=env.physics_dt,
            hand_table_allowance_n=cfg.hand_table_allowance_n,
            hand_table_duration_cost_rate=cfg.hand_table_duration_cost_rate,
            hand_table_excess_force_cost_rate=cfg.hand_table_excess_force_cost_rate,
            hand_table_max_cost_rate=cfg.hand_table_max_cost_rate,
            hand_table_sustained_limit_n=cfg.hand_table_sustained_limit_n,
            sustained_limit_window_steps=duration_to_physics_steps(cfg.sustained_limit_window_s, env.physics_dt),
            hand_table_instant_limit_n=cfg.hand_table_instant_limit_n,
            hand_object_instant_limit_n=cfg.hand_object_instant_limit_n,
            hand_object_sustained_limit_n=cfg.hand_object_sustained_limit_n,
            table_force_ema_limit_n=cfg.table_force_ema_limit_n, table_force_ema_alpha=cfg.table_force_ema_alpha)

    def _sample_partner_forces(self):
        """The tick's safety readers in one launch (safety_tick.py): core's table part and the hand/object part of the
        safety over the hand and arm/bracket bodies (their table forces under the same table safety; their object
        contacts allowed: zero object columns, the summed force in the backstop, logged by ``arm_contacts``), the table
        force cost, the start window and the first measured contact (a non-finite reading is a contact fault, latched by
        the safety, not a contact)."""
        self.arm_contacts.tick()
        return self._safety_tick(self._asset.data.root_link_pose_w.torch, self._asset.data.body_mass.torch)

    def _on_control_step_begin(self) -> None:
        # The table force cost's step mean and the lift's return / drop charge restart with the step's first sampled tick.
        self.table_force_excess.begin_control_step()
        self.lift.begin_control_step()
        # The best-so-far ledger's episode-start bests at s_0 (best_progress.BestProgress.seed), before any tick.
        if self.best_progress is not None:
            self.best_progress.seed()

    # -- the contact directions (core/sensing/reference_direction.py) -------------------------------------------------
    def _contact_arm_rows(self):
        """The FR3 link 4-7 and bracket bodies (arm_contacts.py): extra rows of the contact sensing."""
        return arm_contact_rows()

    def _arm_contact_detection_force_n(self) -> float:
        return self.cfg.hand_table_allowance_n

    def _bind_contact_references(self) -> None:
        """Bind the palmar walk's reference rows once, at the first reset (cold setup before any physics tick: the
        reference table's construction and the binding's host checks stay out of the sampled ticks): the reference
        table's rows and their object points, so the same pass reduces each finger's contact direction and side test."""
        sensing = self.contact_sensing
        if sensing.directions_bound:
            return
        table = self.reference_table()
        sensing.bind_reference_directions(table.normals, torch.where(table.valid, table.fingers,
                                                                     torch.full_like(table.fingers, -1)))
        # The side test of the same contacts (exp/side-lift-20261115), in every arm: the witness gates need it and
        # every arm logs the side-realized fingers.
        sensing.bind_reference_sides(table.points, offset_m=REFERENCE_SIDE_OFFSET_M, cone_rad=REFERENCE_SIDE_CONE_RAD)

    def _prepare_contact_sample(self) -> None:
        """This tick's target row per environment for the palmar walk's reference rows (_bind_contact_references)."""
        slots, _ = self.reference_table().slots(self.episode_goal_index)
        self.contact_sensing.reference_slots.copy_(slots.to(torch.int32))

    def _sample_contact_directions(self) -> None:
        """This tick's direction scores (the palmar walk's reduction; B3's direction-aware recall reads them), stored
        for the snapshot, with the same walk's side-realized fingers and distal pad pair."""
        palmar = self.contact_sensing
        loads = palmar.forces_n
        scores = torch.nan_to_num(direction_scores(palmar.direction_sums_n, loads), nan=0.0, posinf=0.0, neginf=0.0)
        valid = palmar.direction_valid[:, None] & (loads > 0.0)
        self.current_finger_loads_n.copy_(loads)
        self.current_direction_score.copy_(torch.where(valid, scores, torch.zeros_like(scores)))
        self.current_direction_valid.copy_(valid)
        # The same walk's side test (exp/side-lift-20261115): this tick's side-realized fingers, every arm.
        self.current_side_realized.copy_(palmar.side_realized)
        # The same walk's distal pads: A0's thumb pad and another finger's pad (its aggregate launch).
        self.current_pad_pair.copy_(palmar.pad_pair)

    # -- the gates' witnesses (exp/side-lift-20261115; POSSESSION_SEMANTICS_VALUES above) ----------------------------
    def side_witness_mask(self, level: torch.Tensor) -> torch.Tensor:
        """side_witness_levels of the configured possession semantics."""
        return side_witness_levels(self.cfg.possession_semantics, level)

    def possession_witnesses(self, loaded, side_realized, level):
        """The per-finger evidence (N, 5) a reference-possession gate counts for episodes judged at frozen course
        ``level`` (N,): the loaded fingers ``loaded`` under the identity gates, else per episode the side-realized ones
        ``side_realized`` where side_witness_mask(level) holds and the loaded ones elsewhere."""
        if self.cfg.possession_semantics == POSSESSION_SEMANTICS:
            return loaded
        if side_realized is None or level is None:
            raise ValueError("The side-realized gates need the sample's side-realized fingers and the judged level.")
        return torch.where(self.side_witness_mask(level)[:, None], side_realized.bool(), loaded.bool())

    def reference_possession_at(self, level: torch.Tensor) -> torch.Tensor:
        """Reference-finger possession of the latest physics tick with the witnesses of frozen course ``level`` (N,)
        (the episode's own for its gates, the previewed tick's for a next-tick criterion)."""
        return self.reference_possession_of(
            self.possession_witnesses(self.current_contact_signature, self.current_side_realized, level),
            self.episode_goal_index, self.current_possession)


    @property
    def current_reference_possession(self) -> torch.Tensor:
        """Reference-finger possession of the latest physics tick (computed, never stored): the core tracker's rule on
        the witnesses of the episode's frozen level (possession_witnesses) - the loaded fingers
        (current_contact_signature) or, where the semantics gates that level on the side, the side-realized ones
        (current_side_realized; a restore writes its stored bits). Inside a physics tick, after its contact sample, the
        tick's value (_tick)."""
        memo = self._tick_reference_possession
        if memo is not None:
            return memo
        return self.reference_possession_at(self.episode_course_lambda)

    @property
    def current_reference_side_loads(self):
        """Monitoring (the kept-endpoint log and the per-target episode metrics): (side_realized, wrong_side_loaded)
        (N, 5) of the latest tick, wrong_side_loaded = a finger's wrong-side accepted load >= the possession threshold
        and >= its side-matched load (the side branch's diagnostic). Both are False for a finger without reference rows
        (no side test applies to it)."""
        palmar = self.contact_sensing
        wrong = palmar.wrong_side_forces_n
        return (self.current_side_realized,
                (wrong >= self.cfg.possession_finger_force_n) & (wrong >= palmar.matched_forces_n))

    @property
    def end_effector_height_m(self) -> torch.Tensor:
        """The end effector's height above the robot base: the FR3's fr3_link8 over fr3_link0, the articulation's root
        (user 11-20, "还是用能固定在机械臂上的好"), simulated."""
        data = self._robot.data
        return data.body_link_pose_w.torch[:, self._end_effector_body_id, 2] - data.root_link_pose_w.torch[:, 2]

    @property
    def lift_object_height_m(self) -> torch.Tensor:
        """The object's simulated world height z_obj [m], (N,): the one place that defines the object height the lift
        reads - the rise at B10's confirmation, the height error, the windows' tolerances and the critic's lift context
        (lift.py; PLAN_D addendum B, user 11-26: the object's centre, its root's z, not its lowest point). A view of the
        object's root pose."""
        return self._asset.data.root_link_pose_w.torch[:, 2]

    def _lift_tick_kernel(self):
        kernel = self._fixed_lift_tick_kernel
        if kernel is None and self._fused_tick_kernels and self.lift.active.is_cuda:
            from .lift_kernel import LiftTickKernel

            kernel = self._fixed_lift_tick_kernel = LiftTickKernel(self)
        return kernel

    def lift_slip_m(self) -> torch.Tensor:
        """(N,) the object's slip [m] in the palm frame since the lift started (lift.LiftState.slip; the critic's lift
        context, once per observation): the object's position in the palm frame now against the one at the first
        observation at a lift row, 0 before. Until 11-28 a per-tick drop rule (b) ended the episode above 3 cm."""
        palm = self._robot.data.body_link_pose_w.torch[:, self._grasp_palm_body_id]
        in_palm = rotate_inverse_xyzw(palm[:, 3:7], self._asset.data.root_link_pose_w.torch[:, :3] - palm[:, :3])
        return self.lift.slip(in_palm)

    def _update_lift(self, possession: torch.Tensor) -> None:
        kernel = self._lift_tick_kernel()
        if kernel is not None and kernel.applies(possession):
            # The steps below in one launch and LiftState.update's tilt reduction (lift_kernel.py).
            kernel(possession)
            return
        lifecycle, safety = self.lifecycle, self.safety
        running = ~(lifecycle.drop_latched | safety.severe_table_collision_latched
                    | safety.excessive_object_contact_latched)
        palm_pose = self._robot.data.body_link_pose_w.torch[:, self._grasp_palm_body_id]
        self.lift.update(
            # Row 12's qualification: the grasp at the canonical final bands; the lift rows' at their airborne palm and
            # pad bands.
            final_grasp_held=self.final_grasp_now,
            window_grasp_held=self.lift_window_grasp_now,
            window_height_band=self._ladder_table.window_height_m[(self.episode_course_level - 1).clamp(0,
                                                                                          self.ladder.K - 1)],
            # The qualification: the hand side (hand, arm, bracket) off the table (the safety's 5 N allowance).
            hand_off_table=~self.safety.current_table_contacting,
            # The carry: physical S2 (any fingers).
            possession=possession,
            running=running,
            base_height=self.end_effector_height_m,
            object_height=self.lift_object_height_m,
            base_quat=palm_pose[:, 3:7],
            object_table_contact=self.object_table_contacting,
            table_force_n=self.object_table_contact_force_n,
            weight_n=self._object_weight_n(),
            # The set-down edge: every hand body's object force of this tick (object_safety.py); with the arm / bracket
            # bodies' summed object force the return / drop charge's robot contact.
            hand_object_force_n=self.safety.hand_object_peak_n,
            arm_object_force_n=self.arm_contacts.object_total,
        )

    @property
    def final_grasp_now(self) -> torch.Tensor:
        """This tick's grasp at the canonical final bands (row 12's window grasp): the final palm band and the five
        distal pads at their final band, the target's reference valid. No contact condition (the user 12-02: until then
        reference possession with the direction condition; the pads' band keeps the hand on the grasp; the hand side
        may touch the table, the user 11-26 - the window itself requires it off)."""
        return self.final_pose_eligible & self._reference_valid

    @property
    def lift_window_grasp_now(self) -> torch.Tensor:
        """This tick's grasp at the current lift row's airborne palm band and airborne pad band
        (ladder.LadderRow.window_*: B3's airborne_hold_bands, the user 11-27; the pads' since 12-02,
        ladder.airborne_pad_band): the lift rows' window grasp (final_grasp_now at alpha 1). One table row per
        environment for the palm and the pads; no contact condition (the user 12-02)."""
        table = self._ladder_table
        r = (self.episode_course_level - 1).clamp(0, table.K - 1)
        return (self.target_metrics_valid & (self.target_position_error_m <= table.window_position_m[r])
                & (self.target_rotation_error_rad <= table.window_rotation_rad[r])
                & (self.target_node_way_max_m <= table.window_pad_way_m[r])
                & (self.target_node_angle_max_rad <= table.window_pad_angle_rad[r]))

    def _contact_hold_gate(self, ids) -> torch.Tensor:
        """The hold column's gate G_A: the object pressed onto the table at most its weight + the press margin. Until
        the user's 11-26 decision (no hold judges the hand side's table contact) also the hand off the table - the
        hold column guides toward the holds, so it drops that condition with them."""
        weight = self._object_weight_n()[ids]
        return self.object_table_contact_force_n[ids] <= weight + self.cfg.object_table_press_allowance_n


@configclass
class AdjustOnTableTaskStateCfg(TaskStateCfg):
    # The palm's final band (tolerances.PALM_FINAL_*: 2 cm / 10 deg since 11-25; the shared tracker default is 1 cm).
    final_position_tolerance_m: float = PALM_FINAL_POSITION_M
    final_rotation_tolerance_rad: float = PALM_FINAL_ROTATION_RAD
    final_hand_joint_tolerance_rad: tuple[float, ...] = (math.radians(10.0),) * 22
    hand_table_allowance_n: float = 5.0
    # The table force cost's cap (table_force_cost.py): the excess above it at the most-pressing watched body is charged.
    table_force_excess_cap_n: float = TABLE_FORCE_EXCESS_CAP_N
    class_type: type[AdjustOnTableTaskState] = AdjustOnTableTaskState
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
    # The gates' witnesses (POSSESSION_SEMANTICS_VALUES, exp/side-lift-20261115): side-realized two witnesses at the final
    # stage 11, the identity gates at stages 1-10 (11-23: the levels of user 11-20's "我觉得8.1得启用，但是0不能启用" that
    # remain on the 10-stage course; M11's value from 11-17, "直接M11并入main", gated from stage 11 on only). The plain
    # rules (arm CTL: the identity gates v2 at every level) stay selectable with
    # env.actions.task_state.possession_semantics=reference_finger_identity_gates_v2 (POSSESSION_SEMANTICS); recorded in
    # the stage contract.
    possession_semantics: str = SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS
    lift_blend_full_height_m: float = LIFT_BLEND_FULL_HEIGHT_M
    prelift_height_m: float = PRELIFT_HEIGHT_M
    prelift_hold_s: float = PRELIFT_HOLD_S
    target_contact_cost_rate: float = TARGET_CONTACT_COST_RATE
    target_pose_cost_rate: float = TARGET_POSE_COST_RATE
    hand_band_cost_rate: float = HAND_BAND_COST_RATE
    hand_band_max_weight: float = HAND_BAND_MAX_WEIGHT
    post_lift_clearance_cost_rate: float = POST_LIFT_CLEARANCE_COST_RATE
    # exp/way-potential-20261122, the finger-node hand term (hand_nodes.py; the hand potential and the hand gate): the
    # node file and the two way tables - the PP / MP nodes' (node_way_*.npz) and the fingertip table the DP nodes read
    # (way_excess_*_v2*.npz). exp/fr3-nodes-20261123: on by default with the cluster's 1000-target tables (6 mm storage
    # of the 3 mm solves; /home is shared by every node); a Hydra override replaces them.
    hand_nodes_path: str = str(HAND_NODES_PATH)
    hand_node_way_table_path: str = HAND_NODE_WAY_TABLE_PATH
    hand_tip_way_table_path: str = HAND_TIP_WAY_TABLE_PATH
    # The finger chains' rope value (hand_rope.py; the user 11-26, from the start; the best-so-far chain quantities
    # since 11-27; rope v3 11-29: root + nodes + rigid fingertip; the whole-hand rope field 12-20) - the rope field's
    # directory (field.ts, lookup.pt, checks.json; the prop-mass sets bind their derived/hand_rope_field, no default:
    # a run without one refuses at its setup) - and the objects' signed distance of the beads' depth charge
    # (object_sdf.py; object_sdf/v1, the D1 tables' SDF on its 1.5 mm grid, cropped); both by content in the stage
    # contract.
    hand_rope_field_path: str = ""
    hand_rope_sdf_path: str = OBJECT_SDF_PATH
    # The rope value's composition (hand_rope.py: D_f = the aggregate over the chain's points of s_k + depth_k + kappa
    # e_k + k w_k, e_k the learned per-node excess), recorded in the stage contract (hand_nodes.hand_node_contract):
    # the detour weight kappa (finite, >= 0; 1 by default - the learned excess as it is), the standard deviation of
    # the field's per-episode noise eps (finite, >= 0; 1 by default - the field's standard-normal noise; 0: eps = 0) and
    # the aggregation ("sum", the default - the user 11-29 for the lift v2 lines; "mean"; "max").
    hand_rope_detour_weight: float = DETOUR_WEIGHT
    hand_rope_noise_std: float = NOISE_STD
    hand_rope_normalisation: str = NORMALISATION
    # The node excess weight k (hand_rope.py: w_k a lone-ball node's way-table detour excess at its chain point; finite,
    # >= 0; the user 11-28), recorded in the stage contract. 0 by default (the production value).
    hand_rope_node_excess_weight: float = 0.0
    # Plan C's experiment configs (PLAN_C_v2 section 7, U40): the ladder's arm (ladder.ladder_layout: "B" 13 rows, the
    # finger part from row 1; "A" 22 rows, the finger part from 8.2) and the palm position metric (palm_points.py:
    # "wrist" the palm origin's distance, "six" the six-point m6). Both enter the stage contract; a checkpoint of another
    # arm is refused.
    ladder_layout: str = "T"
    palm_points: str = "wrist"
    # The hand/object safety (object_safety.py; the user 11-27): the only hand/object ending is the smoothed total
    # hand-and-arm object force (EMA alpha 0.1 per physics tick) at 100 N; every hand body above 25 N costs 0.05 / s per
    # N, at most 3 / s (reward hand_object_force_cost). The per-body instant / sustained limits only feed the
    # diagnostics now.
    hand_object_backstop_force_n: float = 100.0
    hand_object_backstop_ema_alpha: float = 0.1
    hand_object_soft_force_n: float = 25.0
    hand_object_soft_cost_rate: float = 0.05
    hand_object_soft_max_cost_rate: float = 3.0
    # The best-so-far shaping's arm (best_progress.ARMS; layout T, the user 11-30): "T" the two ladders' guidance (the palm
    # to the reference in both ladders, A0's pad reach, the finger part in ladder B; no reachability guidance since
    # 12-02) on the
    # region-guidance arm's rules (the user 11-30, "以后在区域引导基础上": the support rule, the table region level, no
    # claw-back). It must name the configured ladder_layout; the stage contract records it with its gates and rules.
    shaping_arm: str = "T"


__all__ = [
    "AdjustOnTableTaskState",
    "AdjustOnTableTaskStateCfg",
    "course_tolerance_bounds",
    "minimum_lift_height_reached",
    "saturating_lift_height_quality",
    "validate_adjustontable_task_state_cfg",
]
