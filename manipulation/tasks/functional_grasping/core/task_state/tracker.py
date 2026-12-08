"""Physics-tick state, goal management, and ordered stage hooks."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manipulation.tasks.functional_grasping.core.task_state.certificate_window import (
        CertificateWindow,
    )
    from manipulation.tasks.functional_grasping.core.task_state.final_band import (
        FinalBandReference,
    )
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.envs import ManagerBasedRLEnv
    from manipulation.tasks.functional_grasping.core.task_state.tick_observers import (
        TickObserver,
    )
import math
import json
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from typing import ClassVar
from typing import NamedTuple
import torch
from manipulation.tensor_checks import require
from manipulation.tensor_constants import constant
from manipulation.tensor_rows import fill_rows, row_index
from manipulation.tasks.functional_grasping.core.rl.smoothness_lanes import training_ids
from manipulation.tasks.functional_grasping.core.constants import DISCOUNT
from manipulation.tasks.functional_grasping.core.constants import (
    FINAL_HAND_JOINT_TOLERANCE_RAD,
)
from manipulation.tasks.functional_grasping.core.constants import (
    FINAL_HAND_RMS_TOLERANCE_RAD,
)
from manipulation.tasks.functional_grasping.core.constants import (
    FINAL_POSITION_TOLERANCE_M,
)
from manipulation.tasks.functional_grasping.core.constants import (
    FINAL_ROTATION_TOLERANCE_RAD,
)
from manipulation.tasks.functional_grasping.core.constants import GRASP_CONFIRM_TIME_S
from manipulation.tasks.functional_grasping.core.constants import GRASP_STABLE_TIME_S
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_OBJECT_INSTANT_LIMIT_N,
)
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_OBJECT_SUSTAINED_LIMIT_N,
)
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_REFERENCE_ACTIVATION_FULL_M,
)
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_REFERENCE_ACTIVATION_START_M,
)
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_REFERENCE_TOLERANCE_RAD,
)
from manipulation.tasks.functional_grasping.core.constants import HAND_TABLE_ALLOWANCE_N
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_TABLE_INSTANT_LIMIT_N,
)
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_TABLE_SUSTAINED_LIMIT_N,
)
from manipulation.tasks.functional_grasping.core.constants import (
    OBJECT_TABLE_CONTACT_FORCE_N,
)
from manipulation.tasks.functional_grasping.core.constants import (
    OBJECT_TABLE_PRESS_ALLOWANCE_N,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_GATE_RELEASE_DISTANCE_M,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_GATE_RELEASE_TIME_S,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_REFERENCE_CONTACT_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_REFERENCE_GRASP_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSITION_APPROACH_STD_M,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSSESSION_FINGER_FORCE_N,
)
from manipulation.tasks.functional_grasping.core.constants import POST_LIFT_CLEARANCE_M
from manipulation.tasks.functional_grasping.core.constants import PRELIFT_CLEARANCE_M
from manipulation.tasks.functional_grasping.core.constants import (
    SUSTAINED_LIMIT_WINDOW_S,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TABLE_CONTACT_DURATION_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TABLE_CONTACT_EXCESS_FORCE_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TABLE_CONTACT_MAXIMUM_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import TARGET_LIFT_HEIGHT_M
from manipulation.tasks.functional_grasping.core.constants import (
    TERMINAL_POSE_QUALITY_ENTER,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TERMINAL_POSE_QUALITY_KEEP,
)
from manipulation.tasks.functional_grasping.core.constants import TOUCH_READY_TIME_S
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    GRASP_PALM_POSITION_OBJECT_M,
)
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    GRASP_PALM_QUATERNION_OBJECT_XYZW,
)
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES,
)
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    STAGE2_GRASP_HAND_QPOS,
)
from manipulation.tasks.functional_grasping.core.task_state.certificate_window import (
    CertificateWindowCfg,
)
from types import SimpleNamespace
from manipulation.tasks.functional_grasping.core.task_state.lifecycle import (
    TouchLifecycle,
)
from manipulation.tasks.functional_grasping.core.sensing.safety import (
    ContactSafetyState,
)
import math
from collections.abc import Sequence
from types import SimpleNamespace
import torch
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import axis_angle_from_quat
from isaaclab.utils.math import subtract_frame_transforms
from manipulation.robots import SHARPA_JOINT_NAMES
from manipulation.robots import SHARPA_PALM_BODY_NAME
from manipulation.tasks.functional_grasping.core.scene.object_catalog import (
    DatasetObjectCfg,
)
from manipulation.tasks.functional_grasping.core.scene.object_catalog import (
    object_catalog,
)
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import GRASP_HAND_QPOS
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    GRASP_PALM_POSITION_OBJECT_M,
)
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    GRASP_PALM_QUATERNION_OBJECT_XYZW,
)
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES,
)
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    STAGE2_GRASP_HAND_QPOS,
)
from manipulation.tasks.functional_grasping.core.constants import GRASP_CONFIRM_TIME_S
from manipulation.tasks.functional_grasping.core.constants import GRASP_STABLE_TIME_S
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_REFERENCE_ACTIVATION_FULL_M,
)
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_REFERENCE_ACTIVATION_START_M,
)
from manipulation.tasks.functional_grasping.core.constants import (
    HAND_REFERENCE_TOLERANCE_RAD,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_REFERENCE_CONTACT_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_REFERENCE_GRASP_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_GATE_RELEASE_DISTANCE_M,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSE_GATE_RELEASE_TIME_S,
)
from manipulation.tasks.functional_grasping.core.constants import (
    POSITION_APPROACH_STD_M,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TABLE_CONTACT_DURATION_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TABLE_CONTACT_EXCESS_FORCE_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TABLE_CONTACT_MAXIMUM_COST_RATE,
)
from manipulation.tasks.functional_grasping.core.constants import TARGET_LIFT_HEIGHT_M
from manipulation.tasks.functional_grasping.core.constants import (
    TERMINAL_POSE_QUALITY_ENTER,
)
from manipulation.tasks.functional_grasping.core.constants import (
    TERMINAL_POSE_QUALITY_KEEP,
)
from manipulation.tasks.functional_grasping.core.sensing.object_clearance import (
    box_table_clearance,
)
from manipulation.tasks.functional_grasping.core.sensing.object_clearance import (
    hull_table_clearance,
)
from manipulation.tasks.functional_grasping.core.sensing.object_clearance import (
    object_table_force_magnitude,
)
from manipulation.tasks.functional_grasping.core.sensing.partner_forces import (
    contact_partner_force_magnitudes,
)
from manipulation.tasks.functional_grasping.core.control.joint_index import (
    select_joints,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    effective_reference_blend,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    pose_qualified_contact_quality,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    proximity_blend,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    reference_band_quality,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    reference_band_satisfied,
)
from manipulation.tasks.functional_grasping.core.sensing.feedforward_fight import (
    HandFeedforwardFightMeter,
)
from manipulation.tasks.functional_grasping.core.sensing.feedforward_fight import (
    hand_feedforward_fight_metrics,
)
from manipulation.tasks.functional_grasping.core.sensing.hand_command_over_limit import (
    HAND_OVER_LIMIT_METRIC_JOINTS,
)
from manipulation.tasks.functional_grasping.core.sensing.hand_command_over_limit import (
    hand_state_cost_unit_rad,
)
from manipulation.tasks.functional_grasping.core.sensing.hand_command_over_limit import (
    HandOverLimitMeter,
)
from manipulation.tasks.functional_grasping.core.sensing.hand_command_over_limit import (
    hand_actuator_columns,
)
from manipulation.tasks.functional_grasping.core.sensing.hand_command_over_limit import (
    over_limit_cost,
)
from manipulation.tasks.functional_grasping.core.sensing.hand_command_over_limit import (
    torque_over_limit,
)
from manipulation.tasks.functional_grasping.core.sensing.hand_feedforward_bias import (
    FEEDFORWARD_BIAS_WARNING_RAD,
    FingerSupport,
    joint_fingers,
)
from manipulation.tasks.functional_grasping.core.sensing.feedforward_bias_kernel import FEEDFORWARD_BIAS_PARTS
from manipulation.tasks.functional_grasping.core.sensing.possession import (
    possession_contacts,
)
from manipulation.tasks.functional_grasping.core.sensing.possession import (
    POSSESSION_FINGER_NAMES,
    POSSESSION_MIN_FINGERS,
)

# What counts as possession in a stage's success / certificate gates (TaskStateTracker.reference_possession_of); credit,
# shaping and the lifecycle keep physical S2 (user 11-09 "保持势能还是不要求参考手指...lifecycle 的 establishing / retaining
# 也不必要参考手指", v1 = reference fingers everywhere was "矫枉过正"). A stage that adopts it records POSSESSION_SEMANTICS in
# its stage contract (checkpoint schema 4).
POSSESSION_SEMANTICS = "reference_finger_identity_gates_v2"
from manipulation.tasks.functional_grasping.core.sensing.possession import (
    possession_finger_index,
)
from manipulation.tasks.functional_grasping.core.sensing.safety import (
    ContactSafetyState,
)

TASK_STATE_ACTION_TERM_NAME = "task_state"


def duration_to_physics_steps(duration_s: float, physics_dt: float) -> int:
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be positive, got {duration_s}.")
    if physics_dt <= 0.0:
        raise ValueError(f"physics_dt must be positive, got {physics_dt}.")
    return max(1, math.ceil(duration_s / physics_dt - 1e-09))


def position_approach_quality(
    position_error_m: torch.Tensor, *, position_std_m: float
) -> torch.Tensor:
    if position_error_m.ndim != 1:
        raise ValueError("position_error_m must be a one-dimensional batch tensor.")
    if position_std_m <= 0.0:
        raise ValueError("position_std_m must be positive.")
    return torch.exp(-0.5 * torch.square(position_error_m / position_std_m))


@configclass
class GraspTargetCfg:
    object_key: str = "dex_cube"
    palm_position_object_m: tuple[float, float, float] = GRASP_PALM_POSITION_OBJECT_M
    palm_quaternion_object_xyzw: tuple[float, float, float, float] = (
        GRASP_PALM_QUATERNION_OBJECT_XYZW
    )
    hand_q_rad: tuple[float, ...] = STAGE2_GRASP_HAND_QPOS


def validate_task_state_cfg(cfg: TaskStateCfg) -> None:
    if not cfg.hand_contact_sensor_names:
        raise ValueError("At least one safety contact sensor is required.")
    if len(set(cfg.hand_contact_sensor_names)) != len(cfg.hand_contact_sensor_names):
        raise ValueError("Safety contact sensor names must be unique.")
    possession_finger_index(cfg.hand_contact_sensor_names)
    if cfg.object_partner_column < 0 or cfg.table_partner_column < 0:
        raise ValueError("Filtered contact partner indices must be non-negative.")
    if cfg.object_partner_column == cfg.table_partner_column:
        raise ValueError("Object and Table partner indices must be distinct.")
    if cfg.lift_reference_height_m <= 0.0:
        raise ValueError("lift_reference_height_m must be positive.")
    if cfg.possession_finger_force_n <= 0.0:
        raise ValueError("possession_finger_force_n must be positive.")
    if not 0.0 <= cfg.hand_activation_full_m < cfg.hand_activation_start_m:
        raise ValueError(
            "Hand-reference activation distances must satisfy 0 <= full < start."
        )
    if cfg.pose_gate_release_distance_m <= 0.0:
        raise ValueError("pose_gate_release_distance_m must be positive.")
    if cfg.position_approach_std_m <= 0.0:
        raise ValueError("position_approach_std_m must be positive.")
    if len(cfg.hand_reference_tolerance_rad) != len(SHARPA_JOINT_NAMES):
        raise ValueError(
            f"hand_reference_tolerance_rad must contain one value per Sharpa joint ({len(SHARPA_JOINT_NAMES)} total)."
        )
    if any(
        (
            not math.isfinite(float(tolerance)) or float(tolerance) <= 0.0
            for tolerance in cfg.hand_reference_tolerance_rad
        )
    ):
        raise ValueError(
            "hand_reference_tolerance_rad values must be finite and positive."
        )
    if cfg.pose_reference_contact_cost_rate < 0.0:
        raise ValueError("pose_reference_contact_cost_rate must be non-negative.")
    if cfg.pose_reference_grasp_cost_rate < 0.0:
        raise ValueError("pose_reference_grasp_cost_rate must be non-negative.")
    fight_cost = cfg.feedforward_fight_cost_rate
    if (
        isinstance(fight_cost, bool)
        or not isinstance(fight_cost, (int, float))
        or (not math.isfinite(fight_cost))
        or (fight_cost < 0.0)
    ):
        raise ValueError("feedforward_fight_cost_rate must be finite and not negative.")
    for name in (
        "prelift_clearance_m",
        "post_lift_clearance_m",
        "object_table_contact_force_n",
    ):
        if not math.isfinite(getattr(cfg, name)) or getattr(cfg, name) <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if cfg.post_lift_clearance_m > cfg.prelift_clearance_m:
        raise ValueError("post_lift_clearance_m cannot exceed prelift_clearance_m.")
    for name in ("object_table_press_cost_rate", "object_table_press_allowance_n"):
        value = getattr(cfg, name)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative.")
    if math.isnan(cfg.object_table_press_max_cost_rate) or cfg.object_table_press_max_cost_rate <= 0.0:
        raise ValueError("object_table_press_max_cost_rate must be positive (inf: no cap).")
    if len(cfg.cube_half_extents_m) != 3 or any(
        (not math.isfinite(v) or v <= 0 for v in cfg.cube_half_extents_m)
    ):
        raise ValueError(
            "cube_half_extents_m must contain three finite positive values."
        )
    if not math.isfinite(cfg.table_surface_height_m):
        raise ValueError("table_surface_height_m must be finite.")
    if not cfg.object_table_contact_sensor_name:
        raise ValueError("object_table_contact_sensor_name must be non-empty.")
    if not cfg.grasp_targets:
        raise ValueError("grasp_targets must contain at least one target.")
    target_keys = tuple((target.object_key for target in cfg.grasp_targets))
    if any((not key for key in target_keys)):
        raise ValueError("Strict grasp target object_key values must be non-empty.")
    if cfg.object_catalog:
        catalog_keys = tuple((spec.object_key for spec in cfg.object_catalog))
        if len(set(catalog_keys)) != len(catalog_keys) or set(target_keys) - set(
            catalog_keys
        ):
            raise ValueError(
                f"Strict grasp targets must name objects of the dataset object catalog {catalog_keys}; got {sorted(set(target_keys))}."
            )
    elif len(set(target_keys)) != 1:
        raise ValueError(
            "Functional grasping accepts multiple grasp targets for one object; all strict target object_key values must therefore match."
        )
    if (
        not math.isfinite(cfg.target_position_input_scale_m)
        or cfg.target_position_input_scale_m <= 0.0
    ):
        raise ValueError("target_position_input_scale_m must be finite and positive.")
    for target in cfg.grasp_targets:
        if len(target.palm_position_object_m) != 3:
            raise ValueError("Each strict target palm position must contain 3 values.")
        if len(target.palm_quaternion_object_xyzw) != 4:
            raise ValueError(
                "Each strict target palm quaternion must contain 4 values."
            )
        if len(target.hand_q_rad) != len(SHARPA_JOINT_NAMES):
            raise ValueError(
                f"Each strict target hand_q_rad must contain one value per Sharpa joint ({len(SHARPA_JOINT_NAMES)} total)."
            )
        values = (
            *target.palm_position_object_m,
            *target.palm_quaternion_object_xyzw,
            *target.hand_q_rad,
        )
        if any((not math.isfinite(float(value)) for value in values)):
            raise ValueError("Strict grasp targets must contain only finite values.")
        quaternion_norm = math.sqrt(
            sum((float(value) ** 2 for value in target.palm_quaternion_object_xyzw))
        )
        if abs(quaternion_norm - 1.0) > 0.0001:
            raise ValueError("Strict target palm quaternions must be unit length.")
    positive_scalars = {
        "final_position_tolerance_m": cfg.final_position_tolerance_m,
        "final_rotation_tolerance_rad": cfg.final_rotation_tolerance_rad,
        "final_hand_rms_tolerance_rad": cfg.final_hand_rms_tolerance_rad,
        "goal_position_smoothing_m": cfg.goal_position_smoothing_m,
        "goal_rotation_smoothing_rad": cfg.goal_rotation_smoothing_rad,
    }
    for name, value in positive_scalars.items():
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    for name, values in (
        ("final_hand_joint_tolerance_rad", cfg.final_hand_joint_tolerance_rad),
    ):
        if len(values) != len(SHARPA_JOINT_NAMES):
            raise ValueError(
                f"{name} must contain one value per Sharpa joint ({len(SHARPA_JOINT_NAMES)} total)."
            )
        if any(
            (not math.isfinite(float(value)) or float(value) <= 0.0 for value in values)
        ):
            raise ValueError(f"{name} values must be finite and positive.")


class ReferencePoseMetrics(NamedTuple):
    position_error_m: torch.Tensor
    contact_pose_quality: torch.Tensor
    lift_pose_quality: torch.Tensor
    position_approach_quality: torch.Tensor
    pose_approach_quality: torch.Tensor
    pose_reference_cost: torch.Tensor
    pose_within_tolerance: torch.Tensor


@dataclass
class TickSample:
    possession: torch.Tensor
    finger_contacts: torch.Tensor
    finger_forces_n: torch.Tensor
    thumb_touching: torch.Tensor
    other_finger_touching: torch.Tensor
    relative_object_height_m: torch.Tensor
    reference: ReferencePoseMetrics
    object_body_forces_n: torch.Tensor
    table_body_forces_n: torch.Tensor


class TaskStateTracker(ActionTerm):
    cfg: TaskStateCfg
    _hand_contact_view = False
    _fused_tick_kernels = True
    final_band_reference: FinalBandReference | None = None
    certificate: CertificateWindow | None = None
    FEEDFORWARD_FIGHT_OUTSIDE_RANGE: ClassVar[bool] = False

    def __init__(self, cfg: TaskStateCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        if env._physics_handles_decimation:
            raise RuntimeError(
                "TaskStateTracker requires Python-side physics decimation to observe every physics tick."
            )
        validate_task_state_cfg(cfg)
        self._empty_actions = torch.empty(
            env.num_envs, 0, dtype=torch.float32, device=env.device
        )
        self._robot = env.scene[cfg.robot_asset_name]
        self._hand_joint_ids, hand_names = self._robot.find_joints(
            list(SHARPA_JOINT_NAMES), preserve_order=True
        )
        if tuple(hand_names) != SHARPA_JOINT_NAMES:
            raise RuntimeError(f"Hand joint order mismatch: {tuple(hand_names)}.")
        dtype = self._robot.data.joint_pos.torch.dtype
        self._object_catalog = object_catalog(env) if cfg.object_catalog else None
        self._fixed_target_hand_q = torch.tensor(
            GRASP_HAND_QPOS, device=env.device, dtype=dtype
        )
        self._target_hand_q = self._fixed_target_hand_q.unsqueeze(0).repeat(
            env.num_envs, 1
        )
        self.episode_goal_index = torch.full(
            (env.num_envs,), -1, dtype=torch.long, device=env.device
        )
        self._episode_metrics_goal_index = self.episode_goal_index.clone()
        # The reference-contact guidance reward term registers itself here (core/mdp/reference_contact.py).
        self.reference_contact_guidance = None
        self._hand_reference_tolerance = torch.tensor(
            cfg.hand_reference_tolerance_rad, device=env.device, dtype=dtype
        )
        self._init_final_targets(env, dtype)
        self._sampled_relative_object_height_m = torch.zeros(
            env.num_envs, dtype=dtype, device=env.device
        )
        self.object_clearance_m = torch.zeros(
            env.num_envs, dtype=dtype, device=env.device
        )
        self.object_table_contact_force_n = torch.zeros_like(self.object_clearance_m)
        self.object_table_excess_impulse_n_s = torch.zeros_like(self.object_clearance_m)
        self.object_table_contacting = torch.zeros_like(
            self.object_clearance_m, dtype=torch.bool
        )
        self.airborne_ready = torch.zeros_like(self.object_table_contacting)
        self.prelift_airborne_ready = torch.zeros_like(self.object_table_contacting)
        self._init_stage(env, dtype)
        self.lifecycle = self._make_lifecycle(env)
        self._endpoint_sample = False
        self.lifecycle.enable_kernel()
        self.safety = self._make_safety(env, cfg)
        palm_ids, _ = self._robot.find_bodies(
            SHARPA_PALM_BODY_NAME, preserve_order=True
        )
        if len(palm_ids) != 1:
            raise ValueError(f"Expected one palm named {SHARPA_PALM_BODY_NAME!r}.")
        self._init_object_reset_state(
            self._asset.data.default_root_pose.torch[:, :3] + env.scene.env_origins,
            palm_ids[0],
        )
        self.initial_object_z = self._default_object_z().clone()
        self._after_object_reset_state(env, dtype)
        self.current_contact_signature = torch.zeros(
            env.num_envs,
            len(POSSESSION_FINGER_NAMES),
            dtype=torch.bool,
            device=env.device,
        )
        self.current_possession = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        # The reference-contact table and its (target row, finger) mask for reference_possession_of, read on first use
        # (observations may need it before the reward manager exists); "_fixed" keeps both out of continuation-pool scans.
        self._fixed_reference_table = None
        self._fixed_reference_finger_mask = None
        self._palmar_contact_tracker = None
        self._last_palmar_health_step = -1
        self._last_sample_step = int(env._sim_step_counter)
        self._tick_observers = []
        actuator, columns = hand_actuator_columns(
            self._robot.actuators, SHARPA_JOINT_NAMES, env.device
        )
        # The held-state excesses (torque, bias, fight) are charged in the fixed cost unit s0 (velocity limit x 0.05 s),
        # not in the control step's increment: the same excess costs the same at any control rate.
        unit = hand_state_cost_unit_rad(env.cfg.actions.hand.joint_velocity_limits_rad_s).to(env.device)
        if unit.shape != (len(SHARPA_JOINT_NAMES),):
            raise ValueError(
                "The hand over-limit meter needs one positive cost unit per Sharpa joint."
            )
        self._hand_over_limit = SimpleNamespace(
            meter=HandOverLimitMeter(
                env.num_envs,
                len(SHARPA_JOINT_NAMES),
                env.physics_dt,
                env.step_dt,
                env.device,
                joint_finger=joint_fingers(SHARPA_JOINT_NAMES),
            ),
            actuator=actuator,
            columns=columns,
            # The nominal hand stiffness (captured before the startup events): the meters are controller-side and keep
            # it under a plant gain randomization (core/scene/pd_gains.py).
            nominal_stiffness=actuator.stiffness.index_select(1, columns).clone(),
            unit=unit,
            # Built at the first tick: the combined hand contact view needs the stepped physics view.
            finger_support=None,
        )
        self._hand_feedforward_fight = HandFeedforwardFightMeter(
            env.num_envs,
            env.step_dt,
            env.device,
            outside=self.FEEDFORWARD_FIGHT_OUTSIDE_RANGE,
        )

    def _make_safety(self, env: ManagerBasedEnv, cfg) -> ContactSafetyState:
        """The contact safety (core/sensing/safety.py); a stage may build its own subclass."""
        return ContactSafetyState(
            num_envs=env.num_envs,
            device=env.device,
            physics_dt=env.physics_dt,
            hand_table_allowance_n=cfg.hand_table_allowance_n,
            hand_table_duration_cost_rate=cfg.hand_table_duration_cost_rate,
            hand_table_excess_force_cost_rate=cfg.hand_table_excess_force_cost_rate,
            hand_table_max_cost_rate=cfg.hand_table_max_cost_rate,
            hand_table_sustained_limit_n=cfg.hand_table_sustained_limit_n,
            sustained_limit_window_steps=duration_to_physics_steps(
                cfg.sustained_limit_window_s, env.physics_dt
            ),
            hand_table_instant_limit_n=cfg.hand_table_instant_limit_n,
            hand_object_instant_limit_n=cfg.hand_object_instant_limit_n,
            hand_object_sustained_limit_n=cfg.hand_object_sustained_limit_n,
            table_force_ema_limit_n=cfg.table_force_ema_limit_n,
            table_force_ema_alpha=cfg.table_force_ema_alpha,
        )

    def _init_final_targets(self, env: ManagerBasedEnv, dtype: torch.dtype) -> None:
        cfg = self.cfg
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
        self._final_target_palm_position_object = (
            self._fixed_final_target_palm_position_object.clone()
        )
        self._final_target_palm_quaternion_object = (
            self._fixed_final_target_palm_quaternion_object.clone()
        )
        self._final_target_hand_q = self._fixed_final_target_hand_q.clone()

    def _init_stage(self, env: ManagerBasedEnv, dtype: torch.dtype) -> None:
        pass

    def _make_lifecycle(self, env: ManagerBasedEnv) -> TouchLifecycle:
        cfg = self.cfg
        return TouchLifecycle(
            env.num_envs,
            env.device,
            grasp_confirm_steps=duration_to_physics_steps(
                cfg.grasp_confirm_time_s, env.physics_dt
            ),
            touch_ready_steps=duration_to_physics_steps(
                cfg.touch_ready_time_s, env.physics_dt
            ),
            grasp_stable_steps=duration_to_physics_steps(
                cfg.grasp_stable_time_s, env.physics_dt
            ),
            pose_gate_release_steps=duration_to_physics_steps(
                cfg.pose_gate_release_time_s, env.physics_dt
            ),
            physics_dt=env.physics_dt,
            pose_reference_contact_cost_rate=cfg.pose_reference_contact_cost_rate,
            pose_reference_grasp_cost_rate=cfg.pose_reference_grasp_cost_rate,
            terminal_pose_quality_enter=cfg.terminal_pose_quality_enter,
            terminal_pose_quality_keep=cfg.terminal_pose_quality_keep,
        )

    def _after_object_reset_state(
        self, env: ManagerBasedEnv, dtype: torch.dtype
    ) -> None:
        pass

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._empty_actions.shape:
            raise ValueError(
                f"Expected zero-width task-state actions {self._empty_actions.shape}, got {actions.shape}."
            )
        self.safety.begin_control_step()
        self._on_control_step_begin()
        metrics = self._reference_pose_metrics()
        self.lifecycle.initialize_approach_records(metrics[3], metrics[4])
        self._after_approach_records()
        if self.hand_over_limit_meter is not None:
            hand = self._env.action_manager.get_term("hand")
            self.hand_over_limit_meter.begin_control_step(
                hand.discarded_request_increments, hand.feedforward_discard_increments
            )

    def _on_control_step_begin(self) -> None:
        pass

    def _after_approach_records(self) -> None:
        pass

    def apply_actions(self) -> None:
        self._sample_if_new(int(self._env._sim_step_counter) - 1)
        self._get_palmar_contact_tracker().capture_poses()

    def sync_latest(self) -> None:
        self._endpoint_sample = True
        try:
            self._sample_if_new(int(self._env._sim_step_counter))
        finally:
            self._endpoint_sample = False
        sample_step = int(self._env._sim_step_counter)
        if (
            self._palmar_contact_tracker is not None
            and self._last_palmar_health_step != sample_step
        ):
            self._palmar_contact_tracker.check_health()
            self._last_palmar_health_step = sample_step

    def _sample_if_new(self, sample_step: int) -> None:
        if sample_step <= self._last_sample_step:
            return
        self._tick_begin(sample_step)
        self._sample_hand_over_limit(sample_step)
        hand_view = self._get_hand_contact_view()
        partner_forces_n = (
            hand_view.force_magnitudes()
            if hand_view is not None
            else contact_partner_force_magnitudes(
                self._env, self.cfg.hand_contact_sensor_names
            )
        )
        partner_count = partner_forces_n.shape[-1]
        required_partner_index = max(
            self.cfg.object_partner_column, self.cfg.table_partner_column
        )
        if required_partner_index >= partner_count:
            raise IndexError(
                f"Configured contact partner index {required_partner_index} is outside a matrix with {partner_count} partners."
            )
        object_body_forces_n = partner_forces_n[..., self.cfg.object_partner_column]
        table_body_forces_n = partner_forces_n[..., self.cfg.table_partner_column]
        self.safety.update(*self._safety_partner_forces(table_body_forces_n, object_body_forces_n))
        self._after_partner_forces(object_body_forces_n)
        finger_forces_n = self._sample_inner_finger_forces()
        finger_contacts, possession = possession_contacts(
            finger_forces_n, force_threshold_n=self.cfg.possession_finger_force_n
        )
        self._after_fingers(finger_forces_n, finger_contacts, possession)
        self.current_contact_signature.copy_(finger_contacts)
        self.current_possession.copy_(possession)
        thumb_touching = finger_contacts[:, 0]
        other_finger_touching = finger_contacts[:, 1:].any(dim=1)
        relative_object_height = self.relative_object_height
        self._sampled_relative_object_height_m.copy_(relative_object_height)
        reference = self._reference_pose_metrics()
        sample = TickSample(
            possession,
            finger_contacts,
            finger_forces_n,
            thumb_touching,
            other_finger_touching,
            relative_object_height,
            reference,
            object_body_forces_n,
            table_body_forces_n,
        )
        self._tick(sample)
        for observer in self._tick_observers:
            observer(self, sample, sample_step)
        self._last_sample_step = sample_step

    def _tick_begin(self, step: int) -> None:
        pass

    def _safety_partner_forces(
        self, table_body_forces_n: torch.Tensor, object_body_forces_n: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The (table, object) per-body forces the contact safety judges: the hand bodies' (a robot with more bodies
        that can reach the table appends them)."""
        return table_body_forces_n, object_body_forces_n

    def _after_partner_forces(self, object_body_forces_n: torch.Tensor) -> None:
        pass

    def _after_fingers(
        self,
        finger_forces_n: torch.Tensor,
        finger_contacts: torch.Tensor,
        possession: torch.Tensor,
    ) -> None:
        pass

    def _tick(self, sample: TickSample) -> None:
        raise NotImplementedError

    def _lifecycle_inputs(
        self, sample: TickSample, *, lift_progress_quality: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return dict(
            establishing_grasp=sample.possession,
            retaining_object=sample.possession,
            pose_within_tolerance=sample.reference.pose_within_tolerance,
            halted=self.safety.severe_table_collision_latched
            | self.safety.excessive_object_contact_latched,
            thumb_touching=sample.thumb_touching,
            other_finger_touching=sample.other_finger_touching,
            far_from_reference=sample.reference.position_error_m
            > self.cfg.pose_gate_release_distance_m,
            contact_pose_quality=sample.reference.contact_pose_quality,
            lift_pose_quality=sample.reference.lift_pose_quality,
            terminal_pose_quality=sample.reference.lift_pose_quality,
            lift_progress_quality=lift_progress_quality,
            position_approach_quality=sample.reference.position_approach_quality,
            pose_approach_quality=sample.reference.pose_approach_quality,
            pose_reference_cost=sample.reference.pose_reference_cost,
        )

    def touch_lift_height_quality(self, sample: TickSample) -> torch.Tensor:
        return torch.clamp(
            1.0
            - torch.abs(
                sample.relative_object_height_m - self.cfg.lift_reference_height_m
            )
            / self.cfg.lift_reference_height_m,
            min=0.0,
            max=1.0,
        )

    def add_tick_observer(self, observer: TickObserver) -> None:
        self._tick_observers.append(observer)

    def remove_tick_observer(self, observer: TickObserver) -> None:
        self._tick_observers.remove(observer)

    def _record_episode_metrics(self, ids) -> None:
        """The ending episodes' metrics of the environments ``ids`` into the environment's log."""
        selected_peak = self.safety.table_peak_force_n[ids]
        if selected_peak.numel() > 0:
            metrics: dict[str, torch.Tensor] = {}
            per_target = None
            metrics["Metrics/table_contact_duration_s"] = (
                self.safety.table_contact_duration_s[ids].mean()
            )
            metrics["Metrics/table_excess_impulse_Ns"] = (
                self.safety.table_excess_impulse_n_s[ids].mean()
            )
            if self.cfg.object_table_press_cost_rate > 0.0:
                metrics["Metrics/object_table_excess_impulse_Ns"] = (
                    self.object_table_excess_impulse_n_s[ids].mean()
                )
            metrics["Metrics/table_peak_force_N"] = selected_peak.mean()
            metrics["Metrics/object_peak_force_N"] = self.safety.object_peak_force_n[
                ids
            ].mean()
            metrics["Metrics/table_contact_events"] = (
                self.safety.table_contact_events[ids].to(torch.float32).mean()
            )
            metrics["Metrics/best_grasp_contact_fraction"] = torch.clamp(
                self.lifecycle.best_grasp_contact_steps[ids].to(torch.float32)
                / float(self.lifecycle.grasp_confirm_steps),
                max=1.0,
            ).mean()
            metrics["Metrics/contact_ready_rate"] = (
                self.lifecycle.contact_ready_latched[ids].to(torch.float32).mean()
            )
            metrics["Metrics/qualified_contact_ready_rate"] = (
                (
                    self.lifecycle.contact_ready_latched[ids]
                    & self.lifecycle.terminal_pose_eligible[ids]
                )
                .to(torch.float32)
                .mean()
            )
            metrics["Metrics/best_contact_ready_quality"] = (
                self.lifecycle.best_contact_ready_quality[ids].mean()
            )
            metrics["Metrics/best_grasp_confirmation_quality"] = (
                self.lifecycle.best_grasp_confirmation_quality[ids].mean()
            )
            metrics["Metrics/grasp_established_rate"] = (
                self.lifecycle.grasp_established[ids].to(torch.float32).mean()
            )
            metrics["Metrics/best_grasp_stable_fraction"] = torch.clamp(
                self.lifecycle.best_grasp_stable_steps[ids].to(torch.float32)
                / float(self.lifecycle.grasp_stable_steps),
                max=1.0,
            ).mean()
            metrics["Metrics/grasp_stable_rate"] = (
                self.lifecycle.grasp_stable_latched[ids].to(torch.float32).mean()
            )
            metrics["Metrics/terminal_pose_eligible_rate"] = (
                self.lifecycle.terminal_pose_eligible[ids].to(torch.float32).mean()
            )
            if self.hand_over_limit_meter is not None:
                metrics.update(self._hand_over_limit_episode_metrics(ids))
            if self.hand_feedforward_fight_meter is not None:
                metrics.update(
                    hand_feedforward_fight_metrics(
                        self.hand_feedforward_fight_meter, ids, len(SHARPA_JOINT_NAMES)
                    )
                )
            per_target = self._stage_episode_metrics(ids, metrics)
            scalars = torch.stack(tuple(metrics.values())).detach()
            accumulator = getattr(self, "episode_metric_accumulator", None)
            if accumulator is not None:
                log = dict(zip(metrics, scalars.unbind(), strict=True))
                if per_target is not None:
                    accumulator.add(*per_target)
            elif per_target is None:
                log = dict(zip(metrics, scalars.cpu().tolist(), strict=True))
            else:
                labels, target_values = per_target
                rows = torch.stack(tuple(target_values.values())).detach()
                dtype = torch.promote_types(scalars.dtype, rows.dtype)
                host = torch.cat(
                    (scalars.to(dtype), rows.flatten().to(dtype))
                ).cpu()
                log = dict(zip(metrics, host[: len(metrics)].tolist(), strict=True))
                rows = (
                    host[len(metrics) : len(metrics) + rows.numel()]
                    .view(rows.shape)
                    .to(torch.float64)
                )
                # Native labels are int64 identities, not floating-point metrics.
                labels = labels.detach().to(device="cpu", dtype=torch.long)
                for target_id in torch.unique(labels).tolist():
                    if target_id < 0:
                        continue
                    means = rows[:, labels == target_id].mean(dim=1).tolist()
                    log.update(
                        {
                            f"Metrics/target/{target_id}/{name}": mean
                            for name, mean in zip(target_values, means, strict=True)
                        }
                    )
            self._env.extras.setdefault("log", {}).update(log)

    def reset(
        self, env_ids: Sequence[int] | torch.Tensor | slice | None = None
    ) -> None:
        ids = row_index(env_ids)
        # The smoothness lanes' episodes (core/rl/smoothness_lanes.py) are no episode metric.
        self._record_episode_metrics(training_ids(self._env, ids))
        if self.hand_over_limit_meter is not None:
            self.hand_over_limit_meter.reset(ids)
        if self.hand_feedforward_fight_meter is not None:
            self.hand_feedforward_fight_meter.reset(ids)
        self.lifecycle.reset(ids)
        self._reset_after_lifecycle(ids)
        self.safety.reset(ids)
        fill_rows(self.current_contact_signature, ids, False)
        fill_rows(self.current_possession, ids, False)
        if self._palmar_contact_tracker is not None:
            self._palmar_contact_tracker.reset(ids)
        fill_rows(self._sampled_relative_object_height_m, ids, 0.0)
        for name in (
            "object_clearance_m",
            "object_table_contact_force_n",
            "object_table_contacting",
            "object_table_excess_impulse_n_s",
            "airborne_ready",
            "prelift_airborne_ready",
        ):
            fill_rows(getattr(self, name), ids, 0)
        self._reset_stage(ids)
        self._reset_course_state(ids)
        self._episode_metrics_goal_index[ids] = self.episode_goal_index[ids]
        self.initial_object_z[ids] = self._default_object_z()[ids]

    def _stage_episode_metrics(self, ids, metrics: dict[str, torch.Tensor]):
        return None

    def _reset_after_lifecycle(self, ids) -> None:
        pass

    def _reset_stage(self, ids) -> None:
        pass

    def _reset_course_state(self, ids) -> None:
        pass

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
        selected = self._target_hand_q[env_ids]
        count = selected.shape[0] if selected.ndim == 2 else 1

        def resolve(
            name: str, value: torch.Tensor | None, fixed: torch.Tensor, width: int
        ) -> torch.Tensor:
            if value is None:
                if fixed.ndim == 1:
                    return fixed.unsqueeze(0).expand(count, -1)
                candidate = fixed[env_ids]
                if candidate.ndim == 1:
                    candidate = candidate.unsqueeze(0)
                return candidate
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor or None.")
            candidate = value.to(device=self._env.device, dtype=fixed.dtype)
            if candidate.ndim == 1:
                candidate = candidate.unsqueeze(0).expand(count, -1)
            if tuple(candidate.shape) != (count, width):
                raise ValueError(
                    f"{name} must have shape {(count, width)}, got {tuple(candidate.shape)}."
                )
            require(torch.isfinite(candidate), ValueError, f"{name} contains a non-finite value.")
            return candidate

        resolved_hand = resolve(
            "hand_q", hand_q, self._fixed_target_hand_q, len(SHARPA_JOINT_NAMES)
        )
        resolved_final_position = resolve(
            "palm_position_object_m",
            palm_position_object_m,
            self._fixed_final_target_palm_position_object,
            3,
        )
        resolved_final_quaternion = resolve(
            "palm_quaternion_object_xyzw",
            palm_quaternion_object_xyzw,
            self._fixed_final_target_palm_quaternion_object,
            4,
        )
        quaternion_norm = torch.linalg.vector_norm(
            resolved_final_quaternion, dim=-1, keepdim=True
        )
        require(~(quaternion_norm <= 1e-08), ValueError, "palm_quaternion_object_xyzw must have non-zero norm.")
        resolved_final_quaternion = resolved_final_quaternion / quaternion_norm
        if final_hand_q is not None:
            resolved_final_hand = resolve(
                "final_hand_q",
                final_hand_q,
                self._fixed_final_target_hand_q,
                len(SHARPA_JOINT_NAMES),
            )
        elif hand_q is not None:
            resolved_final_hand = resolved_hand
        else:
            resolved_final_hand = resolve(
                "final_hand_q",
                None,
                self._fixed_final_target_hand_q,
                len(SHARPA_JOINT_NAMES),
            )
        self._target_hand_q[env_ids] = resolved_hand
        self._final_target_palm_position_object[env_ids] = resolved_final_position
        self._final_target_palm_quaternion_object[env_ids] = resolved_final_quaternion
        self._final_target_hand_q[env_ids] = resolved_final_hand
        goal_indices = torch.as_tensor(
            goal_index, dtype=torch.long, device=self._env.device
        )
        if goal_indices.ndim == 0:
            goal_indices = goal_indices.expand(count)
        if tuple(goal_indices.shape) != (count,):
            raise ValueError(
                f"goal_index must have shape {(count,)}, got {tuple(goal_indices.shape)}."
            )
        self.episode_goal_index[env_ids] = goal_indices

    def goal_pose_error(self) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def reference_contact_scope_name(self) -> str:
        """Where the reference-contact guidance applies: a key of core/mdp/reference_contact.SCOPES. Contact again
        since 11-06 evening, WITHOUT any failure settlement (user: "如果400步还不行你试着加上"; the earlier Contact
        waiting came from the settlement, not from this guidance)."""
        return "episode"

    def reference_contact_scope(self, ids: torch.Tensor):
        """(active, preview potential U, palm position tolerance l) of these episodes for the reference-contact guidance
        (core/mdp/reference_contact.py). Contact: the whole episode, no preview to replace, the final tolerance."""
        count = len(ids)
        device = self.episode_goal_index.device
        return (torch.ones(count, dtype=torch.bool, device=device), torch.zeros(count, device=device),
                torch.full((count,), float(self.cfg.final_position_tolerance_m), device=device))

    def reference_contact_endpoint_scope(self, ids: torch.Tensor):
        """(kept, certified) of these episodes for the reference-contact guidance's kept endpoint K
        (core/mdp/reference_contact.py, K11): the episodes whose recall K replaces, and those whose value C has fixed.
        Contact: none."""
        none = torch.zeros(len(ids), dtype=torch.bool, device=self.episode_goal_index.device)
        return none, none.clone()

    def goal_pose_error_at(self, object_pose_w: torch.Tensor, palm_pose_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`goal_pose_error` of given object and palm world poses (N, 7) each - the actor's measured reading
        (core/sensing/sensor_model.py): the final target's position and rotation vector in the palm frame."""
        palm_position_object, palm_quaternion_object = subtract_frame_transforms(
            object_pose_w[:, :3], object_pose_w[:, 3:7], palm_pose_w[:, :3], palm_pose_w[:, 3:7])
        position_palm, quaternion_palm = subtract_frame_transforms(
            palm_position_object, palm_quaternion_object,
            self._final_target_palm_position_object, self._final_target_palm_quaternion_object)
        return (torch.nan_to_num(position_palm, nan=0.0, posinf=0.0, neginf=0.0),
                torch.nan_to_num(axis_angle_from_quat(quaternion_palm), nan=0.0, posinf=0.0, neginf=0.0))

    def final_target_pose_errors(self):
        return self._palm_errors_to(
            self._final_target_palm_position_object,
            self._final_target_palm_quaternion_object,
        )

    @property
    def hand_over_limit_meter(self) -> HandOverLimitMeter | None:
        state = self._hand_over_limit
        return None if state is None else state.meter

    @property
    def hand_feedforward_fight_meter(self) -> HandFeedforwardFightMeter | None:
        return self._hand_feedforward_fight

    @property
    def relative_object_height(self) -> torch.Tensor:
        return self._asset.data.root_link_pose_w.torch[:, 2] - self.initial_object_z

    @property
    def current_retaining_object(self) -> torch.Tensor:
        return self.current_possession

    def reference_table(self):
        """The TargetSet's reference-contact table (core/targets/reference_contacts.py, the v3 grasp labels; read by
        core/mdp/reference_contact.py's ReferenceTable) on this tracker's device, read on first use."""
        if self._fixed_reference_table is None:
            from manipulation.tasks.functional_grasping.core.mdp.reference_contact import (
                ANNOTATION_PATH, ReferenceTable, geometry_arrays)
            from manipulation.tasks.functional_grasping.core.targets.reference_contacts import read_reference_table

            params = self._env.cfg.events.reset_scene.params
            payload, _ = read_reference_table(params["target_set_path"])
            # The run's targets' rows (a rank-local AdjustOnTable rank's own).
            self._fixed_reference_table = ReferenceTable(payload, geometry_arrays(ANNOTATION_PATH)[0],
                                                         self.current_possession.device,
                                                         target_ids=params["selected_target_ids"])
        return self._fixed_reference_table

    def reference_possession_of(self, signature, goal_ids, physical, *, minimum_fingers: int = POSSESSION_MIN_FINGERS):
        """Reference-finger possession (11-09, the 213 clamp; users "可以，往前插队" + "接触位置我觉得暂时没必要"): at least
        ``minimum_fingers`` (POSSESSION_MIN_FINGERS; AdjustOnTable's stage-0 certificate one) of the target's validated
        reference fingers loaded - the dataset contact fingers of
        core/mdp/reference_contact.py's table, finger identity only (no patch, no radius). A target with fewer than two
        validated fingers (none in the v3 tables of 11-10) keeps physical S2. signature (N, 5) per-finger loads, goal_ids (N,) target ids,
        physical (N,) physical S2. Stages use it only where possession is a success / certificate requirement; credit,
        shaping and the lifecycle keep physical S2 (current_possession). The count is reference_finger_count's: a
        caller that needs several thresholds of the same signature counts once and compares it with each."""
        loaded, covered = reference_finger_count(self, signature, goal_ids)
        return torch.where(covered, loaded >= minimum_fingers, physical.to(torch.bool))

    @property
    def current_reference_possession(self) -> torch.Tensor:
        """Reference-finger possession of the latest physics tick (computed, never stored)."""
        return self.reference_possession_of(self.current_contact_signature, self.episode_goal_index, self.current_possession)

    @property
    def final_target_palm_position_object(self) -> torch.Tensor:
        return self._final_target_palm_position_object

    @property
    def final_target_palm_quaternion_object(self) -> torch.Tensor:
        return self._final_target_palm_quaternion_object

    @property
    def final_target_hand_q(self) -> torch.Tensor:
        return self._final_target_hand_q

    @property
    def object_reset_position_w(self) -> torch.Tensor:
        return self._object_reset_position_w

    @property
    def object_up_axis_object(self) -> torch.Tensor | None:
        """(N, 3) world +Z in the object frame of each environment's episode target's rest pose (the axis an object
        yaw turns about); None without a dataset-object catalog."""
        return None if self._object_catalog is None else self._object_rest_up_axis_object

    @property
    def object_rest_height_m(self) -> torch.Tensor:
        """(N,) the object origin's height above the table top [m] in each environment's episode target's rest pose."""
        return self._object_rest_height_m

    def set_object_reset_pose(self, env_ids, position_w: torch.Tensor) -> None:
        self._object_reset_position_w[env_ids] = position_w.to(
            self._object_reset_position_w.dtype
        )

    def set_object_rest_pose(self, env_ids, up_axis_object: torch.Tensor, height_m: torch.Tensor) -> None:
        """The episode targets' rest poses (TargetSet schema 4, a target's own): world +Z in the object frame at rest
        ``up_axis_object`` (len(env_ids), 3) and origin heights above the table top ``height_m`` (len(env_ids),) [m]."""
        self._object_rest_up_axis_object[env_ids] = up_axis_object.to(self._object_rest_up_axis_object.dtype)
        self._object_rest_height_m[env_ids] = height_m.to(self._object_rest_height_m.dtype)

    def sample_hand_feedforward_fight(self) -> None:
        meter = self.hand_feedforward_fight_meter
        state = self._hand_over_limit
        hand = self._env.action_manager.get_term("hand")
        # Endpoint semantics: the measured joints, the soft (command) range at them (with the coupled side soft limits
        # the side joints' range moves with the measured FE) and the held target projected into it, never the
        # control-start bounds.
        joint_pos = select_joints(self._robot.data.joint_pos.torch, hand, "_joint_ids")
        lower, upper = hand.controller._scaled_joint_limits(hand.command_joint_limits_at(joint_pos))
        actuator, columns = (state.actuator, state.columns)
        meter.sample(
            int(self._env.common_step_counter),
            joint_pos,
            torch.clamp(hand.controller.joint_pos_target, min=lower, max=upper),
            hand.feedforward_torque,
            lower,
            upper,
            state.nominal_stiffness,
            state.unit,
            actuator.effort_limit.index_select(1, columns),
            self.lifecycle.prelift_latched,
        )

    def _reference_pose_metrics(self) -> ReferencePoseMetrics:
        position_error = torch.linalg.vector_norm(
            self.final_target_pose_errors()[0], dim=-1
        )
        raw_blend = proximity_blend(
            position_error,
            self.cfg.hand_activation_start_m,
            self.cfg.hand_activation_full_m,
        )
        hand_q = select_joints(
            self._robot.data.joint_pos.torch, self, "_hand_joint_ids"
        )
        reference_pose_quality = reference_band_quality(
            hand_q,
            self._target_hand_q,
            self._hand_reference_tolerance,
            validate_tolerance_values=False,
        )
        pose_within_tolerance = reference_band_satisfied(
            hand_q,
            self._target_hand_q,
            self._hand_reference_tolerance,
            validate_tolerance_values=False,
        )
        pose_reference_cost = 1.0 - reference_pose_quality
        effective_blend = effective_reference_blend(
            raw_blend, self.lifecycle.pose_gate_latched
        )
        gated_pose_quality = pose_qualified_contact_quality(
            effective_blend, reference_pose_quality
        )
        return ReferencePoseMetrics(
            position_error,
            gated_pose_quality,
            reference_pose_quality,
            position_approach_quality(
                position_error, position_std_m=self.cfg.position_approach_std_m
            ),
            gated_pose_quality,
            pose_reference_cost,
            pose_within_tolerance,
        )

    def object_clearance_now(self) -> torch.Tensor:
        """(N,) the object's lowest collider point above the table top at its current pose (signed; -inf for an invalid
        pose): the clearance _sample_object_clearance stores each physics tick, for a reader between ticks."""
        table_z = self._env.scene.env_origins[:, 2] + self.cfg.table_surface_height_m
        if self._object_catalog is not None:
            return hull_table_clearance(self._asset.data.root_link_pose_w.torch, table_z, self._object_catalog)
        return box_table_clearance(self._asset.data.root_link_pose_w.torch, table_z, self.cfg.cube_half_extents_m)

    def _sample_object_clearance(self) -> None:
        self.object_clearance_m.copy_(self.object_clearance_now())
        sensor = self._env.scene.sensors[self.cfg.object_table_contact_sensor_name]
        force = sensor.data.force_matrix_w
        if hasattr(force, "torch"):
            force = force.torch
        if force is None:
            raise RuntimeError(
                "Object/Table clearance requires a filtered contact force matrix."
            )
        self.object_table_contact_force_n.copy_(object_table_force_magnitude(force))
        self.object_table_contacting.copy_(
            self.object_table_contact_force_n > self.cfg.object_table_contact_force_n
        )
        table_clear = (
            ~self.object_table_contacting & ~self.safety.current_table_contacting
        )
        self.airborne_ready.copy_(
            table_clear & (self.object_clearance_m >= self.cfg.post_lift_clearance_m)
        )
        self.prelift_airborne_ready.copy_(
            table_clear & (self.object_clearance_m >= self.cfg.prelift_clearance_m)
        )

    def _charge_object_table_press(self, live: torch.Tensor) -> None:
        object_weight_n = self._object_weight_n()
        force_n = torch.nan_to_num(
            self.object_table_contact_force_n,
            nan=self.cfg.hand_object_instant_limit_n,
            posinf=self.cfg.hand_object_instant_limit_n,
            neginf=0.0,
        )
        excess_force_n = (
            force_n - object_weight_n - self.cfg.object_table_press_allowance_n
        ).clamp_min(0.0)
        impulse_n_s = torch.where(live, excess_force_n * self._env.physics_dt, 0.0)
        self.object_table_excess_impulse_n_s += impulse_n_s
        # The charge per tick at most object_table_press_max_cost_rate per second (PLAN_D addendum B (a): AdjustOnTable's
        # 3 / s, the hand-table cost's cap; unbounded where a configuration leaves it at inf).
        self.safety.cumulative_table_cost += (
            self.cfg.object_table_press_cost_rate * impulse_n_s
        ).clamp_max(self.cfg.object_table_press_max_cost_rate * self._env.physics_dt)

    def _sample_inner_finger_forces(self) -> torch.Tensor:
        tracker = self._get_palmar_contact_tracker()
        tracker.sample()
        return tracker.forces_n

    def _sample_hand_over_limit(self, sample_step: int) -> None:
        state = self._hand_over_limit
        if state is None or not state.meter.is_new_tick(sample_step):
            return
        actuator, columns = (state.actuator, state.columns)
        stiffness = state.nominal_stiffness
        u = torque_over_limit(
            actuator.computed_effort.index_select(1, columns),
            actuator.effort_limit.index_select(1, columns),
            stiffness,
            state.unit,
        )
        state.meter.sample(sample_step, u, self.lifecycle.prelift_latched)
        # Feed-forward bias (hand_feedforward_bias.py): the soft (command) range, the held target projected into it,
        # the hard (PhysX) stops. The own-FF excursion beyond the soft range (FF cancelling the boundary pull-back) is
        # always charged; the drive a hard stop blocks only in free air.
        hand = self._env.action_manager.get_term("hand")
        joint_pos = select_joints(self._robot.data.joint_pos.torch, hand, "_joint_ids")
        soft = hand.command_joint_limits * float(hand.controller.cfg.joint_limit_scale)
        hard = select_joints(self._robot.data.joint_pos_limits.torch, hand, "_joint_ids")
        lower, upper = soft[..., 0], soft[..., 1]
        # One launch per tick (feedforward_bias_kernel.py; the torch steps hand_feedforward_bias.feedforward_bias_parts).
        motion, stop = FEEDFORWARD_BIAS_PARTS(
            joint_pos, lower, upper, hand.controller.joint_pos_target, hand.feedforward_torque, stiffness,
            hard[..., 0], hard[..., 1])
        unsupported = motion + stop
        if state.finger_support is None:
            state.finger_support = FingerSupport(self._get_hand_contact_view(), self._env.num_envs, joint_pos.device)
        excess = torch.maximum(joint_pos - upper, lower - joint_pos)
        state.meter.bias.sample(over_limit_cost(motion / state.unit),
                                over_limit_cost(unsupported / state.unit), state.finger_support.sample(),
                                unsupported > 0.0, excess > FEEDFORWARD_BIAS_WARNING_RAD)

    def _hand_over_limit_episode_metrics(self, ids) -> dict[str, torch.Tensor]:
        meter = self.hand_over_limit_meter
        ticks = meter.ticks[ids].clamp_min(1.0)
        steps = meter.steps[ids].clamp_min(1.0)
        torque_share = meter.torque_ticks[ids] / ticks[:, None]
        range_share = meter.range_steps[ids] / steps[:, None]
        metrics = {
            "Metrics/hand_command_over_limit/torque_J": meter.torque_cost_s[ids].mean(),
            "Metrics/hand_command_over_limit/torque_J_postlift": meter.torque_cost_postlift_s[
                ids
            ].mean(),
            "Metrics/hand_command_over_limit/range_J": meter.range_cost_s[ids].mean(),
            "Metrics/hand_command_over_limit/torque_share": torque_share.mean(),
            "Metrics/hand_command_over_limit/range_share": range_share.mean(),
            # A cached one-element table instead of a per-call upload (the same float32 value).
            "Metrics/hand_command_over_limit/ticks_per_step": constant(
                (float(meter.torque_step_ticks),), dtype=torch.float32, device=ticks.device)[0],
            "Metrics/hand_command_over_limit/ff_range_J": meter.ff_range_cost_s[ids].mean(),
            "Metrics/hand_command_over_limit/ff_range_share": (meter.ff_range_steps[ids] / steps[:, None]).mean(),
            **meter.bias.episode_metrics(ids, "Metrics/hand_command_over_limit"),
        }
        for name in HAND_OVER_LIMIT_METRIC_JOINTS:
            joint = SHARPA_JOINT_NAMES.index(name)
            tag = name.removeprefix("right_")
            metrics[f"Metrics/hand_command_over_limit/{tag}/torque_share"] = (
                torque_share[:, joint].mean()
            )
            metrics[f"Metrics/hand_command_over_limit/{tag}/u_max"] = meter.u_max[
                ids, joint
            ].mean()
            metrics[f"Metrics/hand_command_over_limit/{tag}/range_share"] = range_share[
                :, joint
            ].mean()
            metrics[f"Metrics/hand_command_over_limit/{tag}/range_mean"] = (
                meter.range_sum[ids, joint] / steps
            ).mean()
        return metrics

    def _default_object_z(self) -> torch.Tensor:
        return self._object_reset_position_w[:, 2]

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._empty_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._empty_actions

    @property
    def target_hand_q(self) -> torch.Tensor:
        return self._target_hand_q

    def _palm_errors_to(self, target_position_object, target_quaternion_object):
        object_pose = self._asset.data.root_link_pose_w.torch
        palm_pose = self._robot.data.body_link_pose_w.torch[:, self._goal_palm_body_id]
        palm_position_object, palm_quaternion_object = subtract_frame_transforms(
            object_pose[:, :3], object_pose[:, 3:7], palm_pose[:, :3], palm_pose[:, 3:7]
        )
        count = palm_position_object.shape[0]
        position_palm, quaternion_palm = subtract_frame_transforms(
            palm_position_object,
            palm_quaternion_object,
            target_position_object.expand(count, 3),
            target_quaternion_object.expand(count, 4),
        )
        return (position_palm, axis_angle_from_quat(quaternion_palm))

    def _get_hand_contact_view(self):
        view = self._hand_contact_view
        if view is not False:
            return view
        view = None
        sensors = getattr(self._env.scene, "sensors", None)
        names = tuple(self.cfg.hand_contact_sensor_names)
        if isinstance(sensors, dict) and all(
            (
                name in sensors
                and isinstance(
                    getattr(type(sensors[name]), "contact_view", None), property
                )
                and (getattr(sensors[name], "_physics_sim_view", None) is not None)
                for name in names
            )
        ):
            from manipulation.tasks.functional_grasping.core.sensing.hand_contact_view import (
                HandContactView,
            )

            per_prim = max(
                (sensors[name].cfg.max_contact_data_count_per_prim for name in names)
            )
            view = HandContactView(
                self._env, names, max_contact_data_count_per_prim=per_prim
            )
        self._hand_contact_view = view
        return view

    def _get_palmar_contact_tracker(self):
        if self._palmar_contact_tracker is None:
            from manipulation.tasks.functional_grasping.core.sensing.palmar_contacts import (
                PalmarContactTracker,
            )

            self._palmar_contact_tracker = PalmarContactTracker(
                self._env,
                force_threshold_n=self.cfg.possession_finger_force_n,
                contact_view=self._get_hand_contact_view(),
            )
        return self._palmar_contact_tracker

    def _object_weight_n(self) -> torch.Tensor:
        return self._asset.data.body_mass.torch[:, 0] * abs(
            self._env.cfg.sim.gravity[2]
        )

    def _init_object_reset_state(
        self, default_object_position_w: torch.Tensor, palm_body_id: int
    ) -> None:
        self._object_reset_position_w = default_object_position_w.clone()
        # The episode target's rest pose (set at each reset with a dataset-object catalog; upright at the origin before).
        self._object_rest_up_axis_object = torch.zeros_like(default_object_position_w)
        self._object_rest_up_axis_object[:, 2] = 1.0
        self._object_rest_height_m = torch.zeros_like(default_object_position_w[:, 2])
        self._goal_palm_body_id = palm_body_id


@configclass
class TaskStateCfg(ActionTermCfg):
    class_type: type = TaskStateTracker
    asset_name: str = "object"
    robot_asset_name: str = "robot"
    possession_finger_force_n: float = POSSESSION_FINGER_FORCE_N
    hand_contact_sensor_names: tuple[str, ...] = HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES
    object_partner_column: int = 0
    table_partner_column: int = 1
    hand_table_allowance_n: float = HAND_TABLE_ALLOWANCE_N
    hand_table_duration_cost_rate: float = TABLE_CONTACT_DURATION_COST_RATE
    hand_table_excess_force_cost_rate: float = TABLE_CONTACT_EXCESS_FORCE_COST_RATE
    hand_table_max_cost_rate: float = TABLE_CONTACT_MAXIMUM_COST_RATE
    hand_table_sustained_limit_n: float = HAND_TABLE_SUSTAINED_LIMIT_N
    sustained_limit_window_s: float = SUSTAINED_LIMIT_WINDOW_S
    hand_table_instant_limit_n: float = HAND_TABLE_INSTANT_LIMIT_N
    hand_object_instant_limit_n: float = HAND_OBJECT_INSTANT_LIMIT_N
    # The table backstop (core/sensing/safety.py; exp/fr3-table-clamp-20261127): the total table force's per-tick EMA
    # limit [N] in place of the per-body sustained / instant rules, and its weight; None keeps the per-body rules.
    table_force_ema_limit_n: float | None = None
    table_force_ema_alpha: float = 0.1
    hand_object_sustained_limit_n: float | None = HAND_OBJECT_SUSTAINED_LIMIT_N
    touch_ready_time_s: float = TOUCH_READY_TIME_S
    grasp_confirm_time_s: float = GRASP_CONFIRM_TIME_S
    grasp_stable_time_s: float = GRASP_STABLE_TIME_S
    pose_gate_release_time_s: float = POSE_GATE_RELEASE_TIME_S
    pose_gate_release_distance_m: float = POSE_GATE_RELEASE_DISTANCE_M
    hand_activation_start_m: float = HAND_REFERENCE_ACTIVATION_START_M
    hand_activation_full_m: float = HAND_REFERENCE_ACTIVATION_FULL_M
    position_approach_std_m: float = POSITION_APPROACH_STD_M
    hand_reference_tolerance_rad: tuple[float, ...] = HAND_REFERENCE_TOLERANCE_RAD
    pose_reference_contact_cost_rate: float = POSE_REFERENCE_CONTACT_COST_RATE
    pose_reference_grasp_cost_rate: float = POSE_REFERENCE_GRASP_COST_RATE
    terminal_pose_quality_enter: float = TERMINAL_POSE_QUALITY_ENTER
    terminal_pose_quality_keep: float = TERMINAL_POSE_QUALITY_KEEP
    lift_reference_height_m: float = TARGET_LIFT_HEIGHT_M
    prelift_clearance_m: float = PRELIFT_CLEARANCE_M
    post_lift_clearance_m: float = POST_LIFT_CLEARANCE_M
    object_table_contact_force_n: float = OBJECT_TABLE_CONTACT_FORCE_N
    object_table_contact_sensor_name: str = "table_object_contact"
    object_table_press_cost_rate: float = 0.0
    object_table_press_allowance_n: float = OBJECT_TABLE_PRESS_ALLOWANCE_N
    # The press charge's largest rate per second (inf: no cap; AdjustOnTable 3 / s, PLAN_D addendum B (a)).
    object_table_press_max_cost_rate: float = math.inf
    table_surface_height_m: float = 0.0
    object_catalog: tuple[DatasetObjectCfg, ...] = ()
    grasp_targets: tuple[GraspTargetCfg, ...] = (GraspTargetCfg(),)
    target_position_input_scale_m: float = 0.1
    final_position_tolerance_m: float = FINAL_POSITION_TOLERANCE_M
    final_rotation_tolerance_rad: float = FINAL_ROTATION_TOLERANCE_RAD
    final_hand_rms_tolerance_rad: float = FINAL_HAND_RMS_TOLERANCE_RAD
    final_hand_joint_tolerance_rad: tuple[float, ...] = FINAL_HAND_JOINT_TOLERANCE_RAD
    goal_position_smoothing_m: float = 0.001
    goal_rotation_smoothing_rad: float = math.radians(1.0)
    feedforward_fight_cost_rate: float = 0.05
    potential_discount: float = DISCOUNT
    certificate: CertificateWindowCfg | None = None
    cube_half_extents_m: tuple[float, float, float] = (0.03, 0.03, 0.03)


def get_task_state(env: ManagerBasedRLEnv) -> TaskStateTracker:
    term = env.action_manager.get_term(TASK_STATE_ACTION_TERM_NAME)
    if not isinstance(term, TaskStateTracker):
        raise TypeError(
            f"Action term {TASK_STATE_ACTION_TERM_NAME!r} is not a TaskStateTracker."
        )
    return term


def reference_finger_table(tracker) -> tuple:
    """``tracker``'s reference-contact table (TaskStateTracker.reference_table's) and its (target row, finger) mask of
    validated reference fingers (rows, 5), both built on first use and kept ("_fixed": out of continuation-pool scans)."""
    if tracker._fixed_reference_table is None:
        from manipulation.tasks.functional_grasping.core.mdp.reference_contact import (
            ANNOTATION_PATH, ReferenceTable, geometry_arrays)
        from manipulation.tasks.functional_grasping.core.targets.reference_contacts import read_reference_table

        params = tracker._env.cfg.events.reset_scene.params
        payload, _ = read_reference_table(params["target_set_path"])
        tracker._fixed_reference_table = ReferenceTable(payload, geometry_arrays(ANNOTATION_PATH)[0],
                                                        tracker.current_possession.device,
                                                        target_ids=params["selected_target_ids"])
    table = tracker._fixed_reference_table
    if tracker._fixed_reference_finger_mask is None:
        mask = torch.zeros((len(table.target_ids), 5), dtype=torch.bool, device=table.fingers.device)
        good = table.valid & (table.fingers >= 0)
        rows = torch.arange(len(table.target_ids), device=mask.device)[:, None].expand_as(table.fingers)
        mask[rows[good], table.fingers[good]] = True
        tracker._fixed_reference_finger_mask = mask
    return table, tracker._fixed_reference_finger_mask


def reference_finger_count(tracker, signature, goal_ids) -> tuple[torch.Tensor, torch.Tensor]:
    """(loaded, covered) of TaskStateTracker.reference_possession_of: per row the number (int64) of the target's validated
    reference fingers loaded in ``signature`` (N, 5) and whether the target is in the table with reference fingers
    (``covered``; a row that is not keeps physical S2). goal_ids (N,) target ids."""
    table, mask = reference_finger_table(tracker)
    slots, covered = table.slots(goal_ids.to(torch.long))
    return (signature.to(torch.bool) & mask[slots]).sum(dim=-1), covered


__all__ = [
    "GraspTargetCfg",
    "ReferencePoseMetrics",
    "TASK_STATE_ACTION_TERM_NAME",
    "TaskStateCfg",
    "TaskStateTracker",
    "TickSample",
    "duration_to_physics_steps",
    "get_task_state",
    "position_approach_quality",
    "reference_finger_count",
    "reference_finger_table",
    "validate_task_state_cfg",
]
