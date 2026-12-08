"""Shared policy observations and numerical encoders."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv
import math
import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import axis_angle_from_quat
from isaaclab.utils.math import compute_pose_error
from isaaclab.utils.math import matrix_from_quat
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.utils.math import subtract_frame_transforms
from manipulation.controllers.static_com import mark_static_com_fresh
from manipulation.robots import FLOATING_BASE_JOINT_NAMES
from manipulation.robots import SHARPA_JOINT_NAMES
from manipulation.robots import SHARPA_PALM_BODY_NAME
from manipulation.tasks.functional_grasping.core.scene.object_catalog import (
    object_catalog,
)
from manipulation.tasks.functional_grasping.core.control.actions import (
    BaseDeltaPoseAction,
)
from manipulation.tasks.functional_grasping.core.control.actions import SharpaMITAction
from manipulation.tasks.functional_grasping.core.control.joint_index import (
    select_joints,
)
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    TaskStateTracker,
)
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    get_task_state,
)

PROPRIOCEPTION_DIM = 99
OBJECT_POSE_IN_PALM_DIM = 9
# The age of the estimator's delivered object pose [s] (ObjectPoseAgeObservation): the state block's last column.
OBJECT_POSE_AGE_DIM = 1
GOAL_ERROR_DIM = 31
ABSOLUTE_ERROR_MAGNITUDE_DIM = 2
GOAL_PROGRESS_DIM = 2
FEEDFORWARD_COMMAND_DIM = len(SHARPA_JOINT_NAMES)
FEEDFORWARD_COMMAND_KEY = "feedforward_command"
OBJECT_INDEX_DIM = 1
FINAL_GRASP_TARGET_DIM = 3 + 6 + len(SHARPA_JOINT_NAMES)
FINAL_GRASP_TARGET_CONDITION_DIM = OBJECT_INDEX_DIM + FINAL_GRASP_TARGET_DIM
STATE_OBSERVATION_DIM = PROPRIOCEPTION_DIM + OBJECT_POSE_IN_PALM_DIM + OBJECT_POSE_AGE_DIM
POLICY_OBSERVATION_DIM = (
    STATE_OBSERVATION_DIM
    + GOAL_ERROR_DIM
    + FINAL_GRASP_TARGET_CONDITION_DIM
    + ABSOLUTE_ERROR_MAGNITUDE_DIM
)
POLICY_OBSERVATION_WITH_PROGRESS_DIM = POLICY_OBSERVATION_DIM + GOAL_PROGRESS_DIM
# The policy group after its state block (goal error, target condition, magnitudes, progress), common to both robots.
POLICY_TAIL_DIM = POLICY_OBSERVATION_WITH_PROGRESS_DIM - STATE_OBSERVATION_DIM
# The FR3-mounted hand (AdjustOnTable): palm pose / twist in the FR3 base frame (15), the arm's joint positions,
# velocities, target errors and executed command velocities (4 x 7), the hand's terms (66); then the object's pose in
# the palm and in the base frame and the pose's age.
ARM_PROPRIOCEPTION_DIM = 15 + 4 * 7 + 3 * len(SHARPA_JOINT_NAMES)
# The arm proprioception's executed arm velocity columns: the PC's limiter state, a command (computed from the latents and
# the actor's own measured arm joints, core/control/arm_actions.py), not a sensor reading.
ARM_EXECUTED_VELOCITY_COLUMNS = (15 + 3 * 7, 15 + 4 * 7)
OBJECT_POSE_IN_BASE_DIM = 9
ARM_STATE_OBSERVATION_DIM = (ARM_PROPRIOCEPTION_DIM + OBJECT_POSE_IN_PALM_DIM + OBJECT_POSE_IN_BASE_DIM
                             + OBJECT_POSE_AGE_DIM)
POLICY_STATE_DIMS = (STATE_OBSERVATION_DIM, ARM_STATE_OBSERVATION_DIM)
# Base-frame positions (palm, object) over PALM_POSITION_SCALE_M = 1 m, no offset (the running observation
# normalization removes the constant part; user 11-20): no clamp over the reachable workspace.
PALM_POSITION_SCALE_M = 1.0
PALM_LINEAR_VELOCITY_SCALE_M_S = 3.0
PALM_ANGULAR_VELOCITY_SCALE_RAD_S = 2.5
OBJECT_RELATIVE_POSITION_SCALE_M = 1.0
FINAL_TARGET_POSITION_SCALE_M = 0.1
BASE_TARGET_POSITION_ERROR_SCALE_M = 0.05
BASE_TARGET_ROTATION_ERROR_SCALE_RAD = 0.25
POS_MAGNITUDE_FINE_SCALE_M = 0.05
POS_MAGNITUDE_REFERENCE_SCALE_M = 0.1
GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M = POS_MAGNITUDE_REFERENCE_SCALE_M
ROT_MAGNITUDE_FINE_SCALE_RAD = math.pi / 18.0
# The critic's copy of the actor's policy group, every measured input read from the simulated state
# (core/sensing/sensor_model.py).
TRUE_POLICY_GROUP = "policy_true"


def _normalize_position(position: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.clamp(position / scale, min=-1.0, max=1.0)


def _normalize_joint_position(
    joint_pos: torch.Tensor, joint_pos_limits: torch.Tensor
) -> torch.Tensor:
    lower = joint_pos_limits[..., 0]
    upper = joint_pos_limits[..., 1]
    joint_range = torch.clamp_min(upper - lower, 1e-06)
    return torch.clamp(2.0 * (joint_pos - lower) / joint_range - 1.0, min=-1.0, max=1.0)


def _normalize_joint_velocity(
    joint_vel: torch.Tensor, joint_vel_limits: torch.Tensor
) -> torch.Tensor:
    safe_limits = torch.clamp_min(torch.abs(joint_vel_limits), 1e-06)
    return torch.clamp(joint_vel / safe_limits, min=-1.0, max=1.0)


def encode_stage_progress(raw_progress: torch.Tensor) -> torch.Tensor:
    return torch.where(
        raw_progress < 0.0,
        torch.tanh(raw_progress),
        torch.where(
            raw_progress <= 1.0, raw_progress, 1.0 + torch.tanh(raw_progress - 1.0)
        ),
    )


def stage_progress_from_error(
    error: torch.Tensor, end_tolerance: torch.Tensor, stage_width: torch.Tensor
) -> torch.Tensor:
    zero_width = stage_width == 0.0
    denominator = torch.where(zero_width, torch.ones_like(stage_width), stage_width)
    raw_progress = 1.0 + (end_tolerance - error) / denominator
    return torch.where(
        zero_width, torch.ones_like(raw_progress), encode_stage_progress(raw_progress)
    )


def hand_stage_progress_from_error(
    error: torch.Tensor, tolerance: torch.Tensor, width: torch.Tensor
) -> torch.Tensor:
    denominator = torch.where(width > 0.0, width, tolerance)
    return encode_stage_progress(1.0 + (tolerance - error) / denominator)


def encode_position_scale(
    value: torch.Tensor,
    reference_scale_m: float = GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M,
) -> torch.Tensor:
    return torch.asinh(value / POS_MAGNITUDE_FINE_SCALE_M) / math.asinh(
        reference_scale_m / POS_MAGNITUDE_FINE_SCALE_M
    )


def encode_rotation_scale(value: torch.Tensor) -> torch.Tensor:
    return torch.asinh(value / ROT_MAGNITUDE_FINE_SCALE_RAD) / math.asinh(
        math.pi / ROT_MAGNITUDE_FINE_SCALE_RAD
    )


def goal_error_magnitude(
    pos_error: torch.Tensor,
    rot_error: torch.Tensor,
    pos_reference_scale_m: float = GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M,
) -> torch.Tensor:
    distance = torch.linalg.vector_norm(pos_error, dim=-1, keepdim=True)
    theta = torch.linalg.vector_norm(rot_error, dim=-1, keepdim=True)
    pos_magnitude = encode_position_scale(distance, pos_reference_scale_m)
    rot_magnitude = encode_rotation_scale(theta)
    return torch.cat([pos_magnitude, rot_magnitude], dim=-1)


def rotation_error_6d(rotation_vector: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(rotation_vector, dim=-1, keepdim=True)
    x, y, z = (rotation_vector / angle.clamp_min(1e-12)).unbind(-1)
    sine = torch.sin(angle).squeeze(-1)
    versine = 2.0 * torch.sin(0.5 * angle).square().squeeze(-1)
    return torch.stack(
        (
            versine * (x * x - 1.0),
            sine * z + versine * y * x,
            versine * z * x - sine * y,
            versine * x * y - sine * z,
            versine * (y * y - 1.0),
            sine * x + versine * z * y,
        ),
        dim=-1,
    )


class ProprioceptionObservation(ManagerTermBase):
    feature_dim = PROPRIOCEPTION_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._robot: Articulation = env.scene["robot"]
        self._base_joint_ids, base_joint_names = self._robot.find_joints(
            FLOATING_BASE_JOINT_NAMES, preserve_order=True
        )
        self._hand_joint_ids, hand_joint_names = self._robot.find_joints(
            SHARPA_JOINT_NAMES, preserve_order=True
        )
        if tuple(base_joint_names) != FLOATING_BASE_JOINT_NAMES:
            raise RuntimeError(
                f"Floating-base observation joint order mismatch: {tuple(base_joint_names)}."
            )
        if tuple(hand_joint_names) != SHARPA_JOINT_NAMES:
            raise RuntimeError(
                f"Sharpa observation joint order mismatch: {tuple(hand_joint_names)}."
            )
        palm_body_ids, palm_body_names = self._robot.find_bodies(
            SHARPA_PALM_BODY_NAME, preserve_order=True
        )
        if len(palm_body_ids) != 1:
            raise RuntimeError(
                f"Expected one palm named {SHARPA_PALM_BODY_NAME!r}; found {palm_body_names}."
            )
        self._palm_body_id = palm_body_ids[0]
        base_action = env.action_manager.get_term("base")
        if not isinstance(base_action, BaseDeltaPoseAction):
            raise TypeError(
                f"ProprioceptionObservation requires the local BaseDeltaPoseAction; got {type(base_action).__name__}."
            )
        self._base_action = base_action
        hand_action = env.action_manager.get_term("hand")
        if not isinstance(hand_action, SharpaMITAction):
            raise TypeError(
                f"ProprioceptionObservation requires the local SharpaMITAction; got {type(hand_action).__name__}."
            )
        self._hand_action = hand_action
        hard_hand_limits = self._robot.data.joint_pos_limits.torch[
            :, self._hand_joint_ids
        ]
        self._safe_hand_joint_limits = (
            hard_hand_limits * self._hand_action.controller.cfg.joint_limit_scale
        )
        self._sensors = get_sensor_model(env)

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        """``measured``: the actor's delayed reading of the joints and the palm (core/sensing/sensor_model.py); the
        commands (the held joint targets, the base pose command) are the host's own and never delayed. The fixed root's
        pose and velocity are constants."""
        del env
        robot = self._robot
        mark_static_com_fresh(robot.data)
        state = self._sensors.robot_state(measured)
        root_pose_w = robot.data.root_link_pose_w.torch
        root_vel_w = robot.data.root_link_vel_w.torch
        palm_pose_w = state.palm_pose_w
        palm_vel_w = state.palm_vel_w
        palm_pos_b, palm_quat_b = subtract_frame_transforms(
            root_pose_w[:, :3],
            root_pose_w[:, 3:7],
            palm_pose_w[:, :3],
            palm_pose_w[:, 3:7],
        )
        palm_linear_vel_b, palm_angular_vel_b = _relative_twist(
            root_pose_w[:, :3],
            root_pose_w[:, 3:7],
            root_vel_w,
            palm_pose_w[:, :3],
            palm_vel_w,
        )
        joint_pos = state.joint_pos
        joint_vel = state.joint_vel
        joint_pos_limits = robot.data.soft_joint_pos_limits.torch
        joint_vel_limits = robot.data.joint_vel_limits.torch
        base_joint_pos = select_joints(joint_pos, self, "_base_joint_ids")
        base_joint_vel = select_joints(joint_vel, self, "_base_joint_ids")
        hand_joint_pos = select_joints(joint_pos, self, "_hand_joint_ids")
        hand_joint_vel = select_joints(joint_vel, self, "_hand_joint_ids")
        hand_target_error = (
            self._hand_action.controller.joint_pos_target - hand_joint_pos
        )
        hand_joint_range = torch.clamp_min(
            self._safe_hand_joint_limits[..., 1] - self._safe_hand_joint_limits[..., 0],
            1e-06,
        )
        base_target_position_error, base_target_rotation_error = compute_pose_error(
            palm_pos_b,
            palm_quat_b,
            self._base_action.controller.desired_ee_pos_b,
            self._base_action.controller.desired_ee_quat_b,
            rot_error_type="axis_angle",
        )
        base_target_error = torch.cat(
            (
                _normalize_position(
                    base_target_position_error, BASE_TARGET_POSITION_ERROR_SCALE_M
                ),
                _normalize_position(
                    base_target_rotation_error, BASE_TARGET_ROTATION_ERROR_SCALE_RAD
                ),
            ),
            dim=-1,
        )
        base_target_error = torch.where(
            self._base_action.command_ready.unsqueeze(-1),
            base_target_error,
            torch.zeros_like(base_target_error),
        )
        observation = torch.cat(
            (
                _normalize_position(palm_pos_b, PALM_POSITION_SCALE_M),
                _rotation_6d_from_quat(palm_quat_b),
                _normalize_position(palm_linear_vel_b, PALM_LINEAR_VELOCITY_SCALE_M_S),
                _normalize_position(
                    palm_angular_vel_b, PALM_ANGULAR_VELOCITY_SCALE_RAD_S
                ),
                _normalize_joint_position(
                    base_joint_pos,
                    select_joints(joint_pos_limits, self, "_base_joint_ids"),
                ),
                _normalize_joint_velocity(
                    base_joint_vel,
                    select_joints(joint_vel_limits, self, "_base_joint_ids"),
                ),
                _normalize_joint_position(hand_joint_pos, self._safe_hand_joint_limits),
                _normalize_joint_velocity(
                    hand_joint_vel,
                    select_joints(joint_vel_limits, self, "_hand_joint_ids"),
                ),
                torch.clamp(hand_target_error / hand_joint_range, min=-1.0, max=1.0),
                base_target_error,
            ),
            dim=-1,
        )
        if observation.shape[-1] != self.feature_dim:
            raise RuntimeError(
                f"Floating proprioception must be {self.feature_dim}-D; got {observation.shape[-1]}."
            )
        return observation


class ArmProprioceptionObservation(ManagerTermBase):
    """The FR3-mounted hand's proprioception (ARM_PROPRIOCEPTION_DIM): the palm pose (position, 6-D rotation) and twist
    in the FR3 base frame, the arm joints normalized by their limits,
    their velocities by the velocity limits, the held arm target's error (q* - q) over the joint range clamped to
    [-1, 1] like the hand's, the executed arm joint velocity over its commanded maximum (the acceleration limiter's
    state), then the hand's positions, velocities and target errors as for the floating hand. The palm pose and twist
    are the simulator's palm body pose and velocity expressed in the FR3 base frame (on the robot: the FK of the
    measured joints). ``measured``: the actor's delayed reading of the joints and the palm (core/sensing/sensor_model.py;
    the arm joints without reading noise, the hand joints with it); the commands (the held arm and hand targets, the
    executed arm velocity) are the host's own and never delayed. The fixed base's pose and velocity are constants."""

    feature_dim = ARM_PROPRIOCEPTION_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        from manipulation.robots import FR3_JOINT_NAMES
        from manipulation.tasks.functional_grasping.core.control.arm_actions import FR3JointDeltaAction

        self._robot: Articulation = env.scene["robot"]
        self._arm_joint_ids, arm_names = self._robot.find_joints(FR3_JOINT_NAMES, preserve_order=True)
        self._hand_joint_ids, hand_names = self._robot.find_joints(SHARPA_JOINT_NAMES, preserve_order=True)
        if tuple(arm_names) != FR3_JOINT_NAMES or tuple(hand_names) != SHARPA_JOINT_NAMES:
            raise RuntimeError("Arm proprioception joint order mismatch.")
        palm_body_ids, palm_body_names = self._robot.find_bodies(SHARPA_PALM_BODY_NAME, preserve_order=True)
        if len(palm_body_ids) != 1:
            raise RuntimeError(f"Expected one palm named {SHARPA_PALM_BODY_NAME!r}; found {palm_body_names}.")
        self._palm_body_id = palm_body_ids[0]
        arm_action = env.action_manager.get_term("arm")
        if not isinstance(arm_action, FR3JointDeltaAction):
            raise TypeError(f"Arm proprioception requires FR3JointDeltaAction; got {type(arm_action).__name__}.")
        self._arm_action = arm_action
        hand_action = env.action_manager.get_term("hand")
        if not isinstance(hand_action, SharpaMITAction):
            raise TypeError(f"Arm proprioception requires SharpaMITAction; got {type(hand_action).__name__}.")
        self._hand_action = hand_action
        hard_hand_limits = self._robot.data.joint_pos_limits.torch[:, self._hand_joint_ids]
        self._safe_hand_joint_limits = hard_hand_limits * self._hand_action.controller.cfg.joint_limit_scale
        self._arm_joint_limits = self._robot.data.joint_pos_limits.torch[:, self._arm_joint_ids].clone()
        self._sensors = get_sensor_model(env)

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        del env
        robot = self._robot
        mark_static_com_fresh(robot.data)
        state = self._sensors.robot_state(measured)
        root_pose_w = robot.data.root_link_pose_w.torch
        root_vel_w = robot.data.root_link_vel_w.torch
        palm_pose_w = state.palm_pose_w
        palm_vel_w = state.palm_vel_w
        palm_pos_b, palm_quat_b = subtract_frame_transforms(
            root_pose_w[:, :3], root_pose_w[:, 3:7], palm_pose_w[:, :3], palm_pose_w[:, 3:7])
        palm_linear_vel_b, palm_angular_vel_b = _relative_twist(
            root_pose_w[:, :3], root_pose_w[:, 3:7], root_vel_w, palm_pose_w[:, :3], palm_vel_w)
        joint_pos = state.joint_pos
        joint_vel = state.joint_vel
        joint_vel_limits = robot.data.joint_vel_limits.torch
        arm_joint_pos = select_joints(joint_pos, self, "_arm_joint_ids")
        hand_joint_pos = select_joints(joint_pos, self, "_hand_joint_ids")
        arm_range = (self._arm_joint_limits[..., 1] - self._arm_joint_limits[..., 0]).clamp_min(1e-06)
        hand_range = torch.clamp_min(
            self._safe_hand_joint_limits[..., 1] - self._safe_hand_joint_limits[..., 0], 1e-06)
        arm = self._arm_action
        observation = torch.cat(
            (
                _normalize_position(palm_pos_b, PALM_POSITION_SCALE_M),
                _rotation_6d_from_quat(palm_quat_b),
                _normalize_position(palm_linear_vel_b, PALM_LINEAR_VELOCITY_SCALE_M_S),
                _normalize_position(palm_angular_vel_b, PALM_ANGULAR_VELOCITY_SCALE_RAD_S),
                _normalize_joint_position(arm_joint_pos, self._arm_joint_limits),
                _normalize_joint_velocity(select_joints(joint_vel, self, "_arm_joint_ids"),
                                          select_joints(joint_vel_limits, self, "_arm_joint_ids")),
                torch.clamp((arm.held_target - arm_joint_pos) / arm_range, min=-1.0, max=1.0),
                arm.velocity / arm.max_joint_speed,
                _normalize_joint_position(hand_joint_pos, self._safe_hand_joint_limits),
                _normalize_joint_velocity(select_joints(joint_vel, self, "_hand_joint_ids"),
                                          select_joints(joint_vel_limits, self, "_hand_joint_ids")),
                torch.clamp((self._hand_action.controller.joint_pos_target - hand_joint_pos) / hand_range,
                            min=-1.0, max=1.0),
            ),
            dim=-1,
        )
        if observation.shape[-1] != self.feature_dim:
            raise RuntimeError(f"Arm proprioception must be {self.feature_dim}-D; got {observation.shape[-1]}.")
        return observation


class ObjectPoseInBaseObservation(ManagerTermBase):
    """The object's pose in the FR3 base frame: position over PALM_POSITION_SCALE_M, 6-D rotation (the object pose in
    the palm frame stays a separate term). ``measured``: the estimator's object pose (core/sensing/sensor_model.py: bias,
    jitter, frame hold, dropout, tracking loss and registration) - the same one the object pose in the palm reads; the
    fixed base's pose is a constant."""

    feature_dim = OBJECT_POSE_IN_BASE_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._robot: Articulation = env.scene["robot"]
        self._sensors = get_sensor_model(env)

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        del env
        root_pose_w = self._robot.data.root_link_pose_w.torch
        object_pose_w = self._sensors.object_pose_w(measured)
        object_pos_b, object_quat_b = subtract_frame_transforms(
            root_pose_w[:, :3], root_pose_w[:, 3:7], object_pose_w[:, :3], object_pose_w[:, 3:7])
        return torch.cat((_normalize_position(object_pos_b, PALM_POSITION_SCALE_M),
                          _rotation_6d_from_quat(object_quat_b)), dim=-1)


class ObjectPoseInPalmObservation(ManagerTermBase):
    feature_dim = OBJECT_POSE_IN_PALM_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._robot: Articulation = env.scene["robot"]
        self._object: RigidObject = env.scene["object"]
        palm_body_ids, palm_body_names = self._robot.find_bodies(
            SHARPA_PALM_BODY_NAME, preserve_order=True
        )
        if len(palm_body_ids) != 1:
            raise RuntimeError(
                f"Expected one palm named {SHARPA_PALM_BODY_NAME!r}; found {palm_body_names}."
            )
        self._palm_body_id = palm_body_ids[0]
        self._sensors = get_sensor_model(env)

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        """``measured``: the estimator's object pose relative to the delayed palm (core/sensing/sensor_model.py)."""
        del env
        palm_pose_w = self._sensors.robot_state(measured).palm_pose_w
        object_pose_w = self._sensors.object_pose_w(measured)
        object_pos_p, object_quat_p = subtract_frame_transforms(
            palm_pose_w[:, :3],
            palm_pose_w[:, 3:7],
            object_pose_w[:, :3],
            object_pose_w[:, 3:7],
        )
        observation = torch.cat(
            (
                _normalize_position(object_pos_p, OBJECT_RELATIVE_POSITION_SCALE_M),
                _rotation_6d_from_quat(object_quat_p),
            ),
            dim=-1,
        )
        if observation.shape[-1] != self.feature_dim:
            raise RuntimeError(
                f"State-based vision must be {self.feature_dim}-D; got {observation.shape[-1]}."
            )
        return observation


class ObjectPoseAgeObservation(ManagerTermBase):
    """The age of the object pose the actor reads (user 11-20, Codex design round 2), one column in seconds: the policy
    time minus the exposure time of the estimator pose delivered to it, clipped to [0, 3] s (core/sensing/sensor_model.py
    SensorModelAction.object_pose_age_s). A held pose keeps its original exposure stamp, a registration's pose carries
    the stamp of the frame it was refined on, the reset's reading the reset's tick; a newly delivered pose's age is its
    delivery delay plus the time since. The actor reads no loss bit. The term has no simulated-state variant: the critic's
    copy of the policy group (``policy_true``) reads this same column, so it enters the critic once."""

    feature_dim = OBJECT_POSE_AGE_DIM
    COLUMNS = ("object_pose_age_s",)

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._sensors = get_sensor_model(env)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        del env
        return self._sensors.object_pose_age_s()


class GoalErrorObservation(ManagerTermBase):
    feature_dim = GOAL_ERROR_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._robot: Articulation = env.scene["robot"]
        self._hand_joint_ids, hand_names = self._robot.find_joints(
            SHARPA_JOINT_NAMES, preserve_order=True
        )
        if tuple(hand_names) != SHARPA_JOINT_NAMES:
            raise RuntimeError(
                f"Sharpa goal joint order mismatch: {tuple(hand_names)}."
            )
        tracker = get_task_state(env)
        if not isinstance(tracker, TaskStateTracker):
            raise TypeError("GoalErrorObservation requires TaskStateTracker.")
        self._tracker = tracker
        self._sensors = get_sensor_model(env)

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        """``measured``: the goal error from the estimator's object pose and the delayed palm and joints
        (core/sensing/sensor_model.py); the simulated state's error is the task state's own."""
        del env
        tracker = self._tracker
        sensors = self._sensors
        measured = measured and sensors.records
        joint_pos = sensors.robot_state(measured).joint_pos
        # The hand columns by a cached device index (a Python-list index uploads the list: a host synchronization).
        joint_limits = select_joints(self._robot.data.soft_joint_pos_limits.torch, self, "_hand_joint_ids")
        hand_range = torch.clamp_min(
            joint_limits[..., 1]
            - joint_limits[..., 0],
            1e-06,
        )
        hand_error = (
            tracker.final_target_hand_q - select_joints(joint_pos, self, "_hand_joint_ids")
        ) / hand_range
        if measured:
            position_error, rotation_error = tracker.goal_pose_error_at(
                sensors.object_pose_w(True), sensors.robot_state(True).palm_pose_w)
        else:
            position_error, rotation_error = tracker.goal_pose_error()
        delta_m = tracker.cfg.goal_position_smoothing_m
        position_observation = position_error / torch.sqrt(
            position_error.square().sum(dim=-1, keepdim=True) + delta_m**2
        )
        delta_rad = tracker.cfg.goal_rotation_smoothing_rad
        rotation_observation = rotation_error_6d(rotation_error) / torch.sqrt(
            rotation_error.square().sum(dim=-1, keepdim=True) + delta_rad**2
        )
        observation = torch.cat(
            (position_observation, rotation_observation, hand_error.clamp(-1.0, 1.0)),
            dim=-1,
        )
        if observation.shape[-1] != self.feature_dim:
            raise RuntimeError(
                f"Grasp goal observation must be {self.feature_dim}-D; got {observation.shape[-1]}."
            )
        return observation


class TargetConditionObservation(ManagerTermBase):
    feature_dim = FINAL_GRASP_TARGET_CONDITION_DIM
    _final_target_position_scale_m = FINAL_TARGET_POSITION_SCALE_M

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._robot: Articulation = env.scene["robot"]
        hand_joint_ids, hand_names = self._robot.find_joints(
            SHARPA_JOINT_NAMES, preserve_order=True
        )
        if tuple(hand_names) != SHARPA_JOINT_NAMES:
            raise RuntimeError(
                f"Sharpa final-target joint order mismatch: {tuple(hand_names)}."
            )
        self._hand_joint_ids = hand_joint_ids
        self._hand_joint_limits = self._robot.data.joint_pos_limits.torch[
            :, self._hand_joint_ids
        ]
        tracker = get_task_state(env)
        if not isinstance(tracker, TaskStateTracker):
            raise TypeError("TargetConditionObservation requires TaskStateTracker.")
        self._tracker = tracker
        self._final_target_position_scale_m = float(
            tracker.cfg.target_position_input_scale_m
        )

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        observation = torch.cat(
            (
                object_indices(env)
                .unsqueeze(-1)
                .to(self._tracker.final_target_hand_q.dtype),
                _normalize_position(
                    self._tracker.final_target_palm_position_object,
                    self._final_target_position_scale_m,
                ),
                _rotation_6d_from_quat(
                    self._tracker.final_target_palm_quaternion_object
                ),
                _normalize_joint_position(
                    self._tracker.final_target_hand_q, self._hand_joint_limits
                ),
            ),
            dim=-1,
        )
        if observation.shape != (env.num_envs, self.feature_dim):
            raise RuntimeError(
                f"Final grasp target condition must have shape {(env.num_envs, self.feature_dim)}; got {tuple(observation.shape)}."
            )
        # On the device (a host read would synchronize every observation): a non-finite target aborts the run.
        torch._assert_async(torch.isfinite(observation).all(), "Final grasp target condition contains non-finite values.")
        return observation


class GoalErrorMagnitudeObservation(ManagerTermBase):
    feature_dim = ABSOLUTE_ERROR_MAGNITUDE_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._robot = env.scene["robot"]
        self._object = env.scene["object"]
        palm_ids, _ = self._robot.find_bodies(
            SHARPA_PALM_BODY_NAME, preserve_order=True
        )
        if len(palm_ids) != 1:
            raise RuntimeError(
                "Absolute magnitude observation requires exactly one palm."
            )
        self._palm_body_id = palm_ids[0]
        self._tracker = get_task_state(env)
        self._sensors = get_sensor_model(env)

    def poses(self, measured: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """(palm, object) world poses (N, 7) as the actor reads them (``measured``) or as simulated."""
        return self._sensors.robot_state(measured).palm_pose_w, self._sensors.object_pose_w(measured)

    def __call__(
        self,
        env: ManagerBasedEnv,
        pos_reference_scale_m: float = POS_MAGNITUDE_REFERENCE_SCALE_M,
        measured: bool = True,
    ) -> torch.Tensor:
        del env
        palm_pose, object_pose = self.poses(measured)
        palm_position, palm_quaternion = subtract_frame_transforms(
            object_pose[:, :3], object_pose[:, 3:7], palm_pose[:, :3], palm_pose[:, 3:7]
        )
        pos_error, error_quaternion = subtract_frame_transforms(
            palm_position,
            palm_quaternion,
            self._tracker.final_target_palm_position_object,
            self._tracker.final_target_palm_quaternion_object,
        )
        rot_error = axis_angle_from_quat(error_quaternion)
        return goal_error_magnitude(pos_error, rot_error, pos_reference_scale_m)


def zero_goal_progress(env: ManagerBasedEnv) -> torch.Tensor:
    return torch.zeros((env.num_envs, 2), device=env.device)


class FeedforwardCommandObservation(ManagerTermBase):
    feature_dim = FEEDFORWARD_COMMAND_DIM

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        hand_action = env.action_manager.get_term("hand")
        if not isinstance(hand_action, SharpaMITAction):
            raise TypeError(
                f"Hand feed-forward observation requires SharpaMITAction; got {type(hand_action).__name__}."
            )
        self._hand_action = hand_action

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        return self._hand_action.feedforward_command


def object_indices(env: ManagerBasedEnv) -> torch.Tensor:
    """Every environment's object as its configured catalog slot (global: a rank-local catalog's compact index would
    name another object on another rank)."""
    catalog = object_catalog(env)
    if catalog is not None:
        return catalog.global_env_object_index
    return torch.zeros(env.num_envs, dtype=torch.long, device=env.device)


@configclass
class FeedforwardCommandObservationCfg(ObsGroup):
    command = ObsTerm(func=FeedforwardCommandObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


class PolicyBlockObservation(ManagerTermBase):
    """Every environment's SAPG policy block (core/rl/sapg.py): a constant policy selector, not a sensor. The leader
    until a runner binds its layout (sapg.bind_policy_blocks); playback binds the evaluated block."""

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        blocks = cfg.params["blocks"]
        if type(blocks) is not int or blocks < 2:
            raise ValueError("The policy block observation needs at least two blocks.")
        env.policy_block_ids = torch.full((env.num_envs,), blocks - 1, dtype=torch.long, device=env.device)

    def __call__(self, env: ManagerBasedEnv, blocks: int) -> torch.Tensor:
        return env.policy_block_ids[:, None].to(torch.float32)


@configclass
class PolicyBlockObservationCfg(ObsGroup):
    block = ObsTerm(func=PolicyBlockObservation, params={"blocks": 4})

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


def _rotation_6d_from_quat(quat: torch.Tensor) -> torch.Tensor:
    rotation = matrix_from_quat(quat)
    return torch.cat((rotation[..., :, 0], rotation[..., :, 1]), dim=-1)


def _relative_twist(
    reference_pos_w: torch.Tensor,
    reference_quat_w: torch.Tensor,
    reference_vel_w: torch.Tensor,
    target_pos_w: torch.Tensor,
    target_vel_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    offset_w = target_pos_w - reference_pos_w
    relative_linear_w = (
        target_vel_w[:, :3]
        - reference_vel_w[:, :3]
        - torch.cross(reference_vel_w[:, 3:], offset_w, dim=-1)
    )
    relative_angular_w = target_vel_w[:, 3:] - reference_vel_w[:, 3:]
    return (
        quat_apply_inverse(reference_quat_w, relative_linear_w),
        quat_apply_inverse(reference_quat_w, relative_angular_w),
    )


def true_policy_group(policy: ObsGroup) -> ObsGroup:
    """The critic's copy of a policy group: the same terms reading the simulated state (``measured=False``)."""
    import copy
    import inspect

    group = copy.deepcopy(policy)
    for term in vars(group).values():
        if (isinstance(term, ObsTerm) and inspect.isclass(term.func)
                and "measured" in inspect.signature(term.func.__call__).parameters):
            term.params = {**(term.params or {}), "measured": False}
    return group


@configclass
class PolicyObservationCfg(ObsGroup):
    proprioception = ObsTerm(func=ProprioceptionObservation)
    object_pose_in_palm = ObsTerm(func=ObjectPoseInPalmObservation)
    # The state block's last column: the delivered object pose's age [s].
    object_pose_age = ObsTerm(func=ObjectPoseAgeObservation)
    goal_error = ObsTerm(func=GoalErrorObservation)
    target_condition = ObsTerm(func=TargetConditionObservation)
    goal_error_magnitude = ObsTerm(func=GoalErrorMagnitudeObservation)
    goal_progress = ObsTerm(func=zero_goal_progress)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


__all__ = [
    "ARM_EXECUTED_VELOCITY_COLUMNS",
    "ARM_PROPRIOCEPTION_DIM",
    "ARM_STATE_OBSERVATION_DIM",
    "ArmProprioceptionObservation",
    "OBJECT_POSE_AGE_DIM",
    "OBJECT_POSE_IN_BASE_DIM",
    "ObjectPoseAgeObservation",
    "ObjectPoseInBaseObservation",
    "POLICY_STATE_DIMS",
    "POLICY_TAIL_DIM",
    "FEEDFORWARD_COMMAND_DIM",
    "FEEDFORWARD_COMMAND_KEY",
    "FeedforwardCommandObservation",
    "FeedforwardCommandObservationCfg",
    "GOAL_ERROR_DIM",
    "GoalErrorMagnitudeObservation",
    "GoalErrorObservation",
    "ObjectPoseInPalmObservation",
    "POLICY_OBSERVATION_DIM",
    "POLICY_OBSERVATION_WITH_PROGRESS_DIM",
    "PolicyBlockObservation",
    "PolicyBlockObservationCfg",
    "PolicyObservationCfg",
    "ProprioceptionObservation",
    "TRUE_POLICY_GROUP",
    "TargetConditionObservation",
    "encode_stage_progress",
    "goal_error_magnitude",
    "hand_stage_progress_from_error",
    "object_indices",
    "rotation_error_6d",
    "stage_progress_from_error",
    "true_policy_group",
    "zero_goal_progress",
]
