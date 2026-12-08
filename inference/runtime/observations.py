"""The checkpoint's actor observation groups from the robot's readings, the PC's command state and the episode's task.

The groups and their order are the checkpoint's (``policy``, ``feedforward_command``, ``lift_command``,
``object_shape``, ``hand_object_geometry``, ``hand_split``, ``policy_block``). Every term is the repository's term
(stages/adjustontable/observations.ArmPolicyObservationCfg, core/mdp/observations.py, LiftCommand,
core/mdp/object_shape.py, core/mdp/hand_object_geometry.py, core/mdp/split_observations.py, PolicyBlockObservation)
with its ``measured=True`` reading; the term classes are IsaacLab manager terms bound to the simulator, so their
``__call__`` bodies are restated here on the same helpers (``_normalize_position``, ``_rotation_6d_from_quat``,
``rotation_error_6d``, ``goal_error_magnitude``, ``reference_progress_from_error``, ``remaining_height_column``,
``HandLinkKinematics``, ``launch_snapshot``, ``SharpaMITAction.split_state``); inference/tools/compare_isaaclab.py
checks every column against IsaacLab on recorded inputs.

Frames: the FR3 base frame is the world here. The training's world has a vertical z axis and the base an identity
orientation (manipulation/robots/fr3_sharpa_cfg.py), and every actor input is either a base-frame quantity (the palm,
the object pose in the base frame), relative (object in palm, goal errors, the token snapshot) or a height difference
(the lift command, T - z_obj with T = base height + H), so with the base pose the identity and its twist zero the
terms' base-frame changes are identities and are left out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from isaaclab.utils.math import axis_angle_from_quat, subtract_frame_transforms

from manipulation.controllers.sharpa_mit import SharpaMITControllerCfg
from manipulation.robots import SHARPA_JOINT_NAMES, SHARPA_PALM_BODY_NAME
from manipulation.tasks.functional_grasping.core.mdp.object_shape import OBJECT_SHAPE_COLUMNS
from manipulation.tasks.functional_grasping.core.mdp.observations import (
    ARM_STATE_OBSERVATION_DIM,
    FEEDFORWARD_COMMAND_DIM,
    GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M,
    OBJECT_RELATIVE_POSITION_SCALE_M,
    PALM_ANGULAR_VELOCITY_SCALE_RAD_S,
    PALM_LINEAR_VELOCITY_SCALE_M_S,
    PALM_POSITION_SCALE_M,
    POLICY_TAIL_DIM,
    _normalize_joint_position,
    _normalize_joint_velocity,
    _normalize_position,
    _rotation_6d_from_quat,
    goal_error_magnitude,
    rotation_error_6d,
)
from manipulation.tasks.functional_grasping.core.mdp.split_observations import HAND_SPLIT_DIM
from manipulation.tasks.functional_grasping.core.sensing.hand_kinematics import HandLinkKinematics
from manipulation.tasks.functional_grasping.shape.keypoints import USD_KEYPOINTS_PATH, load_hand_keypoints
from manipulation.tasks.functional_grasping.shape.point_tokens import SNAPSHOT_WIDTH, launch_snapshot
from manipulation.tasks.functional_grasping.stages.adjustontable.course.tolerances import (
    COURSE_REFERENCE_POSITION_M,
    COURSE_REFERENCE_ROTATION_RAD,
    PALM_FINAL_POSITION_M,
    PALM_FINAL_ROTATION_RAD,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.lift import remaining_height_column
from manipulation.tasks.functional_grasping.stages.adjustontable.observations import (
    LiftCommand,
    ReferenceProgressObservation,
    reference_progress_from_error,
)

from .checkpoint import CheckpointConstants
from .commands import CommandSide
from .objects import ObjectRows

# The actor groups' widths (the terms' feature dims; hand_object_geometry the raw snapshot).
GROUP_WIDTHS = {"policy": ARM_STATE_OBSERVATION_DIM + POLICY_TAIL_DIM, "feedforward_command": FEEDFORWARD_COMMAND_DIM,
                "lift_command": LiftCommand.feature_dim, "object_shape": len(OBJECT_SHAPE_COLUMNS),
                "hand_object_geometry": SNAPSHOT_WIDTH, "hand_split": HAND_SPLIT_DIM, "policy_block": 1}


@dataclass
class Readings:
    """The readings of every lane in the FR3 base frame: joints (N, 7 / 22), the palm pose (N, 7) and twist (N, 6) by
    forward kinematics, the object pose (N, 7) and its age (N, 1) [s]."""

    arm_q: torch.Tensor
    arm_dq: torch.Tensor
    hand_q: torch.Tensor
    hand_dq: torch.Tensor
    palm_pose: torch.Tensor
    palm_vel: torch.Tensor
    object_pose: torch.Tensor
    object_age: torch.Tensor


@dataclass
class Task:
    """The episode's task of every lane: the final palm pose in the object frame (N, 3 / N, 4, normalized), the grasp
    hand (N, 22), the object's slot in the encoding rows (N,), the lift target T [m above the base] (N,) and the prelift
    latch (N,) bool."""

    palm_position: torch.Tensor
    palm_quaternion: torch.Tensor
    hand_q: torch.Tensor
    object_slot: torch.Tensor
    lift_target: torch.Tensor
    prelift: torch.Tensor


class _HandJoints:
    """The joint layout of the hand readings (SHARPA_JOINT_NAMES), as HandLinkKinematics resolves joint columns."""

    @staticmethod
    def find_joints(names, preserve_order: bool = True):
        return [SHARPA_JOINT_NAMES.index(name) for name in names], list(names)


class ActorObservations:
    """The actor groups of ``num_lanes`` lanes (module docstring) for the SAPG ``block``."""

    def __init__(self, constants: CheckpointConstants, num_lanes: int, device: torch.device, *, block: int) -> None:
        self.device = device
        n = int(num_lanes)

        def limits(values) -> torch.Tensor:
            table = torch.as_tensor(np.asarray(values), dtype=torch.float32, device=device)
            return table.expand(n, *table.shape)

        self.arm_limits = limits(constants.arm_joint_limits)
        self.arm_velocity_limits = limits(constants.arm_velocity_limits)
        self.arm_max_speed = torch.as_tensor(constants.arm_max_joint_speed, dtype=torch.float32, device=device)
        hard = limits(constants.hand_hard_limits)
        self.hand_hard_limits = hard
        self.hand_safe_limits = hard * SharpaMITControllerCfg().joint_limit_scale
        self.hand_soft_limits = limits(constants.hand_soft_limits)
        self.hand_velocity_limits = limits(constants.hand_velocity_limits)
        self.position_smoothing = constants.goal_position_smoothing_m
        self.rotation_smoothing = constants.goal_rotation_smoothing_rad
        self.target_scale = constants.target_position_input_scale_m
        self.block = float(block)
        names, links, offsets = load_hand_keypoints(USD_KEYPOINTS_PATH)
        bodies = sorted(set(links) | {SHARPA_PALM_BODY_NAME})
        self.kinematics = HandLinkKinematics(_HandJoints(), bodies, n, device)
        body_of = {link: index for index, link in enumerate(bodies)}
        self._palm_body = int(body_of[SHARPA_PALM_BODY_NAME])
        self._keypoint_body = wp.array(np.asarray([body_of[link] for link in links], dtype=np.int32), dtype=wp.int32,
                                       device=str(device))
        self._keypoint_offset = wp.array(np.asarray(offsets, dtype=np.float32), dtype=wp.vec3, device=str(device))
        self._snapshot = torch.zeros(n, SNAPSHOT_WIDTH, device=device)

    # -- the policy group's terms ------------------------------------------------------------------------------------
    def proprioception(self, r: Readings, pc: CommandSide) -> torch.Tensor:
        """ArmProprioceptionObservation."""
        arm_range = (self.arm_limits[..., 1] - self.arm_limits[..., 0]).clamp_min(1e-06)
        hand_range = torch.clamp_min(self.hand_safe_limits[..., 1] - self.hand_safe_limits[..., 0], 1e-06)
        return torch.cat((
            _normalize_position(r.palm_pose[:, :3], PALM_POSITION_SCALE_M), _rotation_6d_from_quat(r.palm_pose[:, 3:7]),
            _normalize_position(r.palm_vel[:, :3], PALM_LINEAR_VELOCITY_SCALE_M_S),
            _normalize_position(r.palm_vel[:, 3:], PALM_ANGULAR_VELOCITY_SCALE_RAD_S),
            _normalize_joint_position(r.arm_q, self.arm_limits),
            _normalize_joint_velocity(r.arm_dq, self.arm_velocity_limits),
            torch.clamp((pc.held_target - r.arm_q) / arm_range, min=-1.0, max=1.0),
            pc.velocity / self.arm_max_speed,
            _normalize_joint_position(r.hand_q, self.hand_safe_limits),
            _normalize_joint_velocity(r.hand_dq, self.hand_velocity_limits),
            torch.clamp((pc.hand_target - r.hand_q) / hand_range, min=-1.0, max=1.0)), dim=-1)

    @staticmethod
    def object_pose_in_palm(r: Readings) -> torch.Tensor:
        """ObjectPoseInPalmObservation."""
        p, q = subtract_frame_transforms(r.palm_pose[:, :3], r.palm_pose[:, 3:7], r.object_pose[:, :3],
                                         r.object_pose[:, 3:7])
        return torch.cat((_normalize_position(p, OBJECT_RELATIVE_POSITION_SCALE_M), _rotation_6d_from_quat(q)), dim=-1)

    @staticmethod
    def object_pose_in_base(r: Readings) -> torch.Tensor:
        """ObjectPoseInBaseObservation."""
        return torch.cat((_normalize_position(r.object_pose[:, :3], PALM_POSITION_SCALE_M),
                          _rotation_6d_from_quat(r.object_pose[:, 3:7])), dim=-1)

    @staticmethod
    def _palm_error(r: Readings, task: Task) -> tuple[torch.Tensor, torch.Tensor]:
        """The final target in the measured palm frame (position, quaternion): the tracker's goal_pose_error_at."""
        palm_po, palm_qo = subtract_frame_transforms(r.object_pose[:, :3], r.object_pose[:, 3:7], r.palm_pose[:, :3],
                                                     r.palm_pose[:, 3:7])
        return subtract_frame_transforms(palm_po, palm_qo, task.palm_position, task.palm_quaternion)

    def goal_error(self, r: Readings, task: Task) -> torch.Tensor:
        """GoalErrorObservation."""
        hand_range = torch.clamp_min(self.hand_soft_limits[..., 1] - self.hand_soft_limits[..., 0], 1e-06)
        hand_error = (task.hand_q - r.hand_q) / hand_range
        p, q = self._palm_error(r, task)
        position = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        rotation = torch.nan_to_num(axis_angle_from_quat(q), nan=0.0, posinf=0.0, neginf=0.0)
        position_obs = position / torch.sqrt(position.square().sum(dim=-1, keepdim=True) + self.position_smoothing ** 2)
        rotation_obs = rotation_error_6d(rotation) / torch.sqrt(rotation.square().sum(dim=-1, keepdim=True)
                                                                + self.rotation_smoothing ** 2)
        return torch.cat((position_obs, rotation_obs, hand_error.clamp(-1.0, 1.0)), dim=-1)

    def target_condition(self, task: Task) -> torch.Tensor:
        """TargetConditionObservation (the object-index column: the object's slot; the actor drops it)."""
        return torch.cat((task.object_slot.unsqueeze(-1).to(task.hand_q.dtype),
                          _normalize_position(task.palm_position, self.target_scale),
                          _rotation_6d_from_quat(task.palm_quaternion),
                          _normalize_joint_position(task.hand_q, self.hand_hard_limits)), dim=-1)

    def goal_error_magnitude(self, r: Readings, task: Task) -> torch.Tensor:
        """GoalErrorMagnitudeObservation (pos_reference_scale_m = GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M)."""
        p, q = self._palm_error(r, task)
        return goal_error_magnitude(p, axis_angle_from_quat(q), GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M)

    def goal_progress(self, r: Readings, task: Task) -> torch.Tensor:
        """ReferenceProgressObservation: the course's constant reference errors, its final tolerances and the prelift
        latch."""
        p, q = self._palm_error(r, task)
        distance = torch.linalg.vector_norm(p, dim=-1, keepdim=True)
        theta = torch.linalg.vector_norm(axis_angle_from_quat(q), dim=-1, keepdim=True)
        latched = task.prelift.unsqueeze(-1)
        cls = ReferenceProgressObservation
        return torch.cat((
            reference_progress_from_error(distance, COURSE_REFERENCE_POSITION_M, PALM_FINAL_POSITION_M,
                                          cls.MINIMUM_POSITION_SPAN_M, latched),
            reference_progress_from_error(theta, COURSE_REFERENCE_ROTATION_RAD, PALM_FINAL_ROTATION_RAD,
                                          cls.MINIMUM_ROTATION_SPAN_RAD, latched)), dim=-1)

    # -- the other groups --------------------------------------------------------------------------------------------
    def hand_object_geometry(self, r: Readings, task: Task, objects: ObjectRows) -> torch.Tensor:
        """HandObjectGeometryObservation: the keypoint links by the hand's forward kinematics of the measured joints on
        the palm reading, the token snapshot at the perceived object pose."""
        links = self.kinematics(r.hand_q.contiguous(), r.palm_pose.contiguous())
        registration = task.object_slot.to(device=self.device, dtype=torch.int32).contiguous()
        launch_snapshot(links, r.object_pose.contiguous(), registration, self._keypoint_body, self._keypoint_offset,
                        self._palm_body, objects, self._snapshot)
        return self._snapshot.clone()

    def build(self, r: Readings, task: Task, pc: CommandSide, objects: ObjectRows) -> TensorDict:
        policy = torch.cat((self.proprioception(r, pc), self.object_pose_in_palm(r), self.object_pose_in_base(r),
                            r.object_age, self.goal_error(r, task), self.target_condition(task),
                            self.goal_error_magnitude(r, task), self.goal_progress(r, task)), dim=-1)
        n = policy.shape[0]
        groups = {
            "policy": policy,
            "feedforward_command": pc.feedforward_command.clone(),
            "lift_command": remaining_height_column(task.lift_target, r.object_pose[:, 2])[:, None],
            "object_shape": objects.shape_inputs[task.object_slot],
            "hand_object_geometry": self.hand_object_geometry(r, task, objects),
            "hand_split": pc.split_state(r.hand_q).flatten(1),
            "policy_block": torch.full((n, 1), self.block, device=self.device),
        }
        return TensorDict(groups, batch_size=[n], device=self.device)


__all__ = ["ActorObservations", "GROUP_WIDTHS", "Readings", "Task"]
