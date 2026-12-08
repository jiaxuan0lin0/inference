"""The checkpoint's actor observation groups from a perception tier's reading, the PC's own command state and the
episode's task (no simulator object).

The groups and their order are the checkpoint's (checkpoint.ACTOR_GROUPS); every term is the repository's term
(stages/adjustontable/observations.ArmPolicyObservationCfg, core/mdp/observations.py, core/mdp/object_shape.py,
core/mdp/hand_object_geometry.py, core/mdp/split_observations.py) with its ``measured=True`` reading. The term classes
are IsaacLab ManagerTermBase objects welded to the environment (scene articulations, the action terms and the sensor
model by isinstance), so their ``__call__`` bodies are restated here line for line on the same repository helpers
(_normalize_position, _rotation_6d_from_quat, _relative_twist, rotation_error_6d, goal_error_magnitude,
reference_progress_from_error, remaining_height_column, the shape table, the token table's snapshot kernel and the
hand's link kinematics); gates/obs_compare.py checks every column against IsaacLab on recorded inputs.

``Reading``: what the actor reads at a control step - the delayed joints (arm and hand, the hand with its reading noise),
the delayed palm pose and twist, the delivered object pose and its age (the perception tier's; sensing/). ``TaskInputs``:
the episode's target (the final palm pose in the object frame, the grasp hand, the object's catalog slot), the lift
target T (native) or T-hat (deployable) and whether a physics tick has run in the episode (the course's prelift latch:
the lifecycle latches it at the first tick without an overload, i.e. from the second observation of an episode on).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from isaaclab.utils.math import axis_angle_from_quat, subtract_frame_transforms

from manipulation.robots import SHARPA_PALM_BODY_NAME
from manipulation.tasks.functional_grasping.core.mdp.hand_object_geometry import REGISTRATION_TOLERANCE_M
from manipulation.tasks.functional_grasping.core.mdp.object_shape import (
    OBJECT_SHAPE_COLUMNS,
    RADIUS_AGREEMENT,
    shape_object_name,
)
from manipulation.tasks.functional_grasping.core.mdp.observations import (
    GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M,
    OBJECT_RELATIVE_POSITION_SCALE_M,
    PALM_ANGULAR_VELOCITY_SCALE_RAD_S,
    PALM_LINEAR_VELOCITY_SCALE_M_S,
    PALM_POSITION_SCALE_M,
    _normalize_joint_position,
    _normalize_joint_velocity,
    _normalize_position,
    _relative_twist,
    _rotation_6d_from_quat,
    goal_error_magnitude,
    rotation_error_6d,
)
from manipulation.tasks.functional_grasping.core.sensing.hand_kinematics import HandLinkKinematics
from manipulation.tasks.functional_grasping.shape.keypoints import load_hand_keypoints
from manipulation.tasks.functional_grasping.shape.point_tokens import (
    SNAPSHOT_WIDTH,
    PointTokenTable,
    launch_snapshot,
)
from manipulation.tasks.functional_grasping.shape.policy_table import PolicyShapeTable
from manipulation.tasks.functional_grasping.stages.adjustontable.course.tolerances import (
    COURSE_REFERENCE_POSITION_M,
    COURSE_REFERENCE_ROTATION_RAD,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.lift import remaining_height_column
from manipulation.tasks.functional_grasping.stages.adjustontable.observations import (
    ReferenceProgressObservation,
    reference_progress_from_error,
)
from manipulation.tasks.functional_grasping.stages.adjustontable.task_state import course_tolerance_bounds

from evalbench.judge.shim import ShimArticulation

from .actions import ARM, HAND, CommandSide


@dataclass
class Reading:
    """The actor's readings at a control step (every lane): ``joint_pos`` / ``joint_vel`` (N, 29) canonical order,
    ``palm_pose`` (N, 7) and ``palm_vel`` (N, 6) world [m, xyzw; m/s, rad/s], ``object_pose`` (N, 7) the delivered
    object pose (root origin, world), ``object_age`` (N, 1) [s]."""

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    palm_pose: torch.Tensor
    palm_vel: torch.Tensor
    object_pose: torch.Tensor
    object_age: torch.Tensor


@dataclass
class TaskInputs:
    """The episode's task as the actor reads it (every lane): ``palm_position`` (N, 3) / ``palm_quaternion`` (N, 4) the
    final palm pose in the object frame, ``hand_q`` (N, 22) the grasp hand, ``object_index`` (N,) the object's configured
    catalog slot, ``lift_target`` (N,) T or T-hat [world z, m], ``prelift`` (N,) bool (a tick has run: module
    docstring), ``root_pose`` (N, 7) / ``root_vel`` (N, 6) the FR3 base's (fixed) pose and twist."""

    palm_position: torch.Tensor
    palm_quaternion: torch.Tensor
    hand_q: torch.Tensor
    object_index: torch.Tensor
    lift_target: torch.Tensor
    prelift: torch.Tensor
    root_pose: torch.Tensor
    root_vel: torch.Tensor


@dataclass(frozen=True)
class EncodingFiles:
    """The frozen shape table and the point-token table of ``count`` consecutive slots of a configured catalog: the
    files its objects' encoding rows (the actor's object_shape row and point-token row, gathered by the object's slot)
    are read from."""

    count: int
    shape_table: str
    point_tokens: str


@dataclass(frozen=True)
class CatalogTokens:
    """The point-token rows of a configured catalog, one per slot, joined from its parts' PointTokenTables: the arrays
    the snapshot kernel (point_tokens.launch_snapshot) and the actor's resident table (checkpoint.attach_token_table)
    read."""

    points: torch.Tensor
    normals: torch.Tensor
    order: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    scales: torch.Tensor

    @classmethod
    def join(cls, tables) -> CatalogTokens:
        return cls(*(torch.cat([getattr(t, f.name) for t in tables]).contiguous() for f in fields(cls)))


class ActorObservations:
    """The actor groups of ``num_lanes`` lanes. ``env_cfg`` the checkpoint's environment configuration, ``layout`` the
    robot layout, ``catalog`` the object catalog (its configured objects: the shape and token tables' rows),
    ``blocks`` / ``block`` the SAPG blocks and the evaluated block (the leader). ``encodings``: the files of the
    configured catalog's encoding rows in slot order (EncodingFiles; default the environment configuration's shape and
    point-token tables for every slot)."""

    def __init__(self, env_cfg, layout, num_lanes: int, catalog, *, block: int, device="cpu",
                 encodings: Sequence[EncodingFiles] | None = None) -> None:
        device = torch.device(device)
        self.device = device
        state = env_cfg.actions.task_state
        self.num_lanes = int(num_lanes)
        f = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)  # noqa: E731
        hard, soft, vel = f(layout.joint_pos_limits), f(layout.soft_joint_pos_limits), f(layout.joint_vel_limits)
        n = self.num_lanes
        self.arm_limits = hard[:ARM].expand(n, ARM, 2)
        self.hand_safe_limits = (hard[ARM:] * float(env_cfg.actions.hand.controller.joint_limit_scale)).expand(n, HAND, 2)
        self.hand_soft_limits = soft[ARM:].expand(n, HAND, 2)
        self.hand_hard_limits = hard[ARM:].expand(n, HAND, 2)
        self.velocity_limits = vel.expand(n, ARM + HAND)
        self.arm_max_speed = f(env_cfg.actions.arm.max_joint_speed_rad_s)
        self.position_smoothing = float(state.goal_position_smoothing_m)
        self.rotation_smoothing = float(state.goal_rotation_smoothing_rad)
        self.target_scale = float(state.target_position_input_scale_m)
        self.bounds = course_tolerance_bounds(state)
        self.block = float(block)
        # The frozen shape table and the point-token table of the configured catalog objects (core/mdp/object_shape.
        # policy_shape_table, hand_object_geometry.hand_object_token_table, with their checks), each run of slots from
        # its own files (policy/backend.py: the training objects from the checkpoint's, objects appended after them
        # from the run's asset index).
        specs = catalog.configured_specs
        names, scales = [shape_object_name(spec.usd_path) for spec in specs], [spec.scale for spec in specs]
        parts = (tuple(encodings) if encodings is not None
                 else (EncodingFiles(len(specs), env_cfg.shape_table_path, env_cfg.point_token_table_path),))
        if sum(part.count for part in parts) != len(specs) or any(part.count < 1 for part in parts):
            raise ValueError("The encoding files must cover the configured catalog's slots, each part at least one.")
        shapes, tokens, start = [], [], 0
        for part in parts:
            rows = slice(start, start + part.count)
            shape = PolicyShapeTable(part.shape_table, names[rows], scales[rows], device=device)
            if shape.columns != OBJECT_SHAPE_COLUMNS:
                raise ValueError("The shape table's columns are not the object_shape input's.")
            shapes.append(shape)
            tokens.append(PointTokenTable(part.point_tokens, names[rows], scales[rows], device=device))
            start += part.count
        # (configured slots, OBJECT_SHAPE_COLUMNS) the object_shape rows.
        self.shape_inputs = torch.cat([shape.global_inputs for shape in shapes])
        shape_radius = torch.cat([shape.radius_m for shape in shapes])
        radius = torch.linalg.vector_norm(catalog.surface_points_m.to(shape_radius), dim=-1).amax(-1)
        ratio = radius / shape_radius[list(catalog.global_slots)]
        if not bool(((ratio - 1).abs() <= RADIUS_AGREEMENT).all()):
            raise ValueError("Catalog object radii differ from the shape table's.")
        self.tokens = CatalogTokens.join(tokens)
        slots = torch.tensor(catalog.global_slots, dtype=torch.long, device=self.tokens.points.device)
        metric = self.tokens.points[slots] * self.tokens.scales[slots, None, None]
        if not bool((metric - catalog.surface_points_m.to(metric)).abs().amax() < REGISTRATION_TOLERANCE_M):
            raise ValueError("The token table's clouds x scale differ from the catalog's.")
        keypoint_names, links, offsets = load_hand_keypoints(env_cfg.hand_keypoints_path)
        bodies = sorted(set(links) | {SHARPA_PALM_BODY_NAME})
        self.kinematics = HandLinkKinematics(ShimArticulation(layout, 1, "cpu"), bodies, n, device)
        body_of = {link: index for index, link in enumerate(bodies)}
        self._palm_body = int(body_of[SHARPA_PALM_BODY_NAME])
        self._keypoint_body = wp.array(np.asarray([body_of[link] for link in links], dtype=np.int32), dtype=wp.int32,
                                       device=str(device))
        self._keypoint_offset = wp.array(np.asarray(offsets, dtype=np.float32), dtype=wp.vec3, device=str(device))
        self._snapshot = torch.zeros(n, SNAPSHOT_WIDTH, device=device)

    # -- the terms -------------------------------------------------------------------------------------------------------
    def proprioception(self, r: Reading, task: TaskInputs, pc: CommandSide) -> torch.Tensor:
        """observations.ArmProprioceptionObservation (measured)."""
        root = task.root_pose
        palm_pos_b, palm_quat_b = subtract_frame_transforms(root[:, :3], root[:, 3:7], r.palm_pose[:, :3],
                                                            r.palm_pose[:, 3:7])
        lin_b, ang_b = _relative_twist(root[:, :3], root[:, 3:7], task.root_vel, r.palm_pose[:, :3], r.palm_vel)
        arm_q, hand_q = r.joint_pos[:, :ARM], r.joint_pos[:, ARM:]
        arm_range = (self.arm_limits[..., 1] - self.arm_limits[..., 0]).clamp_min(1e-06)
        hand_range = torch.clamp_min(self.hand_safe_limits[..., 1] - self.hand_safe_limits[..., 0], 1e-06)
        return torch.cat((
            _normalize_position(palm_pos_b, PALM_POSITION_SCALE_M), _rotation_6d_from_quat(palm_quat_b),
            _normalize_position(lin_b, PALM_LINEAR_VELOCITY_SCALE_M_S),
            _normalize_position(ang_b, PALM_ANGULAR_VELOCITY_SCALE_RAD_S),
            _normalize_joint_position(arm_q, self.arm_limits),
            _normalize_joint_velocity(r.joint_vel[:, :ARM], self.velocity_limits[:, :ARM]),
            torch.clamp((pc.held_target - arm_q) / arm_range, min=-1.0, max=1.0),
            pc.velocity / self.arm_max_speed,
            _normalize_joint_position(hand_q, self.hand_safe_limits),
            _normalize_joint_velocity(r.joint_vel[:, ARM:], self.velocity_limits[:, ARM:]),
            torch.clamp((pc.hand_target - hand_q) / hand_range, min=-1.0, max=1.0)), dim=-1)

    def object_pose_in_palm(self, r: Reading) -> torch.Tensor:
        p, q = subtract_frame_transforms(r.palm_pose[:, :3], r.palm_pose[:, 3:7], r.object_pose[:, :3],
                                         r.object_pose[:, 3:7])
        return torch.cat((_normalize_position(p, OBJECT_RELATIVE_POSITION_SCALE_M), _rotation_6d_from_quat(q)), dim=-1)

    def object_pose_in_base(self, r: Reading, task: TaskInputs) -> torch.Tensor:
        root = task.root_pose
        p, q = subtract_frame_transforms(root[:, :3], root[:, 3:7], r.object_pose[:, :3], r.object_pose[:, 3:7])
        return torch.cat((_normalize_position(p, PALM_POSITION_SCALE_M), _rotation_6d_from_quat(q)), dim=-1)

    def _goal_pose(self, r: Reading, task: TaskInputs):
        """tracker.goal_pose_error_at: the final target in the measured palm frame (position, rotation vector)."""
        palm_po, palm_qo = subtract_frame_transforms(r.object_pose[:, :3], r.object_pose[:, 3:7], r.palm_pose[:, :3],
                                                     r.palm_pose[:, 3:7])
        p, q = subtract_frame_transforms(palm_po, palm_qo, task.palm_position, task.palm_quaternion)
        return (torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0),
                torch.nan_to_num(axis_angle_from_quat(q), nan=0.0, posinf=0.0, neginf=0.0))

    def goal_error(self, r: Reading, task: TaskInputs) -> torch.Tensor:
        """observations.GoalErrorObservation (measured)."""
        limits = self.hand_soft_limits
        hand_range = torch.clamp_min(limits[..., 1] - limits[..., 0], 1e-06)
        hand_error = (task.hand_q - r.joint_pos[:, ARM:]) / hand_range
        position, rotation = self._goal_pose(r, task)
        position_obs = position / torch.sqrt(position.square().sum(dim=-1, keepdim=True) + self.position_smoothing ** 2)
        rotation_obs = rotation_error_6d(rotation) / torch.sqrt(rotation.square().sum(dim=-1, keepdim=True)
                                                                + self.rotation_smoothing ** 2)
        return torch.cat((position_obs, rotation_obs, hand_error.clamp(-1.0, 1.0)), dim=-1)

    def target_condition(self, task: TaskInputs) -> torch.Tensor:
        """observations.TargetConditionObservation."""
        return torch.cat((task.object_index.unsqueeze(-1).to(task.hand_q.dtype),
                          _normalize_position(task.palm_position, self.target_scale),
                          _rotation_6d_from_quat(task.palm_quaternion),
                          _normalize_joint_position(task.hand_q, self.hand_hard_limits)), dim=-1)

    def _palm_error(self, r: Reading, task: TaskInputs):
        palm_po, palm_qo = subtract_frame_transforms(r.object_pose[:, :3], r.object_pose[:, 3:7], r.palm_pose[:, :3],
                                                     r.palm_pose[:, 3:7])
        p, q = subtract_frame_transforms(palm_po, palm_qo, task.palm_position, task.palm_quaternion)
        return p, q

    def goal_error_magnitude(self, r: Reading, task: TaskInputs) -> torch.Tensor:
        p, q = self._palm_error(r, task)
        return goal_error_magnitude(p, axis_angle_from_quat(q), GRASP_POS_MAGNITUDE_REFERENCE_SCALE_M)

    def goal_progress(self, r: Reading, task: TaskInputs) -> torch.Tensor:
        """observations.ReferenceProgressObservation (measured; the prelift latch)."""
        p, q = self._palm_error(r, task)
        distance = torch.linalg.vector_norm(p, dim=-1, keepdim=True)
        theta = torch.linalg.vector_norm(axis_angle_from_quat(q), dim=-1, keepdim=True)
        latched = task.prelift.unsqueeze(-1)
        cls = ReferenceProgressObservation
        return torch.cat((
            reference_progress_from_error(distance, COURSE_REFERENCE_POSITION_M, self.bounds.final_position_m,
                                          cls.MINIMUM_POSITION_SPAN_M, latched),
            reference_progress_from_error(theta, COURSE_REFERENCE_ROTATION_RAD, self.bounds.final_rotation_rad,
                                          cls.MINIMUM_ROTATION_SPAN_RAD, latched)), dim=-1)

    def hand_object_geometry(self, r: Reading, task: TaskInputs) -> torch.Tensor:
        """hand_object_geometry.HandObjectGeometryObservation (measured): the links by the hand's forward kinematics of
        the measured joints on the measured palm, the token snapshot at the delivered object pose."""
        links = self.kinematics(r.joint_pos.contiguous(), r.palm_pose.contiguous())
        registration = task.object_index.to(device=self.device, dtype=torch.int32).contiguous()
        launch_snapshot(links, r.object_pose.contiguous(), registration, self._keypoint_body, self._keypoint_offset,
                        self._palm_body, self.tokens, self._snapshot)
        return self._snapshot.clone()

    def hand_split(self, r: Reading, pc: CommandSide) -> torch.Tensor:
        """SharpaMITAction.split_state(measured hand joints), flattened feature-major."""
        lower, upper = pc.command_limits[..., 0], pc.command_limits[..., 1]
        nearest = torch.minimum(torch.maximum(r.joint_pos[:, ARM:], lower), upper)
        scale = pc.controller.action_scale_rad
        increment = pc.feedforward_increment
        return torch.stack(((pc.hand_target - nearest) / scale, pc.feedforward / increment, (lower - nearest) / scale,
                            (upper - nearest) / scale, pc.feedforward_bound / increment), dim=1).flatten(1)

    # -- the groups ------------------------------------------------------------------------------------------------------
    def build(self, r: Reading, task: TaskInputs, pc: CommandSide) -> TensorDict:
        policy = torch.cat((self.proprioception(r, task, pc), self.object_pose_in_palm(r),
                            self.object_pose_in_base(r, task), r.object_age, self.goal_error(r, task),
                            self.target_condition(task), self.goal_error_magnitude(r, task),
                            self.goal_progress(r, task)), dim=-1)
        n = policy.shape[0]
        groups = {
            "policy": policy,
            "feedforward_command": pc.feedforward / pc.feedforward_bound,
            "lift_command": remaining_height_column(task.lift_target, r.object_pose[:, 2])[:, None],
            "object_shape": self.shape_inputs[task.object_index.to(self.shape_inputs.device)],
            "hand_object_geometry": self.hand_object_geometry(r, task),
            "hand_split": self.hand_split(r, pc),
            "policy_block": torch.full((n, 1), self.block, device=self.device),
        }
        return TensorDict(groups, batch_size=[n], device=self.device)


__all__ = ["ActorObservations", "CatalogTokens", "EncodingFiles", "Reading", "TaskInputs"]
