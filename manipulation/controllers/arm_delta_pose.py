"""Cartesian delta-pose control through differential inverse kinematics.

The controller converts a bounded 6-D action (two vectors in the unit ball),
expressed in the robot-base frame, into a joint-position target through damped
least-squares differential inverse kinematics (in the tasks: the floating
hand's six virtual base joints, ``BaseDeltaPoseAction`` in
manipulation/tasks/functional_grasping/core/control/actions.py). Each increment is composed on
the previous commanded pose, so a zero action holds the target.

Differential IK is solved internally in the robot-base frame. Therefore, the
end-effector pose and Jacobian supplied to the IK computation must be expressed
in that common frame; a task-defined external frame transforms its increments
into the base frame before IK.

The rotational action is represented as a rotation vector (axis multiplied by
angle), not Euler angles.

This controller returns only the joint-position target.  When gravity is
enabled, the simulation execution layer should also apply model-based ``g(q)``
feed-forward (``BaseDeltaPoseAction`` sets it as the joints' effort target).
"""

from __future__ import annotations

import torch
from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import compute_pose_error

from manipulation.tensor_checks import require
from manipulation.tensor_rows import fill_rows


class _SyncFreeDifferentialIKController(DifferentialIKController):
    """Isaac Lab's differential IK, whose damped least squares inverts without the singularity check's host read.

    ``torch.inverse`` is ``linalg.inv``: ``linalg.inv_ex`` and a host-side check of its ``info``. The check
    synchronizes the device on every physics tick; ``inv_ex`` alone returns the same inverse (DLS's damped matrix
    J J^T + lambda^2 I is positive definite). ``DifferentialIKControllerCfg`` always holds the method's ``ik_params``
    (its ``__post_init__`` fills Isaac Lab's defaults).
    """

    def compute_toward(self, ee_pos: torch.Tensor, ee_quat: torch.Tensor, jacobian: torch.Tensor,
                       joint_pos: torch.Tensor, pos_des: torch.Tensor, quat_des: torch.Tensor) -> torch.Tensor:
        """``compute`` (the pose command type) toward the given desired pose instead of the held one."""
        position_error, axis_angle_error = compute_pose_error(ee_pos, ee_quat, pos_des, quat_des,
                                                              rot_error_type="axis_angle")
        pose_error = torch.cat((position_error, axis_angle_error), dim=1)
        return joint_pos + self._compute_delta_joint_pos(delta_pose=pose_error, jacobian=jacobian)

    def _compute_delta_joint_pos(self, delta_pose: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        lambda_val = self.cfg.ik_params["lambda_val"]
        jacobian_T = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (lambda_val**2) * torch.eye(n=jacobian.shape[1], device=self._device)
        inverse = torch.linalg.inv_ex(jacobian @ jacobian_T + lambda_matrix)[0]
        return (jacobian_T @ inverse @ delta_pose.unsqueeze(-1)).squeeze(-1)


# FR3 Cartesian limits published by Franka Robotics.  They are hardware-limit
# references, not values that should be sent directly by a learning policy.
# Source: https://frankarobotics.github.io/docs/robot_specifications.html
FR3_MAX_TRANSLATIONAL_VELOCITY_M_S = 3.0
FR3_MAX_ROTATIONAL_VELOCITY_RAD_S = 2.5


@configclass
class ArmDeltaPoseControllerCfg:
    """Configuration of :class:`ArmDeltaPoseController`.

    Each three-vector of the bounded input action lies in the unit ball and
    scales to a per-policy-step pose increment from the FR3 hardware velocity
    reference::

        max_position_increment = v_max * translational_limit_fraction * control_dt
        max_rotation_increment = w_max * rotational_limit_fraction * control_dt

    ``control_dt`` therefore means the interval between two policy commands
    (usually ``sim.dt * decimation``), not necessarily the physics time step.
    Both action three-vectors are expressed in the robot-base frame and every
    increment accumulates on the previous desired pose (the measured pose for
    the first command after a reset), so a zero action holds the previous
    target. The Jacobian is inverted by damped least squares.
    """

    ik_params: dict[str, float] | None = None
    """Optional parameters forwarded to Isaac Lab's differential IK."""

    control_dt: float | None = None
    """Time in seconds between two calls that introduce a new policy action."""

    translational_limit_fraction: float = 0.1
    """Fraction of the published FR3 translational-velocity limit used in simulation."""

    rotational_limit_fraction: float = 0.1
    """Fraction of the published FR3 rotational-velocity limit used in simulation."""

    max_translational_velocity_m_s: float = FR3_MAX_TRANSLATIONAL_VELOCITY_M_S
    """Hardware translational-velocity reference used to derive the step limit."""

    max_rotational_velocity_rad_s: float = FR3_MAX_ROTATIONAL_VELOCITY_RAD_S
    """Hardware rotational-velocity reference used to derive the step limit."""

    joint_limit_margin_rad: float = 0.0
    """Margin applied inside the joint-position limits supplied to ``compute``."""

    def __post_init__(self) -> None:
        if self.control_dt is None or self.control_dt <= 0.0:
            raise ValueError("control_dt must be provided and positive.")
        if not 0.0 < self.translational_limit_fraction <= 1.0:
            raise ValueError("translational_limit_fraction must be in (0, 1].")
        if not 0.0 < self.rotational_limit_fraction <= 1.0:
            raise ValueError("rotational_limit_fraction must be in (0, 1].")
        if self.max_translational_velocity_m_s <= 0.0:
            raise ValueError("max_translational_velocity_m_s must be positive.")
        if self.max_rotational_velocity_rad_s <= 0.0:
            raise ValueError("max_rotational_velocity_rad_s must be positive.")
        if self.joint_limit_margin_rad < 0.0:
            raise ValueError("joint_limit_margin_rad must be non-negative.")


class ArmDeltaPoseController:
    """Convert batched 6-D Cartesian actions into arm joint-position targets.

    The expected action order is ``(dx, dy, dz, rx, ry, rz)``.  Translation is
    measured in metres after scaling; rotation is a rotation vector in radians.
    Quaternions use Isaac Lab's ``(x, y, z, w)`` convention.
    """

    action_dim = 6

    def __init__(self, cfg: ArmDeltaPoseControllerCfg, num_envs: int, device: str):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive.")

        self.cfg = cfg
        self.num_envs = num_envs
        # ``ArmDeltaPoseControllerCfg.__post_init__`` has already rejected None.
        self._control_dt = float(cfg.control_dt)
        # Resolve aliases such as ``"cuda"`` to the concrete device used by
        # newly created tensors (for example ``cuda:0``).
        self.device = torch.empty(0, device=device).device

        ik_cfg = DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=True,
            ik_method="dls",
            ik_params=cfg.ik_params,
        )
        self._ik = _SyncFreeDifferentialIKController(ik_cfg, num_envs=num_envs, device=str(self.device))

        self._raw_actions = torch.zeros(num_envs, self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._delta_pose_b = torch.zeros_like(self._raw_actions)

        # The accumulated command the next increment composes on.
        self._command_pos_b = torch.zeros(num_envs, 3, device=self.device)
        self._command_quat_b = torch.zeros(num_envs, 4, device=self.device)
        self._command_quat_b[:, 3] = 1.0
        self._command_initialized = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

    @property
    def max_translation_step_m(self) -> float:
        """Maximum norm of one policy-step translation command."""

        return (
            self.cfg.max_translational_velocity_m_s
            * self.cfg.translational_limit_fraction
            * self._control_dt
        )

    @property
    def max_rotation_step_rad(self) -> float:
        """Maximum norm of one policy-step rotation-vector command."""

        return (
            self.cfg.max_rotational_velocity_rad_s
            * self.cfg.rotational_limit_fraction
            * self._control_dt
        )

    @property
    def raw_actions(self) -> torch.Tensor:
        """Allocation template for action-shaped buffers."""

        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Bounded pose increments expressed in the robot-base frame."""

        return self._processed_actions

    @property
    def command_pos_b(self) -> torch.Tensor:
        """Held Cartesian position command in the robot-base frame (equal to the IK's desired position)."""

        return self._command_pos_b

    @property
    def command_quat_b(self) -> torch.Tensor:
        """Held Cartesian orientation command in ``(x, y, z, w)`` order."""

        return self._command_quat_b

    @property
    def desired_ee_pos_b(self) -> torch.Tensor:
        """Latest desired end-effector positions in the robot-base frame."""

        return self._ik.ee_pos_des

    @property
    def desired_ee_quat_b(self) -> torch.Tensor:
        """Latest desired end-effector quaternions in ``(x, y, z, w)`` order."""

        return self._ik.ee_quat_des

    def reset(self, env_ids: torch.Tensor | list[int] | slice | None = None) -> None:
        """Clear action and accumulated-command state for selected environments.

        The next call to :meth:`set_bounded_command` initializes an accumulated
        command from the measured pose supplied in that call.  This avoids
        storing a stale pose across episode resets.
        """

        ids = slice(None) if env_ids is None else env_ids
        fill_rows(self._processed_actions, ids, 0.0)
        fill_rows(self._delta_pose_b, ids, 0.0)
        fill_rows(self._command_initialized, ids, False)
        self._ik.reset(env_ids)

    def sync_desired_pose(self, env_ids: torch.Tensor | list[int] | slice | None = None) -> None:
        """Set the IK desired pose of selected environments to their accumulated command.

        Every command leaves the two equal. A state restore writes the command
        buffers only, so it calls this before anything reads the desired pose.
        """

        ids = slice(None) if env_ids is None else env_ids
        self._ik.ee_pos_des[ids] = self._command_pos_b[ids]
        self._ik.ee_quat_des[ids] = self._command_quat_b[ids]

    def set_bounded_command(
        self,
        actions: torch.Tensor,
        ee_pos_b: torch.Tensor,
        ee_quat_b: torch.Tensor,
    ) -> None:
        """Scale already bounded translation/rotation vectors without clipping and set the desired Cartesian pose.

        Both three-vectors must lie in the normalized unit ball. This entry
        point is for policies whose distribution already enforces that domain;
        an invalid command is an error, not an alternate action mapping.

        Args:
            actions: Tensor of shape ``(num_envs, 6)``.
            ee_pos_b: Measured end-effector position in the robot-base frame,
                shape ``(num_envs, 3)``.
            ee_quat_b: Measured end-effector quaternion in the robot-base frame,
                shape ``(num_envs, 4)`` and convention ``(x, y, z, w)``.
        """

        ee_quat_b = self._validate_inputs_and_normalize_quaternion(
            (
                ("actions", actions, (self.num_envs, self.action_dim)),
                ("ee_pos_b", ee_pos_b, (self.num_envs, 3)),
                ("ee_quat_b", ee_quat_b, (self.num_envs, 4)),
            ),
            ee_quat_b,
        )
        lengths = torch.linalg.vector_norm(actions.reshape(self.num_envs, 2, 3), dim=-1)
        require(~(lengths > 1.0 + 8.0 * torch.finfo(actions.dtype).eps), ValueError,
                "Bounded pose commands must lie in two unit balls.")
        self._processed_actions[:, :3] = actions[:, :3] * self.max_translation_step_m
        self._processed_actions[:, 3:] = actions[:, 3:] * self.max_rotation_step_rad
        self._set_pose_target(ee_pos_b, ee_quat_b)

    def _set_pose_target(self, ee_pos_b: torch.Tensor, ee_quat_b: torch.Tensor) -> None:
        """Compose the processed increment on the accumulated command (the measured pose where none is held yet)."""

        # The measured pose where no command is held yet (torch.where: the masked copy without a host synchronization).
        uninitialized = ~self._command_initialized.unsqueeze(-1)
        self._command_pos_b.copy_(torch.where(uninitialized, ee_pos_b, self._command_pos_b))
        self._command_quat_b.copy_(torch.where(uninitialized, ee_quat_b, self._command_quat_b))
        reference_pos_b = self._command_pos_b
        reference_quat_b = self._command_quat_b

        self._delta_pose_b.copy_(self._processed_actions)
        self._ik.set_command(self._delta_pose_b, reference_pos_b, reference_quat_b)
        self._command_pos_b.copy_(self._ik.ee_pos_des)
        self._command_quat_b.copy_(self._ik.ee_quat_des)
        self._command_initialized[:] = True

    def compute(
        self,
        ee_pos_b: torch.Tensor,
        ee_quat_b: torch.Tensor,
        jacobian_b: torch.Tensor,
        arm_joint_pos: torch.Tensor,
        joint_pos_limits: torch.Tensor,
        command_pos_b: torch.Tensor | None = None,
        command_quat_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute arm joint-position targets for the latest Cartesian command, or toward the given pose command
        (``command_pos_b``, ``command_quat_b``: a delayed command, core/sensing/sensor_model.py; the held command is
        not changed).

        Args:
            ee_pos_b: Current end-effector position in the robot-base frame,
                shape ``(num_envs, 3)``.
            ee_quat_b: Current end-effector quaternion in the robot-base frame,
                shape ``(num_envs, 4)``.
            jacobian_b: Geometric Jacobian in the robot-base frame, shape
                ``(num_envs, 6, num_arm_joints)``.
            arm_joint_pos: Current controlled-joint positions, shape
                ``(num_envs, num_arm_joints)``.
            joint_pos_limits: Lower/upper limits with shape
                ``(num_envs, num_arm_joints, 2)``.

        Returns:
            Desired arm joint positions with the same shape as
            ``arm_joint_pos``.
        """

        if arm_joint_pos.ndim != 2:
            raise ValueError(
                "arm_joint_pos must have shape "
                f"(num_envs, num_arm_joints); got {tuple(arm_joint_pos.shape)}."
            )
        num_joints = arm_joint_pos.shape[-1]
        ee_quat_b = self._validate_inputs_and_normalize_quaternion(
            (
                ("ee_pos_b", ee_pos_b, (self.num_envs, 3)),
                ("ee_quat_b", ee_quat_b, (self.num_envs, 4)),
                ("arm_joint_pos", arm_joint_pos, (self.num_envs, num_joints)),
                ("jacobian_b", jacobian_b, (self.num_envs, 6, num_joints)),
            ),
            ee_quat_b,
        )

        if command_pos_b is None:
            joint_pos_des = self._ik.compute(ee_pos_b, ee_quat_b, jacobian_b, arm_joint_pos)
        else:
            joint_pos_des = self._ik.compute_toward(ee_pos_b, ee_quat_b, jacobian_b, arm_joint_pos, command_pos_b,
                                                    command_quat_b)
        return self._validate_output_and_apply_joint_limits(joint_pos_des, joint_pos_limits)

    def _validate_inputs_and_normalize_quaternion(
        self,
        inputs: tuple[tuple[str, torch.Tensor, tuple[int, ...]], ...],
        ee_quat_b: torch.Tensor,
    ) -> torch.Tensor:
        """Check every input with one successful-path host transfer.

        Metadata checks require no device reads. On failure, replay the original
        ordered checks so a later malformed tensor cannot mask an earlier
        non-finite value. Dynamic values are still validated on every call.
        """

        try:
            for name, value, shape in inputs:
                self._validate_tensor_metadata(name, value, shape)
        except (TypeError, ValueError):
            for name, value, shape in inputs:
                self._validate_tensor(name, value, shape)
            raise

        norms = torch.linalg.vector_norm(ee_quat_b, dim=-1, keepdim=True)
        valid = [torch.isfinite(value).all() for _, value, _ in inputs]
        valid.append(~torch.any(norms < 1.0e-8))
        if ee_quat_b.is_cuda:
            # Every physics tick: a device-side assertion instead of a host read (a failure aborts the run).
            torch._assert_async(torch.stack(valid).all())
        elif not torch.stack(valid).all().item():
            for name, value, shape in inputs:
                self._validate_tensor(name, value, shape)
            self._normalize_quaternions("ee_quat_b", ee_quat_b)
        return ee_quat_b / norms

    def _validate_output_and_apply_joint_limits(
        self,
        joint_pos_des: torch.Tensor,
        joint_pos_limits: torch.Tensor,
    ) -> torch.Tensor:
        """Combine output and mutable-limit checks into one host transfer."""

        target_finite = torch.isfinite(joint_pos_des).all()
        try:
            self._validate_joint_limit_metadata(joint_pos_des, joint_pos_limits)
        except (AttributeError, TypeError, ValueError):
            # Preserve the output-error priority even if limits are malformed.
            if not target_finite.item():
                raise RuntimeError("Differential IK produced a non-finite joint-position target.")
            raise

        lower = joint_pos_limits[..., 0] + self.cfg.joint_limit_margin_rad
        upper = joint_pos_limits[..., 1] - self.cfg.joint_limit_margin_rad
        valid = torch.stack(
            (target_finite, torch.isfinite(joint_pos_limits).all(), ~torch.any(lower > upper))
        )
        if joint_pos_des.is_cuda:
            # Every physics tick: a device-side assertion instead of a host read (a failure aborts the run).
            torch._assert_async(valid.all())
            return torch.clamp(joint_pos_des, min=lower, max=upper)
        if not valid.all().item():
            if not target_finite.item():
                raise RuntimeError("Differential IK produced a non-finite joint-position target.")
            return self._apply_joint_limits(joint_pos_des, joint_pos_limits)
        return torch.clamp(joint_pos_des, min=lower, max=upper)

    def _apply_joint_limits(self, joint_pos_des: torch.Tensor, joint_pos_limits: torch.Tensor) -> torch.Tensor:
        self._validate_joint_limit_metadata(joint_pos_des, joint_pos_limits)
        self._validate_device_and_values("joint_pos_limits", joint_pos_limits)

        lower = joint_pos_limits[..., 0] + self.cfg.joint_limit_margin_rad
        upper = joint_pos_limits[..., 1] - self.cfg.joint_limit_margin_rad
        if torch.any(lower > upper):
            raise ValueError("joint_limit_margin_rad leaves an empty valid interval for at least one joint.")
        return torch.clamp(joint_pos_des, min=lower, max=upper)

    def _validate_joint_limit_metadata(self, joint_pos_des: torch.Tensor, joint_pos_limits: torch.Tensor) -> None:
        expected = (self.num_envs, joint_pos_des.shape[1], 2)
        if tuple(joint_pos_limits.shape) != expected:
            raise ValueError(
                f"joint_pos_limits must have shape {expected}; got {tuple(joint_pos_limits.shape)}."
            )
        self._validate_device_and_dtype("joint_pos_limits", joint_pos_limits)

    def _validate_tensor(self, name: str, value: torch.Tensor, shape: tuple[int, ...]) -> None:
        self._validate_tensor_metadata(name, value, shape)
        self._validate_device_and_values(name, value)

    def _validate_tensor_metadata(self, name: str, value: torch.Tensor, shape: tuple[int, ...]) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
        if tuple(value.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}; got {tuple(value.shape)}.")
        self._validate_device_and_dtype(name, value)

    def _validate_device_and_values(self, name: str, value: torch.Tensor) -> None:
        self._validate_device_and_dtype(name, value)
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains a non-finite value.")

    def _validate_device_and_dtype(self, name: str, value: torch.Tensor) -> None:
        if value.device != self.device:
            raise ValueError(f"{name} must be on {self.device}; got {value.device}.")
        if not torch.is_floating_point(value):
            raise TypeError(f"{name} must have a floating-point dtype.")
        if value.dtype != self._raw_actions.dtype:
            raise TypeError(f"{name} must have dtype {self._raw_actions.dtype}; got {value.dtype}.")

    @staticmethod
    def _normalize_quaternions(name: str, quaternions: torch.Tensor) -> torch.Tensor:
        norms = torch.linalg.vector_norm(quaternions, dim=-1, keepdim=True)
        if torch.any(norms < 1.0e-8):
            raise ValueError(f"{name} contains a zero-norm quaternion.")
        return quaternions / norms


__all__ = [
    "ArmDeltaPoseController",
    "ArmDeltaPoseControllerCfg",
    "FR3_MAX_ROTATIONAL_VELOCITY_RAD_S",
    "FR3_MAX_TRANSLATIONAL_VELOCITY_M_S",
]
