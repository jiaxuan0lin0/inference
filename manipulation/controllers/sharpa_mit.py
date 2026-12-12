"""Sharpa Wave delta-joint commands for an MIT-mode actuator.

The controller follows the public Sharpa RL delta-action processing at the
policy/actuator boundary::

    bounded delta-joint action in [-1, 1]
        -> scaled joint increment
        -> accumulated joint-position target
        -> zero desired velocity and zero feed-forward effort

An action term may then set a policy feed-forward torque for the same control
step (:meth:`set_feedforward_effort`); every new joint target resets it to zero.

Position targets use the active USD limits unchanged by default because this
project loads the official MIT-mode asset, which already authors the hardware
working range.  The target is held until the next policy action.  The
configured Isaac Lab ``IdealPDActuator`` owns the actual MIT PD computation
using the calibrated gains and effort limits loaded from that USD::

    tau = Kp * (q_target - q) + Kd * (0 - q_dot) + tau_ff

Keeping target generation here and actuator dynamics in ``IdealPDActuator``
avoids evaluating the same PD law twice.  The task execution layer should send
all three tensors returned by :meth:`compute` to the hand actuator every
physics step.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from isaaclab.utils.configclass import configclass

from manipulation.tensor_checks import require
from manipulation.tensor_rows import fill_rows

# Public Sharpa RL action-processing value. Keep it named and traceable
# instead of hiding hardware-alignment assumptions inside controller arithmetic.
# Source: sharpa-robotics/sharpa-rl-lab, SharpaWaveEnvCfg.
SHARPA_OFFICIAL_ACTION_SCALE_RAD = 1.0 / 24.0
# The active MIT-mode USD already contains the official hardware working
# limits. Use it directly instead of applying the regular-URDF 0.9 margin a
# second time.
SHARPA_MIT_DOF_LIMIT_SCALE = 1.0


def clamp_request(reference: torch.Tensor, increment: torch.Tensor, lower: torch.Tensor,
                  upper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of a held, range-bounded target (elementwise, any unit): the held ``reference`` projected into
    ``[lower, upper]`` first (anti-windup: a held target outside the bound never turns into a request), moved by
    ``increment`` and clamped to the bound. Returns the new target and the request the clamp discards,
    ``[r - upper]+ + [lower - r]+`` with ``r = Pi(reference) + increment``. The controller's step in radians; the bounds
    loss's (core/rl/ppo.py) in full increments of the split state (core/control/command_chain.py)."""
    requested = torch.clamp(reference, min=lower, max=upper) + increment
    discard = (requested - upper).clamp_min(0.0) + (lower - requested).clamp_min(0.0)
    return torch.clamp(requested, min=lower, max=upper), discard


def clamp_effort(requested: torch.Tensor, bound: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A held feed-forward request clipped to ``+-bound`` (elementwise, any unit): the held value and the part of the
    request the clip discards, ``|requested - held|``."""
    held = torch.minimum(torch.maximum(requested, -bound), bound)
    return held, (requested - held).abs()


@configclass
class SharpaMITControllerCfg:
    """Configuration of :class:`SharpaMITController`.

    Increments reproduce the public Sharpa RL processing; each increment
    accumulates on the previous target, matching the Sharpa RL example.
    Per-joint hard position limits are deliberately not copied into this
    configuration: they must be supplied from the initialized articulation so
    that the controller uses the exact limits authored in the active MIT USD.
    """

    action_scale_rad: float | tuple[float, ...] = SHARPA_OFFICIAL_ACTION_SCALE_RAD
    """Per-step joint-position increment represented by a unit action.

    A scalar applies one scale to every joint.  A tuple allows an action term
    to preserve the different target-velocity limits of MCP, PIP, DIP, and CMC
    joints.  Tuple length is checked against the controlled articulation when
    the controller is constructed.
    """

    joint_limit_scale: float = SHARPA_MIT_DOF_LIMIT_SCALE
    """Optional scale applied to the active MIT USD joint limits.

    The default ``1.0`` uses the authored limits unchanged. Values below one
    remain available when an experiment explicitly requires an extra margin.
    """

    def __post_init__(self) -> None:
        if isinstance(self.action_scale_rad, tuple):
            if not self.action_scale_rad or any(scale <= 0.0 for scale in self.action_scale_rad):
                raise ValueError("Every action_scale_rad tuple entry must be positive.")
        elif self.action_scale_rad <= 0.0:
            raise ValueError("action_scale_rad must be positive.")
        if not 0.0 < self.joint_limit_scale <= 1.0:
            raise ValueError("joint_limit_scale must be in (0, 1].")


class SharpaMITController:
    """Convert batched policy actions into Sharpa MIT joint-state targets.

    The controller is stateful because it stores and advances the previous
    desired joint position.  It does not own gains
    and does not calculate torque; the Sharpa ``IdealPDActuator`` reads the
    calibrated ``Kp``, ``Kd``, velocity limits, and effort limits from the USD.
    """

    def __init__(
        self,
        cfg: SharpaMITControllerCfg,
        num_envs: int,
        num_joints: int,
        device: str,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive.")
        if num_joints <= 0:
            raise ValueError("num_joints must be positive.")

        self.cfg = cfg
        self.num_envs = num_envs
        self.num_joints = num_joints
        self.device = torch.empty(0, device=device).device

        action_scale_rad = torch.as_tensor(
            cfg.action_scale_rad,
            dtype=torch.float32,
            device=self.device,
        )
        if action_scale_rad.ndim == 0:
            action_scale_rad = action_scale_rad.expand(num_joints)
        elif tuple(action_scale_rad.shape) != (num_joints,):
            raise ValueError(
                "A vector action_scale_rad must have one entry per controlled "
                f"joint; expected {(num_joints,)}, got {tuple(action_scale_rad.shape)}."
            )
        self._action_scale_rad = action_scale_rad

        shape = (num_envs, num_joints)
        self._raw_actions = torch.zeros(shape, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._joint_pos_target = torch.zeros_like(self._raw_actions)
        self._joint_vel_target = torch.zeros_like(self._raw_actions)
        self._feedforward_effort = torch.zeros_like(self._raw_actions)
        self._safe_joint_pos_lower = torch.zeros_like(self._raw_actions)
        self._safe_joint_pos_upper = torch.zeros_like(self._raw_actions)
        self._command_initialized = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        # Initialization is monotonic: reset/set_bounded_command only mark entries true.
        # Cache the aggregate on the host so each physics tick avoids a GPU sync.
        self._all_commands_initialized = False
        # Optional record of the request the joint-limit clamp discards (record_discarded_requests);
        # a plain object, so replay snapshots never bind it.
        self._discard_record = None

    def record_discarded_requests(self) -> None:
        """Keep, after every new target, the part of the position request beyond the joint limits."""

        if self._discard_record is None:
            self._discard_record = SimpleNamespace(value=torch.zeros_like(self._raw_actions))

    @property
    def discarded_request(self) -> torch.Tensor | None:
        """Request beyond the limits at the latest target [rad], ``[r - upper]+ + [lower - r]+`` with
        ``r = reference + increment``; None unless :meth:`record_discarded_requests` was called."""

        record = self._discard_record
        return None if record is None else record.value

    @property
    def action_dim(self) -> int:
        """Number of policy action components."""

        return self.num_joints

    @property
    def processed_actions(self) -> torch.Tensor:
        """Latest processed joint increments in radians."""

        return self._processed_actions

    @property
    def action_scale_rad(self) -> torch.Tensor:
        """Resolved per-joint target increment for a unit policy action."""

        return self._action_scale_rad

    @property
    def joint_pos_target(self) -> torch.Tensor:
        """Accumulated and limit-clipped position target in radians."""

        return self._joint_pos_target

    @property
    def feedforward_effort(self) -> torch.Tensor:
        """Feed-forward joint effort ``tau_ff``; zero unless set after the latest joint target."""

        return self._feedforward_effort

    def set_feedforward_effort(self, effort: torch.Tensor) -> None:
        """Hold a feed-forward joint effort ``tau_ff`` [N m] until the next joint target.

        The MIT law adds it to the PD torque before the actuator's effort clip:
        ``tau = Kp (q_target - q) - Kd q_dot + tau_ff``. It lets a policy press at a held
        position instead of moving the position target past it.
        """

        self._validate_state_tensor("effort", effort)
        self._feedforward_effort.copy_(effort)

    @property
    def safe_joint_pos_limits(self) -> torch.Tensor:
        """Latest active USD joint limits after any explicit optional scale."""

        return torch.stack((self._safe_joint_pos_lower, self._safe_joint_pos_upper), dim=-1)

    def reset(
        self,
        joint_pos: torch.Tensor,
        env_ids: torch.Tensor | list[int] | slice | None = None,
    ) -> None:
        """Initialize selected command targets from their measured joint state.

        Copying the reset state into the target makes a zero first action hold
        the reset pose instead of accidentally commanding an all-zero buffer.

        Args:
            joint_pos: Full measured joint-position tensor with shape
                ``(num_envs, num_joints)``.
            env_ids: Environments to reset.  ``None`` resets every environment.
        """

        self._validate_state_tensor("joint_pos", joint_pos)
        ids = slice(None) if env_ids is None else env_ids
        fill_rows(self._processed_actions, ids, 0.0)
        self._joint_pos_target[ids] = joint_pos[ids]
        fill_rows(self._joint_vel_target, ids, 0.0)
        fill_rows(self._feedforward_effort, ids, 0.0)
        if self._discard_record is not None:
            fill_rows(self._discard_record.value, ids, 0.0)
        fill_rows(self._command_initialized, ids, True)
        if not self._all_commands_initialized:
            self._all_commands_initialized = env_ids is None or bool(self._command_initialized.all())

    def set_bounded_command(
        self,
        actions: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_pos_limits: torch.Tensor,
    ) -> None:
        """Scale policy-bounded unit-interval commands without action clipping and update the held joint target.

        Joint-position limits still apply to the accumulated actuator target;
        they are a physical constraint, separate from the policy command domain.

        Args:
            actions: Bounded delta-joint actions in ``[-1, 1]`` with shape
                ``(num_envs, num_joints)``.
            joint_pos: Measured hand joint positions with the same shape.
            joint_pos_limits: Hard lower/upper limits read from the initialized
                articulation, shape ``(num_envs, num_joints, 2)``.
        """

        self._validate_state_tensor("actions", actions)
        self._validate_state_tensor("joint_pos", joint_pos)
        lower, upper = self._scaled_joint_limits(joint_pos_limits)
        require(~(actions.abs() > 1.0 + 8.0 * torch.finfo(actions.dtype).eps), ValueError,
                "Bounded hand commands must lie in [-1, 1].")
        self._processed_actions.copy_(actions * self._action_scale_rad)
        self._set_joint_target(joint_pos, lower, upper)

    def _set_joint_target(
        self, joint_pos: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor
    ) -> None:
        """Apply the processed increment to the held joint-position target."""

        # A command may be set before an explicit reset.  Initialize those
        # environments from measurement so the first increment is safe.
        reference = torch.where(
            self._command_initialized.unsqueeze(-1),
            self._joint_pos_target,
            joint_pos,
        )

        # A held target outside the current command bound (a reset from measured joints beyond it, or a bound that
        # moved - the coupled side ranges follow the measured FE) must not turn into a new policy request: project it
        # into the range first (anti-windup; clamp_request).
        target, discard = clamp_request(reference, self._processed_actions, lower, upper)
        if self._discard_record is not None:
            self._discard_record.value.copy_(discard)
        self._joint_pos_target.copy_(target)
        self._joint_vel_target.zero_()
        self._feedforward_effort.zero_()
        self._safe_joint_pos_lower.copy_(lower)
        self._safe_joint_pos_upper.copy_(upper)
        self._command_initialized[:] = True
        self._all_commands_initialized = True

    def compute(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the held MIT command for the current physics step.

        Returns:
            A tuple ``(joint_pos_target, joint_vel_target,
            feedforward_effort)``.  These tensors are internal buffers and
            should be treated as read-only by callers.
        """

        if not self._all_commands_initialized:
            missing = torch.nonzero(~self._command_initialized, as_tuple=False).flatten().tolist()
            raise RuntimeError(
                "Sharpa MIT command is uninitialized for environments "
                f"{missing}; call reset() or set_bounded_command() before compute()."
            )
        return self._joint_pos_target, self._joint_vel_target, self._feedforward_effort

    def _scaled_joint_limits(self, joint_pos_limits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected = (self.num_envs, self.num_joints, 2)
        if not isinstance(joint_pos_limits, torch.Tensor):
            raise TypeError("joint_pos_limits must be a torch.Tensor.")
        if tuple(joint_pos_limits.shape) != expected:
            raise ValueError(
                f"joint_pos_limits must have shape {expected}; got {tuple(joint_pos_limits.shape)}."
            )
        self._validate_device_dtype_and_values("joint_pos_limits", joint_pos_limits)

        hard_lower = joint_pos_limits[..., 0]
        hard_upper = joint_pos_limits[..., 1]
        require(~(hard_lower >= hard_upper), ValueError, "Every joint position lower limit must be smaller than its upper limit.")
        require(~((hard_lower > 0.0) | (hard_upper < 0.0)), ValueError,
                "Sharpa joint-limit scaling assumes every joint range contains zero.")

        lower = hard_lower * self.cfg.joint_limit_scale
        upper = hard_upper * self.cfg.joint_limit_scale
        return lower, upper

    def _validate_state_tensor(self, name: str, value: torch.Tensor) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
        expected_shape = (self.num_envs, self.num_joints)
        if tuple(value.shape) != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}; got {tuple(value.shape)}.")
        self._validate_device_dtype_and_values(name, value)

    def _validate_device_dtype_and_values(self, name: str, value: torch.Tensor) -> None:
        if value.device != self.device:
            raise ValueError(f"{name} must be on {self.device}; got {value.device}.")
        if not torch.is_floating_point(value):
            raise TypeError(f"{name} must have a floating-point dtype.")
        if value.dtype != self._raw_actions.dtype:
            raise TypeError(f"{name} must have dtype {self._raw_actions.dtype}; got {value.dtype}.")
        require(torch.isfinite(value), ValueError, f"{name} contains a non-finite value.")


__all__ = [
    "clamp_effort",
    "clamp_request",
    "SHARPA_MIT_DOF_LIMIT_SCALE",
    "SHARPA_OFFICIAL_ACTION_SCALE_RAD",
    "SharpaMITController",
    "SharpaMITControllerCfg",
]
