"""The PC side of the checkpoint's action terms: the actor's env actions -> the held commands, once per control step.

The per-control-step processing of AdjustOnTable's action terms (core/control/arm_actions.FR3JointDeltaAction and
core/control/actions.SharpaMITAction, the plain terms: the checkpoint's line has no force unloading) on the runtime's
own state, with the repository's code:

* arm (7 latents): ``fr3_joint_command_kernel`` (manipulation/controllers/fr3_joint_delta.py), the kernel training
  launches - the latent clipped to [-1, 1], the command filter, the acceleration limit, the held target's windup
  projection around the measured arm joints of this step's reading, the joint limits minus the margin; the executed
  velocity (and the windup / limit discard the kernel records, which nothing on the robot reads);
* hand (22 + 22 commands): each command clipped to [-1, 1] (``clip_command``; the D2 split commands already lie there),
  the command filter on the joint-target request and, separately, on the feed-forward request; the held feed-forward
  moves by ``Kp s u_f`` and is clipped to +-E (``clamp_effort``); the joint target q* by
  ``SharpaMITController.set_bounded_command`` (the held target projected into the command range C, the increment
  s = 1.5 rad/s x control step, the clamp to C: ``clamp_request``).

The robot side is the low-level PC's: the arm's ramp and joint PD on the held target, the hand's MIT law
``tau = Kp (q* - q) + Kd (0 - qd) + tau_ff`` with the MIT gains the training's USD carries.

The D2 split (rule B since schema 172, inside the actor's ``env_actions``) reads the hand command filter's states from
the ``hand_split`` group and issues requests that this filter turns into the drive it booked: the filter here must be
the one whose states the observation read (``command_filter``, stepped once per control step after the actor).
"""
from __future__ import annotations

import numpy as np
import torch

from manipulation.controllers.fr3_joint_delta import fr3_joint_command_kernel
from manipulation.controllers.sharpa_mit import SharpaMITController, SharpaMITControllerCfg, clamp_effort
from manipulation.robots import FR3_JOINT_NAMES, SHARPA_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.control.actions import SharpaMITAction
from manipulation.tasks.functional_grasping.core.control.command_filter import CommandFilterState
from manipulation.tasks.functional_grasping.core.rl.model.action_mapping import clip_command
from manipulation.tensor_rows import fill_rows

from .checkpoint import CheckpointConstants
from .palm import launch

ARM = len(FR3_JOINT_NAMES)
HAND = len(SHARPA_JOINT_NAMES)


class CommandSide:
    """The command state of ``num_lanes`` lanes (module docstring). The hand part keeps the attribute names of
    ``SharpaMITAction`` (``_controller``, ``command_joint_limits``, ``_fixed_feedforward_increment``,
    ``_fixed_feedforward_scale``), so its held feed-forward, observation and split state run that class's own code."""

    def __init__(self, constants: CheckpointConstants, num_lanes: int, device: torch.device) -> None:
        self.device = device
        n = int(num_lanes)

        def f32(value) -> torch.Tensor:
            return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)

        # The arm (FR3JointDeltaAction.__init__): the held target's bounds, the windup bound b + v_max (largest arm
        # command + proprioception delay) dt_tick with b = windup torque / nominal drive stiffness, the step's
        # acceleration bound.
        limits = f32(constants.arm_joint_limits)
        self.lower = (limits[:, 0] + constants.arm_joint_limit_margin).contiguous()
        self.upper = (limits[:, 1] - constants.arm_joint_limit_margin).contiguous()
        self.max_speed = f32(constants.arm_max_joint_speed)
        margin = f32(constants.arm_windup_torque) / f32(constants.arm_drive_stiffness)
        self.windup = (margin + self.max_speed * (constants.arm_delay_ticks * constants.physics_dt_s)).contiguous()
        self.dt = constants.step_dt_s
        self.acceleration_step = constants.arm_max_joint_acceleration * self.dt
        self.joint_ids = torch.arange(ARM, dtype=torch.int32, device=device)
        self.held_target = torch.zeros(n, ARM, device=device)
        self.velocity = torch.zeros_like(self.held_target)
        # The kernel's windup / joint-limit discard in full steps (the training's bounds-loss meter; not a command).
        self.arm_discard = torch.zeros_like(self.held_target)
        self.arm_filter = CommandFilterState(n, device, constants.command_filter_weight, speed=ARM)
        # The hand (SharpaMITAction.__init__): the increment s per joint, the command range C (the soft limits), the
        # feed-forward increment Kp s and bound E.
        controller_cfg = SharpaMITControllerCfg().replace(
            action_scale_rad=tuple(velocity * self.dt for velocity in constants.hand_command_velocity))
        self._controller = SharpaMITController(controller_cfg, num_envs=n, num_joints=HAND, device=str(device))
        self.command_joint_limits = f32(constants.hand_soft_limits).expand(n, HAND, 2).contiguous()
        self._fixed_feedforward_increment = f32(constants.hand_feedforward_increment).expand(n, HAND).contiguous()
        self._fixed_feedforward_scale = f32(constants.hand_feedforward_bound).expand(n, HAND).contiguous()
        self.command_filter = CommandFilterState(n, device, constants.command_filter_weight, position=HAND,
                                                 feedforward=HAND)

    @property
    def hand_target(self) -> torch.Tensor:
        """The held hand joint target q* (N, 22) [rad]."""
        return self._controller.joint_pos_target

    @property
    def feedforward_torque(self) -> torch.Tensor:
        """The held hand feed-forward torque tau_ff (N, 22) [N m]."""
        return self._controller.feedforward_effort

    @property
    def feedforward_command(self) -> torch.Tensor:
        """The ``feedforward_command`` group: the held torque over the effort limit (SharpaMITAction's)."""
        return SharpaMITAction.feedforward_command.fget(self)

    def split_state(self, hand_q: torch.Tensor) -> torch.Tensor:
        """(N, 5, 22) the D2 split state at the measured hand joints (SharpaMITAction.split_state)."""
        return SharpaMITAction.split_state(self, hand_q)

    def state(self) -> dict[str, torch.Tensor]:
        """The live command state tensors (N, ...), by name: the arm's held target, executed velocity and filter, the
        hand's held target q*, held feed-forward and both filters."""
        return {"arm_held": self.held_target, "arm_velocity": self.velocity, "arm_filter": self.arm_filter.speed,
                "hand_target": self._controller.joint_pos_target,
                "hand_feedforward": self._controller.feedforward_effort,
                "hand_filter_position": self.command_filter.position,
                "hand_filter_feedforward": self.command_filter.feedforward}

    def reset(self, lanes: torch.Tensor, arm_q: torch.Tensor, hand_q: torch.Tensor) -> None:
        """Episode starts on ``lanes``: the held targets at the measured joints (len(lanes), 7 / 22), no executed arm
        velocity, no feed-forward, both filters at rest (the action terms' reset; training's reads the simulated
        joints)."""
        self.held_target[lanes] = arm_q
        fill_rows(self.velocity, lanes, 0.0)
        self.arm_filter.reset(lanes)
        target = self._controller.joint_pos_target.clone()
        target[lanes] = hand_q
        self._controller.reset(target, lanes)
        self.command_filter.reset(lanes)

    def step(self, actions: torch.Tensor, arm_q: torch.Tensor, hand_q: torch.Tensor) -> None:
        """Apply the env actions (N, 51: arm 7, hand joint-target 22, hand feed-forward 22) with this step's measured
        joints (N, 7 / N, 22)."""
        arm = actions[:, :ARM].contiguous()
        launch(fr3_joint_command_kernel, arm.shape[0], (
            arm, 0, arm_q.contiguous(), self.joint_ids, self.lower, self.upper, self.max_speed, self.windup,
            self.acceleration_step, self.dt, self.arm_filter.weight, self.held_target, self.velocity,
            self.arm_filter.speed, self.arm_discard), self.device)
        hand = actions[:, ARM:]
        command_filter = self.command_filter
        position = command_filter.position.lerp_(clip_command(hand[:, :HAND]), command_filter.weight)
        feedforward = command_filter.feedforward.lerp_(clip_command(hand[:, HAND:]), command_filter.weight)
        requested = self._controller.feedforward_effort + self._fixed_feedforward_increment * feedforward
        held, _ = clamp_effort(requested, self._fixed_feedforward_scale)
        self._controller.set_bounded_command(position, hand_q, self.command_joint_limits)
        self._controller.set_feedforward_effort(held)


__all__ = ["ARM", "CommandSide", "HAND"]
