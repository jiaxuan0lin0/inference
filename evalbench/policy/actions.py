"""The PC side of the checkpoint's action terms: D2 env actions -> the held commands the PC sends (``RobotCommand``).

Exactly the action terms' per-control-step processing (core/control/arm_actions.FR3JointDeltaAction.process_actions,
core/control/actions.SharpaMITAction.process_actions), on the policy process's own state:

* arm (7 latents): the repository's ``fr3_joint_command_kernel`` (manipulation/controllers/fr3_joint_delta.py, the
  same Warp kernel training launched, one thread per lane; ``wp.launch`` on the tensors' device as the action term does
  off CUDA) - the request clipped to [-1, 1], the command filter (EMA weight w from the checkpoint), the acceleration
  limit, the held target's windup projection around the actor's own measured arm joints (the delayed reading of this
  step's observation) and the joint limits minus the margin; the executed velocity (and the discard, which only the
  training's bounds loss reads);
* hand (22 + 22 latents): the command filter on each channel's request clipped to [-1, 1] (clip_command, torch.lerp_,
  w), the held feed-forward moved by Kp s u_f and clipped to +-E (clamp_effort; Kp the nominal stiffness, s the
  per-step increment = velocity limit x control step), the joint target by the repository's SharpaMITController
  (projection into the command range, the increment, the clamp). No force unloading: the action terms read no contact
  force.

The robot side (the arm command delay, hold and miss, the ramp, the implicit joint drive, the hand's FIFO and MIT PD) is
builder A's (evalbench/control): it receives ``RobotCommand`` once per control step. Reset: the held targets are the
start state's joints (the action terms' reset reads the simulator's joints at the reset; the PC reads its encoders),
the feed-forward and both filters at rest.
"""
from __future__ import annotations

import torch
import warp as wp

from manipulation.controllers.fr3_joint_delta import fr3_joint_command_kernel
from manipulation.controllers.sharpa_mit import SharpaMITController, clamp_effort
from manipulation.robots import FR3_JOINT_NAMES, SHARPA_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.control.command_filter import CommandFilterState
from manipulation.tasks.functional_grasping.core.rl.model.action_mapping import clip_command
from manipulation.tensor_rows import fill_rows

ARM = len(FR3_JOINT_NAMES)
HAND = len(SHARPA_JOINT_NAMES)


class CommandSide:
    """The PC-side command state of ``num_lanes`` lanes (module docstring). ``env_cfg``: the checkpoint's environment
    configuration (its arm / hand action and sensor configurations, the step lengths); ``layout``: the robot layout
    (hard / soft limits, the hand's nominal gains and effort limits)."""

    def __init__(self, env_cfg, layout, num_lanes: int, device="cpu") -> None:
        device = torch.device(device)
        self.device = device
        arm_cfg, hand_cfg, sensors = env_cfg.actions.arm, env_cfg.actions.hand, env_cfg.actions.sensors
        physics_dt = float(env_cfg.sim.dt)
        self.dt = physics_dt * int(env_cfg.decimation)
        f = lambda value: torch.tensor(value, dtype=torch.float32, device=device)  # noqa: E731
        limits = torch.as_tensor(layout.joint_pos_limits[:ARM], device=device)
        self.lower = (limits[:, 0] + arm_cfg.joint_limit_margin_rad).contiguous()
        self.upper = (limits[:, 1] - arm_cfg.joint_limit_margin_rad).contiguous()
        self.max_speed = f(arm_cfg.max_joint_speed_rad_s)
        # The windup bound b + v_max (largest arm command + proprioception delay) dt_tick with b = windup torque / the
        # drive's nominal stiffness (its configured K: FR3JointDeltaAction reads the actuator group's before the gain draw).
        drive = env_cfg.scene.robot.actuators["fr3_arm"]
        margin = f(arm_cfg.windup_torque_nm) / f([drive.stiffness[name] for name in arm_cfg.joint_names])
        delay_ticks = int(sensors.arm_action_delay_ticks[1]) + int(sensors.proprioception_delay_ticks[1])
        self.windup = (margin + self.max_speed * (delay_ticks * physics_dt)).contiguous()
        self.acceleration_step = float(arm_cfg.max_joint_acceleration_rad_s2) * self.dt
        self.weight = float(env_cfg.command_ema_weight)
        self.joint_ids = torch.arange(ARM, dtype=torch.int32, device=device)
        self.held_target = torch.zeros(num_lanes, ARM, device=device)
        self.velocity = torch.zeros_like(self.held_target)
        self.arm_discard = torch.zeros_like(self.held_target)
        self.arm_filter = CommandFilterState(num_lanes, device, self.weight, speed=ARM)
        # The hand (SharpaMITAction): the per-step increment s = velocity limit x control step, the command range (the
        # soft working range under the mechanical stops), Kp s and the effort bound E.
        scale = tuple(v * self.dt for v in hand_cfg.joint_velocity_limits_rad_s)
        self.controller = SharpaMITController(hand_cfg.controller.replace(action_scale_rad=scale), num_envs=num_lanes,
                                              num_joints=HAND, device=str(device))
        self.command_limits = torch.as_tensor(layout.soft_joint_pos_limits[ARM:], device=device).expand(
            num_lanes, HAND, 2).contiguous()
        stiffness = torch.as_tensor(layout.hand_stiffness, device=device).expand(num_lanes, HAND)
        self.feedforward_increment = (stiffness * self.controller.action_scale_rad).contiguous()
        self.feedforward_bound = torch.as_tensor(layout.hand_effort_limit, device=device).expand(
            num_lanes, HAND).contiguous()
        self.hand_filter = CommandFilterState(num_lanes, device, self.weight, position=HAND, feedforward=HAND)

    # -- state ---------------------------------------------------------------------------------------------------------
    def reset(self, lanes, joint_pos: torch.Tensor) -> None:
        """New episodes on ``lanes``: ``joint_pos`` (len(lanes), 29) the start state's joints (canonical order)."""
        ids = torch.as_tensor(lanes, dtype=torch.long, device=self.device)
        q = joint_pos.to(self.device, torch.float32)
        self.held_target[ids] = q[:, :ARM]
        fill_rows(self.velocity, ids, 0.0)
        self.arm_filter.reset(ids)
        hand = self.controller.joint_pos_target.clone()
        hand[ids] = q[:, ARM:]
        self.controller.reset(hand, ids)
        ff = self.controller.feedforward_effort.clone()
        ff[ids] = 0.0
        self.controller.set_feedforward_effort(ff)
        self.hand_filter.reset(ids)

    @property
    def hand_target(self) -> torch.Tensor:
        return self.controller.joint_pos_target

    @property
    def feedforward(self) -> torch.Tensor:
        return self.controller.feedforward_effort

    # -- one control step ----------------------------------------------------------------------------------------------
    def step(self, actions: torch.Tensor, measured_joint_pos: torch.Tensor) -> None:
        """Apply this step's env actions (N, 51: arm 7, hand joint targets 22, hand feed-forward 22) with the actor's
        measured joints of this step's observation (N, 29, canonical)."""
        actions = actions.to(self.device, torch.float32).contiguous()
        measured = measured_joint_pos.to(self.device, torch.float32).contiguous()
        arm = actions[:, :ARM].contiguous()
        wp.launch(fr3_joint_command_kernel, dim=arm.shape[0], inputs=[
            wp.from_torch(arm), 0, wp.from_torch(measured), wp.from_torch(self.joint_ids), wp.from_torch(self.lower),
            wp.from_torch(self.upper), wp.from_torch(self.max_speed), wp.from_torch(self.windup), self.acceleration_step,
            self.dt, self.weight, wp.from_torch(self.held_target), wp.from_torch(self.velocity),
            wp.from_torch(self.arm_filter.speed), wp.from_torch(self.arm_discard)], device=str(self.device))
        latents = actions[:, ARM:]
        position = self.hand_filter.position.lerp_(clip_command(latents[:, :HAND]), self.hand_filter.weight)
        executed_ff = self.hand_filter.feedforward.lerp_(clip_command(latents[:, HAND:]), self.hand_filter.weight)
        requested = self.controller.feedforward_effort + self.feedforward_increment * executed_ff
        feedforward, _ = clamp_effort(requested, self.feedforward_bound)
        self.controller.set_bounded_command(position, measured[:, ARM:], self.command_limits)
        self.controller.set_feedforward_effort(feedforward)

    def command(self):
        """The commands the PC sends now (evalbench.core.types.RobotCommand fields, batched): the arm's held joint
        target, the hand's held q* and tau_ff."""
        return self.held_target.clone(), self.controller.joint_pos_target.clone(), self.controller.feedforward_effort.clone()


__all__ = ["CommandSide"]
