"""The hand over-limit meter's physics tick in one Warp launch (TickSample fusion, group 3).

Per environment, over the 22 hand joints in the meter's order, the float32 steps of the separate readers it replaces
(the tracker's _sample_hand_over_limit until 12-18):

* the torque part (hand_command_over_limit.torque_over_limit, HandOverLimitMeter.sample): the explicit PD group's
  unclipped effort beyond its limit in cost units, ``u = [|tau| - E]+ / (Kp s0)``, its unit pseudo-Huber summed over the
  joints into the step sum and the episode integrals (the post-lift integral where ``postlift``), the ticks with u > 0
  and the per-joint maximum;
* the feed-forward bias part (feedforward_bias_kernel.feedforward_bias_parts_t, FeedforwardBiasPart.sample): per joint
  the motion and stop parts against the soft (command) range and the hard stops, their pseudo-Huber costs per finger for
  a supported and an unsupported finger, the interval support flags, the step cost (the chosen case per finger, summed,
  over the step's ticks) and the diagnostics' counts.

The per-joint values are the separate readers' exactly (the same operations without contracted multiply-adds; the IEEE
quotients); three sums differ by rounding only: the joint sum of the torque cost and the step cost's finger sum (torch
row reductions, their own order; here in joint and finger order), the per-finger sums (torch index_add_, CUDA atomics in
any order; here in joint order) and the pseudo-Huber's hypotenuse (torch.hypot; here a scaled square root), within a few
float32 ulps (tests/functional_grasping/core/test_hand_over_limit_tick.py).

One launch per sampled tick in place of about 80 torch and Warp launches, no host synchronisation (the meter's tick
counters stay host integers, as before).
"""

from __future__ import annotations

import torch
import warp as wp
from warp._src.types import is_array

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.kernels.warp_math import (
    torch_clamp_min_t,
    torch_maximum_t,
)

from .feedforward_bias_kernel import feedforward_bias_parts_t
from .hand_feedforward_bias import FEEDFORWARD_BIAS_STOP_EPS_RAD, FEEDFORWARD_BIAS_WARNING_RAD

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def pseudo_huber_t(x: float):
    """pose_metrics.pseudo_huber_cost: |x| (|x| / (hypot(|x|, 1) + 1)), the hypotenuse scaled above 1 (finite for every
    finite x)."""
    a = wp.abs(x)
    hypotenuse = float(0.0)
    if a > 1.0:
        r = 1.0 / a
        hypotenuse = a * wp.sqrt(1.0 + r * r)
    else:
        hypotenuse = wp.sqrt(1.0 + a * a)
    return a * (a / (hypotenuse + 1.0))


@wp.kernel
def hand_over_limit_tick_kernel(
    effort: wp.array2d(dtype=float), effort_columns: wp.array(dtype=wp.int32), effort_limit: wp.array2d(dtype=float),
    limit_columns: wp.array(dtype=wp.int32), stiffness: wp.array2d(dtype=float), unit: wp.array(dtype=float),
    postlift: wp.array(dtype=wp.bool), joint_pos: wp.array2d(dtype=float), hand_ids: wp.array(dtype=wp.int32),
    soft: wp.array3d(dtype=float), soft_scale: float, hard: wp.array3d(dtype=float), target: wp.array2d(dtype=float),
    feedforward: wp.array2d(dtype=float), support: wp.array2d(dtype=wp.bool), joint_finger: wp.array(dtype=wp.int32),
    eps: float, warning: float, dt: float, bias_ticks: float,
    # HandOverLimitMeter
    torque_step_sum: wp.array(dtype=float), ticks: wp.array(dtype=float), torque_cost_s: wp.array(dtype=float),
    torque_cost_postlift_s: wp.array(dtype=float), torque_ticks: wp.array2d(dtype=float),
    u_max: wp.array2d(dtype=float),
    # FeedforwardBiasPart
    tick_cost_supported: wp.array2d(dtype=float), tick_cost_unsupported: wp.array2d(dtype=float),
    supported: wp.array2d(dtype=wp.bool), last_supported: wp.array2d(dtype=wp.bool), step_cost: wp.array(dtype=float),
    joint_ticks: wp.array(dtype=float), bias_joint_ticks: wp.array(dtype=float),
    unsupported_bias_joint_ticks: wp.array(dtype=float), warning_joint_ticks: wp.array(dtype=float),
    unsupported_warning_joint_ticks: wp.array(dtype=float), finger_ticks: wp.array(dtype=float),
    unsupported_finger_ticks: wp.array(dtype=float),
):
    n = wp.tid()
    joints = stiffness.shape[1]
    cost = float(0.0)
    biased = int(0)
    unsupported_biased = int(0)
    warned = int(0)
    unsupported_warned = int(0)
    for j in range(joints):
        kp = stiffness[n, j]
        s0 = unit[j]
        u = torch_clamp_min_t(wp.abs(effort[n, effort_columns[j]]) - effort_limit[n, limit_columns[j]], 0.0) / (kp * s0)
        cost = cost + pseudo_huber_t(u)
        if u > 0.0:
            torque_ticks[n, j] = torque_ticks[n, j] + 1.0
        u_max[n, j] = torch_maximum_t(u_max[n, j], u)
        joint = hand_ids[j]
        q = joint_pos[n, joint]
        lower = soft[n, j, 0] * soft_scale
        upper = soft[n, j, 1] * soft_scale
        motion, stop = feedforward_bias_parts_t(q, lower, upper, target[n, j], feedforward[n, j], kp, hard[n, joint, 0],
                                                hard[n, joint, 1], eps)
        unsupported = motion + stop
        excess = torch_maximum_t(q - upper, lower - q)
        f = joint_finger[j]
        tick_cost_supported[n, f] = tick_cost_supported[n, f] + pseudo_huber_t(motion / s0)
        tick_cost_unsupported[n, f] = tick_cost_unsupported[n, f] + pseudo_huber_t(unsupported / s0)
        finger_unsupported = not support[n, f]
        if unsupported > 0.0:
            biased = biased + 1
            if finger_unsupported:
                unsupported_biased = unsupported_biased + 1
        if excess > warning:
            warned = warned + 1
            if finger_unsupported:
                unsupported_warned = unsupported_warned + 1
    torque_step_sum[n] = torque_step_sum[n] + cost
    ticks[n] = ticks[n] + 1.0
    torque_cost_s[n] = torque_cost_s[n] + dt * cost
    lifted = float(0.0)
    if postlift[n]:
        lifted = 1.0
    torque_cost_postlift_s[n] = torque_cost_postlift_s[n] + dt * cost * lifted
    chosen = float(0.0)
    unsupported_fingers = int(0)
    for f in range(support.shape[1]):
        touched = support[n, f]
        interval = supported[n, f] or touched
        supported[n, f] = interval
        last_supported[n, f] = touched
        if interval:
            chosen = chosen + tick_cost_supported[n, f]
        else:
            chosen = chosen + tick_cost_unsupported[n, f]
        if not touched:
            unsupported_fingers = unsupported_fingers + 1
    step_cost[n] = chosen / bias_ticks
    joint_ticks[n] = joint_ticks[n] + float(joints)
    bias_joint_ticks[n] = bias_joint_ticks[n] + float(biased)
    unsupported_bias_joint_ticks[n] = unsupported_bias_joint_ticks[n] + float(unsupported_biased)
    warning_joint_ticks[n] = warning_joint_ticks[n] + float(warned)
    unsupported_warning_joint_ticks[n] = unsupported_warning_joint_ticks[n] + float(unsupported_warned)
    finger_ticks[n] = finger_ticks[n] + float(support.shape[1])
    unsupported_finger_ticks[n] = unsupported_finger_ticks[n] + float(unsupported_fingers)


class HandOverLimitTick:
    """The fused launch over the meter's tick (module docstring), bound to the tracker's over-limit state ``state``
    (meter, actuator: the explicit hand PD group (joint_index.NewtonPDGroup), columns, nominal stiffness, unit), the
    robot and the hand action term."""

    def __init__(self, state, robot, hand) -> None:
        self.state = state
        self.robot = robot
        self.hand = hand
        device = state.nominal_stiffness.device
        self.effort_columns = state.actuator.joint_indices.to(device).index_select(0, state.columns).to(torch.int32)
        self.limit_columns = state.columns.to(device=device, dtype=torch.int32)
        self.hand_ids = torch.as_tensor(hand._joint_ids, device=device).to(torch.int32)
        self.joint_finger = state.meter.bias.joint_finger.to(device=device, dtype=torch.int32)
        self.soft_scale = float(hand.controller.cfg.joint_limit_scale)
        if device.type == "cuda":
            self._launch = CachedLaunch(hand_over_limit_tick_kernel, device)
        else:
            dtypes = [arg.type.dtype if is_array(arg.type) else None for arg in hand_over_limit_tick_kernel.adj.args]

            def launch(dim, args):
                wp.launch(hand_over_limit_tick_kernel, dim=dim, device="cpu", inputs=[
                    value if dtype is None else wp.from_torch(value, dtype=dtype)
                    for value, dtype in zip(args, dtypes, strict=True)])
            self._launch = launch

    def __call__(self, tick: int, postlift: torch.Tensor, support: torch.Tensor) -> None:
        """Physics tick ``tick`` (new to the meter: is_new_tick) with the lifecycle's prelift latch ``postlift`` (N,)
        and the fingers' support (N, 5) (ContactSensing.finger_support)."""
        state, robot, hand = self.state, self.robot, self.hand
        meter, bias = state.meter, state.meter.bias
        meter.last_tick = tick
        meter.torque_step_ticks += 1
        bias.ticks += 1
        self._launch(meter.ticks.shape[0], (
            state.actuator.effort_telemetry, self.effort_columns, state.actuator.effort_limit, self.limit_columns,
            state.nominal_stiffness, state.unit, postlift, robot.data.joint_pos.torch, self.hand_ids,
            hand.command_joint_limits, self.soft_scale, robot.data.joint_pos_limits.torch,
            hand.controller.joint_pos_target, hand.feedforward_torque, support, self.joint_finger,
            FEEDFORWARD_BIAS_STOP_EPS_RAD, FEEDFORWARD_BIAS_WARNING_RAD, meter.physics_dt, float(bias.ticks),
            meter.torque_step_sum, meter.ticks, meter.torque_cost_s, meter.torque_cost_postlift_s, meter.torque_ticks,
            meter.u_max, bias.tick_cost_supported, bias.tick_cost_unsupported, bias.supported, bias.last_supported,
            bias.step_cost, bias.joint_ticks, bias.bias_joint_ticks, bias.unsupported_bias_joint_ticks,
            bias.warning_joint_ticks, bias.unsupported_warning_joint_ticks, bias.finger_ticks,
            bias.unsupported_finger_ticks))


__all__ = ["HandOverLimitTick", "hand_over_limit_tick_kernel", "pseudo_huber_t"]
