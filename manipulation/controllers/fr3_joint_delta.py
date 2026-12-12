"""FR3 joint-space delta command: a held joint target driven by bounded per-joint velocity commands.

The PC side, per control step (``fr3_joint_command_kernel``, one Warp kernel over the environments, a loop over the
joints j, no host read); it reads only the arm joint reading the actor sees (``q_meas``, the sensor model's delayed proprioception), as a
real policy process does:

- the latent clipped to [-1, 1], ``a = clip(x)`` (the hand's one-dimensional action map, since 12-11; the square-root
  map before), is the step's request; the command filter (core/control/command_filter.py, weight ``w_ema``, state ``e``: the previous executed
  request) executes ``e <- lerp(e, a, w_ema)`` (torch.lerp's two-sided form), which requests the joint velocity
  ``e v_max_j``;
- the request is acceleration limited against the previous executed velocity, ``|v - v_prev| <= A dt``;
- the held target moves by ``v dt`` and is projected (anti-windup) into ``q_meas +- w_j``, the windup bound
  ``w_j = b_j + v_max_j (d_arm + d_proprio) dt_tick`` with ``b_j = tau_windup_j / K_j`` (the nominal drive stiffness)
  and the largest arm command and proprioception delays ``d`` [ticks]: the held target leads the reading by at most
  what a free arm at full speed builds under both delays plus ``b_j``, so free motion is not slowed, and a blocked
  joint's target lead - its PD torque ``K e`` - grows by at most ``tau_windup_j`` beyond the delay lead;
- the held target is clamped to the joint limits minus the margin; what the windup bound and the limits cut from the
  target the limiter requested, ``|q* - (q*_{k-1} + v dt)| / (v_max_j dt)`` in full steps, is the step's discard
  (``discard``; the acceleration limiter is not a discard);
- the executed velocity is the realized target rate ``(q*_k - q*_{k-1}) / dt`` within ``+- v_max_j``: the joint
  velocity feed-forward of the step and the limiter's next state.

Until 12-11 a table unloading (12-07) replaced the request by a retreat of the held target toward the reading while a
watched body pressed the table above 20 N; removed (the user 12-11): every step executes its request.

The robot's controller (``fr3_joint_drive_kernel``, one Warp kernel over the environments per physics tick) acts on
the target that reached it (core/sensing/sensor_model.py: the arm command delay, the pre-episode command, the missed
commands): when a new target arrives it ramps linearly from its current ramp position toward it over one control
step's ticks, at the rate ``(target - start) / dt`` within the FR3's position-dependent, directional joint velocity
envelope (libfranka 0.15.0 ``computeUpper/LowerLimitsJointVelocity``, the lab's pre-5.9 system image; evaluated at both
ends of the ramp, the stricter applies; where it limits the rate, the ramp ends short of the target), and then holds
its end until the next target arrives. With no delay, no missed command and the envelope not binding, a target arrives
on every control step's first tick and the ramp position at the arrival is ``q*_{k-1}``: the ramp is the linear
interpolation from ``q*_{k-1}`` to ``q*_k`` and its rate the executed velocity. The joint control is PhysX's implicit
joint drive (robots/fr3_sharpa_cfg.py; SimToolReal's arm), a joint PD ``K (q_d - q) + D (qd_d - qd)`` the solver
integrates implicitly, its force within the joint effort limits: the kernel writes the drive's position target ``q_d``
(the ramp position), its velocity target ``qd_d`` (the ramp's rate, zero once the ramp has ended) and the joint effort
(PhysX's gravity compensation ``tau_g`` of the arm joints - the robot's own model in the real loop).
"""

from __future__ import annotations

import torch
import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.kernel
def fr3_joint_command_kernel(
    actions: wp.array2d(dtype=wp.float32), column0: int,
    measured_pos: wp.array2d(dtype=wp.float32), joint_ids: wp.array(dtype=wp.int32),
    lower: wp.array(dtype=wp.float32), upper: wp.array(dtype=wp.float32), max_speed: wp.array(dtype=wp.float32),
    windup: wp.array(dtype=wp.float32), acceleration_step: float, dt: float, filter_weight: float,
    held: wp.array2d(dtype=wp.float32), velocity: wp.array2d(dtype=wp.float32),
    executed: wp.array2d(dtype=wp.float32), discard: wp.array2d(dtype=wp.float32),
):
    n = wp.tid()
    joints = held.shape[1]
    for j in range(joints):
        bounded = wp.min(wp.max(actions[n, column0 + j], -1.0), 1.0)
        # The command filter before the acceleration limiter: torch.lerp(executed, bounded, w) in its two-sided form
        # (the hand's filter and the high-pass replay use torch.lerp; w = 1 returns the bounded request unchanged).
        origin_request = executed[n, j]
        request = bounded - (bounded - origin_request) * (1.0 - filter_weight)
        if filter_weight < 0.5:
            request = origin_request + filter_weight * (bounded - origin_request)
        executed[n, j] = request
        center = measured_pos[n, joint_ids[j]]
        origin = held[n, j]
        previous = velocity[n, j]
        speed = wp.min(wp.max(request * max_speed[j], previous - acceleration_step), previous + acceleration_step)
        requested = origin + speed * dt
        target = wp.min(wp.max(requested, center - windup[j]), center + windup[j])
        target = wp.min(wp.max(target, lower[j]), upper[j])
        held[n, j] = target
        discard[n, j] = wp.abs(requested - target) / (max_speed[j] * dt)
        velocity[n, j] = wp.min(wp.max((target - origin) / dt, -max_speed[j]), max_speed[j])


def reference_joint_command(actions, measured_pos, held, velocity, executed, lower, upper, max_speed, windup,
                            acceleration_step: float, dt: float, filter_weight: float):
    """Torch reference of ``fr3_joint_command_kernel`` on arm columns: returns (held, velocity, executed request,
    discard in full steps). Differentiable in ``actions`` inside the clip (the bounds loss's arm chain,
    core/control/command_chain.py)."""
    bounded = actions.clamp(-1.0, 1.0)
    request = torch.lerp(executed, bounded, filter_weight)
    speed = torch.minimum(torch.maximum(request * max_speed, velocity - acceleration_step), velocity + acceleration_step)
    requested = held + speed * dt
    target = torch.minimum(torch.maximum(requested, measured_pos - windup), measured_pos + windup)
    target = torch.minimum(torch.maximum(target, lower), upper)
    realized = torch.minimum(torch.maximum((target - held) / dt, -max_speed), max_speed)
    discard = (requested - target).abs() / (max_speed * dt)
    return target, realized, request, discard


@wp.func
def velocity_envelope(q: float, upward: int, cap: float, offset: float, gain: float, upper: float, lower: float,
                      tolerance: float):
    """libfranka 0.15.0's joint velocity limit at the joint position ``q`` toward the upper (``upward``) or the lower
    limit: ``min(cap, max(0, -offset + sqrt(max(0, gain (upper - q))))) - tolerance``, mirrored below."""
    if upward != 0:
        return wp.min(cap, wp.max(0.0, -offset + wp.sqrt(wp.max(0.0, gain * (upper - q))))) - tolerance
    return wp.max(-cap, wp.min(0.0, offset - wp.sqrt(wp.max(0.0, gain * (q - lower))))) + tolerance


@wp.kernel
def fr3_joint_drive_kernel(
    received: wp.array2d(dtype=wp.float32), arrived: wp.array(dtype=wp.int32), ramp_ticks_per_step: int, dt: float,
    velocity_limit: wp.array(dtype=wp.float32), envelope_offset: wp.array(dtype=wp.float32),
    envelope_gain: wp.array(dtype=wp.float32), envelope_upper: wp.array(dtype=wp.float32),
    envelope_lower: wp.array(dtype=wp.float32), envelope_tolerance: float,
    ramp_start: wp.array2d(dtype=wp.float32), ramp_end: wp.array2d(dtype=wp.float32),
    ramp_velocity: wp.array2d(dtype=wp.float32), ramp_ticks: wp.array(dtype=wp.int32),
    joint_ids: wp.array(dtype=wp.int32), gravity: wp.array2d(dtype=wp.float32), gravity_ids: wp.array(dtype=wp.int32),
    position_target: wp.array2d(dtype=wp.float32), velocity_target: wp.array2d(dtype=wp.float32),
    effort_target: wp.array2d(dtype=wp.float32),
):
    """One physics tick of the controller. The ramp: a newly arrived target (``arrived``) starts a ramp from the
    current ramp position toward it at the rate ``(target - start) / dt`` within the velocity envelope at the start and
    at the end it reaches (``velocity_envelope``, caps ``velocity_limit``); the ramp ends at the target, or short of it
    where the envelope limits the rate. Then the joint drive's targets at the arm joints' columns ``joint_ids`` of the
    articulation's (N, joints) buffers: the position target the ramp's position ``lerp(start, end, min(ticks /
    ramp_ticks_per_step, 1))`` (torch.lerp's two-sided form), the velocity target the ramp's rate during the ramp and
    zero once it has ended, the effort target the gravity compensation (``gravity`` at the columns ``gravity_ids``)."""
    n = wp.tid()
    joints = received.shape[1]
    ticks = ramp_ticks[n]
    previous = wp.min(float(ticks) / float(ramp_ticks_per_step), 1.0)
    if arrived[n] != 0:
        for j in range(joints):
            start = ramp_start[n, j]
            end = ramp_end[n, j]
            value = end - (end - start) * (1.0 - previous)
            if previous < 0.5:
                value = start + previous * (end - start)
            target = received[n, j]
            desired = (target - value) / dt
            rate = desired
            cap = velocity_limit[j]
            offset = envelope_offset[j]
            gain = envelope_gain[j]
            upper = envelope_upper[j]
            lower = envelope_lower[j]
            if desired >= 0.0:
                rate = wp.min(rate, velocity_envelope(value, 1, cap, offset, gain, upper, lower, envelope_tolerance))
                rate = wp.min(rate, velocity_envelope(value + rate * dt, 1, cap, offset, gain, upper, lower,
                                                      envelope_tolerance))
            else:
                rate = wp.max(rate, velocity_envelope(value, 0, cap, offset, gain, upper, lower, envelope_tolerance))
                rate = wp.max(rate, velocity_envelope(value + rate * dt, 0, cap, offset, gain, upper, lower,
                                                      envelope_tolerance))
            if rate != desired:
                target = value + rate * dt
            ramp_start[n, j] = value
            ramp_end[n, j] = target
            ramp_velocity[n, j] = rate
        ticks = 0
    # Counted up to one past the ramp (the hold after it).
    ticks = wp.min(ticks + 1, ramp_ticks_per_step + 1)
    ramp_ticks[n] = ticks
    weight = wp.min(float(ticks) / float(ramp_ticks_per_step), 1.0)
    for j in range(joints):
        start = ramp_start[n, j]
        end = ramp_end[n, j]
        value = end - (end - start) * (1.0 - weight)
        if weight < 0.5:
            value = start + weight * (end - start)
        speed = float(0.0)
        if ticks <= ramp_ticks_per_step:
            speed = ramp_velocity[n, j]
        joint = joint_ids[j]
        position_target[n, joint] = value
        velocity_target[n, joint] = speed
        effort_target[n, joint] = gravity[n, gravity_ids[j]]


def reference_velocity_envelope(q, upward: bool, cap, offset, gain, upper, lower, tolerance: float):
    """Torch reference of ``velocity_envelope``."""
    if upward:
        return torch.clamp(-offset + torch.sqrt(torch.clamp(gain * (upper - q), min=0.0)), min=0.0).minimum(cap) - tolerance
    return torch.clamp(offset - torch.sqrt(torch.clamp(gain * (q - lower), min=0.0)), max=0.0).maximum(-cap) + tolerance


def reference_joint_drive(received, arrived, ramp_ticks_per_step: int, dt: float, velocity_limit, envelope,
                          ramp_start, ramp_end, ramp_velocity, ramp_ticks, gravity):
    """Torch reference of ``fr3_joint_drive_kernel`` on the arm columns (``gravity`` (N, 7)); ``envelope`` = (offset,
    gain, upper, lower, tolerance): returns (ramp_start, ramp_end, ramp_velocity, ramp_ticks, position target, velocity
    target, effort target)."""

    def lerp(start, end, weight):
        weight = weight.unsqueeze(-1).to(start.dtype)
        return torch.where(weight < 0.5, start + weight * (end - start), end - (end - start) * (1.0 - weight))

    steps = float(ramp_ticks_per_step)
    new = arrived.bool().unsqueeze(-1)
    current = lerp(ramp_start, ramp_end, torch.clamp(ramp_ticks.to(torch.float32) / steps, max=1.0))
    start = torch.where(new, current, ramp_start)
    offset, gain, upper, lower, tolerance = envelope

    def limited(rate, at):
        up = torch.minimum(rate, reference_velocity_envelope(at, True, velocity_limit, offset, gain, upper, lower,
                                                             tolerance))
        down = torch.maximum(rate, reference_velocity_envelope(at, False, velocity_limit, offset, gain, upper, lower,
                                                               tolerance))
        return torch.where(desired >= 0.0, up, down)

    desired = (received - current) / dt
    rate = limited(desired, current)
    rate = limited(rate, current + rate * dt)
    end = torch.where(new, torch.where(rate != desired, current + rate * dt, received), ramp_end)
    velocity = torch.where(new, rate, ramp_velocity)
    ticks = torch.clamp(torch.where(arrived.bool(), torch.zeros_like(ramp_ticks), ramp_ticks) + 1,
                        max=ramp_ticks_per_step + 1)
    position = lerp(start, end, torch.clamp(ticks.to(torch.float32) / steps, max=1.0))
    speed = torch.where((ticks <= ramp_ticks_per_step).unsqueeze(-1), velocity, torch.zeros_like(velocity))
    return start, end, velocity, ticks, position, speed, gravity.clone()


__all__ = ["fr3_joint_command_kernel", "fr3_joint_drive_kernel", "reference_joint_command", "reference_joint_drive",
           "reference_velocity_envelope", "velocity_envelope"]
