from __future__ import annotations

from collections.abc import Sequence

import torch

from manipulation.tensor_rows import fill_rows, row_index

"""Feed-forward bias: the part of a held feed-forward that drives a hand joint beyond its soft range or into a stop.

History: added 11-05 by another session (user: "找出现在有哪些该罚不罚的，但是想清楚哪些是不该罚的不要误伤了"; attribution
"only the excursion this joint's own feed-forward drives"; finger-level contact exemption), ported from the old-code copy
``aot_contact81_coupled_cost_D_r16e2``. Revised 11-05 evening with the feed-forward accumulator bound, from the user's
principle "让角度和ff分清各自的作用" (the angle channel does position, FF does force; the part of FF that cancels an opposing
PD is FF holding an angle), discussed with Codex (logs/analysis/ff_clamp_20261105).

Every physics tick, per hand joint, with the soft (command) range ``C = [l, u]``, the held target projected into it
``z = Pi_C(q*)``, the held feed-forward ``F`` and the actuator stiffness ``Kp``, the nominal equilibrium is
``v = z + F / Kp`` and::

    a_motion = min([q - u]+, [v - u]+) + min([l - q]+, [l - v]+)   (excursion beyond C that the joint's own F drives)
    a_stop   = I(q >= h_u - eps) [v - max(q, h_u)]+ + I(q <= h_l + eps) [min(q, h_l) - v]+   (drive a hard stop blocks)

with the hard (PhysX) limits ``[h_l, h_u]`` and ``eps = 1e-4`` rad. ``Kp a_motion`` is the part of F that cancels the
boundary pull-back (after the overlap with an inner target offset, which the fight meter charges): F holding the joint at
an angle the position channel cannot command. It is charged whatever the finger touches; pressing an object needs no such
cancellation from inside the soft range. A joint pushed out by a contact or a neighbour (``v`` inside ``C``) pays nothing,
nor does the net torque left after the cancellation. ``a_stop`` does not oppose the PD (the pull-back is already
cancelled): it loads the stop, or with contact possibly the object - the angle cannot tell - so it is exempt for a
supported finger and charged in free air. A finger is supported for a control step when
a contact row of it (MC / MCP_VL / PP / MP / distal shell and the fingertip pad) carries a strictly positive (or
non-finite) summed Object or Table normal force (core/sensing/contact_sensing.ContactSensing.finger_support) at the last
tick of the previous control step or at any tick of this one, or in the first control step after a reset. Per finger and tick the meter adds ``sum_j H(a_j / s0_j)`` for both cases (``a_motion`` alone for a supported
finger, ``a_motion + a_stop`` otherwise) and the step uses the case of the finger's interval support flag; the step cost
is ``rho`` times the tick mean, summed over the fingers (``H`` the unit pseudo-Huber, ``rho = 1 + sqrt 2``, ``s0`` the
fixed cost unit, 0.075 rad = the 20 Hz position increment at 1.5 rad/s: hand_command_over_limit.HAND_STATE_COST_UNIT_RAD),
charged with ``hand_command_over_limit_cost``'s weight -0.15: one cost unit costs 0.15 per second, as one full discarded
increment does in the range part. The support interval is the control step (4 physics ticks at 60 Hz, 12 at 20 Hz).
"""

FEEDFORWARD_BIAS_STOP_EPS_RAD = 1.0e-4
FEEDFORWARD_BIAS_WARNING_RAD = 0.05235987755982989  # 3 degrees: diagnostics only
HAND_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def feedforward_bias_parts(q, lower, upper, target, feedforward, stiffness, hard_lower, hard_upper,
                           eps: float = FEEDFORWARD_BIAS_STOP_EPS_RAD):
    """Per-joint feed-forward bias parts [rad] ``(a_motion, a_stop)``: the measured excursion beyond the soft range that
    the joint's own feed-forward drives, and the drive a hard stop blocks. Every tensor broadcasts to (N, J)."""
    z = torch.minimum(torch.maximum(target, lower), upper)
    v = z + feedforward / stiffness
    zero = torch.zeros_like(q)
    motion = (torch.minimum((q - upper).clamp_min(0.0), (v - upper).clamp_min(0.0))
              + torch.minimum((lower - q).clamp_min(0.0), (lower - v).clamp_min(0.0)))
    stop = (torch.where(q >= hard_upper - eps, (v - torch.maximum(q, hard_upper)).clamp_min(0.0), zero)
            + torch.where(q <= hard_lower + eps, (torch.minimum(q, hard_lower) - v).clamp_min(0.0), zero))
    return motion, stop


def feedforward_bias_amount(q, lower, upper, target, feedforward, stiffness, hard_lower, hard_upper,
                            eps: float = FEEDFORWARD_BIAS_STOP_EPS_RAD) -> torch.Tensor:
    """Per-joint feed-forward bias [rad] without any exemption: the sum of :func:`feedforward_bias_parts`."""
    motion, stop = feedforward_bias_parts(q, lower, upper, target, feedforward, stiffness, hard_lower, hard_upper, eps)
    return motion + stop


def joint_fingers(joint_names: Sequence[str]) -> torch.Tensor:
    """Finger index (0..4, ``HAND_FINGERS``) of every hand joint."""
    out = []
    for name in joint_names:
        part = name.removeprefix("right_").split("_")[0]
        if part not in HAND_FINGERS:
            raise ValueError(f"Hand joint {name!r} belongs to no finger")
        out.append(HAND_FINGERS.index(part))
    return torch.tensor(out)


class FeedforwardBiasPart:
    """Control-step accumulators of the feed-forward bias part of the hand over-limit meter, and episode diagnostics;
    part of the plain meter object (never a replay snapshot column). Per finger, the tick sums of sum_j H for a supported
    finger (stop drive exempt) and for an unsupported one; the step uses the finger's interval support flag."""

    def __init__(self, num_envs: int, joint_finger: torch.Tensor, control_dt: float, device) -> None:
        fingers = len(HAND_FINGERS)
        self.control_dt = float(control_dt)
        self.joint_finger = joint_finger.to(device)
        self.tick_cost_supported = torch.zeros(num_envs, fingers, device=device)
        self.tick_cost_unsupported = torch.zeros(num_envs, fingers, device=device)
        self.ticks = 0
        self.supported = torch.ones(num_envs, fingers, dtype=torch.bool, device=device)        # this control step
        self.last_supported = torch.ones(num_envs, fingers, dtype=torch.bool, device=device)   # latest sampled tick
        self.step_cost = torch.zeros(num_envs, device=device)             # sum_f mean_ticks(case of finger f)
        self.closed_cost_s = torch.zeros(num_envs, device=device)         # closed steps' cost x seconds
        self.joint_ticks = torch.zeros(num_envs, device=device)
        self.bias_joint_ticks = torch.zeros(num_envs, device=device)
        self.unsupported_bias_joint_ticks = torch.zeros(num_envs, device=device)
        self.warning_joint_ticks = torch.zeros(num_envs, device=device)
        self.unsupported_warning_joint_ticks = torch.zeros(num_envs, device=device)
        self.finger_ticks = torch.zeros(num_envs, device=device)
        self.unsupported_finger_ticks = torch.zeros(num_envs, device=device)

    def begin_control_step(self) -> None:
        self.closed_cost_s += self.control_dt * self.step_cost
        self.tick_cost_supported.zero_()
        self.tick_cost_unsupported.zero_()
        self.ticks = 0
        self.supported.copy_(self.last_supported)     # the interval starts with the previous step's last tick
        self.step_cost.zero_()

    def sample(self, cost_supported: torch.Tensor, cost_unsupported: torch.Tensor, supported: torch.Tensor,
               biased: torch.Tensor, warned: torch.Tensor) -> None:
        """Add one tick: per-joint bias costs ``H(a / s)`` (N, J) of a supported finger (stop drive exempt) and of an
        unsupported one, the fingers' support at this tick (N, 5), and the diagnostics' masks."""
        self.tick_cost_supported.index_add_(1, self.joint_finger, cost_supported)
        self.tick_cost_unsupported.index_add_(1, self.joint_finger, cost_unsupported)
        self.ticks += 1
        self.supported |= supported
        self.last_supported.copy_(supported)
        chosen = torch.where(self.supported, self.tick_cost_supported, self.tick_cost_unsupported)
        self.step_cost.copy_(chosen.sum(dim=-1) / self.ticks)
        joint_unsupported = (~supported)[:, self.joint_finger]
        self.joint_ticks += cost_supported.shape[1]
        self.bias_joint_ticks += biased.sum(dim=-1)
        self.unsupported_bias_joint_ticks += (biased & joint_unsupported).sum(dim=-1)
        self.warning_joint_ticks += warned.sum(dim=-1)
        self.unsupported_warning_joint_ticks += (warned & joint_unsupported).sum(dim=-1)
        self.finger_ticks += supported.shape[1]
        self.unsupported_finger_ticks += (~supported).sum(dim=-1)

    def reset_rows(self) -> list:
        """The (buffer, value) row fills of a reset."""
        # supported: nothing is known about a restarted episode's start yet.
        return [(self.tick_cost_supported, 0.0), (self.tick_cost_unsupported, 0.0), (self.supported, True),
                (self.last_supported, True), (self.step_cost, 0.0),
                *((value, 0.0) for value in (self.closed_cost_s, self.joint_ticks, self.bias_joint_ticks,
                                             self.unsupported_bias_joint_ticks, self.warning_joint_ticks,
                                             self.unsupported_warning_joint_ticks, self.finger_ticks,
                                             self.unsupported_finger_ticks))]

    def reset(self, env_ids) -> None:
        env_ids = row_index(env_ids)
        for buffer, value in self.reset_rows():
            fill_rows(buffer, env_ids, value)

    def episode_metrics(self, ids, prefix: str) -> dict[str, torch.Tensor]:
        ticks = self.joint_ticks[ids].clamp_min(1.0)
        fingers = self.finger_ticks[ids].clamp_min(1.0)
        charged = self.closed_cost_s[ids] + self.control_dt * self.step_cost[ids]
        return {f"{prefix}/bias_J": charged.mean(),
                f"{prefix}/bias_share": (self.bias_joint_ticks[ids] / ticks).mean(),
                f"{prefix}/bias_unsupported_share": (self.unsupported_bias_joint_ticks[ids] / ticks).mean(),
                f"{prefix}/warning3_share": (self.warning_joint_ticks[ids] / ticks).mean(),
                f"{prefix}/warning3_unsupported_share": (self.unsupported_warning_joint_ticks[ids] / ticks).mean(),
                f"{prefix}/unsupported_finger_share": (self.unsupported_finger_ticks[ids] / fingers).mean()}


__all__ = ['FEEDFORWARD_BIAS_STOP_EPS_RAD', 'FEEDFORWARD_BIAS_WARNING_RAD', 'HAND_FINGERS', 'FeedforwardBiasPart',
           'feedforward_bias_amount', 'feedforward_bias_parts', 'joint_fingers']
