from __future__ import annotations

import math

import torch

from manipulation.tasks.functional_grasping.core.rl.episode_metrics import EpisodePair
from manipulation.tensor_rows import fill_rows, row_index
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    pseudo_huber_cost,
)

"""Opposition ("fight") of the hand's held position target and feed-forward torque, and its Grasp penalty.

At fixed MIT gains a hand joint's static drive is ``Kp (q* - q) + tau_ff``: inside the command range only
``q* + tau_ff / Kp`` acts, so the pair (q*, tau_ff) has a one-dimensional null space per joint, and a policy can hold a
joint with a target far from it and a feed-forward torque pulling it back (incremental feed-forward traces: 85-99 % of
the feed-forward torque of free fingers cancelled by an opposing PD offset; logs/training/ff_penalty_20261008). Per
joint and control step, in the fixed cost unit ``s0`` (0.075 rad, the 20 Hz increment at 1.5 rad/s;
hand_command_over_limit.HAND_STATE_COST_UNIT_RAD - a held-state torque, not a per-step increment, so the same opposition
costs the same at any control rate; 60 Hz line, 2026-11-15):

    P = Kp (q* - Pi_C(q)),   F = tau_ff,   w = min(|P|, |F|) / (Kp s0) where P F < 0, else 0,

with ``Pi_C(q)`` the position nearest to q inside the joint's command range: a joint held beyond its bound with the
target at the bound has ``P = 0``, since no legal target removes that opposition. ``P`` is the stiffness term only (no
damping). A tracking offset with ``tau_ff = 0`` and a feed-forward torque adding to the PD's direction are free. Cost of
a control step: ``sum_j H(w_j)`` with the unit pseudo-Huber ``H(x) = sqrt(1 + x^2) - 1`` (no dead zone, no cap); the
reward term ``hand_feedforward_fight`` charges ``hand_feedforward_fight_cost`` (per second, task state) times it at the
end of every executed Grasp control step (codex gpt-6-astra rounds 1-2, 2026-10-08).
"""


FIGHT_PHASES = ("prelift", "postlift")


OUTSIDE_FIGHT_DEAD_ZONE_RAD = math.radians(0.5)


def fight_overlap(position_torque: torch.Tensor, feedforward_torque: torch.Tensor) -> torch.Tensor:
    """Opposing overlap ``min(|P|, |F|)`` where ``P F < 0``, else zero, elementwise (no subtraction of near-equal
    magnitudes)."""
    opposing = position_torque * feedforward_torque < 0.0
    overlap = torch.minimum(position_torque.abs(), feedforward_torque.abs())
    return torch.where(opposing, overlap, torch.zeros_like(overlap))


class HandFeedforwardFightMeter:
    """Per-step fight cost of the hand and per-episode integrals for logging (Grasp with hand feed-forward torques).

    A plain object, like HandOverLimitMeter, so replay snapshots never bind its per-environment tensors; the tracker
    reset clears the episode integrals, and an episode restored from the continuation pool integrates from its restore
    point. Episode tensors are (N, 2), column 0 before and column 1 after the prelift latch: ``cost_s`` sum_j H(w) x
    seconds, ``raw_cost_s`` the same without the command-range projection, ``time_s`` the sampled seconds, the joint-step
    counts ``fight_steps`` (w > 1), ``beyond_effort_steps`` (|tau_ff| > E) and ``outside_steps`` (q outside the command
    range), and the sums ``overlap_sum`` (the unprojected overlap) and ``feedforward_sum`` (|tau_ff|), both in cost
    units, and ``outside_cost_s`` the outside-range fight's integral (OUTSIDE_FIGHT_DEAD_ZONE_RAD's comment).
    ``step_cost`` (N,) is sum_j H(w) of the latest sampled step. The outside-range fight is computed and logged only
    with ``outside`` (the place search); otherwise its integral stays zero and its metrics are left out.
    """

    def __init__(self, num_envs: int, control_dt: float, device, outside: bool = False) -> None:
        if control_dt <= 0.0:
            raise ValueError("control_dt must be positive.")
        self.control_dt = float(control_dt)
        self.outside = bool(outside)
        self.last_step: int | None = None
        self.step_cost = torch.zeros(num_envs, device=device)
        self.cost_s = torch.zeros(num_envs, len(FIGHT_PHASES), device=device)
        self.raw_cost_s = torch.zeros_like(self.cost_s)
        self.outside_cost_s = torch.zeros_like(self.cost_s)
        self.time_s = torch.zeros_like(self.cost_s)
        self.fight_steps = torch.zeros_like(self.cost_s)
        self.beyond_effort_steps = torch.zeros_like(self.cost_s)
        self.outside_steps = torch.zeros_like(self.cost_s)
        self.overlap_sum = torch.zeros_like(self.cost_s)
        self.feedforward_sum = torch.zeros_like(self.cost_s)

    def sample(self, step: int, joint_pos: torch.Tensor, joint_target: torch.Tensor, feedforward: torch.Tensor,
               lower: torch.Tensor, upper: torch.Tensor, stiffness: torch.Tensor, unit_rad: torch.Tensor,
               effort_limit: torch.Tensor, postlift: torch.Tensor) -> None:
        """Add control step ``step`` (a step already sampled is ignored). Joint tensors are (N, J) in one joint order;
        ``unit_rad`` (J,) or (N, J) is the cost unit s0 [rad]; ``postlift`` (N,) the prelift latch."""
        if self.last_step is not None and step <= self.last_step:
            return
        self.last_step = step
        unit = stiffness * unit_rad
        nearest = torch.minimum(torch.maximum(joint_pos, lower), upper)
        w = fight_overlap(stiffness * (joint_target - nearest), feedforward) / unit
        raw = fight_overlap(stiffness * (joint_target - joint_pos), feedforward) / unit
        cost_terms = pseudo_huber_cost(w, validate_error_values=False)
        cost = cost_terms.sum(dim=-1)
        raw_cost = pseudo_huber_cost(raw, validate_error_values=False).sum(dim=-1)
        self.step_cost.copy_(cost)
        post = postlift.to(cost.dtype).unsqueeze(-1)
        phase = torch.cat((1.0 - post, post), dim=-1)
        self.cost_s += phase * (self.control_dt * cost).unsqueeze(-1)
        self.raw_cost_s += phase * (self.control_dt * raw_cost).unsqueeze(-1)
        if self.outside:
            beyond = joint_pos - nearest
            allowed = nearest + torch.sign(beyond) * (beyond.abs() - OUTSIDE_FIGHT_DEAD_ZONE_RAD).clamp_min(0.0)
            w_outside = fight_overlap(stiffness * (joint_target - allowed), feedforward) / unit
            outside_terms = pseudo_huber_cost(w_outside, validate_error_values=False) - cost_terms
            outside_cost = outside_terms.clamp_min(0.0).sum(dim=-1)
            self.outside_cost_s += phase * (self.control_dt * outside_cost).unsqueeze(-1)
        self.time_s += phase * self.control_dt
        outside = (joint_pos < lower) | (joint_pos > upper)
        for total, count in ((self.fight_steps, (w > 1.0).sum(dim=-1)),
                             (self.beyond_effort_steps, (feedforward.abs() > effort_limit).sum(dim=-1)),
                             (self.outside_steps, outside.sum(dim=-1))):
            total += phase * count.to(cost.dtype).unsqueeze(-1)
        self.overlap_sum += phase * raw.sum(dim=-1, keepdim=True)
        self.feedforward_sum += phase * (feedforward.abs() / unit).sum(dim=-1, keepdim=True)

    def reset_rows(self) -> list:
        """The (buffer, value) row fills of a reset (the tracker's reset writes them in one launch)."""
        return [(value, 0.0) for value in (self.step_cost, self.cost_s, self.raw_cost_s, self.outside_cost_s,
                                           self.time_s, self.fight_steps, self.beyond_effort_steps,
                                           self.outside_steps, self.overlap_sum, self.feedforward_sum)]

    def reset(self, env_ids) -> None:
        env_ids = row_index(env_ids)
        for buffer, value in self.reset_rows():
            fill_rows(buffer, env_ids, value)


def hand_feedforward_fight_metrics(meter: HandFeedforwardFightMeter, ids,
                                   num_joints: int) -> dict[str, torch.Tensor | EpisodePair]:
    """Episode metrics of the finishing episodes ``ids``, per phase: the means of the cost integral J (unweighted,
    x seconds), of its unprojected version and of the sampled seconds; and, pooled over these episodes (exposure
    weighted), the cost rate J per second and per joint-step the shares with w > 1, |tau_ff| > E and q outside the
    command range and the mean unprojected overlap and |tau_ff| in cost units - as EpisodePairs with count 0 when the
    phase was never sampled in these episodes, so they add no false zero (the logged mean is over the batches that
    sampled it; until 12-18 the keys were left out after a host read of the sampled time)."""
    metrics = {}
    for index, phase in enumerate(FIGHT_PHASES):
        tag = f"Metrics/feedforward_fight/{phase}"
        seconds = meter.time_s[ids, index]
        metrics[f"{tag}/J"] = meter.cost_s[ids, index].mean()
        metrics[f"{tag}/J_raw"] = meter.raw_cost_s[ids, index].mean()
        if meter.outside:
            metrics[f"{tag}/J_outside"] = meter.outside_cost_s[ids, index].mean()
        metrics[f"{tag}/seconds"] = seconds.mean()
        total = seconds.sum()
        sampled = total > 0.0
        count = sampled.to(total.dtype)
        joint_steps = total / meter.control_dt * num_joints

        def pooled(value, sampled=sampled, count=count):
            return EpisodePair(torch.where(sampled, value, 0.0), count)

        metrics[f"{tag}/rate"] = pooled(meter.cost_s[ids, index].sum() / total)
        metrics[f"{tag}/rate_raw"] = pooled(meter.raw_cost_s[ids, index].sum() / total)
        if meter.outside:
            metrics[f"{tag}/rate_outside"] = pooled(meter.outside_cost_s[ids, index].sum() / total)
        metrics[f"{tag}/fight_share"] = pooled(meter.fight_steps[ids, index].sum() / joint_steps)
        metrics[f"{tag}/beyond_effort_share"] = pooled(meter.beyond_effort_steps[ids, index].sum() / joint_steps)
        metrics[f"{tag}/outside_share"] = pooled(meter.outside_steps[ids, index].sum() / joint_steps)
        metrics[f"{tag}/overlap_mean"] = pooled(meter.overlap_sum[ids, index].sum() / joint_steps)
        metrics[f"{tag}/feedforward_mean"] = pooled(meter.feedforward_sum[ids, index].sum() / joint_steps)
    return metrics


__all__ = ['FIGHT_PHASES', 'OUTSIDE_FIGHT_DEAD_ZONE_RAD', 'HandFeedforwardFightMeter', 'fight_overlap', 'hand_feedforward_fight_metrics']

