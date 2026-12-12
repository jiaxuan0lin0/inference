from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from manipulation.tensor_rows import fill_rows, row_index
from manipulation.tasks.functional_grasping.core.sensing.hand_feedforward_bias import (
    FeedforwardBiasPart,
)
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import (
    pseudo_huber_cost,
)

"""Hand command the actuator chain cannot execute ("over-limit" request) and its Contact and Grasp penalty.

A joint has reached a limit while the policy still asks for more in four places. The two parts a control step's new
request discards (c, d) are measured in full command increments of that step (the position step ``s`` = velocity
limit x control dt; the feed-forward step ``A = Kp s``): a discard per step over the increment per step is a speed
fraction, the same at any control rate. The two parts of the held state (u, b) are measured in the fixed cost unit
``s0`` = velocity limit x ``HAND_STATE_COST_UNIT_S`` (0.075 rad; ``Kp s0`` for a torque), the 20 Hz increment the
weights were set at (60 Hz line, 2026-11-15; the user's fixed physical cost units of 11-05):

* range: the executed action's position request ``r = q_ref + s a`` (``a`` the executed request, its latent clipped to
  [-1, 1] and filtered) beyond the joint's command range, ``c = ([r - hi]+ + [lo - r]+) / s`` per control step (recorded
  by SharpaMITController at its clamp);
* feed-forward range (user 11-05, anti-windup): the held feed-forward plus this step's increment beyond the effort bound
  ``+-E``, ``d = |f_req - clip(f_req, -E, E)| / A`` per control step (recorded by SharpaMITAction at its clamp; < 1);
* torque: the explicit actuator's unclipped PD + feed-forward effort beyond its effort limit ``E``,
  ``u = [|tau_computed| - E]+ / (Kp s0)`` per physics tick, also when the object pushed the joint back;
* feed-forward bias (user 11-05, :mod:`hand_feedforward_bias`): per physics tick, the excursion beyond the soft range
  that a joint's own held feed-forward drives (FF cancelling the boundary pull-back; always charged) plus the drive a hard
  stop blocks (exempt for a finger with an Object/Table load: the object and the stop cannot be told apart), ``b = a / s0``.

Cost of a control step (12-11): ``sum_j mean_ticks H(u_j) + rho sum_fingers mean_ticks sum_j H(b_j)`` with the unit
pseudo-Huber ``H(x) = sqrt(1 + x^2) - 1`` (about x^2 / 2 near the limit, about |x| - 1 for a deep excess, no bound) and
the scale ``rho = 1 + sqrt 2`` (``RANGE_SCALE``). The two discard parts c and d are metered and logged but not charged:
the PPO bounds loss's state term prices the discard of the policy mean instead (core/rl/ppo.py, core/control/
command_chain.py); until 12-11 the cost added ``rho sum_j (H(c_j) + H(d_j))``. The reward term ``hand_over_limit_cost``
returns it as a positive cost rate; the stages charge it with weight -0.15 (the RewardManager multiplies the control dt
once).
Not charged: a PD offset inside the effort limit (force, statically the same as tau_ff: equilibrium q* + tau_ff / Kp),
a command exactly at the limit, a held feed-forward at +-E without a further push, a joint resting on its range bound
without a further push, a joint pushed out by a contact or a neighbour, and feed-forward pressing a supported finger's
joint into a hard stop.
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


RANGE_SCALE = 1.0 + math.sqrt(2.0)


# The time at the velocity limit that defines the cost unit s0 of the hand's held-state excesses (the over-limit torque
# and bias parts here, the feed-forward fight w, sensing/feedforward_fight.py): the full position increment of the 20 Hz
# rate the weights were set at, 0.075 rad at 1.5 rad/s.
HAND_STATE_COST_UNIT_S = 0.05


def hand_state_cost_unit_rad(velocity_limits_rad_s) -> torch.Tensor:
    """The cost unit s0 [rad] of every hand joint, (J,) float32: its velocity limit times HAND_STATE_COST_UNIT_S."""
    unit = torch.tensor([float(velocity) * HAND_STATE_COST_UNIT_S for velocity in velocity_limits_rad_s],
                        dtype=torch.float32)
    if unit.ndim != 1 or not bool(torch.isfinite(unit).all()) or bool((unit <= 0.0).any()):
        raise ValueError("The hand cost unit needs one positive finite velocity limit per joint.")
    return unit


HAND_OVER_LIMIT_METRIC_JOINTS = ("right_index_PIP", "right_index_DIP", "right_middle_DIP", "right_pinky_CMC",
                                 "right_thumb_CMC_AA")


def hand_actuator_columns(actuators: dict, joint_names: Sequence[str], device) -> tuple[object, torch.Tensor]:
    """Return the one explicit IdealPD actuator group driving every hand joint and its columns in ``joint_names`` order."""
    names = list(joint_names)
    groups = [group for group in actuators.values() if set(names) <= set(group.joint_names)]
    if len(groups) != 1 or groups[0].is_implicit_model or type(groups[0]).__name__ != "IdealPDActuator":
        raise ValueError("The hand over-limit cost needs one explicit IdealPDActuator group driving every Sharpa "
                         "joint: its unclipped PD + feed-forward output and effort clip define the torque excess.")
    actuator = groups[0]
    columns = torch.tensor([list(actuator.joint_names).index(name) for name in names], device=device)
    return actuator, columns


def torque_over_limit(computed_effort: torch.Tensor, effort_limit: torch.Tensor, stiffness: torch.Tensor,
                      unit_rad: torch.Tensor) -> torch.Tensor:
    """Unclipped effort beyond the limit in cost units, ``[|tau| - E]+ / (Kp s0)``, of (N, J) tensors."""
    return (computed_effort.abs() - effort_limit).clamp_min(0.0) / (stiffness * unit_rad)


def over_limit_cost(increments: torch.Tensor) -> torch.Tensor:
    """Unit pseudo-Huber of over-limit amounts in increments, elementwise (zero at and inside the limit)."""
    return pseudo_huber_cost(increments, validate_error_values=False)


class HandOverLimitMeter:
    """Per-step over-limit cost of the hand and per-episode integrals for logging.

    The state lives in this plain object rather than in tracker tensor attributes, so replay snapshots never bind
    it; the tracker reset clears the episode integrals, and an episode restored from the continuation pool integrates
    from its restore point. Episode tensors: ``torque_cost_s`` / ``range_cost_s`` (N,) cost x seconds of the torque part
    and of the (uncharged) range part and the torque part after the prelift latch;
    ``torque_ticks`` (N, J) ticks with u > 0, ``u_max`` (N, J), ``range_steps`` (N, J) control steps with c > 0,
    ``range_sum`` (N, J) the summed c; ``ff_range_cost_s`` (N,), ``ff_range_steps`` / ``ff_range_sum`` (N, J) the same for
    the feed-forward range part d; ``ticks`` / ``steps`` (N,) the sampled ticks and control steps.
    ``bias`` holds the feed-forward bias part (:class:`FeedforwardBiasPart`).
    """

    def __init__(self, num_envs: int, num_joints: int, physics_dt: float, control_dt: float, device, *,
                 joint_finger: torch.Tensor) -> None:
        if physics_dt <= 0.0 or control_dt <= 0.0:
            raise ValueError("physics_dt and control_dt must be positive.")
        if tuple(joint_finger.shape) != (num_joints,):
            raise ValueError("The hand over-limit meter needs the finger of every joint.")
        self.physics_dt = float(physics_dt)
        self.control_dt = float(control_dt)
        self.torque_step_sum = torch.zeros(num_envs, device=device)
        self.torque_step_ticks = 0
        self.range_step_cost = torch.zeros(num_envs, device=device)
        self.last_tick: int | None = None
        self.ticks = torch.zeros(num_envs, device=device)
        self.steps = torch.zeros(num_envs, device=device)
        self.torque_cost_s = torch.zeros(num_envs, device=device)
        self.torque_cost_postlift_s = torch.zeros(num_envs, device=device)
        self.range_cost_s = torch.zeros(num_envs, device=device)
        self.torque_ticks = torch.zeros(num_envs, num_joints, device=device)
        self.u_max = torch.zeros(num_envs, num_joints, device=device)
        self.range_steps = torch.zeros(num_envs, num_joints, device=device)
        self.range_sum = torch.zeros(num_envs, num_joints, device=device)
        self.ff_range_step_cost = torch.zeros(num_envs, device=device)
        self.ff_range_cost_s = torch.zeros(num_envs, device=device)
        self.ff_range_steps = torch.zeros(num_envs, num_joints, device=device)
        self.ff_range_sum = torch.zeros(num_envs, num_joints, device=device)
        # The feed-forward bias part (its own per-step accumulators and episode diagnostics).
        self.bias = FeedforwardBiasPart(num_envs, joint_finger, control_dt, device)

    def begin_control_step(self, range_increments: torch.Tensor, feedforward_increments: torch.Tensor) -> None:
        """Start a control step with the range parts of its new request: the position part ``c`` and the feed-forward
        part ``d``, (N, J) each, in their full increments."""
        self.torque_step_sum.zero_()
        self.torque_step_ticks = 0
        self.bias.begin_control_step()
        cost = over_limit_cost(range_increments).sum(dim=-1)
        self.range_step_cost.copy_(cost)
        self.steps += 1.0
        self.range_cost_s += self.control_dt * cost
        self.range_steps += (range_increments > 0.0).to(range_increments.dtype)
        self.range_sum += range_increments
        ff_cost = over_limit_cost(feedforward_increments).sum(dim=-1)
        self.ff_range_step_cost.copy_(ff_cost)
        self.ff_range_cost_s += self.control_dt * ff_cost
        self.ff_range_steps += (feedforward_increments > 0.0).to(feedforward_increments.dtype)
        self.ff_range_sum += feedforward_increments

    def is_new_tick(self, tick: int) -> bool:
        return self.last_tick is None or tick > self.last_tick

    def sample(self, tick: int, u: torch.Tensor, postlift: torch.Tensor) -> None:
        """Add physics tick ``tick`` with per-joint torque excess ``u`` (N, J); a tick already sampled is ignored."""
        if not self.is_new_tick(tick):
            return
        self.last_tick = tick
        cost = over_limit_cost(u).sum(dim=-1)
        self.torque_step_sum += cost
        self.torque_step_ticks += 1
        self.ticks += 1.0
        self.torque_cost_s += self.physics_dt * cost
        self.torque_cost_postlift_s += self.physics_dt * cost * postlift.to(cost.dtype)
        self.torque_ticks += (u > 0.0).to(u.dtype)
        torch.maximum(self.u_max, u, out=self.u_max)

    @property
    def torque_step_cost(self) -> torch.Tensor:
        """Tick-mean torque part of the current control step (zero before its first tick)."""
        return self.torque_step_sum / max(self.torque_step_ticks, 1)

    @property
    def step_cost(self) -> torch.Tensor:
        """Cost of the current control step: the torque part plus ``RANGE_SCALE`` times the bias part (the two range
        parts c and d are metered only: range_step_cost / ff_range_step_cost)."""
        return self.torque_step_cost + RANGE_SCALE * self.bias.step_cost

    def reset(self, env_ids) -> None:
        env_ids = row_index(env_ids)
        fill_rows(self.range_step_cost, env_ids, 0.0)
        fill_rows(self.ff_range_step_cost, env_ids, 0.0)
        self.bias.reset(env_ids)
        for value in (self.ticks, self.steps, self.torque_cost_s, self.torque_cost_postlift_s, self.range_cost_s,
                      self.torque_ticks, self.u_max, self.range_steps, self.range_sum, self.ff_range_cost_s,
                      self.ff_range_steps, self.ff_range_sum):
            fill_rows(value, env_ids, 0.0)


__all__ = ['HAND_OVER_LIMIT_METRIC_JOINTS', 'HAND_STATE_COST_UNIT_S', 'RANGE_SCALE', 'HandOverLimitMeter',
           'hand_actuator_columns', 'hand_state_cost_unit_rad', 'over_limit_cost', 'torque_over_limit']

