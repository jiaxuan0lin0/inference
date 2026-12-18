"""The executable command chain of one control step as pure tensor functions (12-11): what the action terms execute for
a step's requests and how much of them the chain cuts, shared by the environment (core/control/actions.py,
arm_actions.py) and the PPO bounds loss's state term (core/rl/ppo.py).

The hand (per joint, in full increments - 1 = the angle s, the torque Kp s - of the D2 split state
``(p, f, p_lo, p_hi, f_max, ...)``, core/control/actions.SharpaMITAction.split_state): each channel's bounded request passes
the command filter (``torch.lerp(previous executed, request, w)``, core/control/command_filter.py); the held feed-forward
``f + e_f`` is clipped to ``+-f_max`` (clamp_effort; the discard ``d``); the PD offset ``p`` projected into ``[p_lo,
p_hi]`` moves by ``e_q`` and is clamped there (clamp_request; the discard ``c``). The environment runs the same
functions in radians and N m and records ``c`` and ``d`` in increments (the over-limit meter's range parts).

The FR3 arm (per joint, in full steps v_max dt): manipulation/controllers/fr3_joint_delta.reference_joint_command, the
torch reference of the environment's Warp kernel (both return the windup / joint-limit discard). The acceleration limiter
is not a discard: the discard is measured from the target the limiter requested.

The bounds loss evaluates the chain at the rollout's stored state (the ``command_chain`` observation group:
core/mdp/command_chain_observations.py; the split state ``hand_split`` and the stored load estimates) for the policy's
clipped mean. Every function is elementwise or row-wise over a flat (rows, joints) layout and differentiable in the
requests inside their clips (piecewise linear).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

from manipulation.controllers.fr3_joint_delta import reference_joint_command
from manipulation.controllers.sharpa_mit import clamp_effort, clamp_request

from ..rl.split_head import split_commands, split_features

HAND_JOINTS = 22
ARM_JOINTS = 7
COMMAND_CHAIN_KEY = "command_chain"
# The command_chain group's columns (name, width), in order: the hand's command-filter states, the arm's reading (the
# actor's delayed proprioception the kernel reads), held target, executed velocity and command-filter state, and the
# simulated arm joints (the pressing-at-bound diagnostic only).
COMMAND_CHAIN_COLUMNS = (("hand_filter_position", HAND_JOINTS), ("hand_filter_feedforward", HAND_JOINTS),
                         ("arm_reading", ARM_JOINTS), ("arm_held", ARM_JOINTS), ("arm_velocity", ARM_JOINTS),
                         ("arm_filter", ARM_JOINTS), ("arm_joint", ARM_JOINTS))
COMMAND_CHAIN_DIM = sum(width for _, width in COMMAND_CHAIN_COLUMNS)


def unpack_command_chain(state: torch.Tensor) -> dict[str, torch.Tensor]:
    """The command_chain group's (..., COMMAND_CHAIN_DIM) rows as named (..., width) views."""
    if state.shape[-1] != COMMAND_CHAIN_DIM:
        raise ValueError(f"The command chain state has {COMMAND_CHAIN_DIM} columns; got {state.shape[-1]}.")
    parts = state.split([width for _, width in COMMAND_CHAIN_COLUMNS], dim=-1)
    return {name: part for (name, _), part in zip(COMMAND_CHAIN_COLUMNS, parts)}


def hand_chain_step(u_q: torch.Tensor, u_f: torch.Tensor, filter_q: torch.Tensor, filter_f: torch.Tensor,
                    weight: float, p: torch.Tensor, f: torch.Tensor, p_lo: torch.Tensor, p_hi: torch.Tensor,
                    f_max: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One control step of the hand's accumulators in full increments on (M, 22) rows: the bounded requests (u_q, u_f)
    through the command filter (states filter_q / filter_f, weight w), the held feed-forward clipped to +-f_max, then the
    PD offset. Returns (p', f', c, d)."""
    executed_q = torch.lerp(filter_q, u_q, weight)
    executed_f = torch.lerp(filter_f, u_f, weight)
    held, discard = clamp_effort(f + executed_f, f_max)
    target, cut = clamp_request(p, executed_q, p_lo, p_hi)
    return target, held, cut, discard


@dataclass(frozen=True)
class ArmChainConstants:
    """The FR3 arm term's per-joint constants (core/control/arm_actions.FR3JointDeltaAction): the held target's bounds
    (joint limits minus the margin), the speed at a full request v_max, the windup bound w, all (7,); the limiter's
    acceleration step a_max dt, the control step dt and the command filter's weight."""

    lower: torch.Tensor
    upper: torch.Tensor
    max_speed: torch.Tensor
    windup: torch.Tensor
    acceleration_step: float
    dt: float
    filter_weight: float

    @classmethod
    def of(cls, arm) -> ArmChainConstants:
        lower, upper = arm.command_joint_limits
        return cls(lower.clone(), upper.clone(), arm.max_joint_speed.clone(), arm.windup_bound.clone(),
                   float(arm.acceleration_step), float(arm.control_dt), float(arm.command_filter.weight))

    def contract(self) -> dict:
        return {"lower_rad": self.lower.tolist(), "upper_rad": self.upper.tolist(),
                "max_speed_rad_s": self.max_speed.tolist(), "windup_rad": self.windup.tolist(),
                "acceleration_step_rad_s": self.acceleration_step, "dt_s": self.dt, "filter_weight": self.filter_weight}


def arm_chain_step(latent: torch.Tensor, reading: torch.Tensor, held: torch.Tensor, velocity: torch.Tensor,
                   executed: torch.Tensor, constants: ArmChainConstants) -> tuple[torch.Tensor, torch.Tensor]:
    """One control step of the arm's held target on (M, 7) rows: the new held target and the windup / joint-limit
    discard in full steps."""
    c = constants
    target, _, _, discard = reference_joint_command(latent, reading, held, velocity, executed, c.lower, c.upper,
                                                    c.max_speed, c.windup, c.acceleration_step, c.dt, c.filter_weight)
    return target, discard


class ChainDiscards(NamedTuple):
    """The chain's discards (full steps) and its post-step leads as a share of their bounds, (M, joints) each: the arm's
    discard and |q*' - q| / w (q the simulated joints), the hand's range discard c, feed-forward discard d and static
    drive |p' + f'| / f_max."""

    arm: torch.Tensor
    hand_position: torch.Tensor
    hand_feedforward: torch.Tensor
    arm_lead: torch.Tensor
    hand_drive: torch.Tensor


def chain_discards(latent: torch.Tensor, load: torch.Tensor, split_state: torch.Tensor, chain_state: torch.Tensor,
                   arm: ArmChainConstants, hand_weight: float) -> ChainDiscards:
    """The FR3 D2 chain at stored states, flat rows: ``latent`` (M, 29) the 7 arm and 22 net-drive latents (clipped
    here), ``load`` (M, 22) the stored load estimates, ``split_state`` (M, 176) the hand_split group, ``chain_state``
    (M, COMMAND_CHAIN_DIM) the command_chain group. The split (core/rl/split_head.py) issues the drive no channel can
    execute on the joint-target request: it is the range discard here."""
    state = unpack_command_chain(chain_state)
    arm_target, arm_discard = arm_chain_step(latent[:, :ARM_JOINTS], state["arm_reading"], state["arm_held"],
                                             state["arm_velocity"], state["arm_filter"], arm)
    u_q, u_f = split_commands(latent[:, ARM_JOINTS:], load, split_state, hand_weight)
    p, f, p_lo, p_hi, f_max = split_features(split_state)[:5]
    p_next, f_next, cut, discard = hand_chain_step(u_q, u_f, state["hand_filter_position"],
                                                   state["hand_filter_feedforward"], hand_weight, p, f, p_lo, p_hi,
                                                   f_max)
    return ChainDiscards(arm_discard, cut, discard, (arm_target - state["arm_joint"]).abs() / arm.windup,
                         (p_next + f_next).abs() / f_max)


__all__ = ["ARM_JOINTS", "COMMAND_CHAIN_COLUMNS", "COMMAND_CHAIN_DIM", "COMMAND_CHAIN_KEY", "HAND_JOINTS",
           "ArmChainConstants", "ChainDiscards", "arm_chain_step", "chain_discards", "hand_chain_step",
           "unpack_command_chain"]
