from __future__ import annotations

import math

import torch
from .hold_follower import advance_hold_follower

"""Four bounded Contact potential columns; pose and possession hold pay in the Contact recipe."""


POTENTIAL_COLUMNS = ('pose_potential', 'hand_potential_unpaid', 'possession_hold_potential', 'lift_potential_unpaid')


POTENTIAL_WEIGHTS = {'pose_potential': 4.0, 'possession_hold_potential': 2.0}


CONTACT_POTENTIAL_POSITION_SCALE_M = 0.04


CONTACT_POTENTIAL_ROTATION_SCALE_RAD = math.radians(20.0)


CONTACT_POTENTIAL_HAND_SCALE_RAD = 0.2


CONTACT_POTENTIAL_HAND_MAX_WEIGHT = 0.25


CONTACT_POTENTIAL_HAND_POSITION_RAMP_M = (0.05, 0.02)


CONTACT_POTENTIAL_HAND_ROTATION_RAMP_RAD = (math.radians(30.0), math.radians(20.0))


POSSESSION_FOLLOWER_TIME_S = 0.15


CONTACT_LIFT_FULL_CLEARANCE_M = 0.02


def pseudo_huber(x: torch.Tensor) -> torch.Tensor:
    """rho(x) = sqrt(1 + x^2) - 1: quadratic near zero, linear far away, never saturating."""
    return torch.sqrt(1.0 + x * x) - 1.0




def _ramp(value: torch.Tensor, start: float, full: float) -> torch.Tensor:
    return ((start - value) / (start - full)).clamp(0.0, 1.0)


def contact_potential_components(position_error_m: torch.Tensor, rotation_error_rad: torch.Tensor, hand_error_rad: torch.Tensor, follower: torch.Tensor, possession: torch.Tensor, clearance_m: torch.Tensor, gate_any: torch.Tensor, gate_lift: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the running and the terminal (success / time-out) components (N, 4) in [0, 1]: pose, hand, hold, lift.

    Errors (N,), (N,) and (N, J) are the live grasp's against the target; ``follower`` (N,) is z, ``possession`` (N,)
    S2, ``clearance_m`` (N,) the object's lowest-point clearance and the gates (N,) G_A and G_T. Invalid errors count as
    zero quality."""
    pose = 0.5 * (1.0 / (1.0 + pseudo_huber(position_error_m / CONTACT_POTENTIAL_POSITION_SCALE_M)) + 1.0 / (1.0 + pseudo_huber(rotation_error_rad / CONTACT_POTENTIAL_ROTATION_SCALE_RAD)))
    joint = pseudo_huber(hand_error_rad / CONTACT_POTENTIAL_HAND_SCALE_RAD)
    hand = 1.0 / (1.0 + joint.mean(dim=-1) + CONTACT_POTENTIAL_HAND_MAX_WEIGHT * joint.amax(dim=-1))
    activation = _ramp(position_error_m, *CONTACT_POTENTIAL_HAND_POSITION_RAMP_M) * _ramp(rotation_error_rad, *CONTACT_POTENTIAL_HAND_ROTATION_RAMP_RAD)
    hand = activation * hand
    lift = (clearance_m / CONTACT_LIFT_FULL_CLEARANCE_M).clamp(0.0, 1.0)
    any_gate, lift_gate = (gate_any.to(pose.dtype), gate_lift.to(pose.dtype))
    held = follower * possession.to(follower.dtype)
    shape = torch.stack((any_gate * pose, any_gate * hand), dim=-1)
    running = torch.cat((shape, torch.stack((any_gate * follower, lift_gate * follower * lift), dim=-1)), dim=-1)
    terminal = torch.cat((shape, torch.stack((any_gate * held, lift_gate * held * lift), dim=-1)), dim=-1)
    clean = lambda value: torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
    return (clean(running), clean(terminal))


__all__ = ['CONTACT_LIFT_FULL_CLEARANCE_M', 'CONTACT_POTENTIAL_HAND_MAX_WEIGHT', 'CONTACT_POTENTIAL_HAND_POSITION_RAMP_M', 'CONTACT_POTENTIAL_HAND_ROTATION_RAMP_RAD', 'CONTACT_POTENTIAL_HAND_SCALE_RAD', 'CONTACT_POTENTIAL_POSITION_SCALE_M', 'CONTACT_POTENTIAL_ROTATION_SCALE_RAD', 'POSSESSION_FOLLOWER_TIME_S', 'POTENTIAL_COLUMNS', 'POTENTIAL_WEIGHTS', 'advance_hold_follower', 'contact_potential_components', 'pseudo_huber']

