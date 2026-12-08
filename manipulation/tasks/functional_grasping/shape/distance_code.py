"""The bounded signed-distance code u of the tokens' eighth feature, the keypoint's signed distance to a token's
tangent plane (shape/point_tokens.py):

    u(d) = sign(d) * (1 + knee / cap) * min(|d|, cap) / (min(|d|, cap) + knee),   cap 0.25 m, knee 0.04 m,

so |u| <= 1, u = +-1 at and beyond the cap, d > 0 outside.
"""
from __future__ import annotations

import torch
import warp as wp

DISTANCE_CAP_M = 0.25
DISTANCE_KNEE_M = 0.04
DISTANCE_CAP = wp.constant(DISTANCE_CAP_M)
DISTANCE_KNEE = wp.constant(DISTANCE_KNEE_M)


def distance_code(distance: torch.Tensor) -> torch.Tensor:
    """u of signed distances (torch; the Warp function computes the same in float32)."""
    capped = distance.abs().clamp_max(DISTANCE_CAP_M)
    return torch.sign(distance) * (1.0 + DISTANCE_KNEE_M / DISTANCE_CAP_M) * capped / (capped + DISTANCE_KNEE_M)


@wp.func
def signed_distance_code(distance: float, negative: bool, cap: float, knee: float):
    """u of the distance ``distance`` >= 0, negated when ``negative`` (inside)."""
    capped = wp.min(distance, cap)
    code = (1.0 + knee / cap) * capped / (capped + knee)
    if negative:
        code = -code
    return code


__all__ = ["DISTANCE_CAP", "DISTANCE_CAP_M", "DISTANCE_KNEE", "DISTANCE_KNEE_M", "distance_code",
           "signed_distance_code"]
