from __future__ import annotations
import math
import torch
from manipulation.tasks.functional_grasping.core.mdp.potential import log_potential


def validated_endpoint_margin_rate(value) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (not math.isfinite(value))
        or (not 0.0 < value <= 1.0)
    ):
        raise ValueError(
            "The endpoint-margin promotion rate must be a number in (0, 1]."
        )
    return float(value)


POSTLIFT_POTENTIAL_SCALES = {
    "position_m": (0.2, 0.01),
    "rotation_rad": (math.pi, math.radians(10.0)),
    "hand_rms_rad": (1.0, 0.1),
    "hand_max_rad": (2.0, 0.2),
}


def postlift_potential_components(
    position_error_m: torch.Tensor,
    rotation_error_rad: torch.Tensor,
    hand_rms_error_rad: torch.Tensor,
    hand_max_error_rad: torch.Tensor,
) -> torch.Tensor:
    scales = dict(POSTLIFT_POTENTIAL_SCALES)
    phi = [
        log_potential(error, scale=scale, epsilon=epsilon)
        for error, (scale, epsilon) in zip(
            (
                position_error_m,
                rotation_error_rad,
                hand_rms_error_rad,
                hand_max_error_rad,
            ),
            scales.values(),
        )
    ]
    return torch.stack((0.5 * (phi[0] + phi[1]), 0.5 * (phi[2] + phi[3])), dim=-1)


def endpoint_margin(
    errors: torch.Tensor,
    current_limits: torch.Tensor,
    next_limits: torch.Tensor,
    enabled: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not errors.shape == current_limits.shape == next_limits.shape == enabled.shape:
        raise ValueError(
            "Margin errors, limits and enabled flags must share one shape."
        )
    if enabled.dtype != torch.bool:
        raise ValueError("enabled must be boolean.")
    within = errors <= next_limits
    width = current_limits - next_limits
    graded = (
        (current_limits - errors)
        / torch.where(width > 0.0, width, torch.ones_like(width))
    ).clamp(0.0, 1.0)
    score = torch.where(width > 0.0, graded, within.to(errors.dtype))
    score = torch.where(
        torch.isfinite(score) & torch.isfinite(errors), score, torch.zeros_like(score)
    )
    score = torch.where(enabled, score, torch.ones_like(score))
    passed = torch.where(
        enabled, within & torch.isfinite(errors), torch.ones_like(within)
    )
    return (score.amin(dim=-1), passed.all(dim=-1))


__all__ = [
    "validated_endpoint_margin_rate",
    "POSTLIFT_POTENTIAL_SCALES",
    "postlift_potential_components",
    "endpoint_margin",
]
