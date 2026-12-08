"""Continuous tolerance primitives.

This module deliberately has no Isaac Lab manager dependencies.  The task
state and reset event own the simulator-facing wiring; the functions below
only define deterministic curriculum math.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from .course import HAND_CALIBRATION_TICK, HAND_PROMOTION_TICKS, TICKS_PER_LEVEL
HAND_BAND_CURVES = ('linear', 'geometric')
HAND_FIRST_TICK_FRACTION = (HAND_PROMOTION_TICKS[0] - HAND_CALIBRATION_TICK) / (TICKS_PER_LEVEL - HAND_CALIBRATION_TICK)
COURSE_LEVEL_COUNT = 10

@dataclass(frozen=True)
class CourseToleranceBounds:
    """Loose and final-positive endpoints for log-space interpolation."""
    loose_position_m: float = 0.08
    final_position_m: float = 0.01
    loose_rotation_rad: float = math.radians(70.0)
    final_rotation_rad: float = math.radians(10.0)
    loose_hand_rms_rad: float = 0.25
    final_hand_rms_rad: float = 0.1
    loose_hand_joint_rad: tuple[float, ...] = (0.5,) * 22
    final_hand_joint_rad: tuple[float, ...] = (0.2,) * 22
    hand_curve: str = 'linear'

    def __post_init__(self) -> None:
        if self.hand_curve not in HAND_BAND_CURVES:
            raise ValueError(f'hand_curve must be one of {HAND_BAND_CURVES}, got {self.hand_curve!r}')
        scalar_endpoints = {'loose_position_m': self.loose_position_m, 'final_position_m': self.final_position_m, 'loose_rotation_rad': self.loose_rotation_rad, 'final_rotation_rad': self.final_rotation_rad, 'loose_hand_rms_rad': self.loose_hand_rms_rad, 'final_hand_rms_rad': self.final_hand_rms_rad}
        for name, value in scalar_endpoints.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f'{name} must be a real scalar')
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f'{name} must be finite and positive, got {value}')
        if self.loose_position_m < self.final_position_m or self.loose_rotation_rad < self.final_rotation_rad or self.loose_hand_rms_rad < self.final_hand_rms_rad:
            raise ValueError('loose scalar tolerances must not be tighter than final tolerances')
        loose_joint = _validate_joint_endpoint(self.loose_hand_joint_rad, name='loose_hand_joint_rad')
        final_joint = _validate_joint_endpoint(self.final_hand_joint_rad, name='final_hand_joint_rad')
        if len(loose_joint) != len(final_joint):
            raise ValueError(f'loose_hand_joint_rad and final_hand_joint_rad must have the same length, got {len(loose_joint)} and {len(final_joint)}')
        if any((loose < final for loose, final in zip(loose_joint, final_joint, strict=True))):
            raise ValueError('loose_hand_joint_rad must not be tighter than final_hand_joint_rad')
        object.__setattr__(self, 'loose_hand_joint_rad', loose_joint)
        object.__setattr__(self, 'final_hand_joint_rad', final_joint)

@dataclass(frozen=True)
class CourseTolerances:
    """Per-environment success tolerances produced for one curriculum level."""
    position_m: torch.Tensor
    rotation_rad: torch.Tensor
    hand_rms_rad: torch.Tensor
    hand_joint_rad: torch.Tensor

def curriculum_stage_from_level(curriculum_level: torch.Tensor) -> torch.Tensor:
    """Map a normalized level to the nearest stage for display/legacy tags.

    This rounded label must not determine continuous tolerances or activate
    the final hand gate: levels below one can already display stage ten.
    """
    level = _clamp_float_tensor01(curriculum_level)
    if not torch.isfinite(curriculum_level).all():
        raise ValueError('curriculum_level must be finite')
    return torch.floor(level * (COURSE_LEVEL_COUNT - 1) + 0.5).long() + 1

def curriculum_improvement_fraction(curriculum_level: torch.Tensor) -> torch.Tensor:
    """Continuously map normalized difficulty to required error reduction.

    Legacy stage ``k`` has level ``(k - 1) / 9`` and still requires ``k / 10``
    improvement. Intermediate levels retain their own acceptance bands.
    """
    level = _clamp_float_tensor01(curriculum_level)
    if not torch.isfinite(curriculum_level).all():
        raise ValueError('curriculum_level must be finite')
    return 0.1 + 0.9 * level

def _validate_joint_endpoint(values: tuple[float, ...], *, name: str) -> tuple[float, ...]:
    if not isinstance(values, tuple):
        raise TypeError(f'{name} must be a tuple')
    if not values:
        raise ValueError(f'{name} must not be empty')
    normalized: list[float] = []
    for index, value in enumerate(values):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f'{name}[{index}] must be a real scalar')
        normalized_value = float(value)
        if not math.isfinite(normalized_value) or normalized_value <= 0.0:
            raise ValueError(f'{name}[{index}] must be finite and positive, got {value}')
        normalized.append(normalized_value)
    return tuple(normalized)
DEFAULT_COURSE_TOLERANCE_BOUNDS = CourseToleranceBounds()

def hand_course_band(final, reference: torch.Tensor, hand_fraction: torch.Tensor, curve: str='linear') -> torch.Tensor:
    """One hand band (the RMS, or every joint's) at the hand-course fraction ``hand_fraction`` in [0, 1] (stage 8 ->
    10) between the fitted baseline ``reference`` and the final band ``final`` (a float or a broadcastable tensor), on
    ``curve`` (HAND_BAND_CURVES): linear in the excess, or - after the first hand tick, whose linear band it keeps - the
    band times one ratio per equal fraction step, ``final (first / final)^((1 - f) / (1 - f_1))``."""
    excess = (reference - final).clamp_min(0.0)
    linear = final + (1.0 - hand_fraction) * excess
    if curve == 'linear':
        return linear
    if curve != 'geometric':
        raise ValueError(f'curve must be one of {HAND_BAND_CURVES}, got {curve!r}')
    first = final + (1.0 - HAND_FIRST_TICK_FRACTION) * excess
    geometric = final * (first / final) ** ((1.0 - hand_fraction) / (1.0 - HAND_FIRST_TICK_FRACTION))
    return torch.where(hand_fraction <= HAND_FIRST_TICK_FRACTION, linear, geometric)

def hand_course_band_width(final, reference: torch.Tensor, start_fraction: torch.Tensor, end_fraction: torch.Tensor, curve: str='linear') -> torch.Tensor:
    """How much a hand band shrinks over the hand-course interval [``start_fraction``, ``end_fraction``] on ``curve``
    (the critic's local progress width): the fraction width times the excess on the linear curve, the difference of
    the two bands on the geometric one."""
    if curve == 'linear':
        return (end_fraction - start_fraction).clamp_min(0.0) * (reference - final).clamp_min(0.0)
    return (hand_course_band(final, reference, start_fraction, curve) - hand_course_band(final, reference, end_fraction, curve)).clamp_min(0.0)

def interpolate_course_tolerances(curriculum_level: torch.Tensor, *, bounds: CourseToleranceBounds=DEFAULT_COURSE_TOLERANCE_BOUNDS, reference_position_error_m: torch.Tensor | None=None, reference_rotation_error_rad: torch.Tensor | None=None, reference_hand_rms_rad: torch.Tensor | None=None, reference_hand_joint_rad: torch.Tensor | None=None, hand_start_stage: int=8) -> CourseTolerances:
    """Build continuous reference-relative SE(3) and independent hand bands.

    Supply both frozen reference errors to use the current level's required
    reduction of error beyond the final accepted band. Without references,
    preserve the legacy fixed-endpoint interpolation for compatibility. Hand
    references use a separate reduction from ``hand_start_stage`` to stage 10
    on ``bounds.hand_curve`` (``hand_course_band``), independently floored by
    the final RMS and per-joint bands; the geometric curve needs the stage-8
    course. New training starts at stage 8; historical playback selects stage 9.
    Without hand references,
    preserve legacy hand interpolation for older callers/playback. Scalar
    outputs match ``curriculum_level``; joints add one trailing dimension.
    """
    if not isinstance(bounds, CourseToleranceBounds):
        raise TypeError('bounds must be a StrictSuccessToleranceBounds instance')
    if isinstance(hand_start_stage, bool) or not isinstance(hand_start_stage, int):
        raise TypeError('hand_start_stage must be an integer, 8 or 9')
    if hand_start_stage not in (8, 9):
        raise ValueError('hand_start_stage must be 8 or 9')
    if bounds.hand_curve != 'linear' and hand_start_stage != 8:
        raise ValueError('The geometric hand curve needs the stage-8 hand course')
    interpolation = _clamp_float_tensor01(curriculum_level)
    if (reference_position_error_m is None) != (reference_rotation_error_rad is None):
        raise ValueError('Both reference position and rotation errors must be supplied together')
    if reference_position_error_m is None:
        position_m = _log_interpolate_scalar(interpolation, bounds.loose_position_m, bounds.final_position_m)
        rotation_rad = _log_interpolate_scalar(interpolation, bounds.loose_rotation_rad, bounds.final_rotation_rad)
    else:
        fraction = curriculum_improvement_fraction(interpolation)
        position_reference = _reference_error(reference_position_error_m, interpolation, 'reference_position_error_m')
        rotation_reference = _reference_error(reference_rotation_error_rad, interpolation, 'reference_rotation_error_rad')
        position_m = bounds.final_position_m + (1.0 - fraction) * (position_reference - bounds.final_position_m).clamp_min(0.0)
        rotation_rad = bounds.final_rotation_rad + (1.0 - fraction) * (rotation_reference - bounds.final_rotation_rad).clamp_min(0.0)
    final_joint = curriculum_level.new_tensor(bounds.final_hand_joint_rad)
    if (reference_hand_rms_rad is None) != (reference_hand_joint_rad is None):
        raise ValueError('Both reference hand RMS and joint errors must be supplied together')
    if reference_hand_rms_rad is None:
        hand_rms_rad = _log_interpolate_scalar(interpolation, bounds.loose_hand_rms_rad, bounds.final_hand_rms_rad)
        loose_joint = curriculum_level.new_tensor(bounds.loose_hand_joint_rad)
        hand_joint_rad = torch.exp(torch.log(loose_joint) + interpolation.unsqueeze(-1) * (torch.log(final_joint) - torch.log(loose_joint)))
    else:
        rms_reference = _reference_error(reference_hand_rms_rad, interpolation, 'reference_hand_rms_rad')
        joint_shape = interpolation.unsqueeze(-1).expand(*interpolation.shape, final_joint.numel())
        joint_reference = _reference_error(reference_hand_joint_rad, joint_shape, 'reference_hand_joint_rad')
        hand_fraction = ((9.0 * interpolation - (hand_start_stage - 1)) / (10 - hand_start_stage)).clamp(0.0, 1.0)
        hand_rms_rad = hand_course_band(bounds.final_hand_rms_rad, rms_reference, hand_fraction, bounds.hand_curve)
        hand_joint_rad = hand_course_band(final_joint, joint_reference, hand_fraction.unsqueeze(-1), bounds.hand_curve)
    return CourseTolerances(position_m=position_m, rotation_rad=rotation_rad, hand_rms_rad=hand_rms_rad, hand_joint_rad=hand_joint_rad)

def _reference_error(value: torch.Tensor, level: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or not value.dtype.is_floating_point:
        raise TypeError(f'{name} must be a floating tensor')
    try:
        error = torch.broadcast_to(value.to(device=level.device, dtype=level.dtype), level.shape)
    except RuntimeError as exc:
        raise ValueError(f'{name} must broadcast to curriculum_level shape {tuple(level.shape)}') from exc
    if not torch.isfinite(error).all() or torch.any(error < 0.0):
        raise ValueError(f'{name} must contain finite non-negative errors')
    return error

def _clamp_float_tensor01(value: torch.Tensor) -> torch.Tensor:
    """Validate and clamp one real floating tensor to ``[0, 1]``."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f'value must be a torch.Tensor, got {type(value).__name__}')
    if not (value.is_floating_point() or value.is_complex()):
        raise TypeError(f'value must have a floating dtype, got {value.dtype}')
    if value.is_complex():
        raise TypeError(f'value must have a real floating dtype, got {value.dtype}')
    return value.clamp(0.0, 1.0)

def _log_interpolate_scalar(interpolation: torch.Tensor, loose: float, final: float) -> torch.Tensor:
    loose_tensor = interpolation.new_tensor(loose)
    final_tensor = interpolation.new_tensor(final)
    return torch.exp(torch.log(loose_tensor) + interpolation * (torch.log(final_tensor) - torch.log(loose_tensor)))
__all__ = ['DEFAULT_COURSE_TOLERANCE_BOUNDS', 'HAND_BAND_CURVES', 'HAND_FIRST_TICK_FRACTION', 'COURSE_LEVEL_COUNT', 'CourseToleranceBounds', 'CourseTolerances', 'curriculum_stage_from_level', 'curriculum_improvement_fraction', 'hand_course_band', 'hand_course_band_width', 'interpolate_course_tolerances']
