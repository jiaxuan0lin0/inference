"""The band math of the ladder's limits (ladder.ladder_layout builds its rows once from band_size).

No Isaac Lab manager dependencies; deterministic float32 math. The constant reference errors (COURSE_REFERENCE_*: 0.20 m,
pi) set the band of band s geometrically between the reference and the final band,

    band(s) = final * (max(ref, final) / final) ** (1 - s / 10)

so every band tightens by the same ratio, band 10 is the final band and fractional s are bands in between (arm A's
8.2 .. 9.8 palm rows). Three finals: the palm's (position and rotation; the task state's finals PALM_FINAL_*, 2 cm /
10 deg since 11-25), the five distal pads' way (PAD_FINAL_POSITION_M, 2 cm) and the pads' link angle
(PAD_FINAL_ROTATION_RAD, 25 deg; plan C, user 11-25: the geometric pad angle band 25 x (180 / 25) ** (1 - s / 10), 147.75
/ 121.3 / 99.6 / 81.7 / 67.1 / 55.1 / 45.2 / 37.1 / 30.5 / 25.0 deg at s = 1 .. 10, replacing the 40 / 32 / 25 table of
bands 8 / 9 / 10). Which rows judge which band is the ladder's (ladder.LadderRow flags).
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from ..ladder import FINAL_STAGE_TICK, TICKS_PER_LEVEL
# The scale of the actor's remaining-height input (observations.LiftCommand) and of the critic's lift command and
# remaining-height columns (lift.CRITIC_COLUMNS): 30 cm (the top of the 10-30 cm rise of 11-28 .. 11-30; 15 cm until
# then).
LIFT_FULL_RISE_M = 0.30
# The course's reference errors (11-24, the user: one constant pair for every target and episode): the palm position
# 0.20 m and rotation pi, the actor's goal-progress references too (observations.ReferenceProgressObservation), and the
# pads' way / angle reference.
COURSE_REFERENCE_POSITION_M = 0.2
COURSE_REFERENCE_ROTATION_RAD = math.pi
# The palm's final band (the task state's finals, AdjustOnTableTaskStateCfg; the final-hold, lift and strict rows' palm
# limits, the hold rows geometric from them; until 12-02 also C0 / P): 2 cm / 10 deg since 11-25 (the user, after arm R2
# of the lift-fix line: the object-pose sensing - a per-episode bias up to 5 mm / 2-3 deg and about 1 cm / 5 deg of
# jitter - takes 50-60 % of the 1 cm / 5 deg band the gates judge on the simulated truth; "手掌位置和旋转没问题", the pads
# stay). Until 11-25 1 cm / 5 deg. The pose potential's own scales stay (potential.POSTLIFT_POTENTIAL_SCALES: 1 cm / 5 deg).
PALM_FINAL_POSITION_M = 0.02
PALM_FINAL_ROTATION_RAD = math.radians(10.0)
# The five distal pads' own way band (11-24, the user: separate from the palm's band): final 2 cm on the course
# reference above - band 1 0.02 x 10 ** 0.9 = 15.89 cm, band 10 this final.
PAD_FINAL_POSITION_M = 0.02
# The pads' final angle band [rad] (the pad link rotation in the object frame): 25 deg, the geometric band's final and THE
# one place of it (CourseToleranceBounds.final_node_rotation_rad, the final-band gates (until 12-02 also C0's),
# FinalBandNodeProgress, the recorded strings). Until 11-25 (plan B) the per-band table 40 / 32 / 25 deg at bands 8 / 9 /
# 10 and pi below; until 11-24 geometric 10 deg x 18 ** (1 - s / 10).
PAD_FINAL_ROTATION_RAD = math.radians(25.0)
# The recorded rule of the pad angle band (the contract, the node term's gate rule): a checkpoint of other bands is
# refused.
PAD_ANGLE_BAND_RULE = "geometric_25deg_x_(180_over_25)_pow_(1_minus_s_over_10)_ref_pi"


@dataclass(frozen=True)
class CourseToleranceBounds:
    """Loose and final-positive endpoints. The ladder reads the final palm bands, the pads' final way band
    (final_node_position_m) and the pads' final angle band (final_node_rotation_rad, PAD_FINAL_ROTATION_RAD, refused
    otherwise: the geometric angle band's final). The hand joint endpoints only bound the joint-angle diagnostics and the
    Contact-style final-band reference (core/task_state/final_band.py)."""
    loose_position_m: float = 0.08
    final_position_m: float = 0.01
    loose_rotation_rad: float = math.radians(70.0)
    final_rotation_rad: float = math.radians(10.0)
    loose_hand_rms_rad: float = 0.25
    final_hand_rms_rad: float = 0.1
    loose_hand_joint_rad: tuple[float, ...] = (0.5,) * 22
    final_hand_joint_rad: tuple[float, ...] = (0.2,) * 22
    final_node_position_m: float = PAD_FINAL_POSITION_M
    final_node_rotation_rad: float = PAD_FINAL_ROTATION_RAD

    def __post_init__(self) -> None:
        scalar_endpoints = {'loose_position_m': self.loose_position_m, 'final_position_m': self.final_position_m, 'loose_rotation_rad': self.loose_rotation_rad, 'final_rotation_rad': self.final_rotation_rad, 'loose_hand_rms_rad': self.loose_hand_rms_rad, 'final_hand_rms_rad': self.final_hand_rms_rad, 'final_node_position_m': self.final_node_position_m, 'final_node_rotation_rad': self.final_node_rotation_rad}
        for name, value in scalar_endpoints.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f'{name} must be a real scalar')
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f'{name} must be finite and positive, got {value}')
        if self.loose_position_m < self.final_position_m or self.loose_rotation_rad < self.final_rotation_rad or self.loose_hand_rms_rad < self.final_hand_rms_rad:
            raise ValueError('loose scalar tolerances must not be tighter than final tolerances')
        if self.final_node_rotation_rad != PAD_FINAL_ROTATION_RAD:
            raise ValueError("final_node_rotation_rad is the geometric pad angle band's final, "
                             f'{PAD_FINAL_ROTATION_RAD}, got {self.final_node_rotation_rad}')
        loose_joint = _validate_joint_endpoint(self.loose_hand_joint_rad, name='loose_hand_joint_rad')
        final_joint = _validate_joint_endpoint(self.final_hand_joint_rad, name='final_hand_joint_rad')
        if len(loose_joint) != len(final_joint):
            raise ValueError(f'loose_hand_joint_rad and final_hand_joint_rad must have the same length, got {len(loose_joint)} and {len(final_joint)}')
        if any((loose < final for loose, final in zip(loose_joint, final_joint, strict=True))):
            raise ValueError('loose_hand_joint_rad must not be tighter than final_hand_joint_rad')
        object.__setattr__(self, 'loose_hand_joint_rad', loose_joint)
        object.__setattr__(self, 'final_hand_joint_rad', final_joint)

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


def band_size(final: float, reference: float, exponent: torch.Tensor) -> torch.Tensor:
    """final * (max(reference, final) / final) ** exponent: the band ``exponent`` (= 1 - s / 10, in [0, 1]) of the way
    from the reference (exponent 1) to the final band (exponent 0: exactly ``final``)."""
    return final * torch.pow(max(reference, final) / final, exponent)


def final_stage_mask(curriculum_level: torch.Tensor) -> torch.Tensor:
    """The lift and strict rows (their regime level, ladder.LadderRow.level: FINAL_STAGE_TICK, FINAL_STRICT_TICK on the
    old level grid): the canonical-final-grasp hold windows from B10's confirmation (lift.py; the strict row's at the
    episode's height; until 12-02 C0 with the direction and same-side conditions, then C, first)."""
    return torch.isfinite(curriculum_level) & (curriculum_level * TICKS_PER_LEVEL >= FINAL_STAGE_TICK - 0.01)


__all__ = ['COURSE_REFERENCE_POSITION_M', 'COURSE_REFERENCE_ROTATION_RAD', 'LIFT_FULL_RISE_M', 'PAD_ANGLE_BAND_RULE',
           'PAD_FINAL_POSITION_M', 'PAD_FINAL_ROTATION_RAD', 'PALM_FINAL_POSITION_M', 'PALM_FINAL_ROTATION_RAD',
           'CourseToleranceBounds', 'DEFAULT_COURSE_TOLERANCE_BOUNDS', 'band_size', 'final_stage_mask']
