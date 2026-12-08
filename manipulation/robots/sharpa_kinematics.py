"""Deployment URDF of the right Sharpa Wave hand and its kinematic root link, the palm frame ``right_hand_C_MC``."""

from __future__ import annotations

from .sharpa_common import PROJECT_ROOT


SHARPA_URDF_PATH = (
    PROJECT_ROOT
    / "assets"
    / "sharpa_wave"
    / "wave_01"
    / "right_sharpa_wave"
    / "right_sharpa_wave.urdf"
)
SHARPA_ROOT_LINK_NAME = "right_hand_C_MC"


__all__ = [
    "SHARPA_ROOT_LINK_NAME",
    "SHARPA_URDF_PATH",
]
