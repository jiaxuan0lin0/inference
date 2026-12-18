"""Shared Sharpa Wave joint and body semantics.

The constants in this module describe the hand itself and intentionally do not
depend on how the hand is mounted.  The official six-axis floating-base model
imports this contract.
"""

from __future__ import annotations

from pathlib import Path

from manipulation.sharpa_hand import SHARPA_HOME_JOINT_POS, SHARPA_JOINT_NAMES


# Keep asset lookup independent of the process working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The official URDF keeps the mechanical joint ranges. The MIT-mode USD authors the
# narrower hardware working range as its joint limits; sharpa-rl-lab commands
# 0.9 x the URDF limits, which the hand intersects with its firmware limits.
SHARPA_URDF_PATH = PROJECT_ROOT / "assets" / "sharpa_wave" / "wave_01" / "right_sharpa_wave" / "right_sharpa_wave.urdf"


def sharpa_urdf_joint_limits_rad(
    names: tuple[str, ...] = SHARPA_JOINT_NAMES, path: Path = SHARPA_URDF_PATH
) -> tuple[tuple[float, float], ...]:
    """Mechanical ``(lower, upper)`` joint ranges [rad] of the official URDF in ``names`` order."""
    import xml.etree.ElementTree as ElementTree

    limits = {
        joint.get("name"): joint.find("limit") for joint in ElementTree.parse(path).getroot().iter("joint")
    }
    ranges = []
    for name in names:
        limit = limits.get(name)
        if limit is None:
            raise ValueError(f"The Sharpa URDF {path} has no limits for joint {name!r}.")
        ranges.append((float(limit.get("lower")), float(limit.get("upper"))))
    return tuple(ranges)


# Semantic body names. These are USD body names, not absolute prim paths.
SHARPA_PALM_BODY_NAME = "right_hand_C_MC"

SHARPA_FINGERTIP_CONTACT_BODY_NAMES: tuple[str, ...] = (
    "right_thumb_elastomer",
    "right_index_elastomer",
    "right_middle_elastomer",
    "right_ring_elastomer",
    "right_pinky_elastomer",
)
"""Physical fingertip-pad bodies that own the collision shapes."""

SHARPA_DISTAL_PHALANX_BODY_NAMES: tuple[str, ...] = (
    "right_thumb_DP",
    "right_index_DP",
    "right_middle_DP",
    "right_ring_DP",
    "right_pinky_DP",
)
"""Hard distal-finger bodies surrounding the compliant fingertip pads."""

# Every collision-owning non-fingertip hand body. The historical name is
# retained for reward/sensor API compatibility; palm and ordinary finger shells
# use rigid high-friction grip contact while the five distal phalanges use the
# low-friction hard material.
SHARPA_HARD_HAND_BODY_NAMES: tuple[str, ...] = (
    SHARPA_PALM_BODY_NAME,
    "right_thumb_CMC_VL",
    "right_thumb_MC",
    "right_thumb_MCP_VL",
    "right_thumb_PP",
    "right_thumb_DP",
    "right_index_MCP_VL",
    "right_index_PP",
    "right_index_MP",
    "right_index_DP",
    "right_middle_MCP_VL",
    "right_middle_PP",
    "right_middle_MP",
    "right_middle_DP",
    "right_ring_MCP_VL",
    "right_ring_PP",
    "right_ring_MP",
    "right_ring_DP",
    "right_pinky_MC",
    "right_pinky_MCP_VL",
    "right_pinky_PP",
    "right_pinky_MP",
    "right_pinky_DP",
)
"""Palm/finger-shell bodies used for object, table, and outer-surface checks: every hand body with a collider but the
pads (with Sharpa's high-fidelity hulls the thumb's CMC_VL and MCP_VL too)."""


__all__ = [
    "PROJECT_ROOT",
    "SHARPA_DISTAL_PHALANX_BODY_NAMES",
    "SHARPA_FINGERTIP_CONTACT_BODY_NAMES",
    "SHARPA_HARD_HAND_BODY_NAMES",
    "SHARPA_HOME_JOINT_POS",
    "SHARPA_JOINT_NAMES",
    "SHARPA_PALM_BODY_NAME",
]
