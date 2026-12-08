"""Lightweight canonical joint contract for the 22-DoF Sharpa hand.

This module deliberately has no Isaac Lab dependency so offline tools can use
the same joint order as the simulator without importing robot asset configs.
"""

from __future__ import annotations


SHARPA_JOINT_NAMES: tuple[str, ...] = (
    # Thumb
    "right_thumb_CMC_FE",
    "right_thumb_CMC_AA",
    "right_thumb_MCP_FE",
    "right_thumb_MCP_AA",
    "right_thumb_IP",
    # Index
    "right_index_MCP_FE",
    "right_index_MCP_AA",
    "right_index_PIP",
    "right_index_DIP",
    # Middle
    "right_middle_MCP_FE",
    "right_middle_MCP_AA",
    "right_middle_PIP",
    "right_middle_DIP",
    # Ring
    "right_ring_MCP_FE",
    "right_ring_MCP_AA",
    "right_ring_PIP",
    "right_ring_DIP",
    # Pinky
    "right_pinky_CMC",
    "right_pinky_MCP_FE",
    "right_pinky_MCP_AA",
    "right_pinky_PIP",
    "right_pinky_DIP",
)

# The official MIT-mode USD defines the open hand state as all zeros.
SHARPA_HOME_JOINT_POS: dict[str, float] = {name: 0.0 for name in SHARPA_JOINT_NAMES}


__all__ = ["SHARPA_HOME_JOINT_POS", "SHARPA_JOINT_NAMES"]
