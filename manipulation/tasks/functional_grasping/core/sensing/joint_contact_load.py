from __future__ import annotations

import torch

from manipulation.robots import SHARPA_JOINT_NAMES
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES
from manipulation.tasks.functional_grasping.core.sensing.partner_forces import contact_partner_force_magnitudes

"""Per hand joint: does an object (or the table) need this joint's force? Simulation truth.

The distal load of joint j is the summed Object + Table normal force [N] on the sensed bodies that joint moves
(``JOINT_DISTAL_BODIES``, the links distal to it). The D2 split teacher's load label reads it
(core/mdp/split_observations.py, the ``split_teacher`` group); it is never an actor or critic input.
"""

# The sensed bodies each joint moves, from the official chain (right_sharpa_wave_with_float_base.urdf): thumb C_MC ->
# CMC_FE -> CMC_VL -> CMC_AA -> MC -> MCP_FE -> MCP_VL -> MCP_AA -> PP -> IP -> DP -> pad; index/middle/ring C_MC -> MCP_FE ->
# MCP_VL -> MCP_AA -> PP -> PIP -> MP -> DIP -> DP -> pad; pinky C_MC -> CMC -> MC -> MCP_FE -> MCP_VL -> MCP_AA -> PP -> ...
# (CMC_VL and the thumb's MCP_VL carry no sensor). "<finger>_object_contact" is the fingertip pad.
_THUMB = ("thumb_mc", "thumb_pp", "thumb_distal", "thumb")
_PINKY = ("pinky_mc", "pinky_mcp_vl", "pinky_pp", "pinky_mp", "pinky_distal", "pinky")


def _long_finger(name: str) -> dict[str, tuple[str, ...]]:
    chain = (f"{name}_mcp_vl", f"{name}_pp", f"{name}_mp", f"{name}_distal", name)
    return {f"right_{name}_MCP_FE": chain, f"right_{name}_MCP_AA": chain[1:], f"right_{name}_PIP": chain[2:],
            f"right_{name}_DIP": chain[3:]}


JOINT_DISTAL_BODIES: dict[str, tuple[str, ...]] = {
    "right_thumb_CMC_FE": _THUMB, "right_thumb_CMC_AA": _THUMB, "right_thumb_MCP_FE": _THUMB[1:],
    "right_thumb_MCP_AA": _THUMB[1:], "right_thumb_IP": _THUMB[2:],
    **_long_finger("index"), **_long_finger("middle"), **_long_finger("ring"),
    "right_pinky_CMC": _PINKY, "right_pinky_MCP_FE": _PINKY[1:], "right_pinky_MCP_AA": _PINKY[2:],
    "right_pinky_PIP": _PINKY[3:], "right_pinky_DIP": _PINKY[4:],
}


def joint_distal_incidence(sensor_names=HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES,
                           joint_names=SHARPA_JOINT_NAMES) -> torch.Tensor:
    """(J, S) 0/1 incidence: sensor s is on a body distal to joint j."""
    if set(JOINT_DISTAL_BODIES) != set(joint_names):
        raise ValueError("Every Sharpa joint needs its distal body list.")
    index = {name.removesuffix("_object_contact"): k for k, name in enumerate(sensor_names)}
    out = torch.zeros(len(joint_names), len(sensor_names))
    for row, joint in enumerate(joint_names):
        for body in JOINT_DISTAL_BODIES[joint]:
            if body not in index:
                raise ValueError(f"No hand contact sensor for the body {body!r} distal to {joint}.")
            out[row, index[body]] = 1.0
    return out


def distal_contact_load(env, sensor_names, incidence: torch.Tensor) -> torch.Tensor:
    """(N, J): per joint the Object + Table normal force [N] summed over the sensed bodies distal to it (the sensors'
    latest data; ``incidence`` from :func:`joint_distal_incidence` of the same sensors)."""
    forces = contact_partner_force_magnitudes(env, tuple(sensor_names)).sum(dim=-1)   # (N, S): Object + Table
    return forces @ incidence.T


__all__ = ['JOINT_DISTAL_BODIES', 'distal_contact_load', 'joint_distal_incidence']
