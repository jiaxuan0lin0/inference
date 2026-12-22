"""The robot as the runtime reads it: joint names, the FR3 chain's fixed frames, the hand's keypoint chains.

Quaternions are xyzw. The arm's joint frames, the hand mount and every limit are the checkpoint's records
(checkpoint.py); the hand's chains are its deployment URDF's.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "assets"
HAND_URDF_PATH = ASSETS / "sharpa_wave/wave_01/right_sharpa_wave/right_sharpa_wave.urdf"
HAND_KEYPOINTS_PATH = ASSETS / "sharpa_hand_keypoints/hand_keypoints_usd.json"

ARM_JOINT_NAMES = tuple(f"fr3_joint{index}" for index in range(1, 8))
HAND_JOINT_NAMES = tuple(f"right_{finger}_{joint}" for finger, joints in (
    ("thumb", ("CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP")),
    *((finger, ("MCP_FE", "MCP_AA", "PIP", "DIP")) for finger in ("index", "middle", "ring")),
    ("pinky", ("CMC", "MCP_FE", "MCP_AA", "PIP", "DIP"))) for joint in joints)
PALM_LINK = "right_hand_C_MC"

# The joints turn about their frame's x axis; each child link's frame is that frame turned by Ry(90 deg), and link8
# (the flange face) lies 0.107 m along link7's z axis.
ARM_CHILD_INVERSE = np.array([0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)])
FLANGE_POSITION_M = np.array([0.0, 0.0, 0.107])

MAX_CHAIN = 8
"""The most joints between the palm and a keypoint's link (inference/core/core.h)."""


def quaternion_from_matrix(matrix) -> np.ndarray:
    """The unit quaternion (xyzw) of a rotation matrix."""
    m = np.asarray(matrix, dtype=np.float64)
    # The largest eigenvector of the symmetric form q^T K q = tr(R(q)^T m) + 1.
    k = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0], [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
                  [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
                  [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)]])
    q = np.linalg.eigh(k, UPLO="L")[1][:, -1]
    return q if q[3] >= 0 else -q


def rpy_quaternion(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """The quaternion (xyzw) of a URDF origin's rotation Rz(yaw) Ry(pitch) Rx(roll)."""
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a / 2), math.sin(a / 2)) for a in (roll, pitch, yaw))
    return np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                     cr * cp * cy + sr * sp * sy])


def hand_velocity_limits() -> np.ndarray:
    """(22,) the hand URDF's joint velocity limits [rad/s]."""
    limits = {joint.get("name"): joint.find("limit") for joint in ElementTree.parse(HAND_URDF_PATH).getroot().iter("joint")}
    return np.array([float(limits[name].get("velocity")) for name in HAND_JOINT_NAMES])


def keypoint_chains() -> dict[str, np.ndarray]:
    """The hand keypoints the policy reads, as the core's arrays: per keypoint its offset in its link's frame, and the
    joints from the palm to the link (translation, rotation, axis, the hand joint's column or -1 for a fixed joint)."""
    keypoints = json.loads(HAND_KEYPOINTS_PATH.read_text())["keypoints"]
    parents = {joint.find("child").get("link"): joint for joint in ElementTree.parse(HAND_URDF_PATH).getroot().findall("joint")}
    count = len(keypoints)
    translation, rotation = np.zeros((count, MAX_CHAIN, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (count, MAX_CHAIN, 1))
    axis, column, steps = np.zeros((count, MAX_CHAIN, 3)), np.full((count, MAX_CHAIN), -1), np.zeros(count)

    def vector(joint, tag: str, name: str) -> np.ndarray:
        element = joint.find(tag)
        return np.array([float(v) for v in ((element.get(name) if element is not None else None) or "0 0 0").split()])

    for row, keypoint in enumerate(keypoints):
        chain, link = [], keypoint["link"]
        while link != PALM_LINK:
            chain.append(parents[link])
            link = parents[link].find("parent").get("link")
        steps[row] = len(chain)
        for step, joint in enumerate(reversed(chain)):
            translation[row, step] = vector(joint, "origin", "xyz")
            rotation[row, step] = rpy_quaternion(*vector(joint, "origin", "rpy"))
            if joint.get("type") == "revolute":
                direction = vector(joint, "axis", "xyz")
                axis[row, step] = direction / np.linalg.norm(direction)
                column[row, step] = HAND_JOINT_NAMES.index(joint.get("name"))
            elif joint.get("type") != "fixed":
                raise ValueError(f"Unsupported joint type {joint.get('type')!r} ({joint.get('name')}).")
    return {"keypoint_steps": steps, "keypoint_offset": np.array([k["offset_link_m"] for k in keypoints]),
            "chain_translation": translation, "chain_rotation": rotation, "chain_axis": axis, "chain_joint": column}


__all__ = ["ARM_CHILD_INVERSE", "ARM_JOINT_NAMES", "FLANGE_POSITION_M", "HAND_JOINT_NAMES", "HAND_URDF_PATH",
           "PALM_LINK", "hand_velocity_limits", "keypoint_chains", "quaternion_from_matrix"]
