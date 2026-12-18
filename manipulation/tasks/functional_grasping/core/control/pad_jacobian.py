"""The five finger pads' translational Jacobians in the palm frame from joint readings (the split redesign, 12-12).

``PadJacobian()(q)``: for hand joint angles ``q`` (..., 22) [rad] in the canonical Sharpa order, ``J`` (..., 5, 3, 22)
[m / rad] with ``J[..., i, :, j]`` the velocity of finger i's pad point (thumb, index, middle, ring, pinky) per unit
speed of joint j, in the palm frame (``right_hand_C_MC``). ``J_i^T a`` are the joint torques that balance a force ``a``
[N] at the pad: every joint of the finger takes its lever arm's share, no other joint any.

The chains come from the deployment URDF (manipulation/robots/sharpa_kinematics.py), the pad points are the task's own
(stages/adjustontable/object_reach.pad_points: on each elastomer's palmar face). One batched pass over the chain's
segments - a loop over the URDF's fixed segment count, not over rows, fingers or joints.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree

import numpy as np
import torch
from torch import Tensor, nn

from manipulation.robots import SHARPA_JOINT_NAMES
from manipulation.robots.sharpa_kinematics import SHARPA_ROOT_LINK_NAME, SHARPA_URDF_PATH

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def pad_chains(urdf_path=SHARPA_URDF_PATH, root_link: str = SHARPA_ROOT_LINK_NAME) -> tuple[dict, np.ndarray]:
    """Per finger the URDF chain from the palm to its elastomer link, root first, as (xyz (3,), rotation (3, 3), joint
    index in SHARPA_JOINT_NAMES or -1 for a fixed joint, unit axis (3,)) per joint; and the joints' rated torques
    (22,) [N m] (the URDF's effort limits)."""
    names = list(SHARPA_JOINT_NAMES)
    parents, rated = {}, np.zeros(len(names))
    for joint in ElementTree.parse(urdf_path).getroot().findall("joint"):
        origin, axis = joint.find("origin"), joint.find("axis")
        xyz = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()]) if origin is not None else np.zeros(3)
        rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
        name, kind = joint.get("name"), joint.get("type")
        if kind not in ("fixed", "revolute"):
            raise ValueError(f"Unsupported URDF joint type {kind!r}.")
        index, direction = -1, np.zeros(3)
        if kind == "revolute" and name in names:
            index = names.index(name)
            direction = np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else np.array([0., 0., 1.])
            direction = direction / np.linalg.norm(direction)
            rated[index] = float(joint.find("limit").get("effort"))
        elif kind == "revolute":
            raise ValueError(f"The URDF joint {name!r} is not a Sharpa hand joint.")
        parents[joint.find("child").get("link")] = (joint.find("parent").get("link"), xyz, _rpy(*rpy), index, direction)
    chains = {}
    for finger in FINGERS:
        link, chain = f"right_{finger}_elastomer", []
        while link != root_link:
            link, xyz, rotation, index, direction = parents[link]
            chain.append((xyz, rotation, index, direction))
        chains[finger] = chain[::-1]
    if not (rated > 0.0).all():
        raise ValueError("Every Sharpa hand joint needs a rated torque in the URDF.")
    return chains, rated


class PadJacobian(nn.Module):
    """The module docstring's ``J``; ``rated`` (22,) the joints' rated torques [N m]. No parameters."""

    def __init__(self) -> None:
        super().__init__()
        from manipulation.tasks.functional_grasping.stages.adjustontable.object_reach import pad_points

        bodies, points = pad_points()
        if bodies != tuple(f"right_{finger}_elastomer" for finger in FINGERS):
            raise ValueError("The pad points must be the five elastomers' in finger order.")
        chains, rated = pad_chains()
        joints, segments = len(SHARPA_JOINT_NAMES), max(len(chain) for chain in chains.values())
        xyz, fixed = np.zeros((len(FINGERS), segments, 3)), np.tile(np.eye(3), (len(FINGERS), segments, 1, 1))
        skew, index = np.zeros((len(FINGERS), segments, 3, 3)), np.full((len(FINGERS), segments), joints)
        axis = np.zeros((len(FINGERS), segments, 3))
        for row, finger in enumerate(FINGERS):
            for column, (offset, rotation, joint, u) in enumerate(chains[finger]):
                xyz[row, column], fixed[row, column], axis[row, column] = offset, rotation, u
                skew[row, column] = [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]]
                if joint >= 0:
                    index[row, column] = joint
        as_buffer = lambda value: torch.as_tensor(np.asarray(value), dtype=torch.float32)  # noqa: E731
        for name, value in (("xyz", xyz), ("fixed", fixed), ("axis", axis), ("skew", skew), ("skew2", skew @ skew),
                            ("site", points), ("rated", rated), ("eye", np.eye(3))):
            self.register_buffer(name, as_buffer(value), persistent=False)
        self.register_buffer("joint_index", torch.as_tensor(index, dtype=torch.int64), persistent=False)

    def _chain(self, q: Tensor) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        rows, segments = q.shape[0], self.xyz.shape[1]
        angle = torch.cat((q, q.new_zeros(rows, 1)), dim=-1)[:, self.joint_index]                    # (B, 5, S)
        turn = (self.eye + angle.sin()[..., None, None] * self.skew
                + (1.0 - angle.cos())[..., None, None] * self.skew2)                                 # (B, 5, S, 3, 3)
        position = q.new_zeros(rows, len(FINGERS), 3)
        rotation = self.eye.expand(rows, len(FINGERS), 3, 3)
        axes, origins = [], []
        for segment in range(segments):
            position = position + (rotation @ self.xyz[:, segment, :, None]).squeeze(-1)
            rotation = rotation @ self.fixed[:, segment]
            axes.append((rotation @ self.axis[:, segment, :, None]).squeeze(-1))
            origins.append(position)
            rotation = rotation @ turn[:, :, segment]
        return position + (rotation @ self.site[:, :, None]).squeeze(-1), axes, origins

    def pads(self, q: Tensor) -> Tensor:
        """The pad points (..., 5, 3) [m] in the palm frame."""
        return self._chain(q.reshape(-1, q.shape[-1]).to(self.xyz))[0].reshape(*q.shape[:-1], len(FINGERS), 3)

    def forward(self, q: Tensor) -> Tensor:
        lead, joints = q.shape[:-1], q.shape[-1]
        pad, axes, origins = self._chain(q.reshape(-1, joints).to(self.xyz))
        columns = torch.stack([torch.linalg.cross(axis, pad - origin) for axis, origin in zip(axes, origins)], dim=-1)
        index = self.joint_index[None, :, None, :].expand(columns.shape)
        jacobian = columns.new_zeros(*columns.shape[:3], joints + 1).scatter_add_(3, index, columns)
        return jacobian[..., :joints].reshape(*lead, len(FINGERS), 3, joints)


__all__ = ["FINGERS", "PadJacobian", "pad_chains"]
