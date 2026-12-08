"""Shared mdp random_open_hand."""

from __future__ import annotations
import functools
import math
from xml.etree import ElementTree
import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat
from isaaclab.utils.math import quat_from_angle_axis
from isaaclab.utils.math import quat_mul
from manipulation.robots import SHARPA_PALM_BODY_NAME
from manipulation.tensor_constants import constant
from manipulation.robots.sharpa_common import PROJECT_ROOT

HAND_URDF_PATH = (
    PROJECT_ROOT
    / "assets"
    / "sharpa_wave"
    / "wave_01"
    / "sharpa_wave_float_base_urdf_usd"
    / "right_sharpa_wave_with_float_base"
    / "right_sharpa_wave_with_float_base.urdf"
)
HAND_GEOMETRY_MARGIN_M = 0.015
PALM_DOWN_QUATERNION_XYZW = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))
VIRTUAL_ROTATION_LIMIT_RAD = 2.0 * math.pi - 0.01


def _origin_transform(joint: ElementTree.Element) -> np.ndarray:
    origin = joint.find("origin")
    xyz = (
        np.zeros(3)
        if origin is None
        else np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
    )
    rpy = (
        np.zeros(3)
        if origin is None
        else np.array([float(v) for v in origin.get("rpy", "0 0 0").split()])
    )
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll),
        math.sin(roll),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(yaw),
        math.sin(yaw),
    )
    rotation = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = (rotation, xyz)
    return transform


@functools.lru_cache(maxsize=None)
def open_hand_points_palm(
    urdf_path: str = str(HAND_URDF_PATH),
) -> tuple[tuple[float, float, float], ...]:
    joints = ElementTree.parse(urdf_path).getroot().findall("joint")
    children: dict[str, list[ElementTree.Element]] = {}
    for joint in joints:
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    points, stack = ([], [(SHARPA_PALM_BODY_NAME, np.eye(4))])
    while stack:
        link, transform = stack.pop()
        points.append(tuple((float(v) for v in transform[:3, 3])))
        for joint in children.get(link, ()):
            stack.append(
                (joint.find("child").get("link"), transform @ _origin_transform(joint))
            )
    if len(points) < 2:
        raise ValueError(f"{urdf_path} has no links below {SHARPA_PALM_BODY_NAME}.")
    return tuple(points)


def palm_down_quaternions(
    heading: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor
) -> torch.Tensor:
    count = heading.shape[0]
    axes = torch.eye(3, dtype=heading.dtype, device=heading.device)
    down = constant(PALM_DOWN_QUATERNION_XYZW, dtype=heading.dtype, device=heading.device).expand(count, 4)
    tilt = quat_mul(
        quat_from_angle_axis(pitch, axes[1].expand(count, 3)),
        quat_from_angle_axis(roll, axes[2].expand(count, 3)),
    )
    return quat_mul(
        quat_from_angle_axis(heading, axes[2].expand(count, 3)), quat_mul(down, tilt)
    )


def random_palm_down_quaternions(
    count: int, tilt_limit_rad: float, device, dtype=torch.float32
) -> torch.Tensor:
    heading = torch.empty(count, device=device, dtype=dtype).uniform_(-math.pi, math.pi)
    pitch, roll = torch.empty(2, count, device=device, dtype=dtype).uniform_(
        -tilt_limit_rad, tilt_limit_rad
    )
    return palm_down_quaternions(heading, pitch, roll)


def lowest_open_hand_offset(
    quaternion_xyzw: torch.Tensor, points_palm: torch.Tensor
) -> torch.Tensor:
    x, y, z, w = quaternion_xyzw.unbind(-1)
    rz = torch.stack(
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1
    )
    return (rz @ points_palm.to(rz.dtype).T).amin(dim=-1) - HAND_GEOMETRY_MARGIN_M


def virtual_base_joints(
    position_root: torch.Tensor, quaternion_root: torch.Tensor
) -> torch.Tensor:
    matrix = matrix_from_quat(quaternion_root.double())
    pitch = torch.asin(matrix[:, 0, 2].clamp(-1.0, 1.0))
    regular = torch.cos(pitch) > 1e-09
    side = torch.sign(matrix[:, 0, 2])
    roll = torch.where(
        regular,
        torch.atan2(-matrix[:, 1, 2], matrix[:, 2, 2]),
        torch.atan2(side * matrix[:, 1, 0], matrix[:, 1, 1]),
    )
    yaw = torch.where(
        regular, torch.atan2(-matrix[:, 0, 1], matrix[:, 0, 0]), torch.zeros_like(pitch)
    )
    rotation = torch.stack((roll, pitch, yaw), dim=-1).to(position_root.dtype)
    return torch.cat((position_root, rotation), dim=-1)


def virtual_base_quaternion(rotation_joints: torch.Tensor) -> torch.Tensor:
    count = rotation_joints.shape[0]
    axes = torch.eye(3, dtype=rotation_joints.dtype, device=rotation_joints.device)
    roll, pitch, yaw = (
        quat_from_angle_axis(rotation_joints[:, index], axes[index].expand(count, 3))
        for index in range(3)
    )
    return quat_mul(quat_mul(roll, pitch), yaw)


RANDOM_OPEN_HAND_RESET_KIND = "random_open_hand_start"
__all__ = [
    "HAND_GEOMETRY_MARGIN_M",
    "HAND_URDF_PATH",
    "PALM_DOWN_QUATERNION_XYZW",
    "VIRTUAL_ROTATION_LIMIT_RAD",
    "lowest_open_hand_offset",
    "open_hand_points_palm",
    "palm_down_quaternions",
    "random_palm_down_quaternions",
    "virtual_base_joints",
    "virtual_base_quaternion",
]
