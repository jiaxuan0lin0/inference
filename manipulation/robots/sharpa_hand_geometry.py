"""Whole-hand geometry of the right Sharpa Wave hand from its URDF: forward kinematics of every link and the vertices
of every collision mesh, in the palm root frame (``right_hand_C_MC``, the task's palm body). numpy + trimesh, CPU; for
the place search's reference-grasp features at environment start and the place tools (mdp/contact_place.py; the
training loop reads link poses from the simulator instead).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .sharpa_common import SHARPA_JOINT_NAMES
from .sharpa_kinematics import SHARPA_ROOT_LINK_NAME, SHARPA_URDF_PATH


def _vector(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    return np.array([float(v) for v in text.split()]) if text else np.array(default, dtype=float)


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    sr, cr, sp, cp, sy, cy = math.sin(roll), math.cos(roll), math.sin(pitch), math.cos(pitch), math.sin(yaw), math.cos(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def quaternion_matrix(quaternion_xyzw) -> np.ndarray:
    x, y, z, w = (float(v) for v in quaternion_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class SharpaHandGeometry:
    """Link frames and collision-mesh vertices of the hand for a 22-joint configuration."""

    def __init__(self, urdf_path: str | Path = SHARPA_URDF_PATH) -> None:
        import trimesh

        urdf_path = Path(urdf_path)
        root = ET.parse(urdf_path).getroot()
        self._children: dict[str, list[dict]] = {}
        for element in root.findall("joint"):
            origin, axis = element.find("origin"), element.find("axis")
            joint = {
                "name": element.attrib["name"], "type": element.attrib["type"],
                "child": element.find("child").attrib["link"],
                "xyz": _vector(None if origin is None else origin.attrib.get("xyz"), (0.0, 0.0, 0.0)),
                "rotation": _rpy_matrix(*_vector(None if origin is None else origin.attrib.get("rpy"), (0.0, 0.0, 0.0))),
                "axis": _vector(None if axis is None else axis.attrib.get("xyz"), (0.0, 0.0, 1.0)),
            }
            self._children.setdefault(element.find("parent").attrib["link"], []).append(joint)
        mesh_dir = urdf_path.parent / "meshes"
        self.link_vertices: dict[str, np.ndarray] = {}
        for link in root.findall("link"):
            pieces = []
            for collision in link.findall("collision"):
                geometry = collision.find("geometry/mesh")
                if geometry is None:
                    continue
                origin = collision.find("origin")
                mesh = trimesh.load(mesh_dir / geometry.attrib["filename"].split("/")[-1], force="mesh")
                rotation = _rpy_matrix(*_vector(None if origin is None else origin.attrib.get("rpy"), (0.0, 0.0, 0.0)))
                offset = _vector(None if origin is None else origin.attrib.get("xyz"), (0.0, 0.0, 0.0))
                pieces.append(np.asarray(mesh.vertices, dtype=float) @ rotation.T + offset)
            if pieces:
                self.link_vertices[link.attrib["name"]] = np.concatenate(pieces)

    def link_frames(self, hand_q: Mapping[str, float] | np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """(rotation, translation) of every link in the palm root frame; ``hand_q`` by name or in SHARPA_JOINT_NAMES order."""

        if not isinstance(hand_q, Mapping):
            values = np.asarray(hand_q, dtype=float).reshape(-1)
            if values.shape != (len(SHARPA_JOINT_NAMES),):
                raise ValueError(f"hand_q must hold {len(SHARPA_JOINT_NAMES)} joint angles.")
            hand_q = dict(zip(SHARPA_JOINT_NAMES, values.tolist()))
        frames = {SHARPA_ROOT_LINK_NAME: (np.eye(3), np.zeros(3))}
        stack = [SHARPA_ROOT_LINK_NAME]
        while stack:
            link = stack.pop()
            rotation, translation = frames[link]
            for joint in self._children.get(link, []):
                child_rotation = rotation @ joint["rotation"]
                if joint["type"] == "revolute":
                    child_rotation = child_rotation @ _axis_angle(joint["axis"], float(hand_q.get(joint["name"], 0.0)))
                frames[joint["child"]] = (child_rotation, translation + rotation @ joint["xyz"])
                stack.append(joint["child"])
        return frames


__all__ = ["SharpaHandGeometry", "quaternion_matrix"]
