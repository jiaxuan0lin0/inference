"""The grasp candidates shown to the operator: one grasp from each of up to :data:`COUNT` initial templates, and the
pose arithmetic that places them on the table.

Rule: the templates (Dexonomy's initial grasp templates, ``grasp_type``) with the most grasps on this object, at most
:data:`COUNT` (ties by template name), all of them when fewer succeed; per template its medoid grasp: the grasp with the
least mean distance to the template's other grasps, the distance being the palm position difference divided by the
object's half bounding-box diagonal L plus the angle [rad] between the palm normals (the palm frame's +x).
"""

from __future__ import annotations

import numpy as np

COUNT = 10


def palm_normals(palm_quaternion_xyzw: np.ndarray) -> np.ndarray:
    """(N, 3) the palm frame's +x axis in the object frame for (N, 4) unit quaternions (x, y, z, w)."""
    x, y, z, w = np.moveaxis(np.asarray(palm_quaternion_xyzw, dtype=np.float64), -1, 0)
    return np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], axis=-1)


def select(grasp_type: np.ndarray, palm_position_m: np.ndarray, palm_quaternion_xyzw: np.ndarray,
           length_m: float, *, fill: bool = False, count: int = COUNT) -> list[int]:
    """The candidates' rows (module docstring), in the templates' order (most grasps first)."""
    grasp_type = np.asarray(grasp_type).astype(str)
    if count <= 0 or not len(grasp_type):
        return []
    templates, counts = np.unique(grasp_type, return_counts=True)
    order = sorted(range(len(templates)), key=lambda index: (-counts[index], templates[index]))[:count]
    normals = palm_normals(palm_quaternion_xyzw)
    positions = np.asarray(palm_position_m, dtype=np.float64)
    rows = []
    for index in order:
        members = np.flatnonzero(grasp_type == templates[index])
        position = positions[members]
        distance = np.linalg.norm(position[:, None] - position[None], axis=-1) / length_m
        distance += np.arccos(np.clip(normals[members] @ normals[members].T, -1.0, 1.0))
        rows.append(int(members[np.argmin(distance.mean(axis=1))]))
    if fill and len(rows) < min(count, len(positions)):
        def distance_to(row):
            distance = np.linalg.norm(positions - positions[row], axis=-1) / length_m
            return distance + np.arccos(np.clip(normals @ normals[row], -1.0, 1.0))

        nearest = np.minimum.reduce([distance_to(row) for row in rows])
        nearest[rows] = -np.inf
        while len(rows) < min(count, len(positions)):
            row = int(np.argmax(nearest))
            rows.append(row)
            np.minimum(nearest, distance_to(row), out=nearest)
            nearest[row] = -np.inf
    return rows


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product a b of quaternions (x, y, z, w) (rotation b, then a), broadcast over leading axes."""
    ax, ay, az, aw = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def rotate(quaternion_xyzw: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Vectors (..., 3) rotated by the unit quaternion (x, y, z, w)."""
    q = np.asarray(quaternion_xyzw, dtype=np.float64)
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, vectors)
    return vectors + w * t + np.cross(u, t)


def in_base(object_pose_base: np.ndarray, position_object: np.ndarray,
            quaternion_object_xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A pose in the object frame -> the base frame, the object at ``object_pose_base`` (7,) (position, x y z w)."""
    position, quaternion = np.asarray(object_pose_base[:3], float), np.asarray(object_pose_base[3:], float)
    return position + rotate(quaternion, np.asarray(position_object, float)), quaternion_multiply(
        quaternion, quaternion_object_xyzw)
