"""The fingers' gaps to the object over the accepted (S2) surfaces (10-16, got_unstick_20261015).

Possession S2 counts loads on the reviewed inner and side surfaces of two distinct fingers (palmar_contacts.py). Here,
per finger, the smallest signed distance between the object's convex collision pieces and fixed samples on that
finger's accepted collision triangles (every vertex of an accepted triangle, which covers the edges and corners where a
convex finger first meets a convex piece, plus area-weighted interior samples), clamped at zero; the second smallest
over the five fingers is the gap the second accepted contact still has to close. The signed distance is the union of
the pieces' plane distances: exact inside a piece, a lower bound outside it. No simulator dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull

from .palmar_contract import PALMAR_ACCEPTED_SURFACE_LABELS
from .palmar_contacts import LABEL_NAMES, load_annotation_geometry

ACCEPTED_PROXIMITY_INTERIOR_SAMPLES = 64
# The proximity potential's length l (Codex round 4: one global millimetre-scale length): half its value at a 2 mm gap.
ACCEPTED_PROXIMITY_LENGTH_M = 0.002
FINGER_COUNT = 5


def accepted_surface_samples(interior_samples: int = ACCEPTED_PROXIMITY_INTERIOR_SAMPLES, seed: int = 0):
    """Body names (B), their finger indices (B,) and samples (B, K, 3) on each body's accepted triangles in the body
    frame (bodies without accepted triangles are left out; shorter sample sets repeat their first sample)."""
    geometry = load_annotation_geometry()
    accepted = [LABEL_NAMES.index(label) for label in PALMAR_ACCEPTED_SURFACE_LABELS]
    rng = np.random.default_rng(seed)
    names, fingers, samples = [], [], []
    for body in geometry.bodies:
        start, count = geometry.mesh_ranges[body.mesh]
        triangles = geometry.triangles[start:start + count].astype(np.float64)
        triangles = triangles[np.isin(geometry.labels[start:start + count], accepted)]
        if not len(triangles):
            continue
        area = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        pick = rng.choice(len(triangles), size=interior_samples, p=area / area.sum())
        u, v = rng.random(interior_samples), rng.random(interior_samples)
        flip = u + v > 1.0
        u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
        a, b, c = triangles[pick, 0], triangles[pick, 1], triangles[pick, 2]
        interior = a + u[:, None] * (b - a) + v[:, None] * (c - a)
        vertices = np.unique(triangles.reshape(-1, 3).round(9), axis=0)
        names.append(body.body_name)
        fingers.append(body.finger_index)
        samples.append(np.concatenate((vertices, interior)))
    width = max(len(points) for points in samples)
    padded = np.stack([np.concatenate((points, np.repeat(points[:1], width - len(points), 0))) for points in samples])
    return names, torch.tensor(fingers, dtype=torch.long), torch.tensor(padded, dtype=torch.float32)


def object_collision_planes(geometry_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Planes (P, F, 4) (``n . x + d <= 0`` inside, padded with planes that never decide) and their counts (P,) of an
    object's convex collision pieces; an object without pieces (the 6 cm DexCube) is its own convex hull."""
    with np.load(geometry_path) as data:
        if "piece_points_m" in data.files:
            pieces = np.split(data["piece_points_m"].astype(np.float64), np.cumsum(data["piece_sizes"])[:-1])
        else:
            pieces = [data["hull_points_m"].astype(np.float64)]
    equations = [ConvexHull(piece).equations for piece in pieces]
    width = max(len(planes) for planes in equations)
    padded = np.zeros((len(equations), width, 4), dtype=np.float32)
    padded[:, :, 3] = -1.0e3
    for index, planes in enumerate(equations):
        padded[index, : len(planes)] = planes
    return torch.tensor(padded), torch.tensor([len(planes) for planes in equations], dtype=torch.int32)


def quaternion_xyzw_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) of unit quaternions (..., 4) in xyzw order (this IsaacLab's root/body poses)."""
    x, y, z, w = quaternion.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), -1).reshape(*quaternion.shape[:-1], 3, 3)


def union_signed_distance_dense(points: torch.Tensor, planes: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    """The union signed distance (N,) of points (N, 3) to the padded pieces ``planes`` (P, F, 4), in chunks (CPU)."""
    normals, offsets = planes[..., :3].reshape(-1, 3), planes[..., 3].reshape(-1)
    out = []
    for part in points.split(chunk):
        values = (part @ normals.T + offsets).reshape(len(part), *planes.shape[:2])
        out.append(values.amax(-1).amin(-1))
    return torch.cat(out) if out else points.new_zeros(0)


class AcceptedSurfaceProximity:
    """Per-finger accepted-surface gaps and their second smallest, for a batch of environments.

    ``fingers`` (B,) and ``samples`` (B, K, 3) describe the bodies in the order of the body poses passed to
    ``finger_gaps``; ``objects`` holds each object index's (planes, counts) of ``object_collision_planes``.
    """

    def __init__(self, fingers: torch.Tensor, samples: torch.Tensor,
                 objects: Sequence[tuple[torch.Tensor, torch.Tensor]], device: str | torch.device = "cpu") -> None:
        if samples.dim() != 3 or samples.shape[-1] != 3 or fingers.shape != samples.shape[:1]:
            raise ValueError("samples must be (B, K, 3) with one finger index per body.")
        if fingers.min() < 0 or fingers.max() >= FINGER_COUNT:
            raise ValueError("finger indices must lie in [0, 5).")
        self.device = torch.device(device)
        self.fingers = fingers.to(self.device)
        self.samples = samples.to(self.device, torch.float32)
        self.objects = [(planes.to(self.device, torch.float32).contiguous(), counts.to(self.device, torch.int32))
                        for planes, counts in objects]
        # Every object's pieces in one padded table (convex_distance.object_planes_table), built at the first CUDA call.
        self._object_table = None

    def _signed_distance(self, points: torch.Tensor, object_index: int) -> torch.Tensor:
        planes, counts = self.objects[object_index]
        if points.device.type == "cuda":
            from .convex_distance import union_signed_distance

            return union_signed_distance(points, planes, counts)
        return union_signed_distance_dense(points, planes)

    def finger_gaps(self, body_pose_w: torch.Tensor, object_pose_w: torch.Tensor,
                    object_index: torch.Tensor) -> torch.Tensor:
        """Per finger the smallest accepted-surface gap (n, 5) [m], >= 0; a finger without bodies is +inf.

        ``body_pose_w`` (n, B, 7) and ``object_pose_w`` (n, 7) hold positions and xyzw quaternions; ``object_index``
        (n,) selects each environment's object.
        """
        n = body_pose_w.shape[0]
        rotation = quaternion_xyzw_to_matrix(body_pose_w[..., 3:7].float())
        world = torch.einsum("nbij,bkj->nbki", rotation, self.samples) + body_pose_w[:, :, None, :3].float()
        object_rotation = quaternion_xyzw_to_matrix(object_pose_w[:, 3:7].float())
        local = torch.einsum("nji,nbkj->nbki", object_rotation, world - object_pose_w[:, None, None, :3].float())
        distance = torch.full(local.shape[:-1], float("inf"), device=local.device)
        if local.device.type == "cuda":
            # Every environment against its own object in one launch (per point the per-object kernel's arithmetic),
            # without a per-object mask, host synchronization and scatter.
            from .convex_distance import object_planes_table, object_union_signed_distance

            if self._object_table is None:
                self._object_table = object_planes_table(self.objects)
            object_union_signed_distance(local, object_index, self._object_table, distance)
        else:
            for index in range(len(self.objects)):
                mask = object_index == index
                if bool(mask.any()):
                    selected = local[mask]
                    distance[mask] = self._signed_distance(selected.reshape(-1, 3), index).reshape(selected.shape[:-1])
        per_body = distance.amin(-1).clamp_min(0.0)
        gaps = torch.full((n, FINGER_COUNT), float("inf"), device=local.device)
        return gaps.scatter_reduce(1, self.fingers.expand(n, -1), per_body, reduce="amin", include_self=True)

    @staticmethod
    def second_gap(gaps: torch.Tensor) -> torch.Tensor:
        """The second smallest per-finger gap (n,): what the second accepted contact still has to close."""
        return gaps.topk(2, dim=-1, largest=False).values[:, 1]


def proximity_potential(second_gap_m: torch.Tensor, length_m: float) -> torch.Tensor:
    """``1 / (1 + d_(2) / l)`` in (0, 1]: 1 with two fingers' accepted surfaces touching, 0 for an infinite gap."""
    if not length_m > 0.0:
        raise ValueError("The proximity length must be positive.")
    return 1.0 / (1.0 + second_gap_m / length_m)


__all__ = [
    "ACCEPTED_PROXIMITY_INTERIOR_SAMPLES",
    "ACCEPTED_PROXIMITY_LENGTH_M",
    "AcceptedSurfaceProximity",
    "accepted_surface_samples",
    "object_collision_planes",
    "proximity_potential",
    "quaternion_xyzw_to_matrix",
    "union_signed_distance_dense",
]
