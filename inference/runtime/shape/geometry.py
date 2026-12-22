"""Cloud normalization, size descriptor and surface sampling of the shape encoder's inputs."""
from __future__ import annotations

import numpy as np

def unit_radius(points: np.ndarray) -> float:
    """Largest distance of a cloud's points from the object-frame origin (the normalization radius).

    Args:
        points: Surface points in the object frame, shape (N, 3), any length unit.

    Returns:
        The radius in the unit of ``points``.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected a finite (N, 3) point array.")
    radius = float(np.linalg.norm(points, axis=1).max())
    if radius <= 0.0:
        raise ValueError("A shape cloud needs at least one point away from the origin.")
    return radius


def axis_extents(points: np.ndarray) -> np.ndarray:
    """Bounding-box edge lengths along the object-frame x, y, z axes, shape (3,), in the unit of ``points``."""
    points = np.asarray(points, dtype=np.float64)
    return points.max(axis=0) - points.min(axis=0)


def normalize_shape(points: np.ndarray, radius: float) -> np.ndarray:
    """Scale a cloud by ``1 / radius`` about the object-frame origin; no translation and no rotation."""
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("The normalization radius must be positive and finite.")
    return np.asarray(points, dtype=np.float64) / radius


def sample_surface(vertices: np.ndarray, faces: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Area-uniform random points on a triangle mesh, shape (count, 3)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = vertices[np.asarray(faces, dtype=np.int64)]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.isfinite(area).all() or area.sum() <= 0.0:
        raise ValueError("The mesh has no positive surface area.")
    face = rng.choice(len(area), size=count, p=area / area.sum())
    r1 = np.sqrt(rng.random(count))[:, None]
    r2 = rng.random(count)[:, None]
    return (1.0 - r1) * a[face] + r1 * (1.0 - r2) * b[face] + r1 * r2 * c[face]


__all__ = ["axis_extents", "normalize_shape", "sample_surface", "unit_radius"]
