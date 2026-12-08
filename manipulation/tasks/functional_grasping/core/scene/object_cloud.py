from __future__ import annotations

from pathlib import Path

import numpy as np

"""The objects' recorded surface clouds: one representation for the DexCube and the dataset objects.

Every object's cloud is 2048 farthest-point surface samples in its object frame (the frame of its palm targets),
stored offline in its geometry file: the whole 2048-point dataset cloud for a dataset object, 2048 samples of the
faces for the DexCube (``assets/objects/dex_cube/dex_cube_6cm.npz``). The scene reads them for the object radius and
the reset's object heights; the policy no longer sees them (the trainable PointNet++ that read them was replaced by the
frozen object-shape table, core/mdp/object_shape.py, 2026-11-18).
"""


OBJECT_CLOUD_POINT_COUNT = 2048


DEX_CUBE_GEOMETRY_PATH = Path(__file__).resolve().parents[5] / "assets" / "objects" / "dex_cube" / "dex_cube_6cm.npz"


def dex_cube_surface_points() -> np.ndarray:
    """The DexCube's surface cloud (object frame, metres), the same file the multi-object manifests register."""

    with np.load(DEX_CUBE_GEOMETRY_PATH) as geometry:
        points = np.asarray(geometry["surface_points_m"])
    if points.shape != (OBJECT_CLOUD_POINT_COUNT, 3) or not np.isfinite(points).all():
        raise ValueError(f"{DEX_CUBE_GEOMETRY_PATH} needs {OBJECT_CLOUD_POINT_COUNT} finite surface points.")
    return points


__all__ = ['DEX_CUBE_GEOMETRY_PATH', 'OBJECT_CLOUD_POINT_COUNT', 'dex_cube_surface_points']
