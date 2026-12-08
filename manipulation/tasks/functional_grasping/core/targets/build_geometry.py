"""Derive immutable, scaled object geometry without editing source dataset assets."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from ..artifacts import content_digest
from .derived_inputs import DerivedCache
from .target_set import npz_bytes, sha256_file


DEX_CUBE_EDGE_M = 0.06


def collision_pieces(source_arrays, scale, *, cube_hull=None):
    """Retain the arithmetic/dtypes of the original collision-piece writer."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Geometry scale must be positive and finite")
    if cube_hull is not None:
        pieces = np.asarray(cube_hull).astype(np.float64)
        sizes = np.array([len(pieces)], dtype=np.int32)
    else:
        pieces = source_arrays["piece_points"].astype(np.float64) * float(scale)
        raw_sizes = np.asarray(source_arrays["piece_sizes"])
        if raw_sizes.dtype.kind not in "iu" or raw_sizes.ndim != 1 or np.any(raw_sizes > np.iinfo(np.int32).max):
            raise ValueError("Collision piece sizes must be representable int32 counts")
        sizes = raw_sizes.astype(np.int32)
    if pieces.ndim != 2 or pieces.shape[1] != 3 or not np.isfinite(pieces).all():
        raise ValueError("Collision pieces must contain finite 3D points")
    if not len(sizes) or int(sizes.sum()) != len(pieces) or (sizes < 4).any():
        raise ValueError("Collision piece sizes do not split the vertex array")
    return pieces.astype(np.float32), sizes


def derive_geometry(source, scale, surface_points_unit, *, cache: DerivedCache, cube=False):
    """Store native hull/cloud/piece arrays, preserving all other source arrays."""
    source = Path(source)
    with np.load(source, allow_pickle=False) as data:
        arrays = {key: np.array(data[key], copy=True) for key in data.files}
    cloud = np.asarray(surface_points_unit)
    if cloud.shape != (2048, 3) or not np.isfinite(cloud).all():
        raise ValueError("Geometry needs the recorded 2048-point surface cloud")
    if cube:
        if float(scale) != 1.0:
            raise ValueError("The repository 6cm DexCube must use scale1")
        pieces, sizes = collision_pieces(arrays, scale, cube_hull=arrays["hull_points_m"])
        hull = np.asarray(arrays["hull_points_m"], dtype=np.float64)
        expected_hull = np.array([[x, y, z] for x in (-.03, .03)
                                  for y in (-.03, .03) for z in (-.03, .03)],
                                 dtype=np.float32).astype(np.float64)
        if hull.shape != (8, 3) or sorted(map(tuple, hull)) != sorted(map(tuple, expected_hull)):
            raise ValueError("DexCube repository hull must be the eight 6cm box corners")
        # The merged cloud is a unit cube. The repository USD and hull are already
        # 6cm, so only this cloud is converted once; the scene asset stays scale1.
        if not np.allclose(np.max(np.abs(cloud), axis=1), .5, rtol=0, atol=1e-6):
            raise ValueError("DexCube needs the merged unit-cube surface cloud")
        surface = (cloud.astype(np.float64) * DEX_CUBE_EDGE_M).astype(np.float32)
    else:
        from scipy.spatial import ConvexHull
        pieces, sizes = collision_pieces(arrays, scale)
        # Compute support vertices before the required float32 piece-output cast.
        unit_points = np.asarray(arrays["piece_points"], dtype=np.float64)
        hull = (unit_points * float(scale))[ConvexHull(unit_points).vertices]
        surface = (cloud.astype(np.float64) * float(scale)).astype(np.float32)
    if hull.ndim != 2 or hull.shape[1] != 3 or len(hull) < 4 or not np.isfinite(hull).all():
        raise ValueError("Invalid convex hull")
    arrays.update(hull_points_m=hull, surface_points_m=surface,
                  piece_points_m=pieces, piece_sizes=sizes)
    parameters = {"builder": "dataset_geometry", "version": 1, "scale": float(scale),
                  "cube": bool(cube), "surface_points": 2048,
                  "hull": "scipy_convex_hull_source_vertex_order", "piece_dtype": "float32"}
    if cube:
        parameters.update(surface_scale_m=DEX_CUBE_EDGE_M,
                          hull="repository_6cm_hull_points_m",
                          surface="merged_unit_cube_single_scale")
    inputs = {"source_geometry_sha256": sha256_file(source),
              "surface_cloud": content_digest(torch.from_numpy(np.array(cloud, copy=True)))}
    entry = cache.put("derived_input/geometry", inputs=inputs, parameters=parameters,
                      data=npz_bytes(arrays), suffix=".npz",
                      provenance=[{"producer": "target_set derive geometry", "inputs": inputs,
                                   "parameters": parameters}])
    payload = entry.path / "payload.npz"
    return {"root": "derived", "path": payload.relative_to(cache.root).as_posix(),
            "sha256": sha256_file(payload)}, entry
