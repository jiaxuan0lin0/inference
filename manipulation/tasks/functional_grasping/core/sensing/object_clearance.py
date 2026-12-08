from __future__ import annotations

from functools import lru_cache

import torch

"""Object collision clearance and Table support, independent of Isaac Lab."""


@lru_cache(maxsize=16)
def _half_extents_tensor(half_extents_m: tuple[float, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # One upload per configuration instead of a synchronizing copy per physics tick.
    return torch.tensor(half_extents_m, device=device, dtype=dtype)


def box_table_clearance(
    object_pose_w: torch.Tensor,
    table_surface_z_w: torch.Tensor,
    half_extents_m: tuple[float, float, float],
) -> torch.Tensor:
    """Lowest point of an oriented collision box above a horizontal table.

    Poses use ``[x, y, z, qx, qy, qz, qw]``.  This is the exact support
    function of the box collision hull, rather than center-height change.
    Invalid poses return negative infinity so they cannot satisfy clearance.
    """
    if object_pose_w.ndim != 2 or object_pose_w.shape[-1] != 7:
        raise ValueError("object_pose_w must have shape (N, 7).")
    if table_surface_z_w.shape != object_pose_w.shape[:1]:
        raise ValueError("table_surface_z_w must have shape (N,).")
    q = object_pose_w[:, 3:7]
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    q = q / norm.clamp_min(1.0e-12)
    x, y, z, w = q.unbind(-1)
    # World-Z row of the object's rotation matrix, xyzw convention.
    rz = torch.stack((2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)), -1)
    half_extents_m = tuple(float(v) for v in half_extents_m)
    if len(half_extents_m) != 3 or any(v <= 0 for v in half_extents_m):
        raise ValueError("half_extents_m must contain three positive dimensions.")
    extents = _half_extents_tensor(half_extents_m, object_pose_w.device, object_pose_w.dtype)
    clearance = object_pose_w[:, 2] - (rz.abs() * extents).sum(-1) - table_surface_z_w
    finite = torch.isfinite(object_pose_w).all(-1) & torch.isfinite(table_surface_z_w)
    finite &= norm[:, 0] > 1.0e-12
    return torch.where(finite, clearance, torch.full_like(clearance, -torch.inf))


def hull_table_clearance(
    object_pose_w: torch.Tensor,
    table_surface_z_w: torch.Tensor,
    catalog,
) -> torch.Tensor:
    """Lowest point of each environment's dataset object above a horizontal table.

    ``catalog`` is the scene's :class:`ObjectCatalog`; its convex-hull vertices give the exact support function of
    the union of the object's convex collision pieces. Invalid poses return negative infinity, like the box version.
    """
    if object_pose_w.ndim != 2 or object_pose_w.shape[-1] != 7:
        raise ValueError("object_pose_w must have shape (N, 7).")
    if table_surface_z_w.shape != object_pose_w.shape[:1]:
        raise ValueError("table_surface_z_w must have shape (N,).")
    norm = torch.linalg.vector_norm(object_pose_w[:, 3:7], dim=-1)
    clearance = (
        object_pose_w[:, 2]
        + catalog.lowest_point_offset(object_pose_w[:, 3:7]).to(object_pose_w.dtype)
        - table_surface_z_w
    )
    finite = torch.isfinite(object_pose_w).all(-1) & torch.isfinite(table_surface_z_w) & (norm > 1.0e-12)
    return torch.where(finite & torch.isfinite(clearance), clearance, torch.full_like(clearance, -torch.inf))


def object_table_force_magnitude(force_matrix_w: torch.Tensor) -> torch.Tensor:
    """Read the dedicated one-Table/one-Object reporter without cancellation."""
    if force_matrix_w.ndim != 4 or force_matrix_w.shape[1:] != (1, 1, 3):
        raise ValueError("Table/Object force_matrix_w must have shape (N, 1, 1, 3).")
    force = torch.linalg.vector_norm(force_matrix_w[:, 0, 0], dim=-1)
    return torch.nan_to_num(force, nan=torch.inf, posinf=torch.inf, neginf=torch.inf)


def object_table_recovery_costs(
    clearance_m: torch.Tensor,
    contact_force_n: torch.Tensor,
    *,
    clearance_floor_m: float,
    possession_finger_force_n: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounded continuous clearance deficit and contact duration/force costs.

    The caller activates these only after the irreversible prelift handoff.
    Contact costs one duration unit plus a smooth excess-force term in [0, 1].
    Thus a grazing/weight-bearing touch is penalized without ending recovery.
    """
    deficit = ((clearance_floor_m - clearance_m) / clearance_floor_m).clamp(0.0, 1.0)
    deficit = torch.nan_to_num(deficit, nan=1.0, posinf=1.0, neginf=1.0)
    contact = contact_force_n > possession_finger_force_n
    excess = (contact_force_n - possession_finger_force_n).clamp_min(0.0)
    force_cost = 1.0 - possession_finger_force_n / (excess + possession_finger_force_n)
    force_cost = torch.nan_to_num(force_cost, nan=1.0, posinf=1.0, neginf=1.0)
    return deficit, contact.to(deficit.dtype) * (1.0 + force_cost)

