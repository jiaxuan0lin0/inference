"""The five distal pads' points: each finger's pad point is a point of its reviewed palmar pad surface in its DP body's
frame (pad_points: the point of the surface closest to its area-weighted centroid - triangulation-independent since the
Newton port, 12-18). A0's pad reach distances (stages/adjustontable/object_reach.py) and the pad Jacobian
(core/control/pad_jacobian.py) read them; moved here from object_reach (12-20) so core does not import a stage."""

from __future__ import annotations

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PAD_SITE_TIE_M = 1.0e-9
"""Closest points within this distance of the nearest one are ties; tied points farther apart than it are distinct [m].
(The five pads' runner-up faces are >= 29 um farther.)"""


def pad_site(triangles: np.ndarray) -> np.ndarray:
    """A pad's point (3,) float64 on its palmar surface ``triangles`` (m, 3, 3) [m]: the point of that surface (the
    triangles taken as one surface) closest to the surface's area-weighted centroid - a property of the surface, the
    same for any triangulation of it. Distinct points at the same distance (a surface symmetric about its centroid) have
    no such point and fail: the face order would pick one."""
    from manipulation.tasks.functional_grasping.core.mdp.reference_patches import closest_points

    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=-1)
    distances, closest = closest_points(np.average(triangles.mean(1), axis=0, weights=areas), triangles)
    nearest = closest[distances <= distances.min() + PAD_SITE_TIE_M]
    if np.linalg.norm(nearest - nearest[0], axis=-1).max() > PAD_SITE_TIE_M:
        raise ValueError("The pad surface has distinct closest points to its centroid; its site is not defined.")
    return nearest[0]


def pad_points() -> tuple[tuple[str, ...], np.ndarray]:
    """The five pads' carrier bodies (right_<finger>_DP) and their points (5, 3) float32 in the DP frames: per pad the
    pad_site of its reviewed palmar faces."""
    from manipulation.tasks.functional_grasping.core.sensing.palmar_contacts import PALMAR, load_annotation_geometry

    geometry = load_annotation_geometry()
    mesh_of = {body.body_name: body.mesh for body in geometry.bodies if body.surface == "pad"}
    names = tuple(f"right_{finger}_DP" for finger in FINGERS)
    points = []
    for name in names:
        start, count = geometry.mesh_ranges[mesh_of[name]]
        triangles = geometry.triangles[start:start + count].astype(np.float64)
        triangles = triangles[geometry.labels[start:start + count] == PALMAR]
        if not len(triangles):
            raise ValueError(f"The pad {name} has no reviewed palmar face.")
        points.append(pad_site(triangles))
    return names, np.asarray(points, dtype=np.float32)


__all__ = ["FINGERS", "PAD_SITE_TIE_M", "pad_points", "pad_site"]
