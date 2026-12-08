"""A0's pad reach distances (the user 11-30, "A0 的专门引导 没问题"; logs/analysis/two_ladder_20261130, Codex round 4;
best_progress.py's pad reach quantities, paid while A0 is the step-start row): each finger's distal pad's distance to
the nearest object surface, pose-independent.

The surface is the object's convex hull (the scene catalog's hull vertices, object_catalog.ObjectCatalog.hull_points:
the exact support of the union of its convex collision pieces; its facets' planes n . x + c <= 0 inside, from
scipy.spatial.ConvexHull at the setup), the distance of a point x in the object frame d(x) = max(0, max_f n_f . x + c_f)
- the facets' plane bound: exact where the nearest hull point lies inside a facet, a lower bound at its edges and
vertices, 0 inside the hull (a concave pocket counts as filled). Each pad's point is a point of its elastomer body's
palmar surface (pad_points: the palmar triangle centroid nearest the area-weighted centre of the reviewed palmar faces,
core/sensing/palmar_contacts' annotation; on a 2 mm contact it caught 63 % of the exp2 loaded-pad samples, the DP ball
centre 5.9 %, Codex round 4), and a pad carrying the possession threshold of accepted object load at the boundary tick
(PalmarContactTracker.pad_contacts) is at distance 0. One Warp launch per control step (_pad_distance; its torch
reference pad_distance_reference, bit for bit on the CPU), no host synchronisation. A pose is validated before its
quaternion is normalised (Codex review of 7e296ca9, #6: Warp's normalize maps a NaN or zero quaternion to the
identity): a non-finite position or quaternion, or a zero-length quaternion, of the object or a pad's body gives NaN
(no payment, best_progress.py). Until 11-30 the same hull distance of the palm and the fingertip balls (layout R's arm
R, the straight-line object reach).
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
OBJECT_REACH_RULE = {
    "surface": "the_objects_convex_hull_facet_planes_max_over_facets_of_n_dot_x_plus_c_clamped_at_0",
    "pads": ("each_fingers_elastomer_palmar_triangle_centroid_nearest_the_area_weighted_palmar_centre_0_where_the_pad_"
             "carries_the_possession_threshold"),
}


def pad_points() -> tuple[tuple[str, ...], np.ndarray]:
    """The five pads' bodies (right_<finger>_elastomer) and their points (5, 3) float32 in the body frames: per pad the
    centroid of the reviewed palmar triangle nearest the area-weighted centre of its palmar triangles' centroids."""
    from manipulation.tasks.functional_grasping.core.sensing.palmar_contacts import PALMAR, load_annotation_geometry

    geometry = load_annotation_geometry()
    mesh_of = {body.body_name: body.mesh for body in geometry.bodies}
    names = tuple(f"right_{finger}_elastomer" for finger in FINGERS)
    points = []
    for name in names:
        start, count = geometry.mesh_ranges[mesh_of[name]]
        triangles = geometry.triangles[start:start + count].astype(np.float64)
        triangles = triangles[geometry.labels[start:start + count] == PALMAR]
        if not len(triangles):
            raise ValueError(f"The pad {name} has no reviewed palmar face.")
        centroids = triangles.mean(1)
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=-1)
        centre = np.average(centroids, axis=0, weights=areas)
        points.append(centroids[np.argmin(np.linalg.norm(centroids - centre, axis=-1))])
    return names, np.asarray(points, dtype=np.float32)


@wp.func
def _pose_valid(position: wp.vec3, rotation: wp.quat):
    """A raw pose the distance may use: a finite position and a finite quaternion of non-zero length (Warp's
    normalize returns the identity at length 0 or NaN)."""
    return wp.isfinite(position) and wp.isfinite(rotation) and wp.length(rotation) > 0.0


@wp.kernel
def _pad_distance(body_pose: wp.array3d(dtype=float), pad_body: wp.array(dtype=int),
                  pad_point: wp.array(dtype=wp.vec3), object_pose: wp.array2d(dtype=float),
                  env_row: wp.array(dtype=int), planes: wp.array3d(dtype=float), plane_count: wp.array(dtype=int),
                  loaded: wp.array2d(dtype=wp.bool), h: wp.array(dtype=wp.int64), delta_h: wp.array(dtype=wp.int64),
                  out: wp.array2d(dtype=float)):
    """pad_distance_reference per environment (its docstring); only where A0 is the step-start row (h - delta_h = 0,
    the ledger's gate; NaN elsewhere: no payment, the records stay - Codex round 5)."""
    n = wp.tid()
    if h[n] - delta_h[n] != wp.int64(0):
        for k in range(5):
            out[n, k] = float(wp.nan)
        return
    op = wp.vec3(object_pose[n, 0], object_pose[n, 1], object_pose[n, 2])
    oq = wp.quat(object_pose[n, 3], object_pose[n, 4], object_pose[n, 5], object_pose[n, 6])
    object_valid = _pose_valid(op, oq)
    oq = wp.normalize(oq)
    row = env_row[n]
    for k in range(5):
        body = pad_body[k]
        bp = wp.vec3(body_pose[n, body, 0], body_pose[n, body, 1], body_pose[n, body, 2])
        bq = wp.quat(body_pose[n, body, 3], body_pose[n, body, 4], body_pose[n, body, 5], body_pose[n, body, 6])
        valid = object_valid and _pose_valid(bp, bq)
        bq = wp.normalize(bq)
        x = wp.quat_rotate_inv(oq, bp + wp.quat_rotate(bq, pad_point[k]) - op)
        distance = float(wp.nan)
        if row >= 0 and valid and wp.isfinite(x[0]) and wp.isfinite(x[1]) and wp.isfinite(x[2]):
            if loaded[n, k]:
                distance = float(0.0)
            else:
                best = float(-1.0e30)
                for f in range(plane_count[row]):
                    value = (planes[row, f, 0] * x[0] + planes[row, f, 1] * x[1] + planes[row, f, 2] * x[2]
                             + planes[row, f, 3])
                    best = wp.max(best, value)
                distance = wp.max(best, 0.0)
        out[n, k] = distance


def hull_planes(points: np.ndarray) -> np.ndarray:
    """(F, 4) float32 the convex hull's facet planes (n, c), n outward unit, n . x + c <= 0 inside, of ``points`` (V, 3)
    in the object frame."""
    from scipy.spatial import ConvexHull

    return np.asarray(ConvexHull(np.asarray(points, dtype=np.float64)).equations, dtype=np.float32)


class ObjectReach:
    """The five pads' hull distances (N, 5) [m] of every environment, one launch per call."""

    def __init__(self, tracker) -> None:
        catalog = tracker._object_catalog
        if catalog is None:
            raise RuntimeError("A0's pad reach needs the scene's dataset-object catalog (its convex hulls).")
        device = tracker.ladder.h.device
        self.device = device
        slots = tuple(getattr(catalog, "active_slots", range(len(catalog.hull_sizes))))
        tables = [hull_planes(catalog.hull_points(k).detach().cpu().numpy()) for k in slots]
        faces = max(len(table) for table in tables)
        planes = np.zeros((len(tables), faces, 4), dtype=np.float32)
        for row, table in enumerate(tables):
            planes[row, :len(table)] = table
        self.planes = torch.from_numpy(planes).to(device)
        self.plane_count = torch.tensor([len(table) for table in tables], dtype=torch.int32, device=device)
        lookup = torch.full((int(max(slots)) + 1,), -1, dtype=torch.int32)
        lookup[torch.tensor(slots, dtype=torch.long)] = torch.arange(len(slots), dtype=torch.int32)
        self.env_row = lookup[catalog.env_object_index.cpu().long()].to(device).contiguous()
        names, points = pad_points()
        bodies = list(tracker._robot.body_names)
        self.pad_body = torch.tensor([bodies.index(name) for name in names], dtype=torch.int32, device=device)
        self.pad_point = torch.from_numpy(points).to(device).contiguous()
        self.out = torch.full((tracker.ladder.h.shape[0], 5), float("nan"), dtype=torch.float32, device=device)

    def __call__(self, body_pose: torch.Tensor, object_pose: torch.Tensor, loaded: torch.Tensor, h: torch.Tensor,
                 delta_h: torch.Tensor) -> torch.Tensor:
        """``body_pose`` (N, B, 7) the robot's body link poses, ``object_pose`` (N, 7) the object's root pose (world,
        quaternions xyzw), ``loaded`` (N, 5) the pads carrying the threshold, ``h`` / ``delta_h`` (N,) the ladder's h and
        its latest change: (N, 5) thumb .. pinky's distance [m] where A0 is the step-start row, NaN elsewhere."""
        wp.launch(_pad_distance, dim=self.out.shape[0],
                  inputs=[wp.from_torch(body_pose.contiguous()), wp.from_torch(self.pad_body),
                          wp.from_torch(self.pad_point, dtype=wp.vec3), wp.from_torch(object_pose.contiguous()),
                          wp.from_torch(self.env_row), wp.from_torch(self.planes), wp.from_torch(self.plane_count),
                          wp.from_torch(loaded.contiguous()), wp.from_torch(h), wp.from_torch(delta_h)],
                  outputs=[wp.from_torch(self.out)], device=str(self.device),
                  stream=wp.stream_from_torch(self.device) if self.device.type == "cuda" else None)
        return self.out


def pad_distance_reference(points_object: torch.Tensor, row: torch.Tensor, planes: torch.Tensor,
                           plane_count: torch.Tensor, loaded: torch.Tensor) -> torch.Tensor:
    """(N, P) the hull distance of points ``points_object`` (N, P, 3) given in their objects' frames, ``row`` (N,) each
    environment's planes row (-1: NaN), ``planes`` (O, F, 4), ``plane_count`` (O,): max(0, max_f n . x + c) over the
    row's facets (the kernel's arithmetic, for the tests), 0 where ``loaded`` (N, P) and the point is finite."""
    safe = row.clamp_min(0).long()
    table = planes[safe]                                                                    # (N, F, 4)
    value = (table[:, None, :, 0] * points_object[..., 0:1] + table[:, None, :, 1] * points_object[..., 1:2]
             + table[:, None, :, 2] * points_object[..., 2:3] + table[:, None, :, 3])         # (N, P, F)
    used = torch.arange(planes.shape[1], device=planes.device)[None, :] < plane_count[safe][:, None]
    value = torch.where(used[:, None, :], value, torch.full_like(value, -1.0e30))
    distance = torch.where(loaded, 0.0, value.amax(-1).clamp_min(0.0))
    finite = torch.isfinite(points_object).all(-1) & (row >= 0)[:, None]
    return torch.where(finite, distance, torch.full_like(distance, float("nan")))


__all__ = ["OBJECT_REACH_RULE", "ObjectReach", "hull_planes", "pad_distance_reference", "pad_points"]
