'Prospective closure guidance g_near (the place search\'s arm L1; user 10-16 "可以" after gpt-6-astra round 25,\nlogs/training/place_search_20261014/codex_place; CPU prototype scripts/g_near.py there).\n\nAlong the paths on which RL itself certified the staplers, the residual score g of mdp/force_closure.py stays flat\n(0.11-0.22) until the opposing digit lands and then jumps to ~0.99: no gradient for the digit\'s approach. g_near\nscores the CURRENT configuration with its nearby, not yet touching, hand surfaces as discounted virtual contacts:\n\n    a_pv = exp(-d / L) max(0, n_h . e)^2 max(0, -n_h . n_o)^2,   e = (q - p) / d,\n\nfor a hand surface element p (outward normal n_h; finger inner and side faces, the palm\'s grasping face) and an object\nsurface sample q (outward normal n_o) within PROSPECTIVE_RADIUS_M. Per part (thumb..pinky, palm) the best pair of every\nobject surface patch is a candidate; per object-normal bin (the six box directions of the object frame) the\nPROSPECTIVE_PER_BIN best, then the PROSPECTIVE_PER_PART best of those that pass two checks become virtual contacts (the\nsample, pushed along -n_o): not a duplicate of a real contact (within PROSPECTIVE_DUPLICATE_M with a push within 30 deg)\nand an approach segment p -> q whose middle (PROSPECTIVE_SEGMENT) does not pass more than PROSPECTIVE_OCCLUSION_M inside\nany convex piece of the object (an exact segment / convex-piece clip). The virtual primitives (force_closure\'s pyramid\nwrenches) enter scaled by a_pv next to the real ones of the step\'s certificate; FISTA solves the 12 axis combinations\nwith the real coefficients non-negative and each part\'s virtual coefficients in {a >= 0, sum a <= 1} per axis (its\nbudget, a Euclidean projection), the virtual regularization on the force a_pv * a; the real coefficients start from the\ncertificate\'s own. Per axis d = min(d_real, d_aug) and\n\n    g_near = 1 - mean_j min(1, d_j)   in [g, 1],\n\nonly for an environment that has a real accepted contact (otherwise g_near = g) and is active (the potential\'s closure\nactivation can be non-zero there; elsewhere g_near = g, never a stale value). The real certificate q_FC is untouched: its\ncoefficients are solved separately (mdp/force_closure.ClosureCertificate). g_near is guidance, not a proof that the\nvirtual contacts are jointly reachable.\n'

from __future__ import annotations


import math
from pathlib import Path

import numpy as np
import torch
import warp as wp

from manipulation.tasks.functional_grasping.stages.pose_search.search import PLACE_PARTS, load_hand_collision_hulls
from manipulation.tasks.functional_grasping.stages.pose_search.force_closure import FC_EDGES, FC_REGULARIZATION, _momentum_factors, primitive_wrenches
from manipulation.tasks.functional_grasping.core.sensing.palmar_contacts import PALMAR, SIDE, load_annotation_geometry

wp.init()

PROSPECTIVE_LENGTH_M = 0.03
PROSPECTIVE_RADIUS_M = 0.12
PROSPECTIVE_WEIGHT_MIN = 1.0e-3
PROSPECTIVE_PER_PART = 8
PROSPECTIVE_PER_BIN = 3
PROSPECTIVE_PATCHES = 256
PROSPECTIVE_BODY_ELEMENTS = 6
PROSPECTIVE_PALM_ELEMENTS = 24
PROSPECTIVE_PALM_FACE_COS = 0.9
PROSPECTIVE_DUPLICATE_M = 0.003
PROSPECTIVE_DUPLICATE_COS = math.cos(math.radians(30.0))
PROSPECTIVE_OCCLUSION_M = 0.001
PROSPECTIVE_SEGMENT = (0.2, 0.8)
PROSPECTIVE_ITERATIONS = 200
# A surface sample takes the normal of the nearest face of a convex piece it lies within this far outside of.
PROSPECTIVE_NORMAL_PIECE_M = 0.002
PROSPECTIVE_BINS = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]], dtype=np.float64)

# The checkpoint record of the guidance (agents/checkpoint_runner.py).
PROSPECTIVE_GUIDANCE_CONTRACT = {
    "kind": 'prospective_soft_cone',
    "length_m": PROSPECTIVE_LENGTH_M, "radius_m": PROSPECTIVE_RADIUS_M, "weight_min": PROSPECTIVE_WEIGHT_MIN,
    "per_part": PROSPECTIVE_PER_PART, "per_bin": PROSPECTIVE_PER_BIN, "patches": PROSPECTIVE_PATCHES,
    "body_elements": PROSPECTIVE_BODY_ELEMENTS, "palm_elements": PROSPECTIVE_PALM_ELEMENTS,
    "duplicate_m": PROSPECTIVE_DUPLICATE_M, "duplicate_deg": 30.0, "occlusion_m": PROSPECTIVE_OCCLUSION_M,
    "segment": list(PROSPECTIVE_SEGMENT), "iterations": PROSPECTIVE_ITERATIONS,
    "budget": 'per_part_per_axis_simplex', "fallback": 'real_residual_minimum',
    "requires": 'a_real_accepted_contact', "elements": 'annotation_inner_side_faces_and_palm_plus_x_face',
    "object_samples": 'catalog_surface_points_piece_normals',
}


# ----------------------------------------------------------------------------------------------- static geometry
def _farthest_points(points: np.ndarray, count: int, start: int) -> np.ndarray:
    """Indices of ``count`` points by farthest-point sampling from ``start`` (deterministic)."""
    chosen = [int(start)]
    distance = np.linalg.norm(points - points[start], axis=1)
    while len(chosen) < min(count, len(points)):
        index = int(np.argmax(distance))
        chosen.append(index)
        distance = np.minimum(distance, np.linalg.norm(points - points[index], axis=1))
    return np.asarray(chosen, dtype=np.int64)


def prospective_hand_elements(body_names, palm_body_name: str) -> dict[str, np.ndarray]:
    """The hand's surface elements by part (PLACE_PARTS order): per finger collision body PROSPECTIVE_BODY_ELEMENTS of its
    reviewed inner and side face centroids with their outward normals (farthest-point sampling from the face nearest
    their mean), and PROSPECTIVE_PALM_ELEMENTS points of the palm's grasping face (its cooked hull's facets facing +x, the
    palm acceptance direction of mdp/closure_contacts.py) with normal +x, all in their bodies' frames. Returns ``body``
    (H,) articulation body indices, ``part`` (H,), ``point`` (H, 3), ``normal`` (H, 3) and ``part_start`` (P + 1,)."""
    from scipy.spatial import ConvexHull

    names = list(body_names)
    annotation = load_annotation_geometry()
    rows = []
    for body in annotation.bodies:
        start, count = annotation.mesh_ranges[body.mesh]
        labels = annotation.labels[start:start + count]
        keep = (labels == PALMAR) | (labels == SIDE)
        centroids = annotation.triangles[start:start + count][keep].mean(axis=1).astype(np.float64)
        normals = annotation.normals[start:start + count][keep].astype(np.float64)
        first = int(np.argmin(np.linalg.norm(centroids - centroids.mean(axis=0), axis=1)))
        for index in _farthest_points(centroids, PROSPECTIVE_BODY_ELEMENTS, first):
            rows.append((body.finger_index, names.index(body.body_name), centroids[index], normals[index]))
    hull = load_hand_collision_hulls()[palm_body_name]
    convex = ConvexHull(hull)
    grid = [(u / 9.0, v / 9.0) for u in range(10) for v in range(10) if u + v <= 9]
    samples = []
    for simplex, equation in zip(convex.simplices, convex.equations):
        if equation[0] >= PROSPECTIVE_PALM_FACE_COS:
            a, b, c = hull[simplex]
            samples.extend(a + u * (b - a) + v * (c - a) for u, v in grid)
    if not samples:
        raise ValueError("The palm hull has no grasping face facing +x.")
    samples = np.asarray(samples)
    first = int(np.argmin(np.linalg.norm(samples - samples.mean(axis=0), axis=1)))
    palm = names.index(palm_body_name)
    for index in _farthest_points(samples, PROSPECTIVE_PALM_ELEMENTS, first):
        rows.append((len(PLACE_PARTS) - 1, palm, samples[index], np.array([1.0, 0.0, 0.0])))
    rows.sort(key=lambda row: row[0])
    part = np.array([row[0] for row in rows], dtype=np.int32)
    part_start = np.searchsorted(part, np.arange(len(PLACE_PARTS) + 1)).astype(np.int32)
    return {"body": np.array([row[1] for row in rows], dtype=np.int64), "part": part,
            "point": np.stack([row[2] for row in rows]).astype(np.float32),
            "normal": np.stack([row[3] / np.linalg.norm(row[3]) for row in rows]).astype(np.float32),
            "part_start": part_start}


def _piece_planes(piece_points: np.ndarray, piece_sizes: np.ndarray) -> list[np.ndarray]:
    """Each convex piece's distinct face planes (n, d) with n.x + d <= 0 inside, unit n."""
    from scipy.spatial import ConvexHull

    planes, start = [], 0
    for size in piece_sizes:
        equations = ConvexHull(piece_points[start:start + int(size)]).equations
        start += int(size)
        unique = np.unique(np.round(equations, 7), axis=0)
        planes.append(unique)
    return planes


def _surface_normals(surface: np.ndarray, planes: list[np.ndarray]) -> np.ndarray:
    """Outward normals of surface samples: the nearest face plane among the pieces the sample lies within
    PROSPECTIVE_NORMAL_PIECE_M of (else the piece it is least outside of)."""
    normals = np.zeros_like(surface)
    best_distance = np.full(len(surface), np.inf)
    least_outside = np.full(len(surface), np.inf)
    fallback = np.zeros_like(surface)
    for piece in planes:
        signed = surface @ piece[:, :3].T + piece[:, 3]
        outside = signed.max(axis=1)
        nearest = np.argmax(signed, axis=1)
        within = outside <= PROSPECTIVE_NORMAL_PIECE_M
        better = within & (np.abs(outside) < best_distance)
        normals[better] = piece[nearest[better], :3]
        best_distance[better] = np.abs(outside[better])
        closer = outside < least_outside
        fallback[closer] = piece[nearest[closer], :3]
        least_outside[closer] = outside[closer]
    missing = ~np.isfinite(best_distance)
    normals[missing] = fallback[missing]
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def prospective_object_geometry(geometry_paths) -> dict[str, np.ndarray]:
    """Every object's surface samples (its catalog cloud, object frame) sorted by patch - PROSPECTIVE_PATCHES Voronoi
    cells of farthest-point seeds - with their outward normals and normal bins, each patch's sample range, and the
    distinct face planes of its convex pieces. Concatenated over the objects: ``sample_point`` (S, 3), ``sample_normal``
    (S, 3), ``sample_bin`` (S,), ``patch_start`` / ``patch_count`` (K, PATCHES), ``planes`` (L, 4),
    ``piece_plane_start`` / ``piece_plane_count`` (K, Pmax), ``piece_count`` (K,)."""
    points, normals, bins, patch_start, patch_count, all_planes, starts, counts, pieces = [], [], [], [], [], [], [], [], []
    sample_offset, plane_offset = 0, 0
    loaded = []
    for path in geometry_paths:
        with np.load(Path(path)) as geometry:
            loaded.append((np.asarray(geometry["surface_points_m"], dtype=np.float64),
                           np.asarray(geometry["piece_points_m"], dtype=np.float64),
                           np.asarray(geometry["piece_sizes"])))
    max_pieces = max(len(sizes) for _, _, sizes in loaded)
    for surface, piece_points, piece_sizes in loaded:
        planes = _piece_planes(piece_points, piece_sizes)
        normal = _surface_normals(surface, planes)
        seeds = _farthest_points(surface, PROSPECTIVE_PATCHES, 0)
        if len(seeds) < PROSPECTIVE_PATCHES:
            raise ValueError("An object needs at least PROSPECTIVE_PATCHES surface samples.")
        owner = np.argmin(np.linalg.norm(surface[:, None] - surface[seeds][None], axis=-1), axis=1)
        order = np.argsort(owner, kind="stable")
        owner = owner[order]
        points.append(surface[order])
        normals.append(normal[order])
        bins.append(np.argmax(normal[order] @ PROSPECTIVE_BINS.T, axis=1))
        first = np.searchsorted(owner, np.arange(PROSPECTIVE_PATCHES))
        patch_start.append(first + sample_offset)
        patch_count.append(np.diff(np.append(first, len(owner))))
        sample_offset += len(surface)
        piece_start = np.zeros(max_pieces, dtype=np.int64)
        piece_count = np.zeros(max_pieces, dtype=np.int64)
        for k, piece in enumerate(planes):
            piece_start[k], piece_count[k] = plane_offset, len(piece)
            all_planes.append(piece)
            plane_offset += len(piece)
        starts.append(piece_start)
        counts.append(piece_count)
        pieces.append(len(planes))
    return {"sample_point": np.concatenate(points).astype(np.float32),
            "sample_normal": np.concatenate(normals).astype(np.float32),
            "sample_bin": np.concatenate(bins).astype(np.int32),
            "patch_start": np.stack(patch_start).astype(np.int32), "patch_count": np.stack(patch_count).astype(np.int32),
            "planes": np.concatenate(all_planes).astype(np.float32),
            "piece_plane_start": np.stack(starts).astype(np.int32), "piece_plane_count": np.stack(counts).astype(np.int32),
            "piece_count": np.array(pieces, dtype=np.int32)}


# ----------------------------------------------------------------------------------------------- kernels
@wp.kernel(enable_backward=False)
def _patch_best(element_point: wp.array2d(dtype=wp.vec3), element_normal: wp.array2d(dtype=wp.vec3),
                part_start: wp.array(dtype=wp.int32), env_object: wp.array(dtype=wp.int32),
                active: wp.array(dtype=wp.int32), sample_point: wp.array(dtype=wp.vec3),
                sample_normal: wp.array(dtype=wp.vec3), patch_start: wp.array2d(dtype=wp.int32),
                patch_count: wp.array2d(dtype=wp.int32), length: float, radius: float,
                best_weight: wp.array3d(dtype=wp.float32), best_element: wp.array3d(dtype=wp.int32),
                best_sample: wp.array3d(dtype=wp.int32)):
    """One thread per (environment, part, patch): the patch's best pair weight with one of the part's elements."""
    e, part, patch = wp.tid()
    best = float(0.0)
    element = int(-1)
    sample = int(-1)
    if active[e] != 0:
        k = env_object[e]
        first = patch_start[k, patch]
        last = first + patch_count[k, patch]
        for i in range(part_start[part], part_start[part + 1]):
            p = element_point[e, i]
            n = element_normal[e, i]
            for s in range(first, last):
                v = sample_point[s] - p
                d = wp.length(v)
                if d > 1.0e-6 and d <= radius:
                    a = wp.dot(n, v) / d
                    b = -wp.dot(sample_normal[s], n)
                    if a > 0.0 and b > 0.0:
                        w = wp.exp(-d / length) * a * a * b * b
                        if w > best:
                            best = w
                            element = i
                            sample = s
    best_weight[e, part, patch] = best
    best_element[e, part, patch] = element
    best_sample[e, part, patch] = sample


@wp.func
def _occluded(a: wp.vec3, q: wp.vec3, k: int, piece_count: wp.array(dtype=wp.int32),
              piece_plane_start: wp.array2d(dtype=wp.int32), piece_plane_count: wp.array2d(dtype=wp.int32),
              planes: wp.array(dtype=wp.vec4), depth: float, t_low: float, t_high: float):
    """Whether the segment a + t (q - a), t in [t_low, t_high], passes more than ``depth`` inside a convex piece of
    object k: the exact clip of the segment against each piece's shrunk half-spaces."""
    direction = q - a
    blocked = int(0)
    for piece in range(piece_count[k]):
        if blocked == 0:
            t0 = float(t_low)
            t1 = float(t_high)
            inside = int(1)
            first = piece_plane_start[k, piece]
            for index in range(first, first + piece_plane_count[k, piece]):
                if inside == 1:
                    plane = planes[index]
                    normal = wp.vec3(plane[0], plane[1], plane[2])
                    f0 = wp.dot(normal, a) + plane[3] + depth
                    slope = wp.dot(normal, direction)
                    if wp.abs(slope) < 1.0e-12:
                        if f0 > 0.0:
                            inside = 0
                    else:
                        cut = -f0 / slope
                        if slope > 0.0:
                            t1 = wp.min(t1, cut)
                        else:
                            t0 = wp.max(t0, cut)
                        if t0 >= t1:
                            inside = 0
            if inside == 1 and t0 < t1:
                blocked = 1
    return blocked


@wp.kernel(enable_backward=False)
def _select(best_weight: wp.array3d(dtype=wp.float32), best_element: wp.array3d(dtype=wp.int32),
            best_sample: wp.array3d(dtype=wp.int32), sample_bin: wp.array(dtype=wp.int32),
            element_point: wp.array2d(dtype=wp.vec3), sample_point: wp.array(dtype=wp.vec3),
            sample_normal: wp.array(dtype=wp.vec3), env_object: wp.array(dtype=wp.int32),
            active: wp.array(dtype=wp.int32), com: wp.array(dtype=wp.vec3),
            real_point: wp.array2d(dtype=wp.vec3), real_normal: wp.array2d(dtype=wp.vec3),
            real_valid: wp.array2d(dtype=wp.int32), piece_count: wp.array(dtype=wp.int32),
            piece_plane_start: wp.array2d(dtype=wp.int32), piece_plane_count: wp.array2d(dtype=wp.int32),
            planes: wp.array(dtype=wp.vec4), weight_min: float, duplicate_m: float, duplicate_cos: float,
            depth: float, t_low: float, t_high: float, per_bin: int, per_part: int,
            pool_weight: wp.array3d(dtype=wp.float32), pool_patch: wp.array3d(dtype=wp.int32),
            virtual_point: wp.array2d(dtype=wp.vec3), virtual_normal: wp.array2d(dtype=wp.vec3),
            virtual_weight: wp.array2d(dtype=wp.float32), virtual_valid: wp.array2d(dtype=wp.int32)):
    """One thread per (environment, part): the per-bin best patches, then the part's virtual contacts in descending
    weight among those that are not duplicates of a real contact and whose approach is not occluded."""
    e, part = wp.tid()
    slots = 6 * per_bin
    for c in range(slots):
        pool_weight[e, part, c] = 0.0
        pool_patch[e, part, c] = -1
    for r in range(per_part):
        index = part * per_part + r
        virtual_valid[e, index] = 0
        virtual_weight[e, index] = 0.0
        virtual_point[e, index] = wp.vec3(0.0, 0.0, 0.0)
        virtual_normal[e, index] = wp.vec3(1.0, 0.0, 0.0)
    if active[e] != 0:
        for patch in range(best_weight.shape[2]):
            w = best_weight[e, part, patch]
            if w > weight_min:
                base = sample_bin[best_sample[e, part, patch]] * per_bin
                position = int(-1)
                for r in range(per_bin):
                    if position < 0 and w > pool_weight[e, part, base + r]:
                        position = r
                if position >= 0:
                    r = per_bin - 1
                    while r > position:
                        pool_weight[e, part, base + r] = pool_weight[e, part, base + r - 1]
                        pool_patch[e, part, base + r] = pool_patch[e, part, base + r - 1]
                        r = r - 1
                    pool_weight[e, part, base + position] = w
                    pool_patch[e, part, base + position] = patch
        k = env_object[e]
        accepted = int(0)
        for _ in range(slots):
            chosen = int(-1)
            weight = float(0.0)
            for c in range(slots):
                if pool_weight[e, part, c] > weight:
                    weight = pool_weight[e, part, c]
                    chosen = c
            if chosen >= 0 and accepted < per_part:
                patch = pool_patch[e, part, chosen]
                pool_weight[e, part, chosen] = 0.0
                s = best_sample[e, part, patch]
                q = sample_point[s]
                inward = -sample_normal[s]
                q_com = q - com[e]
                keep = int(1)
                for r in range(real_point.shape[1]):
                    if keep == 1 and real_valid[e, r] != 0:
                        if wp.length(real_point[e, r] - q_com) < duplicate_m and wp.dot(real_normal[e, r], inward) > duplicate_cos:
                            keep = 0
                if keep == 1:
                    a = element_point[e, best_element[e, part, patch]]
                    if _occluded(a, q, k, piece_count, piece_plane_start, piece_plane_count, planes, depth, t_low,
                                 t_high) != 0:
                        keep = 0
                if keep == 1:
                    index = part * per_part + accepted
                    virtual_point[e, index] = q_com
                    virtual_normal[e, index] = inward
                    virtual_weight[e, index] = weight
                    virtual_valid[e, index] = 1
                    accepted = accepted + 1


@wp.kernel(enable_backward=False)
def _budget_fista(wrenches: wp.array3d(dtype=wp.float32), keep: wp.array2d(dtype=wp.float32),
                  regularization: wp.array2d(dtype=wp.float32), step: wp.array(dtype=wp.float32),
                  factors: wp.array(dtype=wp.float32), active: wp.array(dtype=wp.int32), real_count: int,
                  group_size: int, groups: int, lam: wp.array2d(dtype=wp.float32),
                  previous: wp.array2d(dtype=wp.float32), moved: wp.array2d(dtype=wp.float32),
                  distance: wp.array(dtype=wp.float32)):
    """One thread per (environment, axis wrench) t = 12 e + j: force_closure's FISTA with the virtual primitives' groups
    projected on their budgets {a >= 0, sum a <= 1} (Michelot's algorithm) after each step; ``distance`` |W lambda - b_j|
    at the end (1 for an inactive environment). Primitive-major arrays: wrenches (M, 6, E), keep and regularization
    (M, E), lam and previous (M, 12 E), moved (M - real_count, 12 E)."""
    t = wp.tid()
    e = t // 12
    j = t - 12 * e
    if active[e] == 0:
        distance[t] = 1.0
        return
    count = lam.shape[0]
    axis = j // 2
    sign = 1.0 - 2.0 * float(j - 2 * axis)
    size = step[e]
    reached = wp.vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for m in range(count):
        start = wp.max(lam[m, t], 0.0) * keep[m, e]
        lam[m, t] = start
        previous[m, t] = start
        column = wp.vector(wrenches[m, 0, e], wrenches[m, 1, e], wrenches[m, 2, e], wrenches[m, 3, e],
                           wrenches[m, 4, e], wrenches[m, 5, e])
        reached = reached + start * column
    reached_before = reached
    for k in range(factors.shape[0]):
        beta = factors[k]
        residual = (1.0 + beta) * reached - beta * reached_before
        following = wp.vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for m in range(count):
            current = lam[m, t]
            y = current + beta * (current - previous[m, t])
            column = wp.vector(wrenches[m, 0, e], wrenches[m, 1, e], wrenches[m, 2, e], wrenches[m, 3, e],
                               wrenches[m, 4, e], wrenches[m, 5, e])
            gradient = wp.dot(column, residual) - sign * column[axis] + regularization[m, e]
            value = y - size * gradient
            if m < real_count:
                updated = wp.max(value, 0.0) * keep[m, e]
                previous[m, t] = current
                lam[m, t] = updated
                following = following + updated * column
            else:
                if keep[m, e] > 0.0:
                    moved[m - real_count, t] = value
                else:
                    moved[m - real_count, t] = -1.0
        for g in range(groups):
            base = g * group_size
            total = float(0.0)
            positive = int(0)
            for i in range(group_size):
                value = moved[base + i, t]
                if value > 0.0:
                    total = total + value
                    positive = positive + 1
            theta = float(0.0)
            if total > 1.0:
                theta = (total - 1.0) / float(positive)
                changing = int(1)
                for _ in range(group_size):
                    if changing == 1:
                        above = float(0.0)
                        members = int(0)
                        for i in range(group_size):
                            value = moved[base + i, t]
                            if value > theta:
                                above = above + value
                                members = members + 1
                        if members == 0:
                            changing = 0
                        else:
                            candidate = (above - 1.0) / float(members)
                            if candidate <= theta + 1.0e-9:
                                changing = 0
                            else:
                                theta = candidate
            for i in range(group_size):
                m = real_count + base + i
                current = lam[m, t]
                updated = wp.max(moved[base + i, t] - theta, 0.0)
                previous[m, t] = current
                lam[m, t] = updated
                column = wp.vector(wrenches[m, 0, e], wrenches[m, 1, e], wrenches[m, 2, e], wrenches[m, 3, e],
                                   wrenches[m, 4, e], wrenches[m, 5, e])
                following = following + updated * column
        reached_before = reached
        reached = following
    total = float(0.0)
    for c in range(6):
        target = float(0.0)
        if c == axis:
            target = sign
        gap = reached[c] - target
        total = total + gap * gap
    distance[t] = wp.sqrt(total)


# ----------------------------------------------------------------------------------------------- the guidance
class ProspectiveClosure:
    """g_near for every environment of a dataset-object scene (module docstring): the static hand elements and object
    geometry on the device, and ``guidance`` per control step."""

    cuda_backend = "cooperative"

    def __init__(self, hand: dict[str, np.ndarray], objects: dict[str, np.ndarray], env_object_index: torch.Tensor,
                 device, *, iterations: int = PROSPECTIVE_ITERATIONS):
        """``hand`` as prospective_hand_elements returns it, ``objects`` as prospective_object_geometry,
        ``env_object_index`` (E,) each environment's object."""
        self.device = torch.device(device)
        tensor = lambda array, dtype=torch.float32: torch.as_tensor(array, dtype=dtype, device=self.device)  # noqa: E731
        self.element_body = tensor(hand["body"], torch.long)
        self.element_part = tensor(hand["part"], torch.int32)
        self.element_point = tensor(hand["point"])
        self.element_normal = tensor(hand["normal"])
        self.part_start = tensor(hand["part_start"], torch.int32)
        self.objects = {key: tensor(value, torch.int32 if value.dtype.kind in "iu" else torch.float32)
                        for key, value in objects.items()}
        self.env_object = env_object_index.to(device=self.device, dtype=torch.int32).contiguous()
        self.parts = len(PLACE_PARTS)
        self.virtual_count = self.parts * PROSPECTIVE_PER_PART
        self.factors = torch.tensor(_momentum_factors(int(iterations)), dtype=torch.float32, device=self.device)
        self.iterations = int(iterations)

    @classmethod
    def from_scene(cls, body_names, palm_body_name: str, geometry_paths, env_object_index: torch.Tensor, device,
                   **kwargs) -> ProspectiveClosure:
        """The guidance of a scene: the robot's body names and palm body, the catalog objects' geometry files."""
        active, local_index = env_object_index.unique(sorted=True, return_inverse=True)
        paths = [geometry_paths[k] for k in active.cpu().tolist()]
        return cls(prospective_hand_elements(body_names, palm_body_name), prospective_object_geometry(paths),
                   local_index, device, **kwargs)

    def _launch_device(self):
        return str(self.device)

    def candidates(self, body_pose_w: torch.Tensor, object_pose_w: torch.Tensor, com_b: torch.Tensor,
                   contacts: dict[str, torch.Tensor], active: torch.Tensor) -> dict[str, torch.Tensor]:
        """The virtual contacts of this step: ``point`` (E, V, 3) relative to the object's centre of mass and
        ``normal`` (E, V, 3) the push direction, both in the object frame, ``weight`` (E, V), ``valid`` (E, V);
        ``body_pose_w`` (E, B, 7) the robot's body poses, ``object_pose_w`` (E, 7) the object's link pose, ``com_b``
        (E, 3) its centre of mass in the link frame, ``contacts`` the closure reader's output of the tick (real points
        relative to the centre of mass, push normals, validity) and ``active`` (E,) the environments to score."""
        from isaaclab.utils.math import quat_apply, quat_apply_inverse

        n, h = body_pose_w.shape[0], self.element_point.shape[0]
        bodies = body_pose_w[:, self.element_body].to(torch.float32)
        rotation = bodies[..., 3:7]
        point_w = bodies[..., :3] + quat_apply(rotation.reshape(-1, 4), self.element_point.expand(n, h, 3).reshape(-1, 3)
                                               ).view(n, h, 3)
        normal_w = quat_apply(rotation.reshape(-1, 4), self.element_normal.expand(n, h, 3).reshape(-1, 3)).view(n, h, 3)
        frame = object_pose_w.to(torch.float32)
        rot = frame[:, None, 3:7].expand(n, h, 4).reshape(-1, 4)
        point = quat_apply_inverse(rot, (point_w - frame[:, None, :3]).reshape(-1, 3)).view(n, h, 3).contiguous()
        normal = quat_apply_inverse(rot, normal_w.reshape(-1, 3)).view(n, h, 3).contiguous()
        active_i = active.to(torch.int32).contiguous()
        o = self.objects
        patches = o["patch_start"].shape[1]
        best_weight = torch.zeros(n, self.parts, patches, device=self.device)
        best_element = torch.full((n, self.parts, patches), -1, dtype=torch.int32, device=self.device)
        best_sample = torch.full_like(best_element, -1)
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        wp.launch(_patch_best, dim=(n, self.parts, patches),
                  inputs=[wp.from_torch(point, dtype=wp.vec3), wp.from_torch(normal, dtype=wp.vec3),
                          wp.from_torch(self.part_start), wp.from_torch(self.env_object), wp.from_torch(active_i),
                          wp.from_torch(o["sample_point"], dtype=wp.vec3), wp.from_torch(o["sample_normal"], dtype=wp.vec3),
                          wp.from_torch(o["patch_start"]), wp.from_torch(o["patch_count"]), PROSPECTIVE_LENGTH_M,
                          PROSPECTIVE_RADIUS_M],
                  outputs=[wp.from_torch(best_weight), wp.from_torch(best_element), wp.from_torch(best_sample)],
                  device=self._launch_device(), stream=stream)
        slots = 6 * PROSPECTIVE_PER_BIN
        pool_weight = torch.zeros(n, self.parts, slots, device=self.device)
        pool_patch = torch.zeros(n, self.parts, slots, dtype=torch.int32, device=self.device)
        virtual_point = torch.zeros(n, self.virtual_count, 3, device=self.device)
        virtual_normal = torch.zeros(n, self.virtual_count, 3, device=self.device)
        virtual_weight = torch.zeros(n, self.virtual_count, device=self.device)
        virtual_valid = torch.zeros(n, self.virtual_count, dtype=torch.int32, device=self.device)
        wp.launch(_select, dim=(n, self.parts),
                  inputs=[wp.from_torch(best_weight), wp.from_torch(best_element), wp.from_torch(best_sample),
                          wp.from_torch(o["sample_bin"]), wp.from_torch(point, dtype=wp.vec3),
                          wp.from_torch(o["sample_point"], dtype=wp.vec3), wp.from_torch(o["sample_normal"], dtype=wp.vec3),
                          wp.from_torch(self.env_object), wp.from_torch(active_i),
                          wp.from_torch(com_b.to(self.device, torch.float32).contiguous(), dtype=wp.vec3),
                          wp.from_torch(contacts["points"].to(torch.float32).contiguous(), dtype=wp.vec3),
                          wp.from_torch(contacts["normals"].to(torch.float32).contiguous(), dtype=wp.vec3),
                          wp.from_torch(contacts["valid"].to(torch.int32).contiguous()),
                          wp.from_torch(o["piece_count"]), wp.from_torch(o["piece_plane_start"]),
                          wp.from_torch(o["piece_plane_count"]), wp.from_torch(o["planes"], dtype=wp.vec4),
                          PROSPECTIVE_WEIGHT_MIN, PROSPECTIVE_DUPLICATE_M, PROSPECTIVE_DUPLICATE_COS,
                          PROSPECTIVE_OCCLUSION_M, PROSPECTIVE_SEGMENT[0], PROSPECTIVE_SEGMENT[1], PROSPECTIVE_PER_BIN,
                          PROSPECTIVE_PER_PART, wp.from_torch(pool_weight), wp.from_torch(pool_patch)],
                  outputs=[wp.from_torch(virtual_point, dtype=wp.vec3), wp.from_torch(virtual_normal, dtype=wp.vec3),
                           wp.from_torch(virtual_weight), wp.from_torch(virtual_valid)],
                  device=self._launch_device(), stream=stream)
        return {"point": virtual_point, "normal": virtual_normal, "weight": virtual_weight,
                "valid": virtual_valid.to(torch.bool)}

    def solve(self, real_wrenches: torch.Tensor, real_mask: torch.Tensor, real_lam: torch.Tensor,
              virtual: dict[str, torch.Tensor], rho: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """The augmented axis residuals d_aug (E, 12) (1 where inactive): the real primitives (E, 6, Mr) with their mask
        and the certificate's coefficients (E, 12, Mr) as the warm start, the virtual contacts scaled by their weights
        under the per-part budgets from zero (each step's g_near depends on that step's state only; 200 iterations stay
        within ~0.016 of 400 on the recorded paths)."""
        n, _, real_count = real_wrenches.shape
        center = torch.zeros(n, 3, device=self.device)
        virtual_wrenches, virtual_mask = primitive_wrenches(virtual["point"], virtual["normal"], virtual["valid"],
                                                            center, rho.to(torch.float32))
        weight = virtual["weight"].repeat_interleave(FC_EDGES, dim=1)
        virtual_wrenches = virtual_wrenches * weight[:, None, :]
        wrenches = torch.cat((real_wrenches.to(torch.float32), virtual_wrenches), dim=2)
        keep = torch.cat((real_mask, virtual_mask), dim=1).to(torch.float32)
        regularization = torch.cat((torch.full_like(real_mask, FC_REGULARIZATION, dtype=torch.float32),
                                    FC_REGULARIZATION * weight), dim=1)
        from .force_closure import largest_gram_eigenvalue
        lipschitz = largest_gram_eigenvalue(wrenches @ wrenches.transpose(1, 2)).clamp_min(1.0e-6)
        if self.device.type == "cuda" and self.cuda_backend == "cooperative":
            from .closure_solver_cuda import budgeted
            return budgeted(wrenches, keep, regularization, lipschitz.reciprocal(), self.factors,
                            real_lam.to(torch.float32), active, PROSPECTIVE_PER_PART * FC_EDGES)
        m = wrenches.shape[2]
        start = torch.cat((torch.nan_to_num(real_lam.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0),
                           torch.zeros(n, 12, m - real_count, device=self.device)), dim=2)
        lam = start.permute(2, 0, 1).reshape(m, n * 12).contiguous()
        del start  # No later operation uses the pre-conversion coefficient layout.
        distance = torch.ones(n * 12, device=self.device)
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        wp.launch(_budget_fista, dim=n * 12,
                  inputs=[wp.from_torch(wrenches.permute(2, 1, 0).contiguous()), wp.from_torch(keep.T.contiguous()),
                          wp.from_torch(regularization.T.contiguous()), wp.from_torch((1.0 / lipschitz).contiguous()),
                          wp.from_torch(self.factors), wp.from_torch(active.to(torch.int32).contiguous()),
                          int(real_count), PROSPECTIVE_PER_PART * FC_EDGES, self.parts],
                  outputs=[wp.from_torch(lam), wp.from_torch(torch.empty_like(lam)),
                           wp.from_torch(torch.empty(m - real_count, n * 12, device=self.device)),
                           wp.from_torch(distance)],
                  device=self._launch_device(), stream=stream)
        return distance.view(n, 12)

    def guidance(self, *, body_pose_w: torch.Tensor, object_pose_w: torch.Tensor, com_b: torch.Tensor,
                 contacts: dict[str, torch.Tensor], real_wrenches: torch.Tensor, real_mask: torch.Tensor,
                 real_lam: torch.Tensor, real_residuals: torch.Tensor, real_guidance: torch.Tensor,
                 rho: torch.Tensor, active: torch.Tensor) -> dict[str, torch.Tensor]:
        """g_near (E,) of this control step's end and its diagnostics (``virtual`` contacts per environment, the
        ``scored`` environments, the per-axis ``residuals`` (E, 12) it read - the real ones where unscored): active
        environments with a real accepted contact are scored, every other one keeps the real guidance
        ``real_guidance`` (the certificate's mean score; module docstring)."""
        scored = active.to(torch.bool) & contacts["valid"].any(dim=1)
        virtual = self.candidates(body_pose_w, object_pose_w, com_b, contacts, scored)
        residuals = self.solve(real_wrenches, real_mask, real_lam, virtual, rho, scored)
        real_residuals = real_residuals.to(torch.float32)
        combined = torch.minimum(real_residuals, residuals)
        real = real_guidance.to(torch.float32)
        near = 1.0 - combined.clamp(max=1.0).mean(dim=-1)
        near = torch.where(scored, torch.maximum(near, real), real)
        return {"guidance": near, "virtual": virtual["valid"].sum(dim=1), "scored": scored,
                "residuals": torch.where(scored[:, None], combined, real_residuals)}


__all__ = [
    "PROSPECTIVE_GUIDANCE_CONTRACT",
    "PROSPECTIVE_ITERATIONS",
    "ProspectiveClosure",
    "prospective_hand_elements",
    "prospective_object_geometry",
]
