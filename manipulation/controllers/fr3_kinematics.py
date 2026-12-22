"""Batched FR3 + adapter palm kinematics: forward kinematics with the arm's table clearance, and the reset IK.

Both are Warp kernels over (problem, seed): the FR3 USD joint frames and the link8 -> palm mount of
manipulation/robots/fr3_sharpa_geometry.py, everything in the FR3 base (link0) frame.

- ``fk``: the palm pose and the arm's table clearance for joint vectors.
- ``solve``: damped least squares from several seeds per problem, a fixed number of iterations, joint steps clamped
  and joints kept inside the limits minus a margin; per seed the final position / rotation error, the smallest joint
  margin and the table clearance; the best seed per problem (success first, then joint margin). No host read.

The table clearance [m] is the smallest of
- every moving arm collider against the table, exactly (``table_polytopes``: the convex hulls of link1..link7's
  colliders, assets/fr3_sharpa/fr3_sharpa_hifi_newton_collision_hulls.npz, and the adapter's convex pieces,
  fr3_sharpa_geometry.bracket_polytopes_link8): the lowest point of each inside the table footprint above the table top
  (a part hanging past a table edge only has to clear the edge: the minimum over its edges clipped to the footprint and
  the footprint's vertical corner lines inside it), and every vertex above ``outside_floor`` (sweep_v2's rule behind /
  beside the table); link0 stands on its mount and never moves;
- the self-collision distance minus ``SELF_COLLISION_MARGIN_M``: the distance (GJK, its certified lower bound) between
  the convex colliders of the pairs the composed asset lets collide (fr3_sharpa_geometry: the FR3 link pairs Franka's
  SRDF keeps, and the adapter pieces and the palm against link0..link6) - the links' and the palm's convex hulls from
  the same file (written with the USD by build_fr3_sharpa_asset.py).
  The fingers are not part of it: they move with the hand joints, which the arm's IK does not set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import warp as wp

from manipulation.robots.fr3_sharpa_geometry import (
    BRACKET_FILTERED_LINKS,
    FR3_CHILD_ROT_WXYZ,
    FR3_FLANGE_OFFSET_M,
    FR3_JOINT_LIMITS_RAD,
    FR3_JOINT_PARENT_POSITION_M,
    FR3_JOINT_PARENT_ROT_WXYZ,
    FR3_SELF_COLLISION_LINK_PAIRS,
    bracket_polytopes_link8,
    mount_transform,
    matrix_to_quat_wxyz,
)

wp.set_module_options({"enable_backward": False})

vec7 = wp.types.vector(length=7, dtype=wp.float32)
vec6 = wp.types.vector(length=6, dtype=wp.float32)
mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)
mat67 = wp.types.matrix(shape=(6, 7), dtype=wp.float32)
# Capsule nodes: the seven joint-frame origins and the flange (link8).
mat83 = wp.types.matrix(shape=(8, 3), dtype=wp.float32)
mat73 = wp.types.matrix(shape=(7, 3), dtype=wp.float32)
# Link frames link0 .. link8 (positions, quaternions xyzw).
mat93 = wp.types.matrix(shape=(9, 3), dtype=wp.float32)
mat94 = wp.types.matrix(shape=(9, 4), dtype=wp.float32)

# The links whose colliders the table clearance checks (link0 is fixed on its mount).
TABLE_CLEARANCE_LINKS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
# Behind / beside the table every arm point only has to stay above this height of the base frame (sweep_v2's -0.05).
OUTSIDE_TABLE_FLOOR_M = -0.05
# Rotation error weight in the DLS residual [m/rad] (sweep_v2: 0.3).
ROTATION_WEIGHT_M = 0.3
# Self-collision: the smallest distance [m] between colliding pairs a start may have (above PhysX's contact distance,
# the colliders' contact offsets 2 x 0.2 mm, so no start begins in self contact).
SELF_COLLISION_MARGIN_M = 1.0e-3
COLLISION_HULLS_PATH = (Path(__file__).resolve().parents[2] / "assets" / "fr3_sharpa"
                        / "fr3_sharpa_hifi_newton_collision_hulls.npz")
# The body frames of the self-collision shapes: 0..7 = link0..link7, 8 = link8 (the bracket boxes and the palm).
LINK8_FRAME = 8
GJK_ITERATIONS = 48


@wp.struct
class ArmChain:
    """The FR3 joint frames and the link8 -> palm mount."""

    parent_pos: wp.array(dtype=wp.vec3)
    parent_rot: wp.array(dtype=wp.quat)
    child_inv: wp.quat
    flange: wp.vec3
    mount_pos: wp.vec3
    mount_rot: wp.quat


@wp.struct
class TableClearance:
    """The arm's table clearance model: the moving colliders as convex polytopes on their body frames (0..7 = link0..
    link7, 8 = link8; per polytope its vertices, edges and face planes n . p <= d), the table in the base frame."""

    frame: wp.array(dtype=wp.int32)
    # A sphere around each polytope (body frame centre, radius): one whose lowest point cannot lower the running
    # minimum is skipped (exact: the minimum is unchanged).
    center: wp.array(dtype=wp.vec3)
    radius: wp.array(dtype=wp.float32)
    vertices: wp.array(dtype=wp.vec3)
    vertex_start: wp.array(dtype=wp.int32)
    vertex_count: wp.array(dtype=wp.int32)
    edge_a: wp.array(dtype=wp.int32)
    edge_b: wp.array(dtype=wp.int32)
    edge_start: wp.array(dtype=wp.int32)
    edge_count: wp.array(dtype=wp.int32)
    planes: wp.array(dtype=wp.vec4)
    plane_start: wp.array(dtype=wp.int32)
    plane_count: wp.array(dtype=wp.int32)
    table_lo: wp.vec2
    table_hi: wp.vec2
    table_top: float
    outside_floor: float


@wp.struct
class SelfCollision:
    """Convex shapes on the arm's body frames and the pairs that may not touch."""

    vertices: wp.array(dtype=wp.vec3)
    shape_frame: wp.array(dtype=wp.int32)
    shape_start: wp.array(dtype=wp.int32)
    shape_count: wp.array(dtype=wp.int32)
    shape_center: wp.array(dtype=wp.vec3)
    shape_radius: wp.array(dtype=wp.float32)
    pair_a: wp.array(dtype=wp.int32)
    pair_b: wp.array(dtype=wp.int32)
    margin: float


@wp.func
def _palm_fk(q: vec7, chain: ArmChain):
    """Palm position / orientation, the joint axes, the capsule nodes and the link8 (flange) orientation in the base
    frame (link8's position is node 7)."""
    rot = wp.quat_identity()
    pos = wp.vec3(0.0, 0.0, 0.0)
    axes = mat73()
    nodes = mat83()
    for i in range(7):
        pos = pos + wp.quat_rotate(rot, chain.parent_pos[i])
        rot = rot * chain.parent_rot[i]
        axis = wp.quat_rotate(rot, wp.vec3(1.0, 0.0, 0.0))
        for c in range(3):
            axes[i, c] = axis[c]
            nodes[i, c] = pos[c]
        rot = rot * wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), q[i]) * chain.child_inv
    flange_pos = pos + wp.quat_rotate(rot, chain.flange)
    for c in range(3):
        nodes[7, c] = flange_pos[c]
    palm_pos = flange_pos + wp.quat_rotate(rot, chain.mount_pos)
    palm_rot = rot * chain.mount_rot
    return palm_pos, palm_rot, axes, nodes, rot


@wp.func
def _node(nodes: mat83, i: int):
    return wp.vec3(nodes[i, 0], nodes[i, 1], nodes[i, 2])


@wp.func
def _clip_range(p: float, q: float, t0: float, t1: float):
    """One Liang-Barsky boundary: the segment's parameter range [t0, t1] inside p t <= q."""
    if p == 0.0:
        if q < 0.0:
            t1 = -1.0
    else:
        r = q / p
        if p < 0.0:
            t0 = wp.max(t0, r)
        else:
            t1 = wp.min(t1, r)
    return t0, t1


@wp.func
def _polytope_table_clearance(model: TableClearance, k: int, flange_pos: wp.vec3, flange_rot: wp.quat, top: float):
    """Collider ``k`` (a convex polytope in its body frame, the body at ``flange_pos`` / ``flange_rot``) against the
    table with its top at ``top``: its lowest point inside the footprint minus the top - over its edges clipped to the
    footprint and the footprint's 4 vertical corner lines inside it (the vertices of its part inside the footprint
    prism) - and its lowest vertex minus ``outside_floor``."""
    best = float(1.0e9)
    first = model.vertex_start[k]
    for i in range(model.vertex_count[k]):
        best = wp.min(best, (flange_pos + wp.quat_rotate(flange_rot, model.vertices[first + i]))[2]
                      - model.outside_floor)
    lo = model.table_lo
    hi = model.table_hi
    for e in range(model.edge_start[k], model.edge_start[k] + model.edge_count[k]):
        a = flange_pos + wp.quat_rotate(flange_rot, model.vertices[model.edge_a[e]])
        b = flange_pos + wp.quat_rotate(flange_rot, model.vertices[model.edge_b[e]])
        d = b - a
        t0 = float(0.0)
        t1 = float(1.0)
        t0, t1 = _clip_range(-d[0], a[0] - lo[0], t0, t1)
        t0, t1 = _clip_range(d[0], hi[0] - a[0], t0, t1)
        t0, t1 = _clip_range(-d[1], a[1] - lo[1], t0, t1)
        t0, t1 = _clip_range(d[1], hi[1] - a[1], t0, t1)
        if t0 <= t1:
            best = wp.min(best, wp.min(a[2] + t0 * d[2], a[2] + t1 * d[2]) - top)
    # The vertical lines through the footprint's corners: their entry into the polytope (its face planes, body frame).
    up = wp.quat_rotate_inv(flange_rot, wp.vec3(0.0, 0.0, 1.0))
    for c in range(4):
        x = lo[0]
        if (c & 1) == 1:
            x = hi[0]
        y = lo[1]
        if (c & 2) == 2:
            y = hi[1]
        origin = wp.quat_rotate_inv(flange_rot, wp.vec3(x, y, 0.0) - flange_pos)
        enter = float(-1.0e9)
        leave = float(1.0e9)
        for j in range(model.plane_start[k], model.plane_start[k] + model.plane_count[k]):
            plane = model.planes[j]
            normal = wp.vec3(plane[0], plane[1], plane[2])
            room = plane[3] - wp.dot(normal, origin)
            rate = wp.dot(normal, up)
            if wp.abs(rate) < 1.0e-9:
                if room < 0.0:
                    leave = -2.0e9
            elif rate > 0.0:
                leave = wp.min(leave, room / rate)
            else:
                enter = wp.max(enter, room / rate)
        if enter <= leave:
            best = wp.min(best, enter - top)
    return best


@wp.func
def _rotation_log(q: wp.quat):
    """Axis-angle vector of a unit quaternion (shortest rotation)."""
    v = wp.vec3(q[0], q[1], q[2])
    w = q[3]
    if w < 0.0:
        v = -v
        w = -w
    s = wp.length(v)
    if s < 1.0e-8:
        return 2.0 * v
    return v * (2.0 * wp.atan2(s, w) / s)


@wp.func
def _solve_spd6(a: mat66, b: vec6):
    """Cholesky solve of a symmetric positive definite 6 x 6 system."""
    low = mat66()
    for i in range(6):
        for j in range(i + 1):
            s = a[i, j]
            for k in range(j):
                s = s - low[i, k] * low[j, k]
            if i == j:
                low[i, i] = wp.sqrt(wp.max(s, 1.0e-12))
            else:
                low[i, j] = s / low[j, j]
    y = vec6()
    for i in range(6):
        s = b[i]
        for k in range(i):
            s = s - low[i, k] * y[k]
        y[i] = s / low[i, i]
    x = vec6()
    for r in range(6):
        i = 5 - r
        s = y[i]
        for k in range(i + 1, 6):
            s = s - low[k, i] * x[k]
        x[i] = s / low[i, i]
    return x


@wp.func
def _link_frames(q: vec7, chain: ArmChain):
    """The frames of link0 .. link7 and link8 in the base frame (positions, quaternions xyzw)."""
    rot = wp.quat_identity()
    pos = wp.vec3(0.0, 0.0, 0.0)
    positions = mat93()
    rotations = mat94()
    rotations[0, 3] = 1.0
    for i in range(7):
        pos = pos + wp.quat_rotate(rot, chain.parent_pos[i])
        rot = rot * chain.parent_rot[i] * wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), q[i]) * chain.child_inv
        for c in range(3):
            positions[i + 1, c] = pos[c]
        for c in range(4):
            rotations[i + 1, c] = rot[c]
    flange = pos + wp.quat_rotate(rot, chain.flange)
    for c in range(3):
        positions[8, c] = flange[c]
    for c in range(4):
        rotations[8, c] = rot[c]
    return positions, rotations


@wp.func
def _frame_position(positions: mat93, i: int):
    return wp.vec3(positions[i, 0], positions[i, 1], positions[i, 2])


@wp.func
def _frame_rotation(rotations: mat94, i: int):
    return wp.quat(rotations[i, 0], rotations[i, 1], rotations[i, 2], rotations[i, 3])


@wp.func
def _clearance(positions: mat93, rotations: mat94, model: TableClearance, top: float):
    """The smallest table clearance of the moving colliders at the link frames (``_link_frames``), the top at ``top``."""
    return _clearance_below(positions, rotations, model, top, 1.0e9)


@wp.func
def _clearance_below(positions: mat93, rotations: mat94, model: TableClearance, top: float, best: float):
    """min(best, the smallest table clearance): with ``best`` = 0 only its sign below zero - a collider that cannot go
    under the running minimum is skipped."""
    floor = wp.max(top, model.outside_floor)
    for k in range(model.vertex_start.shape[0]):
        frame = model.frame[k]
        pos = _frame_position(positions, frame)
        rot = _frame_rotation(rotations, frame)
        if (pos + wp.quat_rotate(rot, model.center[k]))[2] - model.radius[k] - floor < best:
            best = wp.min(best, _polytope_table_clearance(model, k, pos, rot, top))
    return best


@wp.func
def _support(model: SelfCollision, shape: int, rot: wp.quat, pos: wp.vec3, direction: wp.vec3):
    """The shape's vertex farthest along ``direction`` (base frame), in the base frame."""
    d = wp.quat_rotate_inv(rot, direction)
    start = model.shape_start[shape]
    best = wp.dot(model.vertices[start], d)
    arg = model.vertices[start]
    for k in range(1, model.shape_count[shape]):
        v = model.vertices[start + k]
        value = wp.dot(v, d)
        if value > best:
            best = value
            arg = v
    return pos + wp.quat_rotate(rot, arg)


@wp.func
def _closest_on_segment(a: wp.vec3, b: wp.vec3):
    """The point of segment ab closest to the origin and its feature's vertices (point, vertices, count)."""
    ab = b - a
    t = -wp.dot(a, ab) / wp.max(wp.dot(ab, ab), 1.0e-30)
    if t <= 0.0:
        return a, a, a, a, 1
    if t >= 1.0:
        return b, b, b, b, 1
    return a + t * ab, a, b, b, 2


@wp.func
def _closest_on_triangle(a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """The point of triangle abc closest to the origin and the vertices of its feature (Ericson 5.1.5): the point,
    up to three vertices and their count. A degenerate (collinear) triangle is treated as its nearer edge."""
    ab = b - a
    ac = c - a
    d1 = -wp.dot(ab, a)
    d2 = -wp.dot(ac, a)
    if d1 <= 0.0 and d2 <= 0.0:
        return a, a, a, a, 1
    d3 = -wp.dot(ab, b)
    d4 = -wp.dot(ac, b)
    if d3 >= 0.0 and d4 <= d3:
        return b, b, b, b, 1
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 and d1 - d3 > 0.0:
        return a + (d1 / (d1 - d3)) * ab, a, b, b, 2
    d5 = -wp.dot(ab, c)
    d6 = -wp.dot(ac, c)
    if d6 >= 0.0 and d5 <= d6:
        return c, c, c, c, 1
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 and d2 - d6 > 0.0:
        return a + (d2 / (d2 - d6)) * ac, a, c, c, 2
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0 and (d4 - d3) + (d5 - d6) > 0.0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b), b, c, c, 2
    total = va + vb + vc
    if total <= 1.0e-30:
        # Collinear vertices: the nearer of the two edges from a.
        p1, a1, b1, c1, n1 = _closest_on_segment(a, b)
        p2, a2, b2, c2, n2 = _closest_on_segment(a, c)
        if wp.dot(p2, p2) < wp.dot(p1, p1):
            return p2, a2, b2, c2, n2
        return p1, a1, b1, c1, n1
    denominator = 1.0 / total
    return a + ab * (vb * denominator) + ac * (vc * denominator), a, b, c, 3


@wp.func
def _outside_face(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    """The origin is not strictly on d's side of the plane abc."""
    n = wp.cross(b - a, c - a)
    return wp.dot(-a, n) * wp.dot(d - a, n) <= 0.0


@wp.func
def _closest_on_simplex(s0: wp.vec3, s1: wp.vec3, s2: wp.vec3, s3: wp.vec3, count: int):
    """GJK's subalgorithm: the simplex point closest to the origin and the reduced simplex (count 4: the origin is
    inside the tetrahedron). A flat tetrahedron (|volume| at most 1e-5 of its edge product) never contains the
    origin: the face sign tests are noise there (they let float32 rounding report contact between shapes centimetres
    apart), so the closest of its four faces is taken."""
    if count == 1:
        return s0, s0, s0, s0, s0, 1
    if count == 2:
        p, a, b, c, n = _closest_on_segment(s0, s1)
        return p, a, b, c, c, n
    if count == 3:
        p, a, b, c, n = _closest_on_triangle(s0, s1, s2)
        return p, a, b, c, c, n
    e1 = s1 - s0
    e2 = s2 - s0
    e3 = s3 - s0
    flat = wp.abs(wp.dot(e1, wp.cross(e2, e3))) <= 1.0e-5 * wp.length(e1) * wp.length(e2) * wp.length(e3)
    best = float(1.0e30)
    point = s0
    r0 = s0
    r1 = s0
    r2 = s0
    rn = int(4)
    if flat or _outside_face(s0, s1, s2, s3):
        p, a, b, c, n = _closest_on_triangle(s0, s1, s2)
        if wp.dot(p, p) < best:
            best = wp.dot(p, p)
            point = p
            r0 = a
            r1 = b
            r2 = c
            rn = n
    if flat or _outside_face(s0, s2, s3, s1):
        p, a, b, c, n = _closest_on_triangle(s0, s2, s3)
        if wp.dot(p, p) < best:
            best = wp.dot(p, p)
            point = p
            r0 = a
            r1 = b
            r2 = c
            rn = n
    if flat or _outside_face(s0, s3, s1, s2):
        p, a, b, c, n = _closest_on_triangle(s0, s3, s1)
        if wp.dot(p, p) < best:
            best = wp.dot(p, p)
            point = p
            r0 = a
            r1 = b
            r2 = c
            rn = n
    if flat or _outside_face(s1, s3, s2, s0):
        p, a, b, c, n = _closest_on_triangle(s1, s3, s2)
        if wp.dot(p, p) < best:
            best = wp.dot(p, p)
            point = p
            r0 = a
            r1 = b
            r2 = c
            rn = n
    if rn == 4:
        return wp.vec3(0.0, 0.0, 0.0), s0, s1, s2, s3, 4
    return point, r0, r1, r2, r2, rn


@wp.func
def _gjk_distance(model: SelfCollision, shape_a: int, rot_a: wp.quat, pos_a: wp.vec3, shape_b: int, rot_b: wp.quat,
                  pos_b: wp.vec3, stop_above: float):
    """A lower bound of the distance between two convex shapes (0 when they touch or overlap): GJK on their Minkowski
    difference, each iteration's support plane bounding the distance from below and its closest simplex point from
    above. It stops when the bounds meet (relative 1e-6), when the lower bound reaches ``stop_above`` (the pair cannot
    lower the caller's minimum) or after GJK_ITERATIONS; a lower bound keeps every accepted start collision free."""
    d = (pos_b + wp.quat_rotate(rot_b, model.shape_center[shape_b])) - (pos_a + wp.quat_rotate(rot_a,
                                                                                              model.shape_center[shape_a]))
    if wp.dot(d, d) < 1.0e-20:
        d = wp.vec3(1.0, 0.0, 0.0)
    v = _support(model, shape_a, rot_a, pos_a, d) - _support(model, shape_b, rot_b, pos_b, -d)
    s0 = v
    s1 = v
    s2 = v
    s3 = v
    count = int(1)
    lower = float(0.0)
    done = int(0)
    for it in range(GJK_ITERATIONS):
        if done == 0:
            vv = wp.dot(v, v)
            if vv < 1.0e-12:
                lower = 0.0
                done = 1
            else:
                w = _support(model, shape_a, rot_a, pos_a, -v) - _support(model, shape_b, rot_b, pos_b, v)
                norm = wp.sqrt(vv)
                lower = wp.max(lower, wp.dot(v, w) / norm)
                # A support point already in the simplex cannot get closer: converged at the lower bound.
                repeated = wp.length_sq(w - s0) < 1.0e-18
                if count > 1:
                    repeated = repeated or wp.length_sq(w - s1) < 1.0e-18
                if count > 2:
                    repeated = repeated or wp.length_sq(w - s2) < 1.0e-18
                if norm - lower <= 1.0e-6 * norm or lower >= stop_above or repeated:
                    done = 1
                else:
                    if count == 1:
                        s1 = w
                    elif count == 2:
                        s2 = w
                    else:
                        s3 = w
                    count += 1
                    v, s0, s1, s2, s3, count = _closest_on_simplex(s0, s1, s2, s3, count)
                    if count == 4:
                        lower = 0.0
                        done = 1
    if not wp.isfinite(lower):
        # A numerically degenerate case: counted as touching (rejected), never as clear.
        lower = 0.0
    return lower


@wp.kernel
def convex_pair_distance_kernel(model: SelfCollision, pair_a: wp.array(dtype=wp.int32),
                                pair_b: wp.array(dtype=wp.int32), rot_a: wp.array(dtype=wp.quat),
                                pos_a: wp.array(dtype=wp.vec3), distance: wp.array(dtype=wp.float32)):
    """GJK's lower bound per pair: shape pair_a placed by (rot_a, pos_a), shape pair_b at the identity."""
    k = wp.tid()
    distance[k] = _gjk_distance(model, pair_a[k], rot_a[k], pos_a[k], pair_b[k], wp.quat_identity(),
                                wp.vec3(0.0, 0.0, 0.0), 1.0e9)


def convex_pair_distances(shapes: list[np.ndarray], pair_a: np.ndarray, pair_b: np.ndarray, rot_a_xyzw: np.ndarray,
                          pos_a: np.ndarray, device) -> torch.Tensor:
    """Distances (GJK's certified lower bound; 0 when touching or overlapping) between convex shapes (vertex arrays)
    for many pairs at once: shape ``pair_a[k]`` placed by (``rot_a_xyzw[k]``, ``pos_a[k]``), ``pair_b[k]`` as given."""
    model = SelfCollision()
    counts = [len(vertices) for vertices in shapes]
    centers = [0.5 * (vertices.min(0) + vertices.max(0)) for vertices in shapes]
    model.vertices = wp.array(np.concatenate(shapes).astype(np.float32), dtype=wp.vec3, device=str(device))
    model.shape_frame = wp.zeros(len(shapes), dtype=wp.int32, device=str(device))
    model.shape_start = wp.array(np.cumsum([0] + counts[:-1]), dtype=wp.int32, device=str(device))
    model.shape_count = wp.array(counts, dtype=wp.int32, device=str(device))
    model.shape_center = wp.array(np.asarray(centers, dtype=np.float32), dtype=wp.vec3, device=str(device))
    model.shape_radius = wp.array([float(np.linalg.norm(v - c, axis=1).max()) for v, c in zip(shapes, centers)],
                                  dtype=wp.float32, device=str(device))
    model.pair_a = wp.zeros(1, dtype=wp.int32, device=str(device))
    model.pair_b = wp.zeros(1, dtype=wp.int32, device=str(device))
    model.margin = 0.0
    distance = torch.empty(len(pair_a), dtype=torch.float32, device=device)
    if len(pair_a):
        wp.launch(convex_pair_distance_kernel, dim=len(pair_a), device=str(device), inputs=[
            model, wp.array(np.asarray(pair_a, dtype=np.int32), device=str(device)),
            wp.array(np.asarray(pair_b, dtype=np.int32), device=str(device)),
            wp.array(np.asarray(rot_a_xyzw, dtype=np.float32), dtype=wp.quat, device=str(device)),
            wp.array(np.asarray(pos_a, dtype=np.float32), dtype=wp.vec3, device=str(device)), wp.from_torch(distance)])
    return distance


@wp.func
def _self_clearance(positions: mat93, rotations: mat94, model: SelfCollision, best: float):
    """min(best, the smallest distance between the colliding pairs minus the margin) at the link frames; a pair whose
    bounding spheres are farther apart than the running minimum is skipped (it cannot lower it)."""
    for k in range(model.pair_a.shape[0]):
        a = model.pair_a[k]
        b = model.pair_b[k]
        frame_a = model.shape_frame[a]
        frame_b = model.shape_frame[b]
        pos_a = _frame_position(positions, frame_a)
        rot_a = _frame_rotation(rotations, frame_a)
        pos_b = _frame_position(positions, frame_b)
        rot_b = _frame_rotation(rotations, frame_b)
        gap = wp.length((pos_b + wp.quat_rotate(rot_b, model.shape_center[b]))
                        - (pos_a + wp.quat_rotate(rot_a, model.shape_center[a])))
        if gap - model.shape_radius[a] - model.shape_radius[b] - model.margin < best:
            best = wp.min(best, _gjk_distance(model, a, rot_a, pos_a, b, rot_b, pos_b, best + model.margin)
                          - model.margin)
    return best


@wp.kernel
def fr3_fk_kernel(
    q: wp.array(dtype=vec7), chain: ArmChain, model: TableClearance, collision: SelfCollision,
    table_offset: wp.array(dtype=wp.float32),
    palm_pos: wp.array(dtype=wp.vec3), palm_quat: wp.array(dtype=wp.quat), clearance: wp.array(dtype=wp.float32),
):
    n = wp.tid()
    p, r, axes, nodes, flange_rot = _palm_fk(q[n], chain)
    palm_pos[n] = p
    palm_quat[n] = r
    positions, rotations = _link_frames(q[n], chain)
    clearance[n] = _self_clearance(positions, rotations, collision,
                                   _clearance(positions, rotations, model, model.table_top + table_offset[n]))


@wp.kernel
def fr3_mount_clearance_kernel(
    palm_pos: wp.array(dtype=wp.vec3), palm_quat: wp.array(dtype=wp.quat), chain: ArmChain, model: TableClearance,
    clearance: wp.array(dtype=wp.float32),
):
    """The table clearance of what the palm pose alone fixes: link8 = palm * mount^-1 with the adapter, and link7
    (rigid with link8: the same orientation, the flange offset back) - the same rule as ``_clearance``."""
    n = wp.tid()
    flange_rot = palm_quat[n] * wp.quat_inverse(chain.mount_rot)
    flange_pos = palm_pos[n] - wp.quat_rotate(flange_rot, chain.mount_pos)
    link7_pos = flange_pos - wp.quat_rotate(flange_rot, chain.flange)
    best = float(1.0e9)
    for k in range(model.vertex_start.shape[0]):
        frame = model.frame[k]
        if frame == 8:  # LINK8_FRAME
            best = wp.min(best, _polytope_table_clearance(model, k, flange_pos, flange_rot, model.table_top))
        elif frame == 7:  # link7
            best = wp.min(best, _polytope_table_clearance(model, k, link7_pos, flange_rot, model.table_top))
    clearance[n] = best


@wp.func
def _solve_seed(
    seed: vec7, goal_p: wp.vec3, goal_r: wp.quat, lower: vec7, upper: vec7, iterations: int, damping: float,
    rotation_weight: float, max_step: float, chain: ArmChain, model: TableClearance, collision: SelfCollision,
    top: float, lift_from: vec7, lift: int, position_tolerance: float, rotation_tolerance: float, max_jump: float,
):
    """One seed's damped least squares to a palm goal: the joints, the position / rotation errors and the clearance.
    With ``lift`` (a continuous-lift step from ``lift_from``) only the step's outcome counts - a failed step fails the
    lift, the choice among successful seeds is by joint margin - so the clearance is measured only for a seed inside the
    pose tolerances and the jump limit, and only its sign: min(0, clearance), every collider and pair that cannot go
    below zero skipped (-1 for the other seeds, which fail either way)."""
    q = vec7()
    for j in range(7):
        q[j] = wp.min(wp.max(seed[j], lower[j]), upper[j])
    for it in range(iterations):
        p, r, axes, nodes, flange_rot = _palm_fk(q, chain)
        dp = goal_p - p
        dr = _rotation_log(goal_r * wp.quat_inverse(r)) * rotation_weight
        e = vec6(dp[0], dp[1], dp[2], dr[0], dr[1], dr[2])
        jac = mat67()
        for j in range(7):
            a = wp.vec3(axes[j, 0], axes[j, 1], axes[j, 2])
            lin = wp.cross(a, p - _node(nodes, j))
            for c in range(3):
                jac[c, j] = lin[c]
                jac[c + 3, j] = rotation_weight * a[c]
        gram = mat66()
        for i in range(6):
            for k in range(6):
                acc = float(0.0)
                for j in range(7):
                    acc = acc + jac[i, j] * jac[k, j]
                gram[i, k] = acc
            gram[i, i] = gram[i, i] + damping * damping
        y = _solve_spd6(gram, e)
        for j in range(7):
            step = float(0.0)
            for i in range(6):
                step = step + jac[i, j] * y[i]
            step = wp.min(wp.max(step, -max_step), max_step)
            q[j] = wp.min(wp.max(q[j] + step, lower[j]), upper[j])
    p, r, axes, nodes, flange_rot = _palm_fk(q, chain)
    position_error = wp.length(goal_p - p)
    rotation_error = wp.length(_rotation_log(goal_r * wp.quat_inverse(r)))
    clearance = float(-1.0)
    if lift == 0:
        positions, rotations = _link_frames(q, chain)
        clearance = _self_clearance(positions, rotations, collision, _clearance(positions, rotations, model, top))
    else:
        jump = float(0.0)
        for j in range(7):
            jump = wp.max(jump, wp.abs(q[j] - lift_from[j]))
        if position_error < position_tolerance and rotation_error < rotation_tolerance and jump < max_jump:
            positions, rotations = _link_frames(q, chain)
            clearance = _self_clearance(positions, rotations, collision,
                                        _clearance_below(positions, rotations, model, top, 0.0))
    return q, position_error, rotation_error, clearance


@wp.kernel
def fr3_ik_kernel(
    target_pos: wp.array(dtype=wp.vec3), target_quat: wp.array(dtype=wp.quat), seeds: wp.array2d(dtype=vec7),
    lower: vec7, upper: vec7, iterations: int, damping: float, rotation_weight: float, max_step: float,
    chain: ArmChain, model: TableClearance, collision: SelfCollision, table_offset: wp.array(dtype=wp.float32),
    decide_only: int, position_tolerance: float, rotation_tolerance: float,
    q_out: wp.array2d(dtype=vec7), position_error: wp.array2d(dtype=wp.float32),
    rotation_error: wp.array2d(dtype=wp.float32), clearance: wp.array2d(dtype=wp.float32),
):
    n, s = wp.tid()
    # decide_only: _solve_seed's sign-only clearance inside the pose tolerances (no jump limit).
    q, pe, re, cl = _solve_seed(seeds[n, s], target_pos[n], target_quat[n], lower, upper, iterations, damping,
                                rotation_weight, max_step, chain, model, collision, model.table_top + table_offset[n],
                                seeds[n, s], decide_only, position_tolerance, rotation_tolerance, 1.0e9)
    q_out[n, s] = q
    position_error[n, s] = pe
    rotation_error[n, s] = re
    clearance[n, s] = cl


@wp.kernel
def fr3_lift_step_kernel(
    target_pos: wp.array(dtype=wp.vec3), height: float, target_quat: wp.array(dtype=wp.quat),
    previous: wp.array(dtype=vec7), seed_offset: wp.array(dtype=vec7), lower: vec7, upper: vec7, iterations: int,
    damping: float, rotation_weight: float, max_step: float, chain: ArmChain, model: TableClearance,
    collision: SelfCollision, table_offset: wp.array(dtype=wp.float32), position_tolerance: float,
    rotation_tolerance: float, max_jump: float,
    q_out: wp.array2d(dtype=vec7), position_error: wp.array2d(dtype=wp.float32),
    rotation_error: wp.array2d(dtype=wp.float32), clearance: wp.array2d(dtype=wp.float32),
):
    """One step of the continuous lift: the palm goal ``height`` above the target, from the previous step's solution
    plus each seed offset (the same float32 sums as the generator's tensors); the clearance as ``_solve_seed``'s lift
    step measures it."""
    n, s = wp.tid()
    q, pe, re, cl = _solve_seed(previous[n] + seed_offset[s], target_pos[n] + wp.vec3(0.0, 0.0, height),
                                target_quat[n], lower, upper, iterations, damping, rotation_weight, max_step, chain,
                                model, collision, model.table_top + table_offset[n], previous[n], 1,
                                position_tolerance, rotation_tolerance, max_jump)
    q_out[n, s] = q
    position_error[n, s] = pe
    rotation_error[n, s] = re
    clearance[n, s] = cl


@wp.kernel
def fr3_lift_select_kernel(
    q_all: wp.array2d(dtype=vec7), position_error: wp.array2d(dtype=wp.float32),
    rotation_error: wp.array2d(dtype=wp.float32), clearance: wp.array2d(dtype=wp.float32), limit_lower: vec7,
    limit_upper: vec7, position_tolerance: float, rotation_tolerance: float, max_jump: float,
    wrist_singular_margin: float, j6_lower_margin: float,
    previous: wp.array(dtype=vec7), ok: wp.array(dtype=wp.int32),
):
    """``select`` (largest joint margin among the successful seeds with a preferred wrist, else among every successful
    seed, else the one closest to success) with the lift's jump rule (a seed more than ``max_jump`` from the previous
    solution in a joint counts as clearance -1): the step's solution replaces ``previous``, ``ok`` keeps whether every
    step succeeded."""
    n = wp.tid()
    best = int(0)
    best_score = float(0.0)
    best_ok = int(0)
    for s in range(q_all.shape[1]):
        q = q_all[n, s]
        jump = float(0.0)
        margin = float(1.0e9)
        for j in range(7):
            jump = wp.max(jump, wp.abs(q[j] - previous[n][j]))
            margin = wp.min(margin, wp.min(q[j] - limit_lower[j], limit_upper[j] - q[j]))
        c = clearance[n, s]
        if not (jump < max_jump):
            c = -1.0
        success = int(0)
        if position_error[n, s] < position_tolerance and rotation_error[n, s] < rotation_tolerance and c >= 0.0:
            success = 1
        score = margin
        if success == 0:
            miss = (position_error[n, s] / position_tolerance + rotation_error[n, s] / rotation_tolerance
                    + (-wp.min(c, 0.0)) / 0.01)
            score = -1.0e3 - miss
        elif wp.abs(q[5] - wp.pi) >= wrist_singular_margin and q[5] >= limit_lower[5] + j6_lower_margin:
            score = margin + 1.0e2
        if s == 0 or score > best_score:
            best = s
            best_score = score
            best_ok = success
    previous[n] = q_all[n, best]
    if best_ok == 0:
        ok[n] = 0


@wp.kernel
def fr3_select_kernel(
    q_all: wp.array2d(dtype=vec7), position_error: wp.array2d(dtype=wp.float32),
    rotation_error: wp.array2d(dtype=wp.float32), clearance: wp.array2d(dtype=wp.float32), limit_lower: vec7,
    limit_upper: vec7, position_tolerance: float, rotation_tolerance: float, wrist_singular_margin: float,
    j6_lower_margin: float, use_home: int, home: wp.array(dtype=vec7),
    q_out: wp.array(dtype=vec7), ok_out: wp.array(dtype=wp.bool), position_error_out: wp.array(dtype=wp.float32),
    rotation_error_out: wp.array(dtype=wp.float32), clearance_out: wp.array(dtype=wp.float32),
    margin_out: wp.array(dtype=wp.float32),
):
    """``FR3ArmKinematics.select`` per problem in one thread: the successful seed (pose tolerances, clearance) with the
    largest joint margin - or, with ``use_home``, the smallest joint-space distance to ``home`` - among the preferred
    wrists when one has it, else among every successful seed, else the one closest to success; the first such seed on
    ties (``torch.argmax``)."""
    n = wp.tid()
    best = int(0)
    best_score = float(0.0)
    best_ok = bool(False)
    best_margin = float(0.0)
    for s in range(q_all.shape[1]):
        q = q_all[n, s]
        margin = float(1.0e9)
        distance = float(0.0)
        for j in range(7):
            margin = wp.min(margin, wp.min(q[j] - limit_lower[j], limit_upper[j] - q[j]))
            d = q[j] - home[0][j]
            distance += d * d
        pe = position_error[n, s]
        re = rotation_error[n, s]
        c = clearance[n, s]
        success = pe < position_tolerance and re < rotation_tolerance and c >= 0.0
        preference = margin
        if use_home != 0:
            preference = -wp.sqrt(distance)
        score = float(0.0)
        if success and wp.abs(q[5] - wp.pi) >= wrist_singular_margin and q[5] >= limit_lower[5] + j6_lower_margin:
            score = preference + 1.0e2
        elif success:
            score = preference
        else:
            score = -1.0e3 - (pe / position_tolerance + re / rotation_tolerance + (-wp.min(c, 0.0)) / 0.01)
        if s == 0 or score > best_score:
            best = s
            best_score = score
            best_ok = success
            best_margin = margin
    q_out[n] = q_all[n, best]
    ok_out[n] = best_ok
    position_error_out[n] = position_error[n, best]
    rotation_error_out[n] = rotation_error[n, best]
    clearance_out[n] = clearance[n, best]
    margin_out[n] = best_margin


@dataclass(frozen=True)
class IKSettings:
    """The reset IK's numerics and success tolerances."""

    iterations: int = 96
    damping: float = 0.02
    max_step_rad: float = 0.3
    joint_margin_rad: float = 0.10
    position_tolerance_m: float = 2.0e-3
    rotation_tolerance_rad: float = math.radians(1.0)
    # The preferred wrist (user 11-26: twisted starts came from the IK's branch choice): among the successful seeds the
    # ones with J6 at least this far from the wrist singularity (J5 and J7 axes aligned at J6 = pi) and above its lower
    # limit (the wrist folded back) win; only without one does every successful seed compete.
    wrist_singular_margin_rad: float = math.radians(8.0)
    j6_lower_margin_rad: float = math.radians(15.0)


@dataclass
class IKResult:
    q: torch.Tensor
    ok: torch.Tensor
    position_error_m: torch.Tensor
    rotation_error_rad: torch.Tensor
    clearance_m: torch.Tensor
    margin_rad: torch.Tensor


def _wxyz_to_xyzw(q) -> tuple[float, float, float, float]:
    return (float(q[1]), float(q[2]), float(q[3]), float(q[0]))


def polytope_arrays(vertices: np.ndarray, faces: list[list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A convex polytope's vertices (n, 3), unique edges (m, 2) and outward face planes (f, 4: n, d with n . p <= d
    inside) from its faces (vertex index lists in boundary order)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    centroid = vertices.mean(0)
    edges, planes = set(), []
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            edges.add((min(a, b), max(a, b)))
        p0, p1, p2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        normal /= np.linalg.norm(normal)
        if normal @ (centroid - p0) > 0.0:
            normal = -normal
        planes.append(np.r_[normal, normal @ p0])
    return vertices, np.array(sorted(edges), dtype=np.int64), np.array(planes)


def table_polytopes() -> list[tuple[str, int, np.ndarray, list[list[int]]]]:
    """The moving colliders the table clearance checks, (name, body frame, vertices in it, faces): the adapter pieces
    (link8) and link7..link1's collider hulls (triangulated), in that order (the parts nearest the table first)."""
    from scipy.spatial import ConvexHull

    with np.load(COLLISION_HULLS_PATH) as hulls:
        links = [(f"fr3_link{index}", index, np.array(hulls[f"fr3_link{index}_vertices_m"])) for index in
                 TABLE_CLEARANCE_LINKS]
    shapes = [(name, frame, vertices, [list(map(int, simplex)) for simplex in ConvexHull(vertices).simplices])
              for name, frame, vertices in links]
    return [(name, LINK8_FRAME, vertices, faces) for name, vertices, faces in bracket_polytopes_link8()] + shapes[::-1]


def self_collision_shapes() -> tuple[list[tuple[str, int, np.ndarray]], list[tuple[int, int]]]:
    """The self-collision shapes (name, body frame, vertices in that frame) and the shape pairs that may not touch: the
    FR3 link pairs of FR3_SELF_COLLISION_LINK_PAIRS, and every bracket / connector box and the palm against the links
    the bracket is not filtered against (link7: the bolted face; the palm's gap to link7 is fixed, 44.5 mm with the S2
    bracket)."""
    hulls = np.load(COLLISION_HULLS_PATH)
    shapes = [(f"fr3_link{index}", index, hulls[f"fr3_link{index}_vertices_m"]) for index in range(8)]
    for name, vertices, _ in bracket_polytopes_link8():
        shapes.append((name, LINK8_FRAME, vertices))
    rotation, translation = mount_transform()
    shapes.append(("palm", LINK8_FRAME, hulls["right_hand_C_MC_vertices_m"] @ rotation.T + translation))
    pairs = list(FR3_SELF_COLLISION_LINK_PAIRS)
    for shape in range(8, len(shapes)):
        pairs += [(link, shape) for link in range(8) if link not in BRACKET_FILTERED_LINKS]
    return shapes, pairs


def self_collision_model(device: str) -> SelfCollision:
    shapes, pairs = self_collision_shapes()
    model = SelfCollision()
    counts = [len(vertices) for _, _, vertices in shapes]
    centers = [0.5 * (vertices.min(0) + vertices.max(0)) for _, _, vertices in shapes]
    model.vertices = wp.array(np.concatenate([vertices for _, _, vertices in shapes]).astype(np.float32),
                              dtype=wp.vec3, device=device)
    model.shape_frame = wp.array([frame for _, frame, _ in shapes], dtype=wp.int32, device=device)
    model.shape_start = wp.array(np.cumsum([0] + counts[:-1]), dtype=wp.int32, device=device)
    model.shape_count = wp.array(counts, dtype=wp.int32, device=device)
    model.shape_center = wp.array(np.asarray(centers, dtype=np.float32), dtype=wp.vec3, device=device)
    model.shape_radius = wp.array([float(np.linalg.norm(vertices - center, axis=1).max()) for (_, _, vertices), center
                                   in zip(shapes, centers)], dtype=wp.float32, device=device)
    model.pair_a = wp.array([a for a, _ in pairs], dtype=wp.int32, device=device)
    model.pair_b = wp.array([b for _, b in pairs], dtype=wp.int32, device=device)
    model.margin = SELF_COLLISION_MARGIN_M
    return model


class FR3PalmKinematics:
    """The FR3 + bracket palm kinematics on one device, with the table footprint of the clearance proxy given in the
    base frame (x and y bounds [m], top height [m])."""

    def __init__(self, device: torch.device | str, table_x_bounds_m: tuple[float, float],
                 table_y_bounds_m: tuple[float, float], table_top_m: float, settings: IKSettings = IKSettings()):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.settings = settings
        self._wp_device = str(self.device)
        limits = np.asarray(FR3_JOINT_LIMITS_RAD, dtype=np.float64)
        self.lower = torch.tensor(limits[:, 0], dtype=torch.float32, device=self.device)
        self.upper = torch.tensor(limits[:, 1], dtype=torch.float32, device=self.device)
        margin = settings.joint_margin_rad
        self._lower = vec7(*(float(v) + margin for v in limits[:, 0]))
        self._upper = vec7(*(float(v) - margin for v in limits[:, 1]))
        # The raw limits as float32 (``select``'s joint margin).
        self._limit_lower = vec7(*self.lower.cpu().tolist())
        self._limit_upper = vec7(*self.upper.cpu().tolist())
        device = self._wp_device
        chain = ArmChain()
        chain.parent_pos = wp.array([wp.vec3(*p) for p in FR3_JOINT_PARENT_POSITION_M], dtype=wp.vec3, device=device)
        chain.parent_rot = wp.array([wp.quat(*_wxyz_to_xyzw(q)) for q in FR3_JOINT_PARENT_ROT_WXYZ], dtype=wp.quat,
                                    device=device)
        chain.child_inv = wp.quat_inverse(wp.normalize(wp.quat(*_wxyz_to_xyzw(FR3_CHILD_ROT_WXYZ))))
        chain.flange = wp.vec3(0.0, 0.0, FR3_FLANGE_OFFSET_M)
        rotation, translation = mount_transform()
        chain.mount_pos = wp.vec3(*(float(v) for v in translation))
        chain.mount_rot = wp.quat(*_wxyz_to_xyzw(matrix_to_quat_wxyz(rotation)))
        self.chain = chain
        model = TableClearance()
        colliders = table_polytopes()
        model.frame = wp.array([frame for _, frame, _, _ in colliders], dtype=wp.int32, device=device)
        polytopes = [polytope_arrays(vertices, faces) for _, _, vertices, faces in colliders]
        centers = [0.5 * (vertices.min(0) + vertices.max(0)) for vertices, _, _ in polytopes]
        model.center = wp.array(np.asarray(centers, dtype=np.float32), dtype=wp.vec3, device=device)
        # 1 um of room for the float32 rotation of the centre.
        model.radius = wp.array([float(np.linalg.norm(vertices - center, axis=1).max()) + 1.0e-6
                                 for (vertices, _, _), center in zip(polytopes, centers)], dtype=wp.float32,
                                device=device)
        offsets = np.cumsum([0] + [len(vertices) for vertices, _, _ in polytopes[:-1]])
        model.vertices = wp.array(np.concatenate([v for v, _, _ in polytopes]).astype(np.float32), dtype=wp.vec3,
                                  device=device)
        model.vertex_start = wp.array(offsets, dtype=wp.int32, device=device)
        model.vertex_count = wp.array([len(v) for v, _, _ in polytopes], dtype=wp.int32, device=device)
        edges = np.concatenate([e + o for (_, e, _), o in zip(polytopes, offsets)])
        model.edge_a = wp.array(edges[:, 0], dtype=wp.int32, device=device)
        model.edge_b = wp.array(edges[:, 1], dtype=wp.int32, device=device)
        model.edge_start = wp.array(np.cumsum([0] + [len(e) for _, e, _ in polytopes[:-1]]), dtype=wp.int32,
                                    device=device)
        model.edge_count = wp.array([len(e) for _, e, _ in polytopes], dtype=wp.int32, device=device)
        model.planes = wp.array(np.concatenate([p for _, _, p in polytopes]).astype(np.float32), dtype=wp.vec4,
                                device=device)
        model.plane_start = wp.array(np.cumsum([0] + [len(p) for _, _, p in polytopes[:-1]]), dtype=wp.int32,
                                     device=device)
        model.plane_count = wp.array([len(p) for _, _, p in polytopes], dtype=wp.int32, device=device)
        model.table_lo = wp.vec2(float(table_x_bounds_m[0]), float(table_y_bounds_m[0]))
        model.table_hi = wp.vec2(float(table_x_bounds_m[1]), float(table_y_bounds_m[1]))
        model.table_top = float(table_top_m)
        model.outside_floor = OUTSIDE_TABLE_FLOOR_M
        self.clearance_model = model
        self.self_collision = self_collision_model(device)

    def _stream(self):
        return wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None

    def _table_offset(self, table_offset: torch.Tensor | None, count: int) -> torch.Tensor:
        if table_offset is None:
            return torch.zeros(count, dtype=torch.float32, device=self.device)
        return table_offset.to(self.device, torch.float32).contiguous()

    def fk(self, q: torch.Tensor, table_offset: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor,
                                                                                      torch.Tensor]:
        """Palm position (n, 3), quaternion xyzw (n, 4) and arm-table clearance [m] (n,) of joint vectors (n, 7); with
        ``table_offset`` (n,) each one's table top that much higher in the base frame."""
        q = q.to(self.device, torch.float32).contiguous()
        count = q.shape[0]
        offset = self._table_offset(table_offset, count)
        position = torch.empty(count, 3, dtype=torch.float32, device=self.device)
        quaternion = torch.empty(count, 4, dtype=torch.float32, device=self.device)
        clearance = torch.empty(count, dtype=torch.float32, device=self.device)
        if count:
            wp.launch(fr3_fk_kernel, dim=count,
                      inputs=[wp.from_torch(q, dtype=vec7), self.chain, self.clearance_model, self.self_collision,
                              wp.from_torch(offset)],
                      outputs=[wp.from_torch(position, dtype=wp.vec3), wp.from_torch(quaternion, dtype=wp.quat),
                               wp.from_torch(clearance)],
                      device=self._wp_device, stream=self._stream())
        return position, quaternion, clearance

    def solve(self, target_pos: torch.Tensor, target_quat_xyzw: torch.Tensor, seeds: torch.Tensor,
              home: torch.Tensor | None = None, table_offset: torch.Tensor | None = None,
              decide_only: bool = False) -> IKResult:
        """Best of ``seeds`` (n, S, 7) per palm target (positions (n, 3), quaternions xyzw (n, 4), base frame); with
        ``home`` (7,) the successful seed nearest to it (``select``); ``table_offset`` (n,): ``fk``'s. With
        ``decide_only`` a seed's clearance is measured only inside the pose tolerances and only its sign: ``ok`` and the
        chosen solution of a successful problem are unchanged; a failed problem's solution and errors are not
        meaningful."""
        return self.select(*self.solve_seeds(target_pos, target_quat_xyzw, seeds, table_offset, decide_only),
                           home=home)

    def solve_seeds(self, target_pos: torch.Tensor, target_quat_xyzw: torch.Tensor, seeds: torch.Tensor,
                    table_offset: torch.Tensor | None = None, decide_only: bool = False):
        """Every seed's solution: joints (n, S, 7), position / rotation errors and clearances (n, S)."""
        settings = self.settings
        count, seed_count = seeds.shape[0], seeds.shape[1]
        offset = self._table_offset(table_offset, count)
        target_pos = target_pos.to(self.device, torch.float32).contiguous()
        target_quat = target_quat_xyzw.to(self.device, torch.float32)
        target_quat = (target_quat / torch.linalg.vector_norm(target_quat, dim=-1, keepdim=True)).contiguous()
        seeds = seeds.to(self.device, torch.float32).contiguous()
        q = torch.empty_like(seeds)
        position_error = torch.empty(count, seed_count, dtype=torch.float32, device=self.device)
        rotation_error = torch.empty_like(position_error)
        clearance = torch.empty_like(position_error)
        if count:
            wp.launch(fr3_ik_kernel, dim=(count, seed_count),
                      inputs=[wp.from_torch(target_pos, dtype=wp.vec3), wp.from_torch(target_quat, dtype=wp.quat),
                              wp.from_torch(seeds, dtype=vec7), self._lower, self._upper, settings.iterations,
                              settings.damping, ROTATION_WEIGHT_M, settings.max_step_rad, self.chain,
                              self.clearance_model, self.self_collision, wp.from_torch(offset), int(decide_only),
                              settings.position_tolerance_m, settings.rotation_tolerance_rad],
                      outputs=[wp.from_torch(q, dtype=vec7), wp.from_torch(position_error),
                               wp.from_torch(rotation_error), wp.from_torch(clearance)],
                      device=self._wp_device, stream=self._stream())
        return q, position_error, rotation_error, clearance

    def lift_ok(self, target_pos: torch.Tensor, target_quat_xyzw: torch.Tensor, q: torch.Tensor, heights, seed_offsets,
                max_jump_rad: float, table_offset: torch.Tensor | None = None) -> torch.Tensor:
        """The continuous lift from grasp solutions ``q`` (n, 7) of palm targets (base frame): per step ``heights[k]``
        (floats) above the target from the previous solution plus each of ``seed_offsets[k]`` (steps, S, 7), the
        ``select`` rule with a seed beyond ``max_jump_rad`` from the previous solution counted as colliding; whether
        every step succeeded (n,). Two launches per step, every problem through every step, no host read."""
        settings = self.settings
        count, seed_count = q.shape[0], seed_offsets.shape[1]
        target_pos = target_pos.to(self.device, torch.float32).contiguous()
        target_quat = target_quat_xyzw.to(self.device, torch.float32)
        target_quat = (target_quat / torch.linalg.vector_norm(target_quat, dim=-1, keepdim=True)).contiguous()
        offset = self._table_offset(table_offset, count)
        previous = q.to(self.device, torch.float32).clone().contiguous()
        ok = torch.ones(count, dtype=torch.int32, device=self.device)
        q_all = torch.empty(count, seed_count, 7, dtype=torch.float32, device=self.device)
        position_error = torch.empty(count, seed_count, dtype=torch.float32, device=self.device)
        rotation_error, clearance = torch.empty_like(position_error), torch.empty_like(position_error)
        if count:
            outputs = [wp.from_torch(q_all, dtype=vec7), wp.from_torch(position_error), wp.from_torch(rotation_error),
                       wp.from_torch(clearance)]
            for step, height in enumerate(heights):
                wp.launch(fr3_lift_step_kernel, dim=(count, seed_count),
                          inputs=[wp.from_torch(target_pos, dtype=wp.vec3), float(height),
                                  wp.from_torch(target_quat, dtype=wp.quat), wp.from_torch(previous, dtype=vec7),
                                  wp.from_torch(seed_offsets[step].contiguous(), dtype=vec7), self._lower,
                                  self._upper, settings.iterations, settings.damping, ROTATION_WEIGHT_M,
                                  settings.max_step_rad, self.chain, self.clearance_model, self.self_collision,
                                  wp.from_torch(offset), settings.position_tolerance_m,
                                  settings.rotation_tolerance_rad, float(max_jump_rad)],
                          outputs=outputs, device=self._wp_device, stream=self._stream())
                wp.launch(fr3_lift_select_kernel, dim=count,
                          inputs=[*outputs, self._limit_lower, self._limit_upper, settings.position_tolerance_m,
                                  settings.rotation_tolerance_rad, float(max_jump_rad),
                                  settings.wrist_singular_margin_rad, settings.j6_lower_margin_rad],
                          outputs=[wp.from_torch(previous, dtype=vec7), wp.from_torch(ok)],
                          device=self._wp_device, stream=self._stream())
        return ok.bool()

    def mount_clearance(self, palm_pos: torch.Tensor, palm_quat_xyzw: torch.Tensor) -> torch.Tensor:
        """The table clearance [m] of the parts rigid with the palm - the adapter pieces and link7 - for palm poses (base
        frame): a palm pose with a negative value has no arm solution."""
        palm_pos = palm_pos.to(self.device, torch.float32).contiguous()
        quat = palm_quat_xyzw.to(self.device, torch.float32)
        quat = (quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True)).contiguous()
        clearance = torch.empty(palm_pos.shape[0], dtype=torch.float32, device=self.device)
        if palm_pos.shape[0]:
            wp.launch(fr3_mount_clearance_kernel, dim=palm_pos.shape[0],
                      inputs=[wp.from_torch(palm_pos, dtype=wp.vec3), wp.from_torch(quat, dtype=wp.quat), self.chain,
                              self.clearance_model],
                      outputs=[wp.from_torch(clearance)], device=self._wp_device, stream=self._stream())
        return clearance

    def select(self, q, position_error, rotation_error, clearance, home: torch.Tensor | None = None) -> IKResult:
        """Per problem the successful seed (pose tolerances, clearance; every solution keeps the joint margin) with the
        largest joint margin - or, with ``home`` (7,), the one nearest to it in joint space - among the preferred wrists
        (J6 at least ``wrist_singular_margin_rad`` from pi and ``j6_lower_margin_rad`` above its lower limit) when a
        successful seed has one, else among every successful seed; else the one closest to success."""
        # Preferred successes above the other successes (|preference| < 1e2: joint-space distances and margins) above
        # the failures (<= -1e3); one launch (fr3_select_kernel).
        settings = self.settings
        count = q.shape[0]
        q = q.to(self.device, torch.float32).contiguous()
        position_error, rotation_error, clearance = (value.to(self.device, torch.float32).contiguous()
                                                     for value in (position_error, rotation_error, clearance))
        result = IKResult(q=torch.empty(count, 7, dtype=torch.float32, device=self.device),
                          ok=torch.empty(count, dtype=torch.bool, device=self.device),
                          position_error_m=torch.empty(count, dtype=torch.float32, device=self.device),
                          rotation_error_rad=torch.empty(count, dtype=torch.float32, device=self.device),
                          clearance_m=torch.empty(count, dtype=torch.float32, device=self.device),
                          margin_rad=torch.empty(count, dtype=torch.float32, device=self.device))
        if count:
            wp.launch(fr3_select_kernel, dim=count,
                      inputs=[wp.from_torch(q, dtype=vec7), wp.from_torch(position_error),
                              wp.from_torch(rotation_error), wp.from_torch(clearance), self._limit_lower,
                              self._limit_upper, settings.position_tolerance_m, settings.rotation_tolerance_rad,
                              settings.wrist_singular_margin_rad, settings.j6_lower_margin_rad,
                              int(home is not None), wp.from_torch(self._home_row(home), dtype=vec7)],
                      outputs=[wp.from_torch(result.q, dtype=vec7), wp.from_torch(result.ok, dtype=wp.bool),
                               wp.from_torch(result.position_error_m), wp.from_torch(result.rotation_error_rad),
                               wp.from_torch(result.clearance_m), wp.from_torch(result.margin_rad)],
                      device=self._wp_device, stream=self._stream())
        return result

    def _home_row(self, home: torch.Tensor | None) -> torch.Tensor:
        """``home`` (7,) as a (1, 7) float32 device row for the kernel (zeros without one: unused)."""
        if home is None:
            return torch.zeros(1, 7, dtype=torch.float32, device=self.device)
        return home.to(self.device, torch.float32).reshape(1, 7).contiguous()


def _quat_mul_xyzw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz), -1)


def _quat_rotate_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.linalg.cross(u, v, dim=-1)
    return v + w * t + torch.linalg.cross(u, t, dim=-1)


def _rotation_log_xyzw(q: torch.Tensor) -> torch.Tensor:
    q = torch.where(q[..., 3:] < 0.0, -q, q)
    v, w = q[..., :3], q[..., 3]
    s = torch.linalg.vector_norm(v, dim=-1)
    factor = torch.where(s < 1.0e-8, torch.full_like(s, 2.0), 2.0 * torch.atan2(s, w) / s.clamp_min(1.0e-12))
    return v * factor.unsqueeze(-1)


def reference_fk(q: torch.Tensor):
    """Torch reference of ``_palm_fk`` (any dtype): palm position, quaternion xyzw, joint axes (n, 7, 3), nodes
    (n, 8, 3), link8 quaternion xyzw."""
    dtype, device = q.dtype, q.device
    count = q.shape[0]
    rot = torch.zeros(count, 4, dtype=dtype, device=device)
    rot[:, 3] = 1.0
    pos = torch.zeros(count, 3, dtype=dtype, device=device)
    child = torch.tensor(_wxyz_to_xyzw(FR3_CHILD_ROT_WXYZ), dtype=dtype, device=device)
    child = child / child.norm()
    child_inv = torch.cat((-child[:3], child[3:]))
    x_axis = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=device).expand(count, 3)
    axes, nodes = [], []
    for i in range(7):
        pos = pos + _quat_rotate_xyzw(rot, torch.tensor(FR3_JOINT_PARENT_POSITION_M[i], dtype=dtype,
                                                        device=device).expand(count, 3))
        parent = torch.tensor(_wxyz_to_xyzw(FR3_JOINT_PARENT_ROT_WXYZ[i]), dtype=dtype, device=device)
        rot = _quat_mul_xyzw(rot, (parent / parent.norm()).expand(count, 4))
        axes.append(_quat_rotate_xyzw(rot, x_axis))
        nodes.append(pos)
        half = 0.5 * q[:, i]
        joint = torch.stack((torch.sin(half), torch.zeros_like(half), torch.zeros_like(half), torch.cos(half)), -1)
        rot = _quat_mul_xyzw(_quat_mul_xyzw(rot, joint), child_inv.expand(count, 4))
    flange = pos + _quat_rotate_xyzw(rot, torch.tensor([0.0, 0.0, FR3_FLANGE_OFFSET_M], dtype=dtype,
                                                       device=device).expand(count, 3))
    rotation, translation = mount_transform()
    mount_rot = torch.tensor(_wxyz_to_xyzw(matrix_to_quat_wxyz(rotation)), dtype=dtype, device=device)
    palm_pos = flange + _quat_rotate_xyzw(rot, torch.tensor(translation, dtype=dtype, device=device).expand(count, 3))
    palm_rot = _quat_mul_xyzw(rot, mount_rot.expand(count, 4))
    return palm_pos, palm_rot, torch.stack(axes, 1), torch.stack(nodes + [flange], 1), rot


def reference_solve(target_pos: torch.Tensor, target_quat_xyzw: torch.Tensor, seeds: torch.Tensor,
                    settings: IKSettings = IKSettings()) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch reference of ``fr3_ik_kernel``'s iterations (no clearance): q (n, S, 7), position and rotation errors."""
    count, seed_count = seeds.shape[:2]
    dtype = seeds.dtype
    limits = torch.tensor(FR3_JOINT_LIMITS_RAD, dtype=dtype, device=seeds.device)
    lower, upper = limits[:, 0] + settings.joint_margin_rad, limits[:, 1] - settings.joint_margin_rad
    q = torch.minimum(torch.maximum(seeds.reshape(-1, 7), lower), upper)
    goal_p = target_pos.to(dtype).repeat_interleave(seed_count, 0)
    goal_r = target_quat_xyzw.to(dtype)
    goal_r = (goal_r / goal_r.norm(dim=-1, keepdim=True)).repeat_interleave(seed_count, 0)
    eye = torch.eye(6, dtype=dtype, device=seeds.device)

    def residual(q):
        p, r, axes, nodes, _ = reference_fk(q)
        inverse = torch.cat((-r[:, :3], r[:, 3:]), -1)
        return p, axes, nodes, goal_p - p, _rotation_log_xyzw(_quat_mul_xyzw(goal_r, inverse))

    for _ in range(settings.iterations):
        p, axes, nodes, dp, dr = residual(q)
        e = torch.cat((dp, ROTATION_WEIGHT_M * dr), -1)
        linear = torch.linalg.cross(axes, p[:, None] - nodes[:, :7], dim=-1)
        jac = torch.cat((linear, ROTATION_WEIGHT_M * axes), -1).transpose(1, 2)
        y = torch.linalg.solve(jac @ jac.transpose(1, 2) + settings.damping ** 2 * eye, e.unsqueeze(-1))
        step = (jac.transpose(1, 2) @ y).squeeze(-1).clamp(-settings.max_step_rad, settings.max_step_rad)
        q = torch.minimum(torch.maximum(q + step, lower), upper)
    _, _, _, dp, dr = residual(q)
    return (q.reshape(count, seed_count, 7), dp.norm(dim=-1).reshape(count, seed_count),
            dr.norm(dim=-1).reshape(count, seed_count))


__all__ = [
    "TABLE_CLEARANCE_LINKS",
    "SELF_COLLISION_MARGIN_M",
    "FR3PalmKinematics",
    "IKResult",
    "IKSettings",
    "reference_fk",
    "polytope_arrays",
    "reference_solve",
    "convex_pair_distances",
    "self_collision_shapes",
    "table_polytopes",
]
