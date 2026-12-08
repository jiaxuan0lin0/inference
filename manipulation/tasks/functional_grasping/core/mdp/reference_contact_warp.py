"""Warp kernel of the reference-contact distance: one thread per environment and reference point, the closest point of
the point's link (and, for a DP annotation, the same finger's elastomer pad) over the link's accepted (palmar / side)
triangles. Ported unchanged from the r16e2 line's arm B/D (reference_distance_warp.py). exp/side-lift-20261115: N's
patch kernel also writes the closest patch point's signed offset (side-aware N). exp/way-potential-20261122: the
way-excess lookup (the detour excess of a per-(target, ball) grid in the object frame; outside the grid's box at the
point where the segment to the field's centre enters it) that the AdjustOnTable finger-node term reads
(stages/adjustontable/hand_nodes.py); free_way_v2's row distance left with the reference-contact term's use on
exp/fr3-nodes-20261123. Plan C (exp/fr3-planc-20261125): the patch row as one function (patch_row) of the subset kernel
and of K's traversal over every environment (kept_patch_distance_angles), which masks itself on the device by the kept
row and the target's coverage before any per-row work. The best-so-far recall of AdjustOnTable (the user 11-27: B3's
plain recall at row 0, its direction-aware one on the other recall rows): both distances of every row in one masked
pass (recall_row_distances)."""

import warp as wp

wp.init()


@wp.func
def closest(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = wp.dot(ab, ap), wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3, d4 = wp.dot(ab, bp), wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / (d1 - d3)) * ab
    cp = p - c
    d5, d6 = wp.dot(ab, cp), wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    den = 1.0 / (va + vb + vc)
    return a + (vb * den) * ab + (vc * den) * ac


@wp.kernel
def contact_distances(
    slots: wp.array(dtype=int), points: wp.array2d(dtype=wp.vec3),
    bodies: wp.array3d(dtype=int), valid: wp.array2d(dtype=int),
    poses: wp.array3d(dtype=float), objects: wp.array2d(dtype=float),
    triangles: wp.array2d(dtype=wp.vec3), ranges: wp.array2d(dtype=int),
    output: wp.array2d(dtype=float)):
    n, k = wp.tid()
    s = slots[n]
    best = float(wp.inf)
    if valid[s, k] != 0:
        oq = wp.quat(objects[n, 3], objects[n, 4], objects[n, 5], objects[n, 6])
        world = wp.quat_rotate(oq, points[s, k]) + wp.vec3(objects[n, 0], objects[n, 1], objects[n, 2])
        for alias in range(2):
            body = bodies[s, k, alias]
            if body >= 0:
                bq = wp.quat(poses[n, body, 3], poses[n, body, 4], poses[n, body, 5], poses[n, body, 6])
                local = wp.quat_rotate_inv(bq, world - wp.vec3(poses[n, body, 0], poses[n, body, 1], poses[n, body, 2]))
                start = ranges[body, 0]
                count = ranges[body, 1]
                for offset in range(count):
                    j = start + offset
                    delta = local - closest(local, triangles[j, 0], triangles[j, 1], triangles[j, 2])
                    best = wp.min(best, wp.dot(delta, delta))
    output[n, k] = wp.sqrt(best)


@wp.kernel
def contact_point_normal_distances(
    slots: wp.array(dtype=int), points: wp.array2d(dtype=wp.vec3), row_normals: wp.array2d(dtype=wp.vec3),
    bodies: wp.array3d(dtype=int), valid: wp.array2d(dtype=int),
    poses: wp.array3d(dtype=float), objects: wp.array2d(dtype=float),
    triangles: wp.array2d(dtype=wp.vec3), triangle_normals: wp.array(dtype=wp.vec3), ranges: wp.array2d(dtype=int),
    lengths: wp.array(dtype=float), output: wp.array2d(dtype=float)):
    """The direction-aware recall's D (reference_contact.py, AdjustOnTable): min over the row's alias bodies and their
    accepted triangles of sqrt(d(p_r, triangle)^2 + l^2 (1 + n_r . h) / 2), the distance and the normal term of the SAME
    triangle (h its outward normal; n_r the row's outward object normal, rotated into the body frame like the point)."""
    n, k = wp.tid()
    s = slots[n]
    best = float(wp.inf)
    if valid[s, k] != 0:
        oq = wp.quat(objects[n, 3], objects[n, 4], objects[n, 5], objects[n, 6])
        world = wp.quat_rotate(oq, points[s, k]) + wp.vec3(objects[n, 0], objects[n, 1], objects[n, 2])
        normal_world = wp.quat_rotate(oq, row_normals[s, k])
        scale = 0.5 * lengths[n] * lengths[n]
        for alias in range(2):
            body = bodies[s, k, alias]
            if body >= 0:
                bq = wp.quat(poses[n, body, 3], poses[n, body, 4], poses[n, body, 5], poses[n, body, 6])
                local = wp.quat_rotate_inv(bq, world - wp.vec3(poses[n, body, 0], poses[n, body, 1], poses[n, body, 2]))
                normal = wp.quat_rotate_inv(bq, normal_world)
                start = ranges[body, 0]
                count = ranges[body, 1]
                for offset in range(count):
                    j = start + offset
                    delta = local - closest(local, triangles[j, 0], triangles[j, 1], triangles[j, 2])
                    value = wp.dot(delta, delta) + scale * wp.max(1.0 + wp.dot(normal, triangle_normals[j]), 0.0)
                    best = wp.min(best, value)
    output[n, k] = wp.sqrt(best)


@wp.func
def patch_row(world: wp.vec3, normal_world: wp.vec3, bq: wp.quat, bp: wp.vec3, facing: wp.vec3, start: int,
              count: int, patch_triangles: wp.array(dtype=int), triangles: wp.array2d(dtype=wp.vec3)):
    """One used row's (d, theta, sigma) (contact_patch_distance_angles): the row's object point ``world`` and outward
    normal ``normal_world`` (world frame), its hand body's orientation ``bq`` and position ``bp``, the calibrated facing
    direction ``facing`` (body frame) and its region patch (global triangle ids patch_triangles[start .. start +
    count))."""
    local = wp.quat_rotate_inv(bq, world - bp)
    reversed_normal = -wp.quat_rotate_inv(bq, normal_world)
    squared = float(wp.inf)
    # The first strict improvement's offset p_r - x* (body frame), beside the unchanged minimum.
    tracked = float(wp.inf)
    nearest = wp.vec3(0.0, 0.0, 0.0)
    for offset in range(count):
        j = patch_triangles[start + offset]
        delta = local - closest(local, triangles[j, 0], triangles[j, 1], triangles[j, 2])
        candidate = wp.dot(delta, delta)
        squared = wp.min(squared, candidate)
        if candidate < tracked:
            tracked = candidate
            nearest = delta
    best = wp.sqrt(squared)
    # atan2(|a x b|, a . b): accurate near 0 and pi (acos of a float32 dot is not, ~3e-4 rad at 0).
    theta = wp.atan2(wp.length(wp.cross(facing, reversed_normal)), wp.dot(facing, reversed_normal))
    # nearest = p_r - x* and reversed_normal = -n_r (both body frame): (x* - p_r) . n_r.
    sigma = wp.dot(nearest, reversed_normal)
    return wp.vec3(best, theta, sigma)


@wp.kernel
def contact_patch_distance_angles(
    slots: wp.array(dtype=int), points: wp.array2d(dtype=wp.vec3), row_normals: wp.array2d(dtype=wp.vec3),
    row_bodies: wp.array2d(dtype=int), facing: wp.array2d(dtype=wp.vec3), spans: wp.array3d(dtype=int),
    patch_triangles: wp.array(dtype=int), poses: wp.array3d(dtype=float), objects: wp.array2d(dtype=float),
    triangles: wp.array2d(dtype=wp.vec3), distance: wp.array2d(dtype=float), angle: wp.array2d(dtype=float),
    signed_offset: wp.array2d(dtype=float)):
    """N's per-row patch distance and facing angle (reference_contact.py, ReferencePatchScore): one thread per
    environment and table row; a used row (its region's hand body >= 0) takes d = the smallest distance from the row's
    object point to its region's patch triangles (global ids patch_triangles[start .. start + count)) and theta = the
    angle in [0, pi] between the row's calibrated facing direction h*_r (body frame) and the reversed row normal -n_r
    brought into the body frame (0 at the reference grasp; independent of the triangles). Side-aware N
    (exp/side-lift-20261115, the side branch's 7421673): sigma = (x* - p_r) . n_r, x* the patch point realising d (the
    first triangle at the minimum), evaluated in the body frame (> 0: the patch is in front of the reference face, < 0:
    behind it). Unused rows: d = +inf, theta = 0, sigma = 0. ``poses`` (n, geometry bodies, 7)."""
    n, k = wp.tid()
    s = slots[n]
    body = row_bodies[s, k]
    row = wp.vec3(float(wp.inf), 0.0, 0.0)
    if body >= 0:
        oq = wp.quat(objects[n, 3], objects[n, 4], objects[n, 5], objects[n, 6])
        world = wp.quat_rotate(oq, points[s, k]) + wp.vec3(objects[n, 0], objects[n, 1], objects[n, 2])
        normal_world = wp.quat_rotate(oq, row_normals[s, k])
        bq = wp.quat(poses[n, body, 3], poses[n, body, 4], poses[n, body, 5], poses[n, body, 6])
        bp = wp.vec3(poses[n, body, 0], poses[n, body, 1], poses[n, body, 2])
        row = patch_row(world, normal_world, bq, bp, facing[s, k], spans[s, k, 0], spans[s, k, 1], patch_triangles,
                        triangles)
    distance[n, k] = row[0]
    angle[n, k] = row[1]
    signed_offset[n, k] = row[2]


@wp.func
def target_slot(targets: wp.array(dtype=wp.int64), goal: wp.int64):
    """The row of ``goal`` in the sorted target ids ``targets`` (binary search; ReferenceTable.slots), -1 if absent."""
    lo = int(0)
    hi = targets.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if targets[mid] < goal:
            lo = mid + 1
        else:
            hi = mid
    slot = int(-1)
    if hi >= 0:
        if targets[lo] == goal:
            slot = lo
    return slot


@wp.kernel
def kept_patch_distance_angles(
    goals: wp.array(dtype=wp.int64), target_ids: wp.array(dtype=wp.int64), covered: wp.array(dtype=wp.bool),
    kept: wp.array(dtype=wp.bool), include: wp.array(dtype=wp.bool), install: int,
    points: wp.array2d(dtype=wp.vec3), row_normals: wp.array2d(dtype=wp.vec3), row_bodies: wp.array2d(dtype=int),
    facing: wp.array2d(dtype=wp.vec3), spans: wp.array3d(dtype=int), patch_triangles: wp.array(dtype=int),
    body_links: wp.array(dtype=int), poses: wp.array3d(dtype=float), objects: wp.array2d(dtype=float),
    triangles: wp.array2d(dtype=wp.vec3), distance: wp.array2d(dtype=float), angle: wp.array2d(dtype=float),
    signed_offset: wp.array2d(dtype=float), active: wp.array(dtype=int), slots: wp.array(dtype=int)):
    """Plan C's K traversal (stages/adjustontable/reference_guidance.py; PLAN_C_v2 appendix R2 (4)), masked on the
    device BEFORE any per-row work: one thread per environment and table row over every environment; an environment
    traverses only on a kept row (``kept``; K is live through the lift and strict rows, no lock at C: the user 11-25,
    b2), of a target in the table with at least two
    validated reference fingers (``covered``) - and, at a restore's install (``install`` != 0), only if ``include``.
    Thread k = 0 writes ``active`` (1 / 0) and the table row ``slots`` (-1 when not active). An active environment's
    rows take contact_patch_distance_angles' values bit for bit (the same patch_row; ``poses`` (n, links, 7) the
    articulation's link poses, ``body_links`` the geometry bodies' link indices); an inactive environment's row
    buffers are left untouched (nothing reads them)."""
    n, k = wp.tid()
    go = kept[n]
    if install != 0:
        go = go and include[n]
    slot = int(-1)
    if go:
        slot = target_slot(target_ids, goals[n])
    ok = False
    if slot >= 0:
        ok = covered[slot]
    if k == 0:
        active[n] = int(ok)
        if ok:
            slots[n] = slot
        else:
            slots[n] = -1
    if not ok:
        return
    body = row_bodies[slot, k]
    row = wp.vec3(float(wp.inf), 0.0, 0.0)
    if body >= 0:
        link = body_links[body]
        oq = wp.quat(objects[n, 3], objects[n, 4], objects[n, 5], objects[n, 6])
        world = wp.quat_rotate(oq, points[slot, k]) + wp.vec3(objects[n, 0], objects[n, 1], objects[n, 2])
        normal_world = wp.quat_rotate(oq, row_normals[slot, k])
        bq = wp.quat(poses[n, link, 3], poses[n, link, 4], poses[n, link, 5], poses[n, link, 6])
        bp = wp.vec3(poses[n, link, 0], poses[n, link, 1], poses[n, link, 2])
        row = patch_row(world, normal_world, bq, bp, facing[slot, k], spans[slot, k, 0], spans[slot, k, 1],
                        patch_triangles, triangles)
    distance[n, k] = row[0]
    angle[n, k] = row[1]
    signed_offset[n, k] = row[2]


@wp.kernel
def recall_row_distances(
    goals: wp.array(dtype=wp.int64), target_ids: wp.array(dtype=wp.int64), covered: wp.array(dtype=wp.bool),
    level: wp.array(dtype=wp.int64), evaluated_rows: wp.array(dtype=wp.bool), include: wp.array(dtype=wp.bool),
    install: int, points: wp.array2d(dtype=wp.vec3), row_normals: wp.array2d(dtype=wp.vec3),
    bodies: wp.array3d(dtype=int), valid: wp.array2d(dtype=wp.bool), body_links: wp.array(dtype=int),
    poses: wp.array3d(dtype=float), objects: wp.array2d(dtype=float), triangles: wp.array2d(dtype=wp.vec3),
    triangle_normals: wp.array(dtype=wp.vec3), ranges: wp.array2d(dtype=int), length: float,
    distance: wp.array2d(dtype=float), normal_distance: wp.array2d(dtype=float), active: wp.array(dtype=int)):
    """B3's recall rows of AdjustOnTable's best-so-far recall (stages/adjustontable/reference_guidance.py), masked on
    the device BEFORE any per-row work: one thread per environment and table row; an environment evaluates only at a
    bound ladder row ``level`` (1-based) whose ``evaluated_rows`` flag is on (a row where a recall quantity's gate is
    open or opens later) of a target in the table with at least two validated reference fingers (``covered``) - and,
    at an install (``install`` != 0), only if ``include``. Thread k = 0 writes ``active`` (1 / 0); an inactive
    environment's rows are left untouched (nothing reads them). A validated row takes, in ONE pass over its alias
    bodies (its link, a DP's pad; ``body_links`` their articulation links in ``poses`` (n, links, 7)) and their
    accepted triangles, the plain distance d = min sqrt(|p_r - x|^2) (contact_distances) and the point-normal distance
    D = min sqrt(|p_r - x|^2 + l^2 max(1 + n_r . h, 0) / 2) of the same triangle candidate
    (contact_point_normal_distances, l = ``length``); an invalid row +inf; a non-finite object or body pose NaN."""
    n, k = wp.tid()
    go = True
    if install != 0:
        go = include[n]
    slot = int(-1)
    if go:
        slot = target_slot(target_ids, goals[n])
    ok = False
    if slot >= 0:
        ok = covered[slot] and evaluated_rows[int(level[n]) - 1]
    if k == 0:
        active[n] = int(ok)
    if not ok:
        return
    plain = float(wp.inf)
    best = float(wp.inf)
    bad = False
    if valid[slot, k]:
        oq = wp.quat(objects[n, 3], objects[n, 4], objects[n, 5], objects[n, 6])
        world = wp.quat_rotate(oq, points[slot, k]) + wp.vec3(objects[n, 0], objects[n, 1], objects[n, 2])
        normal_world = wp.quat_rotate(oq, row_normals[slot, k])
        scale = 0.5 * length * length
        for alias in range(2):
            body = bodies[slot, k, alias]
            if body >= 0:
                link = body_links[body]
                bq = wp.quat(poses[n, link, 3], poses[n, link, 4], poses[n, link, 5], poses[n, link, 6])
                local = wp.quat_rotate_inv(bq, world - wp.vec3(poses[n, link, 0], poses[n, link, 1], poses[n, link, 2]))
                normal = wp.quat_rotate_inv(bq, normal_world)
                if not (wp.isfinite(local) and wp.isfinite(normal)):
                    bad = True
                else:
                    start = ranges[body, 0]
                    count = ranges[body, 1]
                    for offset in range(count):
                        j = start + offset
                        delta = local - closest(local, triangles[j, 0], triangles[j, 1], triangles[j, 2])
                        squared = wp.dot(delta, delta)
                        plain = wp.min(plain, squared)
                        value = squared + scale * wp.max(1.0 + wp.dot(normal, triangle_normals[j]), 0.0)
                        best = wp.min(best, value)
    if bad:
        distance[n, k] = float(wp.nan)
        normal_distance[n, k] = float(wp.nan)
    else:
        distance[n, k] = wp.sqrt(plain)
        normal_distance[n, k] = wp.sqrt(best)


@wp.func
def ray_exit(c: float, d: float, low: float, top: float):
    """Along one axis, the parameter s where the ray c + s d leaves [low, top] (inf when it does not move along it)."""
    s = float(wp.inf)
    if d > 0.0:
        s = (top - c) / d
    elif d < 0.0:
        s = (low - c) / d
    return s


@wp.func
def way_excess(field: int, local: wp.vec3, origin: wp.array(dtype=wp.vec3), field_centre: wp.array(dtype=wp.vec3),
               shape: wp.array2d(dtype=int), offset: wp.array(dtype=int), spacing: float, unit: float,
               data: wp.array(dtype=wp.int16)):
    """The detour excess [m] of grid ``field`` at ``local`` (object frame), the table's lookup (wayfield2.lookup):
    with c0 = field_centre[field] and the box [origin, origin + (n - 1) spacing] (the table's own spacing), q = c0 +
    (local - c0) clip(s, 0, 1), s the smallest over the axes of ray_exit of the ray from c0 through local - q = local
    inside the box (s >= 1), else the point where the segment from local to c0 enters it (outside the box nothing
    blocks that segment) -; then g = (q - origin) / spacing clamped to the grid, trilinear over the 8 surrounding cells
    (cell (i, j, k) at offset + (i * ny + j) * nz + k), times unit. A non-finite point (an invalid simulated state)
    reads no cell and gives 0. (free_way_v1 clamped local itself to the grid: outside the box the nearest boundary
    cell.)"""
    nx = shape[field, 0]
    ny = shape[field, 1]
    nz = shape[field, 2]
    if not (wp.isfinite(local[0]) and wp.isfinite(local[1]) and wp.isfinite(local[2])):
        return 0.0
    low = origin[field]
    top = low + spacing * wp.vec3(float(nx - 1), float(ny - 1), float(nz - 1))
    c = field_centre[field]
    d = local - c
    s = wp.min(ray_exit(c[0], d[0], low[0], top[0]),
               wp.min(ray_exit(c[1], d[1], low[1], top[1]), ray_exit(c[2], d[2], low[2], top[2])))
    q = local
    if s < 1.0:
        q = c + d * wp.max(s, 0.0)
    g = q - low
    gx = wp.clamp(g[0] / spacing, 0.0, float(nx - 1))
    gy = wp.clamp(g[1] / spacing, 0.0, float(ny - 1))
    gz = wp.clamp(g[2] / spacing, 0.0, float(nz - 1))
    ix = wp.min(int(wp.floor(gx)), nx - 2)
    iy = wp.min(int(wp.floor(gy)), ny - 2)
    iz = wp.min(int(wp.floor(gz)), nz - 2)
    tx = gx - float(ix)
    ty = gy - float(iy)
    tz = gz - float(iz)
    base = offset[field] + (ix * ny + iy) * nz + iz
    step_y = nz
    step_x = ny * nz
    c00 = (1.0 - tz) * float(data[base]) + tz * float(data[base + 1])
    c01 = (1.0 - tz) * float(data[base + step_y]) + tz * float(data[base + step_y + 1])
    c10 = (1.0 - tz) * float(data[base + step_x]) + tz * float(data[base + step_x + 1])
    c11 = (1.0 - tz) * float(data[base + step_x + step_y]) + tz * float(data[base + step_x + step_y + 1])
    c0 = (1.0 - ty) * c00 + ty * c01
    c1 = (1.0 - ty) * c10 + ty * c11
    return unit * ((1.0 - tx) * c0 + tx * c1)


