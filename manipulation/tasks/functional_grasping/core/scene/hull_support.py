"""CUDA support functions without environment-by-all-objects intermediates."""
from __future__ import annotations

import torch
import warp as wp

wp.init()


@wp.func
def object_minimum_t(qx: float, qy: float, qz: float, qw: float, obj: int, points: wp.array3d(dtype=wp.float32),
                     sizes: wp.array(dtype=wp.int32)):
    """The lowest hull point's height relative to the object origin at orientation (qx, qy, qz, qw) (normalised here):
    the support function in -Z (the kernel below and core/sensing/object_clearance.py's tick, in modules with the same
    options, so the same bits)."""
    norm = wp.max(wp.sqrt(qx*qx + qy*qy + qz*qz + qw*qw), 1.e-12)
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    rz = wp.vec3(2. * (x*z - y*w), 2. * (y*z + x*w), 1. - 2. * (x*x + y*y))
    lowest = float(wp.inf)
    for v in range(sizes[obj]):
        point = wp.vec3(points[obj, v, 0], points[obj, v, 1], points[obj, v, 2])
        lowest = wp.min(lowest, wp.dot(rz, point))
    return lowest


@wp.kernel(enable_backward=False)
def _object_minimum(q: wp.array2d(dtype=wp.float32), objects: wp.array(dtype=wp.int64),
                    points: wp.array3d(dtype=wp.float32), sizes: wp.array(dtype=wp.int32),
                    cached_q: wp.array2d(dtype=wp.float32), cached_min: wp.array(dtype=wp.float32),
                    use_cache: int, out: wp.array(dtype=wp.float32)):
    e = wp.tid()
    x, y, z, w = float(q[e, 0]), float(q[e, 1]), float(q[e, 2]), float(q[e, 3])
    if use_cache != 0:
        if x == cached_q[e, 0] and y == cached_q[e, 1] and z == cached_q[e, 2] and w == cached_q[e, 3]:
            out[e] = cached_min[e]
            return
        cached_q[e, 0] = x
        cached_q[e, 1] = y
        cached_q[e, 2] = z
        cached_q[e, 3] = w
    lowest = object_minimum_t(x, y, z, w, int(objects[e]), points, sizes)
    out[e] = lowest
    if use_cache != 0:
        cached_min[e] = lowest


@wp.func
def _rotate(xyz: wp.vec3, w: float, v: wp.vec3, inverse: bool):
    t = 2. * wp.cross(xyz, v)
    if inverse:
        return v - w * t + wp.cross(xyz, t)
    return v + w * t + wp.cross(xyz, t)


@wp.kernel(enable_backward=False)
def _hand_minimum(poses: wp.array3d(dtype=wp.float32), objects: wp.array2d(dtype=wp.float32),
                  up: wp.array2d(dtype=wp.float32), rest: wp.array(dtype=wp.float32),
                  vertices: wp.array3d(dtype=wp.float32), sizes: wp.array(dtype=wp.int32),
                  out: wp.array2d(dtype=wp.float32)):
    e, body = wp.tid()
    object_xyz = wp.vec3(objects[e, 3], objects[e, 4], objects[e, 5])
    up_w = _rotate(object_xyz, objects[e, 6], wp.vec3(up[e, 0], up[e, 1], up[e, 2]), False)
    body_xyz = wp.vec3(poses[e, body, 3], poses[e, body, 4], poses[e, body, 5])
    direction = _rotate(body_xyz, poses[e, body, 6], up_w, True)
    lowest = float(wp.inf)
    for v in range(sizes[body]):
        point = wp.vec3(vertices[body, v, 0], vertices[body, v, 1], vertices[body, v, 2])
        lowest = wp.min(lowest, wp.dot(direction, point))
    offset = wp.vec3(poses[e, body, 0] - objects[e, 0], poses[e, body, 1] - objects[e, 1],
                     poses[e, body, 2] - objects[e, 2])
    out[e, body] = rest[e] + lowest + wp.dot(up_w, offset)


def object_minimum(quaternions, object_index, points, sizes, cache=None):
    out = torch.empty(quaternions.shape[0], device=quaternions.device, dtype=quaternions.dtype)
    cached_q, cached_min = (quaternions, out) if cache is None else cache
    wp.launch(_object_minimum, dim=out.numel(), inputs=[wp.from_torch(t) for t in
        (quaternions, object_index, points, sizes, cached_q, cached_min)] + [int(cache is not None)],
        outputs=[wp.from_torch(out)], device=str(quaternions.device),
        stream=wp.stream_from_torch(torch.cuda.current_stream(quaternions.device)))
    return out


def hand_minimum(poses, objects, up, rest, vertices, sizes):
    out = torch.empty(poses.shape[:2], device=poses.device, dtype=poses.dtype)
    wp.launch(_hand_minimum, dim=out.shape, inputs=[wp.from_torch(t) for t in
        (poses, objects, up, rest, vertices, sizes)], outputs=[wp.from_torch(out)],
        device=str(poses.device), stream=wp.stream_from_torch(torch.cuda.current_stream(poses.device)))
    return out
