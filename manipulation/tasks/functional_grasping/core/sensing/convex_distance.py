"""Memory-bounded convex-union distance and deciding-plane gradient.

Extracted from the frozen A geometry kernel; runtime dependencies are torch and
Warp only. Distances are exact penetration depths inside a convex piece and
plane-distance lower bounds outside. Memory grows with the query count.
"""

from __future__ import annotations

import torch
import warp as wp

wp.init()


@wp.kernel
def _union_sdf_kernel(points: wp.array(dtype=wp.vec3), planes: wp.array(dtype=wp.vec4, ndim=2),
                      plane_counts: wp.array(dtype=wp.int32), distance: wp.array(dtype=wp.float32),
                      normal: wp.array(dtype=wp.vec3)):
    tid = wp.tid()
    x = points[tid]
    best = float(1.0e9)
    best_normal = wp.vec3(0.0, 0.0, 0.0)
    for piece in range(plane_counts.shape[0]):
        piece_max = float(-1.0e9)
        piece_normal = wp.vec3(0.0, 0.0, 0.0)
        for face in range(plane_counts[piece]):
            plane = planes[piece, face]
            n = wp.vec3(plane[0], plane[1], plane[2])
            value = wp.dot(n, x) + plane[3]
            if value > piece_max:
                piece_max = value
                piece_normal = n
        if piece_max < best:
            best = piece_max
            best_normal = piece_normal
    distance[tid] = best
    normal[tid] = best_normal


@wp.kernel
def _object_union_sdf_kernel(points: wp.array(dtype=wp.vec3), env_object: wp.array(dtype=wp.int32),
                             points_per_env: int, planes: wp.array(dtype=wp.vec4, ndim=3),
                             plane_counts: wp.array(dtype=wp.int32, ndim=2), piece_counts: wp.array(dtype=wp.int32),
                             distance: wp.array(dtype=wp.float32)):
    """_union_sdf_kernel's distance of every point to the pieces of its environment's object (one table row per
    object); a point whose object index lies outside the table keeps its value."""
    tid = wp.tid()
    obj = env_object[tid // points_per_env]
    if obj < 0 or obj >= piece_counts.shape[0]:
        return
    x = points[tid]
    best = float(1.0e9)
    for piece in range(piece_counts[obj]):
        piece_max = float(-1.0e9)
        for face in range(plane_counts[obj, piece]):
            plane = planes[obj, piece, face]
            n = wp.vec3(plane[0], plane[1], plane[2])
            value = wp.dot(n, x) + plane[3]
            if value > piece_max:
                piece_max = value
        if piece_max < best:
            best = piece_max
    distance[tid] = best


def object_planes_table(objects) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One padded table of several objects' pieces: planes (O, P, F, 4), plane counts (O, P) and piece counts (O,),
    from each object's (planes (P_o, F_o, 4), plane counts (P_o,)); padded entries are never read."""
    if not objects:
        raise ValueError("The object table needs at least one object.")
    device = objects[0][0].device
    pieces = max(planes.shape[0] for planes, _ in objects)
    faces = max(planes.shape[1] for planes, _ in objects)
    table = torch.zeros(len(objects), pieces, faces, 4, dtype=torch.float32, device=device)
    plane_counts = torch.zeros(len(objects), pieces, dtype=torch.int32, device=device)
    piece_counts = torch.zeros(len(objects), dtype=torch.int32, device=device)
    for index, (planes, counts) in enumerate(objects):
        table[index, :planes.shape[0], :planes.shape[1]] = planes.to(torch.float32)
        plane_counts[index, :counts.shape[0]] = counts.to(torch.int32)
        piece_counts[index] = planes.shape[0]
    return table.contiguous(), plane_counts.contiguous(), piece_counts


def object_union_signed_distance(points: torch.Tensor, env_object: torch.Tensor, table, out: torch.Tensor) -> None:
    """union_signed_distance for a batch of environments with different objects, in one launch: points (n, ..., 3)
    float32 on a CUDA device, ``env_object`` (n,) each environment's row of ``table`` (object_planes_table). Writes
    each point's distance into ``out`` (n, ...) float32; points of an environment whose index lies outside the table
    keep their value in ``out``. The arithmetic per point is _union_sdf_kernel's (same loops, same expression)."""
    planes, plane_counts, piece_counts = table
    count = points.shape[0]
    if out.shape != points.shape[:-1] or out.dtype != torch.float32 or not out.is_contiguous():
        raise ValueError("The distance output must be a contiguous float32 tensor of the points' leading shape.")
    flat = points.detach().reshape(-1, 3).contiguous().float()
    if not flat.shape[0]:
        return
    wp.launch(_object_union_sdf_kernel, dim=flat.shape[0],
              inputs=[wp.from_torch(flat, dtype=wp.vec3), wp.from_torch(env_object.to(torch.int32).contiguous()),
                      flat.shape[0] // count, wp.from_torch(planes, dtype=wp.vec4),
                      wp.from_torch(plane_counts), wp.from_torch(piece_counts)],
              outputs=[wp.from_torch(out.view(-1))],
              device=str(flat.device), stream=wp.stream_from_torch(flat.device))


class UnionSignedDistance(torch.autograd.Function):
    """d(points) for points (N, 3) float32 on a CUDA device; backward uses the deciding plane's normal."""

    @staticmethod
    def forward(ctx, points: torch.Tensor, planes: torch.Tensor, plane_counts: torch.Tensor) -> torch.Tensor:
        flat = points.detach().reshape(-1, 3).contiguous().float()
        distance = torch.empty(flat.shape[0], device=flat.device, dtype=torch.float32)
        normal = torch.empty_like(flat)
        if flat.shape[0]:
            wp.launch(_union_sdf_kernel, dim=flat.shape[0],
                      inputs=[wp.from_torch(flat, dtype=wp.vec3), wp.from_torch(planes, dtype=wp.vec4),
                              wp.from_torch(plane_counts, dtype=wp.int32)],
                      outputs=[wp.from_torch(distance), wp.from_torch(normal, dtype=wp.vec3)],
                      device=str(flat.device), stream=wp.stream_from_torch(flat.device))
        ctx.save_for_backward(normal)
        ctx.shape = points.shape
        return distance.reshape(points.shape[:-1]).to(points.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (normal,) = ctx.saved_tensors
        grad = grad_output.reshape(-1, 1).float() * normal
        return grad.reshape(ctx.shape).to(grad_output.dtype), None, None


def union_signed_distance(points: torch.Tensor, planes: torch.Tensor, plane_counts: torch.Tensor) -> torch.Tensor:
    """Signed distance bound (...,) of points (..., 3) to the union of convex pieces (planes (P, F, 4) float32 with
    plane_counts (P,) int32 valid planes per piece)."""
    return UnionSignedDistance.apply(points, planes, plane_counts)
