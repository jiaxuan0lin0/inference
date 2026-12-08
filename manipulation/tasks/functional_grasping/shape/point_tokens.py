"""Exact local surface tokens of the hand keypoints (the actor's hand-object geometry and attention readout).

Per BASE object (unit scale, shared by all its registered scales), one table row built offline
(scripts/functional_grasping/build_point_token_table.py):

* ``points`` (2048, 3): the dataset's ORIGINAL farthest-point-ordered surface cloud (the merged shards' ``points``);
  every prefix of the FPS order is itself an FPS sample (checked on all 5,694 objects in the 11-18 audit,
  tmp/aot-cloud-audit-M9DCxrJI/round4), so the three levels are the prefixes 2048, 256 and 32;
* ``normals`` (2048, 3) and ``face`` (2048,): per point the nearest triangle of the unit-scale VISUAL mesh (Warp's CPU
  BVH, ``mesh_query_point_no_sign``) and its outward winding normal, fixed once and shared by every scale (re-querying
  per scale changed the face of 3 of 409,600 points, 2 of them by more than 30 degrees);
* per level a complete binary tree over the prefix (median split of the longest node axis, leaf capacity 8, leaves
  hold sorted original ids): ``order`` (2336,) int16 leaf ids and ``lower`` / ``upper`` (581, 3) node boxes.

A registered object's metric point is the unit point x the TargetSet object's scale (float32 product, the same in the
query and the reconstruction).

Per control step ONE Warp kernel over (environment, keypoint, level): the keypoint in the object frame (the pose
reading of ``hand_object_geometry``), the exact 8 nearest points of each level (box-pruned tree search; equal distances
break by the smaller original id, the same order as an exhaustive scan) and the compact snapshot the policy group stores
(``SNAPSHOT_WIDTH`` = 275 float32 columns, 1100 bytes per environment-step):

* [0, 216): the 432 point ids (keypoint-major, level fine -> coarse, rank by distance), two per column as the float32 bit
  pattern ``0x3F800000 | id_odd << 11 | id_even`` (a float in [1, 2): exact through every copy, finite);
* [216, 270): the 18 keypoints in the object frame, metres, float32;
* [270, 274): the palm <- object quaternion (x, y, z, w);
* [274]: the object's registration (catalog slot) as the bit pattern ``0x3F800000 | slot``.

The model rebuilds the tokens from the snapshot and the resident point / normal table with ONE kernel
(:func:`reconstruct_tokens`), in the rollout and in the PPO update alike: per (keypoint, token) in the palm frame
``r / 0.05 m`` (point - keypoint, 3), the point's normal (3), ``|r| / 0.05 m`` (1) and the keypoint's signed distance
to the point's tangent plane, -r . n (positive outside), in the bounded code u of shape/distance_code.py (1).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import warp as wp

from .distance_code import DISTANCE_CAP, DISTANCE_KNEE, signed_distance_code

wp.init()

POINT_TOKEN_TABLE_SCHEMA = "functional_grasping.point_token_table/v1"
POINT_TOKEN_TABLE_PATH = Path("/home/scc/pb24261876/ws/datasets/sharpa_object_point_tokens_v1/point_token_table.npz")
CLOUD_POINTS = 2048
LEVEL_PREFIXES = (2048, 256, 32)
NEIGHBOURS = 8
LEVELS = len(LEVEL_PREFIXES)
TOKENS = LEVELS * NEIGHBOURS
TOKEN_FEATURES = 8
RELATIVE_SCALE_M = 0.05
# 1 / 0.05 m, exact in float32: the kernels multiply by it.
RELATIVE_GAIN = 20.0
# The trees: leaves of 8 points; node and leaf-id offsets of the three levels in one packed row.
LEAF = 8
NODE_COUNTS = tuple(2 * (n // LEAF) - 1 for n in LEVEL_PREFIXES)          # 511, 63, 7
NODE_OFFSETS = (0, NODE_COUNTS[0], NODE_COUNTS[0] + NODE_COUNTS[1])       # 0, 511, 574
NODES = sum(NODE_COUNTS)                                                    # 581
ORDER_OFFSETS = (0, LEVEL_PREFIXES[0], LEVEL_PREFIXES[0] + LEVEL_PREFIXES[1])   # 0, 2048, 2304
ORDER_LENGTH = sum(LEVEL_PREFIXES)                                          # 2336
FIRST_LEAF = tuple(n // LEAF - 1 for n in LEVEL_PREFIXES)                   # 255, 31, 3
# The snapshot columns.
INTEGER_TAG = 0x3F800000
ID_BITS = 11
PACKED_ID_COLUMNS = 18 * TOKENS // 2                                        # 216
KEYPOINT_COLUMN = PACKED_ID_COLUMNS
QUATERNION_COLUMN = KEYPOINT_COLUMN + 18 * 3                                # 270
REGISTRATION_COLUMN = QUATERNION_COLUMN + 4                                 # 274
SNAPSHOT_WIDTH = REGISTRATION_COLUMN + 1                                    # 275


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def build_tree(cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A prefix's tree (leaf ids, node lower and upper bounds), the audit's construction (round4/prepare.py)."""
    first = len(cloud) // LEAF - 1
    lower = np.empty((2 * first + 1, 3), "f4")
    upper = np.empty_like(lower)
    ids = np.empty(len(cloud), "i2")

    def visit(node, indices):
        q = cloud[indices]
        lower[node] = q.min(0)
        upper[node] = q.max(0)
        if node >= first:
            start = LEAF * (node - first)
            ids[start:start + LEAF] = np.sort(indices)
            return
        axis = np.argmax(upper[node] - lower[node])
        ordered = indices[np.lexsort((indices, q[:, axis]))]
        left, right = np.split(ordered, 2)
        visit(2 * node + 1, left)
        visit(2 * node + 2, right)

    visit(0, np.arange(len(cloud)))
    return ids, lower, upper


def build_trees(cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three levels' trees packed into one row: order (2336,), lower and upper (581, 3)."""
    parts = [build_tree(np.asarray(cloud, dtype=np.float32)[:n]) for n in LEVEL_PREFIXES]
    return tuple(np.concatenate(values) for values in zip(*parts))


class PointTokenTable:
    """The token table's rows of a fixed list of scene objects (``names`` with their registered ``scales``), on one
    device: points, normals (registrations, 2048, 3), the packed trees and the float32 scales."""

    ARRAYS = ("points", "normals", "face", "order", "lower", "upper")

    def __init__(self, path: str | Path, names, scales, device: str | torch.device = "cpu") -> None:
        with np.load(path, allow_pickle=False) as table:
            if str(table["schema"]) != POINT_TOKEN_TABLE_SCHEMA:
                raise ValueError(f"{path} is not a {POINT_TOKEN_TABLE_SCHEMA} file.")
            arrays = {key: np.asarray(table[key]) for key in ("names", *self.ARRAYS)}
        row_of = {str(name): row for row, name in enumerate(arrays["names"])}
        missing = [name for name in names if name not in row_of]
        if missing:
            raise ValueError(f"Objects {missing} are not in the point-token table {path}; build their rows offline with "
                             "scripts/functional_grasping/build_point_token_table.py first.")
        rows = np.asarray([row_of[name] for name in names])
        scales = np.asarray(scales, dtype=np.float32)
        if len(scales) != len(rows) or not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError("Every scene object needs one positive finite scale.")
        self.path = str(path)
        self.names = list(names)
        self.base_rows = rows
        self.sha256 = file_sha256(path)
        device = torch.device(device)
        self.device = device
        self.scales = torch.as_tensor(scales, device=device)
        self.points = torch.as_tensor(arrays["points"][rows], dtype=torch.float32, device=device).contiguous()
        self.normals = torch.as_tensor(arrays["normals"][rows], dtype=torch.float32, device=device).contiguous()
        self.order = torch.as_tensor(arrays["order"][rows].astype(np.int16), device=device).contiguous()
        self.lower = torch.as_tensor(arrays["lower"][rows], dtype=torch.float32, device=device).contiguous()
        self.upper = torch.as_tensor(arrays["upper"][rows], dtype=torch.float32, device=device).contiguous()
        unit = arrays["points"][rows]
        self.points_sha256 = array_sha256(unit)
        self.normals_sha256 = array_sha256(arrays["normals"][rows])
        if self.points.shape[1:] != (CLOUD_POINTS, 3) or self.order.shape[1:] != (ORDER_LENGTH,) \
                or self.lower.shape[1:] != (NODES, 3):
            raise ValueError(f"{path} has an unexpected row layout.")

    def metric_points(self) -> np.ndarray:
        """The registered objects' metric points (float32 unit x scale), as the kernels compute them."""
        return (self.points * self.scales[:, None, None]).cpu().numpy()


# -- kernels ---------------------------------------------------------------------------------------------------------
wp.set_module_options({"fuse_fp": False, "enable_backward": False, "fast_math": False})

_Stack = wp.types.vector(length=12, dtype=wp.int32)
_Ids = wp.types.vector(length=8, dtype=wp.int32)
_Distances = wp.types.vector(length=8, dtype=wp.float32)


@wp.func
def _box_distance(x: wp.vec3, lo: wp.vec3, hi: wp.vec3):
    r = wp.max(wp.max(lo - x, x - hi), wp.vec3(0.0, 0.0, 0.0))
    return wp.dot(r, r)


@wp.func
def _offer(dist: _Distances, ids: _Ids, ds: float, index: int):
    # Insertion into the sorted eight; equal distances keep the smaller original id first.
    if ds < dist[7] or (ds == dist[7] and index < ids[7]):
        for j in range(8):
            if ds < dist[j] or (ds == dist[j] and index < ids[j]):
                old_d = dist[j]
                old_i = ids[j]
                dist[j] = ds
                ids[j] = index
                ds = old_d
                index = old_i
    return dist, ids


@wp.func
def _object_frame_keypoint(body_pose: wp.array3d(dtype=wp.float32), object_pose: wp.array2d(dtype=wp.float32),
                           env: int, b: int, offset: wp.vec3):
    """The keypoint in the object frame: the same arithmetic as hand_object_geometry's kernel."""
    link_p = wp.vec3(body_pose[env, b, 0], body_pose[env, b, 1], body_pose[env, b, 2])
    link_q = wp.quat(body_pose[env, b, 3], body_pose[env, b, 4], body_pose[env, b, 5], body_pose[env, b, 6])
    point_w = link_p + wp.quat_rotate(link_q, offset)
    object_p = wp.vec3(object_pose[env, 0], object_pose[env, 1], object_pose[env, 2])
    object_q = wp.quat(object_pose[env, 3], object_pose[env, 4], object_pose[env, 5], object_pose[env, 6])
    return wp.quat_rotate_inv(object_q, point_w - object_p)


@wp.func
def _nearest8(x: wp.vec3, obj: int, s: float, level: int, points: wp.array2d(dtype=wp.vec3),
              order: wp.array2d(dtype=wp.int16), lower: wp.array2d(dtype=wp.vec3), upper: wp.array2d(dtype=wp.vec3)):
    node_base = int(0)
    order_base = int(0)
    first_leaf = int(255)
    if level == 1:
        node_base = 511
        order_base = 2048
        first_leaf = 31
    elif level == 2:
        node_base = 574
        order_base = 2304
        first_leaf = 3
    stack = _Stack(0)
    top = int(1)
    dist = _Distances(1.0e30)
    ids = _Ids(65535)
    while top > 0:
        top -= 1
        node = stack[top]
        b = node_base + node
        if _box_distance(x, lower[obj, b] * s, upper[obj, b] * s) <= dist[7]:
            if node >= first_leaf:
                start = order_base + 8 * (node - first_leaf)
                for j in range(8):
                    index = int(order[obj, start + j])
                    delta = points[obj, index] * s - x
                    dist, ids = _offer(dist, ids, wp.dot(delta, delta), index)
            else:
                a = node * 2 + 1
                c = a + 1
                da = _box_distance(x, lower[obj, node_base + a] * s, upper[obj, node_base + a] * s)
                dc = _box_distance(x, lower[obj, node_base + c] * s, upper[obj, node_base + c] * s)
                if da > dc:
                    t = a
                    a = c
                    c = t
                    td = da
                    da = dc
                    dc = td
                if dc <= dist[7]:
                    stack[top] = c
                    top += 1
                if da <= dist[7]:
                    stack[top] = a
                    top += 1
    return ids


@wp.kernel
def _snapshot(body_pose: wp.array3d(dtype=wp.float32), object_pose: wp.array2d(dtype=wp.float32),
              registration: wp.array(dtype=wp.int32), keypoint_body: wp.array(dtype=wp.int32),
              keypoint_offset: wp.array(dtype=wp.vec3), palm_body: int, scale: wp.array(dtype=wp.float32),
              points: wp.array2d(dtype=wp.vec3), order: wp.array2d(dtype=wp.int16), lower: wp.array2d(dtype=wp.vec3),
              upper: wp.array2d(dtype=wp.vec3), out_int: wp.array2d(dtype=wp.int32),
              out_float: wp.array2d(dtype=wp.float32)):
    env, k, level = wp.tid()
    obj = registration[env]
    x = _object_frame_keypoint(body_pose, object_pose, env, keypoint_body[k], keypoint_offset[k])
    ids = _nearest8(x, obj, scale[obj], level, points, order, lower, upper)
    base = (k * 24 + level * 8) // 2
    for j in range(4):
        out_int[env, base + j] = 0x3F800000 | (ids[2 * j + 1] << 11) | ids[2 * j]
    if level == 0:
        out_float[env, 216 + 3 * k] = x[0]
        out_float[env, 216 + 3 * k + 1] = x[1]
        out_float[env, 216 + 3 * k + 2] = x[2]
        if k == 0:
            palm_q = wp.quat(body_pose[env, palm_body, 3], body_pose[env, palm_body, 4], body_pose[env, palm_body, 5],
                             body_pose[env, palm_body, 6])
            object_q = wp.quat(object_pose[env, 3], object_pose[env, 4], object_pose[env, 5], object_pose[env, 6])
            q = wp.quat_inverse(palm_q) * object_q
            out_float[env, 270] = q[0]
            out_float[env, 271] = q[1]
            out_float[env, 272] = q[2]
            out_float[env, 273] = q[3]
            out_int[env, 274] = 0x3F800000 | obj


@wp.kernel
def _exhaustive(keypoints: wp.array2d(dtype=wp.vec3), registration: wp.array(dtype=wp.int32),
                scale: wp.array(dtype=wp.float32), points: wp.array2d(dtype=wp.vec3), out: wp.array3d(dtype=wp.int32)):
    """Reference: the exact 8 nearest of each prefix by a full scan, the same distance arithmetic and tie order."""
    env, k, level = wp.tid()
    n = int(2048)
    if level == 1:
        n = 256
    elif level == 2:
        n = 32
    obj = registration[env]
    x = keypoints[env, k]
    s = scale[obj]
    dist = _Distances(1.0e30)
    ids = _Ids(65535)
    for i in range(n):
        delta = points[obj, i] * s - x
        dist, ids = _offer(dist, ids, wp.dot(delta, delta), i)
    for j in range(8):
        out[env, k, level * 8 + j] = ids[j]


@wp.func
def token_geometry(snapshot_int: wp.array2d(dtype=wp.int32), snapshot_float: wp.array2d(dtype=wp.float32),
                   scale: wp.array(dtype=wp.float32), points: wp.array2d(dtype=wp.vec3),
                   normals: wp.array2d(dtype=wp.vec3), row: int, k: int, t: int):
    """Token t of keypoint k of snapshot row: the palm-frame offset r and normal n, the object-frame offset delta and
    the code u of the keypoint's signed distance to the point's tangent plane, -r . n."""
    obj = snapshot_int[row, 274] & 0x7FFFFF
    p = k * 24 + t
    packed = snapshot_int[row, p // 2]
    index = (packed >> (11 * (p % 2))) & 0x7FF
    x = wp.vec3(snapshot_float[row, 216 + 3 * k], snapshot_float[row, 216 + 3 * k + 1],
                snapshot_float[row, 216 + 3 * k + 2])
    q = wp.quat(snapshot_float[row, 270], snapshot_float[row, 271], snapshot_float[row, 272], snapshot_float[row, 273])
    delta = points[obj, index] * scale[obj] - x
    r = wp.quat_rotate(q, delta)
    n = wp.quat_rotate(q, normals[obj, index])
    plane = -wp.dot(r, n)
    return r, n, delta, signed_distance_code(wp.abs(plane), plane < 0.0, DISTANCE_CAP, DISTANCE_KNEE)


@wp.kernel
def _reconstruct(snapshot_int: wp.array2d(dtype=wp.int32), snapshot_float: wp.array2d(dtype=wp.float32),
                 scale: wp.array(dtype=wp.float32), points: wp.array2d(dtype=wp.vec3),
                 normals: wp.array2d(dtype=wp.vec3), gain: float, out: wp.array4d(dtype=wp.float32)):
    row, k, t = wp.tid()
    r, n, delta, code = token_geometry(snapshot_int, snapshot_float, scale, points, normals, row, k, t)
    out[row, k, t, 0] = r[0] * gain
    out[row, k, t, 1] = r[1] * gain
    out[row, k, t, 2] = r[2] * gain
    out[row, k, t, 3] = n[0]
    out[row, k, t, 4] = n[1]
    out[row, k, t, 5] = n[2]
    out[row, k, t, 6] = wp.length(delta) * gain
    out[row, k, t, 7] = code


def _stream(device: torch.device):
    return wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None


def _vec3(tensor: torch.Tensor):
    return wp.from_torch(tensor.contiguous(), dtype=wp.vec3)


def launch_snapshot(body_pose: torch.Tensor, object_pose: torch.Tensor, registration: torch.Tensor,
                    keypoint_body: wp.array, keypoint_offset: wp.array, palm_body: int, table: PointTokenTable,
                    out: torch.Tensor) -> None:
    """ONE launch over (environment, keypoint, level) writing the (N, 275) float32 snapshot ``out`` in place."""
    device = body_pose.device
    keypoints = keypoint_body.shape[0]
    wp.launch(_snapshot, dim=(body_pose.shape[0], keypoints, LEVELS),
              inputs=[wp.from_torch(body_pose.contiguous()), wp.from_torch(object_pose.contiguous()),
                      wp.from_torch(registration), keypoint_body, keypoint_offset, palm_body,
                      wp.from_torch(table.scales), _vec3(table.points), wp.from_torch(table.order),
                      _vec3(table.lower), _vec3(table.upper)],
              outputs=[wp.from_torch(out.view(torch.int32)), wp.from_torch(out)], device=str(device),
              stream=_stream(device))


def exhaustive_neighbours(keypoints: torch.Tensor, registration: torch.Tensor, scales: torch.Tensor,
                          points: torch.Tensor) -> torch.Tensor:
    """The reference ids (N, K, 24) of keypoints (N, K, 3) in the object frame by a full scan of each prefix."""
    out = torch.empty(*keypoints.shape[:2], TOKENS, dtype=torch.int32, device=keypoints.device)
    wp.launch(_exhaustive, dim=(keypoints.shape[0], keypoints.shape[1], LEVELS),
              inputs=[_vec3(keypoints), wp.from_torch(registration), wp.from_torch(scales), _vec3(points)],
              outputs=[wp.from_torch(out)], device=str(keypoints.device), stream=_stream(keypoints.device))
    return out


def reconstruct_tokens(snapshot: torch.Tensor, scales: torch.Tensor, points: torch.Tensor,
                       normals: torch.Tensor) -> torch.Tensor:
    """The tokens (M, 18, 24, 7) of snapshots (M, 275): ONE launch; no gradient (the tokens are fixed inputs)."""
    snapshot = snapshot.detach().contiguous()
    out = torch.empty(snapshot.shape[0], 18, TOKENS, TOKEN_FEATURES, dtype=torch.float32, device=snapshot.device)
    if snapshot.shape[0]:
        wp.launch(_reconstruct, dim=(snapshot.shape[0], 18, TOKENS),
                  inputs=[wp.from_torch(snapshot.view(torch.int32)), wp.from_torch(snapshot), wp.from_torch(scales),
                          _vec3(points), _vec3(normals), RELATIVE_GAIN],
                  outputs=[wp.from_torch(out)], device=str(snapshot.device), stream=_stream(snapshot.device))
    return out


def decode_snapshot(snapshot: torch.Tensor) -> dict[str, torch.Tensor]:
    """The snapshot's fields (tests and diagnostics): ids (M, 18, 24), keypoints (M, 18, 3), quaternion (M, 4),
    registration (M,)."""
    bits = snapshot.contiguous().view(torch.int32)
    packed = bits[:, :PACKED_ID_COLUMNS]
    ids = torch.stack((packed & 0x7FF, (packed >> ID_BITS) & 0x7FF), dim=-1).reshape(-1, 18, TOKENS)
    return {"ids": ids, "keypoints": snapshot[:, KEYPOINT_COLUMN:QUATERNION_COLUMN].reshape(-1, 18, 3),
            "quaternion": snapshot[:, QUATERNION_COLUMN:REGISTRATION_COLUMN],
            "registration": bits[:, REGISTRATION_COLUMN] & 0x7FFFFF,
            "tags": torch.cat((packed, bits[:, REGISTRATION_COLUMN:]), dim=1) & ~0x3FFFFF}


def snapshot_columns(keypoint_names) -> tuple[str, ...]:
    ids = tuple(f"point_ids_{2 * c:03d}_{2 * c + 1:03d}" for c in range(PACKED_ID_COLUMNS))
    keypoints = tuple(f"{name}_object_{axis}" for name in keypoint_names for axis in "xyz")
    return ids + keypoints + ("palm_from_object_qx", "palm_from_object_qy", "palm_from_object_qz",
                              "palm_from_object_qw", "object_registration")


__all__ = [
    "LEVEL_PREFIXES",
    "NEIGHBOURS",
    "POINT_TOKEN_TABLE_PATH",
    "POINT_TOKEN_TABLE_SCHEMA",
    "PointTokenTable",
    "RELATIVE_SCALE_M",
    "SNAPSHOT_WIDTH",
    "TOKENS",
    "TOKEN_FEATURES",
    "build_tree",
    "build_trees",
    "decode_snapshot",
    "exhaustive_neighbours",
    "launch_snapshot",
    "reconstruct_tokens",
    "snapshot_columns",
    "token_geometry",
]
