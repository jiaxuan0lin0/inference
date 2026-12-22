"""The reference hand's seated exposure per finger (arm 3 of the user's three-arm plan, 11-27:
logs/analysis/seated_depth_20261127/REF_ROW_RULES_v2.md 8.3 / 13.3 (d), the binding version 8.3).

The reference hand of the episode's target placed on the object's CURRENT orientation, the object set down vertically
as it is (translated straight down until its lowest hull point touches the table: the same set-down as the seated depth
D_s, reference_depth.seated_depth; never re-laid flat, no rest mode):

    x_f = the share of finger f's reference collider points at or above the table top after the set-down   (f = 0 .. 4)
    x_p = the same share of the palm / bracket / link7 points

A point i at world height z_i (live) is at or above the set-down table iff (z_i - z_table) >= gap, gap the object's
lowest hull point above the table top (tracker.object_clearance_m, signed): the object's position cancels, so the
shares depend on the orientation alone (a lift or a translation changes none of them), and D_s = 0 (every point above)
gives x = 1 everywhere up to float rounding at the boundary. The heights use the seated depth's own expressions
(reference_depth.reference_hand_height: (op_z + (u . x_i)) - z_table, u the world vertical in the object frame).

The points (fixed at load, the collider hulls of assets/fr3_sharpa/fr3_sharpa_hifi_newton_collision_hulls.npz):

    fingers  per grasp (the reference depth's grasps: targets deduplicated by reference palm pose and joints) and finger
             f, FINGER_POINTS points of the finger's own bodies (the hull file's hand bodies whose name names the
             finger: thumb MC, PP, DP, pad; index / middle / ring MCP_VL, PP, MP, DP, pad; pinky MC, MCP_VL, PP, MP, DP,
             pad), posed at the reference joints on the reference palm pose in the object frame; the label is the
             finger axis of the table (grasp, finger, point);
    palm     PALM_POINTS points of the palm collider's and the tool pieces' (bracket with the collar, FR3 link7) hull
             vertices (reference_depth.shared_point_pieces_palm), in the palm frame, placed by the reference palm pose.

Each set is a fixed subsample of the exhaustive vertex set (the hull vertices: 140 - 192 per finger, 576 for the palm
and the tool): the budget split over the bodies (pieces) in proportion to their vertex counts (largest remainder, at
least one each), farthest-point sampling inside each body in its own frame (deterministic: the first point farthest from
the body's centroid), and each point weighted by the number of its body's vertices nearest to it (integer weights, so
the shares approximate the exhaustive vertex count; the sums are exact in any order). Validated against the exhaustive
count (logs/analysis/seated_depth_20261127/arm3/scripts/validate_exposure.py).

Evaluated once per control step inside the best-so-far launch (best_progress._best_progress_step, ``seated_exposure``),
and at a seed / restore's install; its torch mirror ``seated_exposure_reference`` (float32, the same operations in the
same order) and the float64 check ``exposure_shares_float64`` serve the tests. NaN for an unknown target or a
non-finite pose, table or clearance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from manipulation.controllers.fr3_kinematics import COLLISION_HULLS_PATH

from .reference_depth import PALM_BODY, ReferenceHandPoints, _matrices, shared_point_pieces_palm

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# The subsample sizes (per finger and grasp; the palm / tool set once).
FINGER_POINTS = 128
PALM_POINTS = 128
EXPOSURE_RULE = {
    "kind": "seated_exposure_share_of_reference_collider_points_at_or_above_the_table_after_the_vertical_set_down",
    "condition": "z_i_minus_z_table_ge_gap_the_objects_lowest_hull_point_above_the_table_orientation_only",
    "fingers": "per_grasp_and_finger_its_own_bodies_hull_vertices_subsample_posed_at_the_reference_joints_object_frame",
    "palm": "palm_collider_and_tool_pieces_bracket_collar_fr3_link7_hull_vertices_subsample_palm_frame",
    "subsample": ("budget_split_over_bodies_by_vertex_count_largest_remainder_at_least_one_farthest_point_sampling_"
                  "per_body_in_its_frame_first_the_farthest_from_the_centroid_each_point_weighted_by_its_bodys_"
                  "vertices_nearest_to_it"),
    "nan": "unknown_target_or_nonfinite_pose_table_or_clearance",
}
_vec6 = wp.types.vector(length=6, dtype=wp.float32)


def finger_of_body(name: str) -> int:
    """The finger index (FINGERS) of a hand body ``name`` (the hull file's "right_<finger>_<link>"), refused unless it
    names exactly one finger."""
    found = [k for k, finger in enumerate(FINGERS) if f"_{finger}_" in f"_{name}_"]
    if len(found) != 1:
        raise ValueError(f"The hand body {name!r} names {len(found)} fingers.")
    return found[0]


def farthest_points(vertices: np.ndarray, count: int) -> np.ndarray:
    """(count,) int64 indices of a farthest-point subsample of ``vertices`` (V, 3) float64: the first the vertex
    farthest from the centroid, then each next the farthest from those chosen (first index on ties)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if not 1 <= count <= len(vertices):
        raise ValueError(f"A subsample of {count} from {len(vertices)} vertices.")
    chosen = [int(np.argmax(((vertices - vertices.mean(0)) ** 2).sum(-1)))]
    distance = ((vertices - vertices[chosen[0]]) ** 2).sum(-1)
    for _ in range(count - 1):
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, ((vertices - vertices[chosen[-1]]) ** 2).sum(-1))
    return np.asarray(chosen, dtype=np.int64)


def proportional_counts(sizes, total: int) -> list[int]:
    """``total`` split over parts of ``sizes`` in proportion (largest remainder, ties to the earlier part), at least
    one each."""
    sizes = np.asarray(sizes, dtype=np.float64)
    if total < len(sizes) or (sizes < 1).any():
        raise ValueError(f"{total} points cannot cover {len(sizes)} parts of sizes {sizes.tolist()}.")
    spare = total - len(sizes)
    share = spare * sizes / sizes.sum()
    counts = np.floor(share).astype(np.int64)
    order = np.argsort(-(share - counts), kind="stable")
    counts[order[:spare - int(counts.sum())]] += 1
    counts = counts + 1
    if (counts > sizes).any():
        raise ValueError("A part has fewer vertices than its share of the subsample.")
    return counts.tolist()


def represented_counts(vertices: np.ndarray, index: np.ndarray) -> np.ndarray:
    """(len(index),) int64 how many of ``vertices`` (V, 3) each chosen vertex ``index`` represents: the vertices whose
    nearest chosen vertex it is (Euclidean, the earlier chosen on ties); they sum to V."""
    vertices = np.asarray(vertices, dtype=np.float64)
    distance = ((vertices[:, None] - vertices[np.asarray(index)][None]) ** 2).sum(-1)
    return np.bincount(np.argmin(distance, axis=1), minlength=len(index)).astype(np.int64)


def finger_body_subsets(kinematics) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    """Per finger body of ``kinematics`` (core/mdp/arm_starts.HandKinematics; the palm excluded) its name, finger,
    subsample indices and their represented vertex counts (the weights), in finger order and the hull file's body order
    inside a finger (FINGER_POINTS per finger)."""
    bodies = [name for name in kinematics.bodies if name != PALM_BODY]
    subsets = []
    for f in range(len(FINGERS)):
        own = [name for name in bodies if finger_of_body(name) == f]
        counts = proportional_counts([len(kinematics.bodies[name]) for name in own], FINGER_POINTS)
        for name, count in zip(own, counts):
            index = farthest_points(kinematics.bodies[name], count)
            subsets.append((name, f, index, represented_counts(kinematics.bodies[name], index)))
    return subsets


def palm_exposure_points() -> tuple[np.ndarray, np.ndarray]:
    """(PALM_POINTS, 3) float64 the palm / bracket / link7 subsample in the palm frame and (PALM_POINTS,) int64 the
    source vertices each represents."""
    pieces = shared_point_pieces_palm()
    counts = proportional_counts([len(piece) for piece in pieces], PALM_POINTS)
    indices = [farthest_points(piece, count) for piece, count in zip(pieces, counts)]
    return (np.concatenate([piece[index] for piece, index in zip(pieces, indices)]),
            np.concatenate([represented_counts(piece, index) for piece, index in zip(pieces, indices)]))


@dataclass(frozen=True)
class ExposurePoints:
    """The exposure's point sets: ``palm`` (PALM_POINTS, 3) in the palm frame with its weights ``palm_weights``
    (PALM_POINTS,), ``fingers`` (G, 5, FINGER_POINTS, 3) per grasp of the reference depth's points in the object frame
    with the weights ``finger_weights`` (5, FINGER_POINTS) - the same for every grasp (float64 points, int64 weights:
    each point stands for the exhaustive vertices nearest to it in its body)."""

    palm: np.ndarray
    palm_weights: np.ndarray
    fingers: np.ndarray
    finger_weights: np.ndarray


def _grasp_rows(points: ReferenceHandPoints) -> np.ndarray:
    """(G,) each grasp's first target row."""
    slot_grasp = np.asarray(points.slot_grasp)
    return np.asarray([int(np.flatnonzero(slot_grasp == g)[0]) for g in range(points.grasp_count)], dtype=np.int64)


def exposure_points(targets_data, points: ReferenceHandPoints, exhaustive: bool = False):
    """The exposure's point sets of ``targets_data`` (the sorted targets of ``points``, reference_depth.
    reference_hand_points; each with ``hand_q_rad``): ExposurePoints; ``exhaustive`` instead (palm (576, 3), per grasp
    a list of (V_f, 3) arrays of every finger vertex) - the validation's exhaustive count."""
    from manipulation.robots import SHARPA_JOINT_NAMES
    from manipulation.tasks.functional_grasping.core.mdp.arm_starts import HandKinematics

    kinematics = HandKinematics(COLLISION_HULLS_PATH, SHARPA_JOINT_NAMES)
    subsets = finger_body_subsets(kinematics)
    rows = _grasp_rows(points)
    joints = np.asarray([targets_data[int(row)].hand_q_rad for row in rows], dtype=np.float64)
    frames = kinematics.body_frames(joints)                                           # palm frame, per grasp
    rotation = _matrices(points.palm_quaternion[rows])
    position = points.palm_position[rows]
    per_finger = [[] for _ in FINGERS]
    weights = [[] for _ in FINGERS]
    for name, f, index, represented in subsets:
        weights[f].append(represented)
        body_rotation, body_position = frames[name]
        vertices = kinematics.bodies[name] if exhaustive else kinematics.bodies[name][index]
        palm = np.einsum("gij,vj->gvi", body_rotation, vertices) + body_position[:, None]
        per_finger[f].append(np.einsum("gij,gvj->gvi", rotation, palm) + position[:, None])
    fingers = [np.concatenate(parts, 1) for parts in per_finger]                     # 5 x (G, V_f, 3)
    if exhaustive:
        return np.concatenate(shared_point_pieces_palm()), [[finger[g] for finger in fingers] for g in range(len(rows))]
    palm, palm_weights = palm_exposure_points()
    return ExposurePoints(palm, palm_weights, np.stack(fingers, 1), np.stack([np.concatenate(w) for w in weights]))


@wp.func
def seated_exposure(slot: int, op: wp.vec3, oq: wp.quat, table: float, clearance: float,
                    palm_position: wp.array(dtype=wp.vec3), palm_quaternion: wp.array(dtype=wp.quat),
                    palm_points: wp.array(dtype=wp.vec3), palm_weights: wp.array(dtype=int),
                    finger_points: wp.array(dtype=wp.vec3), finger_weights: wp.array(dtype=int),
                    slot_grasp: wp.array(dtype=int), per_finger: int):
    """(x_thumb .. x_pinky, x_p) of target row ``slot`` (-1 unknown: NaN) at the object pose (op, oq) over a table top
    at ``table`` with the object's lowest point ``clearance`` above it: the weighted shares of the points whose height
    after the set-down is >= 0, i.e. (op_z + (u . x)) - table >= clearance (the palm's u_p . s + u . p_palm as the
    seated depth's shared points) - each point weighs the exhaustive vertices it represents (integer sums, then one
    float32 division); the finger points of grasp g, finger f at (g * 5 + f) * ``per_finger`` with the weights at f *
    ``per_finger``; the quaternion normalized first; NaN for a non-finite or degenerate pose, table or clearance."""
    nan = float(wp.nan)
    shares = _vec6(nan, nan, nan, nan, nan, nan)
    if (slot >= 0 and wp.isfinite(op) and wp.isfinite(oq) and wp.isfinite(table) and wp.isfinite(clearance)
            and wp.length(oq) > 1.0e-12):
        up = wp.quat_rotate_inv(wp.normalize(oq), wp.vec3(0.0, 0.0, 1.0))
        palm_up = wp.quat_rotate_inv(palm_quaternion[slot], up)
        base = wp.dot(up, palm_position[slot])
        exposed = int(0)
        total = int(0)
        for i in range(palm_points.shape[0]):
            total = total + palm_weights[i]
            if (op[2] + (wp.dot(palm_up, palm_points[i]) + base)) - table >= clearance:
                exposed = exposed + palm_weights[i]
        shares[5] = float(exposed) / float(total)
        g = slot_grasp[slot]
        for f in range(5):
            begin = (g * 5 + f) * per_finger
            exposed = int(0)
            total = int(0)
            for i in range(per_finger):
                weight = finger_weights[f * per_finger + i]
                total = total + weight
                if (op[2] + wp.dot(up, finger_points[begin + i])) - table >= clearance:
                    exposed = exposed + weight
            shares[f] = float(exposed) / float(total)
    return shares


def _dot32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Warp's vec3 dot ((a0 b0 + a1 b1) + a2 b2), float32, over the last axis."""
    return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]


def _rotate_inv32(q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Warp's quat_rotate_inv(q, x), float32 (q (..., 4) xyzw, x (..., 3)), operation for operation."""
    qx, qy, qz, qw = q.unbind(-1)
    x0, x1, x2 = x.unbind(-1)
    c = 2.0 * qw * qw - 1.0
    d = 2.0 * ((qx * x0 + qy * x1) + qz * x2)
    return torch.stack(((x0 * c + qx * d) - (qy * x2 - qz * x1) * qw * 2.0,
                        (x1 * c + qy * d) - (qz * x0 - qx * x2) * qw * 2.0,
                        (x2 * c + qz * d) - (qx * x1 - qy * x0) * qw * 2.0), -1)


def seated_exposure_reference(slot: torch.Tensor, objects: torch.Tensor, table: torch.Tensor, clearance: torch.Tensor,
                              palm_position: torch.Tensor, palm_quaternion: torch.Tensor, palm_points: torch.Tensor,
                              palm_weights: torch.Tensor, finger_points: torch.Tensor, finger_weights: torch.Tensor,
                              slot_grasp: torch.Tensor, per_finger: int) -> torch.Tensor:
    """(N, 6) float32 seated_exposure's torch mirror (the same float32 operations in the same order; the weights'
    integer sums exact in any order): ``slot`` (N,) the target rows (-1 unknown), ``objects`` (N, >= 7) the object root
    poses (xyzw), ``table`` (N,) the table tops, ``clearance`` (N,), the node term's tables (palm pose (T, 3) / (T, 4),
    ``palm_points`` (S, 3) and ``palm_weights`` (S,), ``finger_points`` (G * 5 * per_finger, 3), ``finger_weights``
    (5 * per_finger,), ``slot_grasp`` (T,))."""
    n = slot.shape[0]
    known = slot >= 0
    row = torch.where(known, slot, torch.zeros_like(slot)).long()
    op, oq = objects[:, :3], objects[:, 3:7]
    length = torch.sqrt(((oq[:, 0] * oq[:, 0] + oq[:, 1] * oq[:, 1]) + oq[:, 2] * oq[:, 2]) + oq[:, 3] * oq[:, 3])
    valid = (known & torch.isfinite(op).all(-1) & torch.isfinite(oq).all(-1) & torch.isfinite(table)
             & torch.isfinite(clearance) & (length > 1.0e-12))
    if not len(palm_position):
        return torch.full((n, 6), float("nan"), dtype=op.dtype, device=op.device)
    inverse = torch.ones_like(length) / length
    vertical = torch.zeros_like(op)
    vertical[:, 2] = 1.0
    up = _rotate_inv32(oq * inverse[:, None], vertical)
    palm_up = _rotate_inv32(palm_quaternion[row], up)
    base = _dot32(up, palm_position[row])
    palm = (op[:, 2:3] + (_dot32(palm_up[:, None], palm_points[None]) + base[:, None])) - table[:, None]
    g = slot_grasp[row].long()
    local = torch.arange(per_finger, device=slot.device)
    index = (g[:, None, None] * 5 + torch.arange(5, device=slot.device)[None, :, None]) * per_finger + local[None, None]
    fingers = (op[:, 2:3, None] + _dot32(up[:, None, None], finger_points[index])) - table[:, None, None]
    weights = finger_weights.long().reshape(5, per_finger)
    finger_share = ((fingers >= clearance[:, None, None]).long() * weights[None]).sum(-1).to(op.dtype) / weights.sum(
        -1).to(op.dtype)[None]
    palm_weights = palm_weights.long()
    palm_share = ((palm >= clearance[:, None]).long() * palm_weights[None]).sum(-1, keepdim=True).to(op.dtype) / (
        palm_weights.sum().to(op.dtype))
    shares = torch.cat((finger_share, palm_share), -1)
    return torch.where(valid[:, None], shares, torch.full_like(shares, float("nan")))


def exposure_shares_float64(palm_points: np.ndarray, finger_points, palm_position: np.ndarray,
                            palm_quaternion: np.ndarray, quaternion: np.ndarray, lowest: float, palm_weights=None,
                            finger_weights=None) -> np.ndarray:
    """(6,) float64 the shares of one state in float64 (the tests' and the validation's independent check):
    ``palm_points`` (S, 3) palm frame, ``finger_points`` five (V_f, 3) object-frame arrays of the grasp, the reference palm pose
    (object frame), the object orientation ``quaternion`` (xyzw) and its hull's lowest point along the vertical in the
    object frame ``lowest`` (min_j u . y_j): the (weighted; None: every point 1) share of the points with u . x >=
    lowest."""
    up = _matrices(np.asarray(quaternion, dtype=np.float64)[None] / np.linalg.norm(quaternion))[0][2]
    palm = (palm_points @ _matrices(palm_quaternion[None])[0].T + palm_position) @ up
    finger_weights = [None] * len(finger_points) if finger_weights is None else list(finger_weights)
    sets = list(zip(finger_points, finger_weights)) + [(None, palm_weights)]
    shares = []
    for k, (points_k, weights) in enumerate(sets):
        height = palm if points_k is None else points_k @ up
        weights = np.ones(len(height)) if weights is None else np.asarray(weights, dtype=np.float64)
        shares.append(float((weights * (height >= lowest)).sum() / weights.sum()))
    return np.asarray(shares)


def exposure_contract() -> dict:
    """The stage contract's record of the exposure: the rule and the subsample sizes."""
    return {**EXPOSURE_RULE, "finger_points": FINGER_POINTS, "palm_points": PALM_POINTS, "fingers": list(FINGERS)}


__all__ = ["EXPOSURE_RULE", "ExposurePoints", "FINGERS", "FINGER_POINTS", "PALM_POINTS", "exposure_contract",
           "exposure_points", "exposure_shares_float64", "farthest_points", "finger_body_subsets", "finger_of_body",
           "palm_exposure_points", "proportional_counts", "seated_exposure", "seated_exposure_reference"]
