"""The reference hand's depth below the table top: the quantity of the "reference-reachable" ladder row (the user 11-26,
design (b) of the thin-plate study, logs/analysis/fr3_ladder_20261125/thin_plate_20261126/REPORT_zh.md 0.3; the whole
hand including the fingertip pads with no allowance, the user's final decision 11-26 - the study's census variant iii).

The whole REFERENCE hand placed on the object's CURRENT pose, independent of where the real hand is: every Sharpa hand
body's collider (the palm, every finger link; the distal phalanges with their fingertip pads) at the target's reference
joints on its reference palm pose, plus the rigid tool (the Sharpa bracket's convex pieces with the collar and FR3
link7's collider). Its depth below the table top

    D = max(0, -min_i (z_i - z_table))   [m]

over its collider points i, convex-hull vertices (the lowest point of a convex collider is one of its vertices, so the
minimum is exact), with z_i = p_z + (R(q) x_i)_z the world height of point i (x_i in the object frame, the object's live
root pose (p, q), xyzw like the free-way kernels) and z_table the table top (the environment origin's z plus the task
state's table_surface_height_m, as tracker._sample_object_clearance). D = 0: the reference grasp sits above the table at
this object pose.

The points (assets/fr3_sharpa/fr3_sharpa_hifi_newton_collision_hulls.npz - every collider's hull vertices in its body's
frame, the composed asset's - and the mount of robots/fr3_sharpa_geometry), in two sets:

    shared  rigid in the palm (right_hand_C_MC) frame, the same for every target: the vertices of the convex hull of the
            palm's hull, the bracket pieces and link7's hull (with the S2 bracket 576 vertices, 126 on the joint hull;
            the 11-26 study's point set, sutai_out/census/href_points.npz, was the Rev D bracket's), placed by the
            target's reference palm
            pose (TargetSet palm_position_object_m / palm_quaternion_object_xyzw);
    grasp   per grasp - the targets deduplicated by (reference palm pose, reference joints): the rest modes of a grasp
            share its object-frame placement - the 22 other collision bodies' hull vertices (one hull per body) posed
            by the hull file's own joint tree (core/mdp/arm_starts.HandKinematics: the USD joint frames the vertices are
            expressed in) at the
            reference joints on the reference palm pose, in the object frame, kept where they are vertices of the convex
            hull of (the grasp's points + its placed shared points): the minimum of a linear function over the union is
            attained at one of that hull's vertices, so (shared + grasp) gives the whole hand's minimum exactly.

The approach angle (the user 11-27; 12-02 "可达引导的角度我想要留着，改成引导到90度"): the reference hand's approach
direction - FR3 link8's +z in the palm frame (``approach_axis_palm``: the palm normal, C_MC +x) - placed by the
target's reference palm pose (``approach`` (T, 3) in the object frame, a_obj = R_palm a_palm, at load) and turned by
the object's live orientation: its angle from straight down arccos(-(R(q) a_obj)_z). A lift translates the object and
keeps the angle; only a turn changes it. It feeds the approach excess max(0, angle - APPROACH_CONE_RAD), a two-way level
(best_progress.py); a start whose reference approaches beyond the cone (100 deg; the user 12-07, T5's again; 12-02 ..
12-07 90 deg) installs its excess unpaid, and turning toward the cone pays (the user 12-03: the original FR3 starts
again, no start-table approach rule). Until 12-02 the excess was a best-so-far record gated by the seated depth; until
11-27 the reference-reachable row also required the angle within the cone.

Two depths read h. The LIVE depth D = max(0, -h) (``live_depth``; the user 11-30): the reference hand at the object's
current pose below the table top. The SEATED depth D_s = max(0, gap - h) (``seated_depth``; the user 11-27): the depth
were the object set down as it is now - orientation-only (lift-, yaw- and translation-invariant). Both feed the
effective depth D* (``effective_depth``): the native start scan's reachability (ladder.start_top) and the critic's reach
closeness. Since 12-03 the live depth D is also a two-way best-progress level (best_progress.py, its own term
depth_progress, open off the table; the user 12-03); no row judges a depth since 12-02 (until then the depth rows, the
switch, the reachability duration and the seated-depth guidance, which stays removed).

The per-tick term is part of the node launch (hand_nodes.hand_node_terms: one thread per environment, one pass over the
shared points at the composed palm pose and over its grasp's points): the signed height h only (both depths read it);
a non-finite object pose or table height, or an unknown target, gives h = NaN (D and D_s NaN: the row fails on it, like
the node errors).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import warp as wp

from manipulation.controllers.fr3_kinematics import COLLISION_HULLS_PATH
from manipulation.robots import fr3_sharpa_geometry as geometry

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

PALM_BODY = "right_hand_C_MC"
# The approach cone (the user 12-07: T5's 100 deg again; 11-27 .. 12-02 100 deg, 12-02 .. 12-07 90 deg - "改成引导到90度"):
# the approach excess pays the angle beyond it. Its own constant since 12-03 (the original FR3 starts again: no
# start-table approach limit).
APPROACH_CONE_RAD = math.radians(100.0)
REFERENCE_DEPTH_RULE = {
    "kind": "reference_hand_depth_below_the_table_top_at_the_live_object_pose",
    "depth": "D=max(0,-min_i(z_i-z_table)),z_i=p_z+(R(q)x_i)_z,x_i_in_the_object_frame,z_table=env_origin_z+table_"
             "surface_height_m,nan_for_a_nonfinite_pose_or_table_or_an_unknown_target",
    "points": "the_collider_hull_vertices_of_every_sharpa_hand_body_incl_the_fingertip_pads_of_the_distal_phalanges_at_"
              "the_reference_joints_on_the_reference_palm_pose_plus_the_bracket_pieces_with_the_collar_and_fr3_link7_"
              "no_allowance",
    "shared": "palm_hull_bracket_pieces_link7_hull_in_the_palm_frame_reduced_to_their_joint_convex_hull_placed_by_the_"
              "targets_reference_palm_pose",
    "grasp": "the_other_hand_bodies_hull_vertices_by_the_hull_files_joint_tree_in_the_object_frame_per_distinct_"
             "reference_palm_pose_and_joints_kept_where_vertices_of_the_convex_hull_with_the_placed_shared_points",
    "approach": ("fr3_link8_plus_z_in_the_palm_frame_by_the_reference_palm_pose_angle_arccos_minus_world_z_of_the_"
                 "live_object_rotation_the_two_way_approach_excess_beyond_the_cone_no_requirement"),
    "seated": "D_s_max_0_gap_minus_h_the_objects_lowest_hull_point_gap_and_the_reference_hands_h_signed",
    "live": "D_max_0_minus_h_at_the_live_object_pose",
    "readers": "the_effective_depth_d_star_of_the_native_start_scan_and_the_critics_reach_closeness_no_row_no_reward",
}


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hull_vertices(points: np.ndarray) -> np.ndarray:
    """The indices of the vertices of the convex hull of ``points`` (V, 3)."""
    from scipy.spatial import ConvexHull

    return ConvexHull(points).vertices


def tool_pieces_palm() -> list[np.ndarray]:
    """The rigid tool's convex pieces in the palm (C_MC) frame [m], float64: the adapter (bracket) pieces with the
    collar and FR3 link7's collider hull, every one fixed relative to the palm (the arm-start derivation's
    scripts/functional_grasping/adjustontable/derive_arm_starts.tool_pieces_palm, the same composition)."""
    rotation, translation = geometry.mount_transform()  # link8 -> C_MC: x8 = R x_palm + t
    pieces = [(vertices - translation) @ rotation for _, vertices, _ in geometry.adapter_pieces()]
    links, (r8, p8) = geometry.fr3_forward_kinematics(np.zeros(7))
    r7, p7 = links[6]
    r78, p78 = r7.T @ r8, r7.T @ (p8 - p7)  # link8 in link7
    with np.load(COLLISION_HULLS_PATH) as data:
        link7 = (np.array(data["fr3_link7_vertices_m"]) - p78) @ r78
    return pieces + [(link7 - translation) @ rotation]


def shared_point_pieces_palm() -> list[np.ndarray]:
    """The palm + tool points per collider, palm frame, float64: the palm collider's hull vertices, then each tool
    piece's hull vertices (the seated exposure's palm / bracket / link7 sources, seated_exposure.py)."""
    with np.load(COLLISION_HULLS_PATH) as data:
        palm = np.array(data[f"hand_body_{PALM_BODY}_vertices_m"], dtype=np.float64)
    return [palm[_hull_vertices(palm)]] + [piece[_hull_vertices(piece)] for piece in tool_pieces_palm()]


def shared_point_sources_palm() -> np.ndarray:
    """(S, 3) float64 the palm + tool points before the joint hull, palm frame (576 with the S2 bracket): the palm
    collider's hull vertices, then each tool piece's hull vertices (the thin-plate study's href_points.npz order)."""
    return np.concatenate(shared_point_pieces_palm())


def approach_axis_palm() -> np.ndarray:
    """(3,) float64 the reference hand's approach direction in the palm (C_MC) frame: FR3 link8's +z through the mount
    (geometry.mount_transform: link8 -> C_MC, x8 = R x_palm + t, so R^T e_z; the palm normal +x). The approach angle
    (reference_hand_points' ``approach``) reads it."""
    rotation, _ = geometry.mount_transform()
    axis = rotation.T @ np.array([0.0, 0.0, 1.0])
    return axis / np.linalg.norm(axis)


def shared_points_palm() -> np.ndarray:
    """(S, 3) float64 the shared set: the joint convex hull's vertices of the palm + tool points, palm frame."""
    sources = shared_point_sources_palm()
    return sources[np.sort(_hull_vertices(sources))]


@dataclass(frozen=True)
class ReferenceHandPoints:
    """The depth's point sets for T targets (sorted by id, the node term's target rows) in G grasps: ``shared`` (S, 3)
    the palm-frame set, ``points`` (P, 3) every grasp's object-frame points, grasp g's at ``start[g]`` ..
    ``start[g + 1]`` (``start`` (G + 1,)), ``slot_grasp`` (T,) each target row's grasp, and per target row its
    reference palm pose in the object frame, ``palm_position`` (T, 3) and the unit ``palm_quaternion`` (T, 4) xyzw, and
    its approach direction ``approach`` (T, 3) in the object frame (approach_axis_palm by the palm rotation); all
    float64 / int64."""

    shared: np.ndarray
    points: np.ndarray
    start: np.ndarray
    slot_grasp: np.ndarray
    palm_position: np.ndarray
    palm_quaternion: np.ndarray
    approach: np.ndarray

    @property
    def grasp_count(self) -> int:
        return len(self.start) - 1


def _matrices(quaternion: np.ndarray) -> np.ndarray:
    """(L, 3, 3) the rotation matrices of the unit quaternions ``quaternion`` (L, 4) xyzw, float64."""
    x, y, z, w = np.moveaxis(quaternion, -1, 0)
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(-1, 3, 3)


def reference_hand_points(targets_data, chunk: int = 64) -> ReferenceHandPoints:
    """The point sets of the targets ``targets_data`` (in their order; each with ``hand_q_rad`` in SHARPA_JOINT_NAMES
    order and ``palm_position_object_m`` / ``palm_quaternion_object_xyzw``), refused unless every value is finite."""
    from manipulation.robots import SHARPA_JOINT_NAMES
    from manipulation.tasks.functional_grasping.core.mdp.arm_starts import HandKinematics

    palm_position = np.asarray([target.palm_position_object_m for target in targets_data], dtype=np.float64)
    palm_quaternion = np.asarray([target.palm_quaternion_object_xyzw for target in targets_data], dtype=np.float64)
    joints = np.asarray([target.hand_q_rad for target in targets_data], dtype=np.float64)
    if (palm_position.ndim != 2 or palm_position.shape[1:] != (3,) or palm_quaternion.shape != (len(palm_position), 4)
            or joints.shape != (len(palm_position), len(SHARPA_JOINT_NAMES))):
        raise ValueError("The reference hand needs every target's palm pose and its 22 reference joints.")
    if not (np.isfinite(palm_position).all() and np.isfinite(palm_quaternion).all() and np.isfinite(joints).all()):
        raise ValueError("The reference hand needs finite reference palm poses and joints.")
    norm = np.linalg.norm(palm_quaternion, axis=-1, keepdims=True)
    if not (norm > 0.0).all():
        raise ValueError("A reference palm quaternion is zero.")
    palm_quaternion = palm_quaternion / norm
    # q and -q are one rotation: the sign whose first non-zero component in (w, x, y, z) order is positive, so a grasp
    # whose rest-mode records store opposite signs groups once (Codex PLAN_D code review 1; the rotation, a quadratic
    # form in q, is the same either way).
    ordered = palm_quaternion[:, [3, 0, 1, 2]]
    lead = ordered[np.arange(len(ordered)), (ordered != 0.0).argmax(axis=1)]
    palm_quaternion = palm_quaternion * np.sign(lead)[:, None]
    # One grasp per distinct (reference palm pose, reference joints): the rest modes of a grasp share its points.
    _, first, slot_grasp = np.unique(np.concatenate([palm_position, palm_quaternion, joints], 1), axis=0,
                                     return_index=True, return_inverse=True)
    order = np.argsort(first)                    # grasps numbered by their first target row
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    slot_grasp, rows = rank[slot_grasp.reshape(-1)], first[order]
    shared = shared_points_palm()
    kinematics = HandKinematics(COLLISION_HULLS_PATH, SHARPA_JOINT_NAMES)
    bodies = [name for name in kinematics.bodies if name != PALM_BODY]
    pieces = []
    for begin in range(0, len(rows), chunk):
        block = rows[begin:begin + chunk]
        posed = kinematics.body_vertices(joints[block])                 # palm frame, name -> (L, V, 3)
        fingers = np.concatenate([posed[name] for name in bodies], 1)
        rotation = _matrices(palm_quaternion[block])
        fingers = np.einsum("lij,lvj->lvi", rotation, fingers) + palm_position[block, None]
        placed = np.einsum("lij,vj->lvi", rotation, shared) + palm_position[block, None]
        for grasp_fingers, grasp_shared in zip(fingers, placed):
            vertices = _hull_vertices(np.concatenate([grasp_shared, grasp_fingers]))
            pieces.append(grasp_fingers[np.sort(vertices[vertices >= len(shared)]) - len(shared)])
    start = np.concatenate([[0], np.cumsum([len(piece) for piece in pieces])]).astype(np.int64)
    points = np.concatenate(pieces) if pieces else np.zeros((0, 3))
    approach = _matrices(palm_quaternion) @ approach_axis_palm()
    return ReferenceHandPoints(shared, points, start, slot_grasp.astype(np.int64), palm_position, palm_quaternion,
                               approach)


def reference_depth_reference(points: ReferenceHandPoints, slot: torch.Tensor, objects: torch.Tensor,
                              table_z: torch.Tensor) -> torch.Tensor:
    """(N,) float64 D [m] in float64 (the tests' reference of the kernel): ``slot`` (N,) the target rows (-1 for an
    unknown target), ``objects`` (N, 7) the object root poses (xyzw), ``table_z`` (N,) the table tops [m]."""
    return (-reference_height_reference(points, slot, objects, table_z)).clamp_min(0.0)


def reference_height_reference(points: ReferenceHandPoints, slot: torch.Tensor, objects: torch.Tensor,
                               table_z: torch.Tensor) -> torch.Tensor:
    """(N,) float64 h [m], the reference hand's lowest point above the table top (signed; reference_hand_height's
    reference): ``slot``, ``objects`` and ``table_z`` as reference_depth_reference's; NaN for a non-finite pose or table
    or an unknown target."""
    device = slot.device
    objects, table_z = objects.to(device, torch.float64), table_z.to(device, torch.float64)
    known = slot >= 0
    row = torch.where(known, slot, torch.zeros_like(slot))
    quaternion = objects[:, 3:7] / torch.linalg.vector_norm(objects[:, 3:7], dim=-1, keepdim=True)
    up = torch.as_tensor(_matrices(quaternion.cpu().numpy())[:, 2, :], device=device)       # R^T e_z, object frame
    palm_rotation = torch.as_tensor(_matrices(points.palm_quaternion), device=device)[row]  # (N, 3, 3)
    palm_position = torch.as_tensor(points.palm_position, device=device)[row]
    shared = torch.as_tensor(points.shared, device=device)
    palm_up = torch.einsum("nij,ni->nj", palm_rotation, up)                                 # R_p^T R_o^T e_z
    lowest = (palm_up @ shared.T).amin(-1) + (up * palm_position).sum(-1)
    start = torch.as_tensor(points.start, device=device)
    grasp = torch.as_tensor(points.slot_grasp, device=device)[row]
    count = start[1:] - start[:-1]
    width = int(count.max()) if len(count) else 0
    if width:
        index = start[grasp, None] + torch.arange(width, device=device)
        inside = index < start[grasp + 1, None]
        xyz = torch.as_tensor(points.points, device=device)[torch.where(inside, index, torch.zeros_like(index))]
        height = torch.where(inside, (xyz * up[:, None]).sum(-1), torch.full_like(index, float("inf"), dtype=torch.float64))
        lowest = torch.minimum(lowest, height.amin(-1))
    height = (objects[:, 2] + lowest) - table_z
    finite = torch.isfinite(objects).all(-1) & torch.isfinite(table_z) & known
    return torch.where(finite, height, torch.full_like(height, float("nan")))


def seated_depth_reference(clearance: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
    """The torch reference of seated_depth (elementwise, the inputs' dtype)."""
    finite = torch.isfinite(clearance) & torch.isfinite(height)
    return torch.where(finite, (clearance - height).clamp_min(0.0), torch.full_like(height, float("nan")))


def live_depth_reference(height: torch.Tensor) -> torch.Tensor:
    """The torch reference of live_depth (elementwise, the input's dtype)."""
    return torch.where(torch.isfinite(height), (-height).clamp_min(0.0), torch.full_like(height, float("nan")))


def effective_depth_reference(live: torch.Tensor, seated: torch.Tensor, holding: torch.Tensor,
                              allowance: float) -> torch.Tensor:
    """The torch reference of effective_depth (elementwise, the inputs' dtype)."""
    finite = torch.isfinite(live) & (holding | torch.isfinite(seated))
    value = torch.where(holding, live, torch.maximum(live, seated - allowance))
    return torch.where(finite, value, torch.full_like(live, float("nan")))


def approach_angle_reference(points: ReferenceHandPoints, slot: torch.Tensor, objects: torch.Tensor) -> torch.Tensor:
    """(N,) float64 the approach angle [rad] (the tests' reference of reference_approach_angle): ``slot`` (N,) the
    target rows (-1 unknown: NaN), ``objects`` (N, 7) the object root poses (xyzw); NaN for a non-finite pose."""
    device = slot.device
    objects = objects.to(device, torch.float64)
    known = slot >= 0
    row = torch.where(known, slot, torch.zeros_like(slot))
    quaternion = objects[:, 3:7] / torch.linalg.vector_norm(objects[:, 3:7], dim=-1, keepdim=True)
    up = torch.as_tensor(_matrices(quaternion.cpu().numpy())[:, 2, :], device=device)       # R^T e_z, object frame
    approach = torch.as_tensor(points.approach, device=device)[row]
    angle = torch.arccos((-(approach * up).sum(-1)).clamp(-1.0, 1.0))
    finite = torch.isfinite(objects).all(-1) & known
    return torch.where(finite, angle, torch.full_like(angle, float("nan")))


@wp.func
def reference_approach_angle(slot: int, oq: wp.quat, approach: wp.array(dtype=wp.vec3)):
    """The approach angle [rad] of target row ``slot`` (-1: NaN) at the object orientation ``oq`` (normalized first):
    arccos(-(R(q) a_obj)_z) = arccos(-(a_obj . R(q)^T e_z)), 0 straight down; NaN for a non-finite or degenerate
    quaternion."""
    angle = float(wp.nan)
    if slot >= 0 and wp.isfinite(oq) and wp.length(oq) > 1.0e-12:
        up = wp.quat_rotate_inv(wp.normalize(oq), wp.vec3(0.0, 0.0, 1.0))
        angle = wp.acos(wp.clamp(-wp.dot(approach[slot], up), -1.0, 1.0))
    return angle


@wp.func
def reference_hand_height(slot: int, op: wp.vec3, oq: wp.quat, table: float, palm_position: wp.array(dtype=wp.vec3),
                          palm_quaternion: wp.array(dtype=wp.quat), shared: wp.array(dtype=wp.vec3),
                          points: wp.array(dtype=wp.vec3), grasp_start: wp.array(dtype=int),
                          slot_grasp: wp.array(dtype=int)):
    """h [m], the reference hand's lowest point above the table top (signed; the live depth D = max(0, -h)) of
    target row ``slot`` (-1 unknown: NaN) at the object pose (op, oq) over a table top at ``table``: the lowest point's
    height over the shared points (palm frame, at the composed palm pose) and the grasp's points (object
    frame), each as the dot product with the world's vertical in its frame; the object quaternion normalized first (the
    reference's; a validity-tolerated non-unit quaternion would scale the rotation); NaN for a non-finite or degenerate
    pose or table."""
    height = float(wp.nan)
    if slot >= 0 and wp.isfinite(op) and wp.isfinite(oq) and wp.isfinite(table) and wp.length(oq) > 1.0e-12:
        up = wp.quat_rotate_inv(wp.normalize(oq), wp.vec3(0.0, 0.0, 1.0))  # the world's vertical in the object frame
        palm_up = wp.quat_rotate_inv(palm_quaternion[slot], up)           # ... and in the reference palm frame
        lowest = float(wp.inf)
        for i in range(shared.shape[0]):
            lowest = wp.min(lowest, wp.dot(palm_up, shared[i]))
        lowest = lowest + wp.dot(up, palm_position[slot])
        g = slot_grasp[slot]
        for i in range(grasp_start[g], grasp_start[g + 1]):
            lowest = wp.min(lowest, wp.dot(up, points[i]))
        height = (op[2] + lowest) - table
    return height


@wp.func
def seated_depth(clearance: float, height: float):
    """D_s = max(0, gap - h) (the user 11-27): the reference hand's depth below the table were the object set down as it
    is now - ``clearance`` the object's lowest point above the top (gap, signed), ``height`` the reference hand's (h,
    signed); it depends on the object's orientation alone (a lift or a translation changes both alike), equals D for
    an object resting on the top, and is NaN where either is not finite (an invalid pose's clearance is -inf)."""
    depth = float(wp.nan)
    if wp.isfinite(clearance) and wp.isfinite(height):
        depth = wp.max(0.0, clearance - height)
    return depth


@wp.func
def live_depth(height: float):
    """D = max(0, -h) (the user 11-30): the reference hand at the object's current pose below the table top - ``height``
    its lowest point above the top (h, signed); the effective depth's input; NaN where h is not finite."""
    depth = float(wp.nan)
    if wp.isfinite(height):
        depth = wp.max(0.0, -height)
    return depth


@wp.func
def effective_depth(live: float, seated: float, holding: bool, allowance: float):
    """D* (the user 11-30; ladder.py): the live depth ``live`` where the real palm is within the holding band
    (``holding``: the hand holds the object at the reference), else max(live, seated - allowance) - a lift by another
    grasp buys at most the resting allowance; NaN where a needed depth is not finite."""
    depth = float(wp.nan)
    if wp.isfinite(live):
        if holding:
            depth = live
        elif wp.isfinite(seated):
            depth = wp.max(live, seated - allowance)
    return depth


def reference_depth_contract() -> dict:
    """The stage contract's record of the depth: the rule, the shared set's size, the finger bodies, and the hull file
    and the adapter by content."""
    from manipulation.tasks.functional_grasping.core.mdp.arm_starts import HandKinematics
    from manipulation.robots import SHARPA_JOINT_NAMES

    bodies = [name for name in HandKinematics(COLLISION_HULLS_PATH, SHARPA_JOINT_NAMES).bodies if name != PALM_BODY]
    return {**REFERENCE_DEPTH_RULE, "approach_cone_rad": APPROACH_CONE_RAD,
            "approach_axis_palm": [float(v) for v in approach_axis_palm()],
            "shared_points": int(len(shared_points_palm())),
            "shared_point_sources": int(len(shared_point_sources_palm())), "palm_body": PALM_BODY,
            "grasp_bodies": bodies, "hulls": COLLISION_HULLS_PATH.name,
            "hulls_sha256": _sha256(COLLISION_HULLS_PATH), "adapter": str(geometry.HAND_MOUNT.adapter),
            "adapter_sha256": _sha256(geometry.PROJECT_ROOT / geometry.HAND_MOUNT.adapter)}


__all__ = ["APPROACH_CONE_RAD", "PALM_BODY", "REFERENCE_DEPTH_RULE", "ReferenceHandPoints", "approach_angle_reference",
           "approach_axis_palm", "effective_depth", "effective_depth_reference", "live_depth", "live_depth_reference",
           "reference_approach_angle",
           "reference_depth_contract", "reference_depth_reference", "reference_hand_height", "reference_hand_points",
           "reference_height_reference", "seated_depth", "seated_depth_reference", "shared_point_pieces_palm",
           "shared_point_sources_palm", "shared_points_palm", "tool_pieces_palm"]
