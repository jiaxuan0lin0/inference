"""The finger-node hand term of AdjustOnTable (exp/way-potential-20261122, agreed with the user 11-23; the node sets of
11-24).

It replaces the joint-angle hand term (the hand potential 0.5 (phi(joint RMS; 1, 0.1) + phi(joint max; 2, 10 deg)) and
the joint RMS / joint max hand bands) by errors of 14 finger NODES in the OBJECT frame. A node is a ball fixed to a
finger link (assets/sharpa_hand_nodes/hand_nodes_usd.json: thumb PP, DP; index, middle, ring, pinky PP, MP, DP; the DP
balls - the five distal pads - are the fingertip balls free_way_v2 reads). Every physics tick, from the SIMULATED state
(the reward and the gates may read privileged simulator state; the actor never reads any of it), for every node k:

    x_k      = p_link + R_link o_k in the object frame (the simulator's link pose, the node's link-frame offset o_k)
    c_k      its place: the way table's ``centre`` - the node centre under the reference grasp moved into free space
             (fr3_perf_20261121/scripts/nodebuild.py for PP / MP, the fingertip table's builder for DP)
    W_k      = |x_k - c_k| + E_k(x_k), the free way; E_k from the per-(target, node) detour-excess grid with free_way_v2's
             lookup (reference_contact_warp.way_excess: trilinear inside the grid's box, outside it at the point where
             the segment from x_k to c_k enters the box)
    theta_k  the rotation angle between the node link's orientation and its orientation under the reference grasp (the
             target's reference joints at its reference palm pose, both in the object frame; computed once per target at
             load with the deployment-URDF forward kinematics, core/sensing/hand_kinematics.HandLinkKinematics)

Two node sets (the user's choice 11-24; each one constant, a set of node segments):

    HAND_DIRECTION_SEGMENTS  ("DP",): the five distal pads - the direction shaping
    HAND_GATE_SEGMENTS       ("DP",): the five distal pads - the gates' worst node (way_max / angle_max)

and, per physics tick, the inputs of the best-so-far finger quantities (best_progress.py, the user 11-27: linear on
the raw quantities): the five finger chains' rope values D_f (hand_rope.py; the user 11-26, from the start of the run so
the early shaping is not misled; rope v3 11-29: each chain the finger's root joint, its nodes and its rigid fingertip:
S_f = sum_k |x_k - x_ref,k| its straight distance to the reference chain, C_f = sum_k (|x_k - x_ref,k| + depth_k) with
each bead's intrusion depth depth_k = max(0, r_k - sd(x_k)) into the object, object_sdf.py, D_f = C_f + kappa E_f with
the summed per-node excess E_f of the whole-hand rope field, 12-20), the distal pads' link angles theta_k and the gate
maxima. Until 11-27
the hand potential H = w_node (1 p(mean_f D_f) + 2 p(max_f D_f) + 0.5 p(Xc)) + w_dir (0.3 mean q(theta) + 0.3 min
q(theta)) at the ladder row's weights; Xc = max_f (D_f - S_f) is still written (a log).

A node with a non-finite W_k or theta_k (an invalid simulated state, or an episode without a bound target) makes the gate
set's maxima non-finite (the gates fail on it); a non-finite node position leaves its chain without a value
(hand_rope.py: NaN).

The gates (task_state) read max_G W_k and max_G theta_k over the gate set G: every gate node within the node band = the
worst gate node within it. The node band is the nodes' own (11-24; the palm's until then), one band for every gate node:
the way band geometric from the course reference 0.20 m to its final PAD_FINAL_POSITION_M 2 cm, the angle band geometric
from pi to its final PAD_FINAL_ROTATION_RAD 25 deg (plan C; course/tolerances.py), judged where the row's pad_gate flag
is on; the palm keeps its own band (2 cm / 10 deg since 11-25). (11-23 to 11-24 the shaping
read the five pads and the gates the 14 nodes plus a gate-only thumb metacarpal - its straight distance to its
reference-grasp ball centre - removed 11-24.)

The gates and the critic's final-band hand progress keep the lone-ball way tables' W_k (the
rope value shapes only the potential's position part and the palm's excess). The same launch writes the reference
hand's signed height h above the table top (reference_depth.py; the user 11-26):
the whole reference hand of the episode's target placed on the object's live pose, h = min_i (z_i - z_table) over its
collider points, NaN for an unknown target or a non-finite object pose; the seated depth D_s = max(0, gap - h) of the
reference-reachable row and the best-so-far guidance follows from it and the object's clearance (the fused tick).

Per control step over the environments: the node kernel (each thread the 14 nodes - W_k, theta_k and each bead's one
trilinear signed-distance read -, the chains' other points - the five roots and fingertips, their signed-distance reads
-, the rope field's 24 nodes and grasp row, and the reference hand's points), the rope field's forward and its
composition launch; the tables, the rope field and the signed-distance grids of the rank's objects live on the device,
loaded once.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.mdp.reference_contact_warp import way_excess

from .course.tolerances import PAD_ANGLE_BAND_RULE
from .hand_rope import DETOUR_WEIGHT, NOISE_STD, NORMALISATION
from .object_sdf import BEAD_DEPTH_RULE, bead_depth
from .reference_depth import (reference_approach_angle, reference_hand_height,
                              reference_hand_points)
from .seated_exposure import exposure_points

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

HAND_NODE_ASSET_DIR = Path(__file__).resolve().parents[5] / "assets" / "sharpa_hand_nodes"
HAND_NODES_PATH = HAND_NODE_ASSET_DIR / "hand_nodes_usd.json"
# The default way tables (exp/fr3-nodes-20261123): the cluster dataset of the 1000-target set (6 mm storage of the 3 mm
# solves), on the shared /home - the PP / MP nodes' table and the fingertip table the DP nodes read.
WAY_TABLE_DIR = Path("/home/scc/pb24261876/ws/datasets/sharpa_way_tables")
HAND_NODE_WAY_TABLE_PATH = str(WAY_TABLE_DIR / "node_way_1000_6mm_d1.npz")
HAND_TIP_WAY_TABLE_PATH = str(WAY_TABLE_DIR / "way_excess_1000_v2_6mm_d1.npz")
# The way tables as derived inputs of the TargetSet whose derived directory holds them (12-20, startup): each table an
# uncompressed .npz a training start maps in place (stored_arrays.map_stored_npz: a rank copies only its grasps' grids)
# with a header of its kind bound to the set's digest; the header's digest is the file's sha256, written and checked
# offline (bind_way_tables at publish, derived_inputs.verify_assembled), read by the contract instead of hashing the
# tables.
NODE_WAY_TABLE_KIND = "derived_input/hand_node_way_table"
TIP_WAY_TABLE_KIND = "derived_input/hand_tip_way_table"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# The node definition: thumb PP, DP; every other finger PP, MP, DP (finger order, proximal -> distal).
NODE_SEGMENTS = {"thumb": ("PP", "DP"), "index": ("PP", "MP", "DP"), "middle": ("PP", "MP", "DP"),
                 "ring": ("PP", "MP", "DP"), "pinky": ("PP", "MP", "DP")}
NODE_COUNT = sum(len(segments) for segments in NODE_SEGMENTS.values())
# The two node sets (the user's choice 11-24; each the one place to change its set): the direction shaping over the
# five distal pads, the gates (way_max / angle_max) over the five distal pads. Every gate node is judged against the one
# node band (task_state). The position shaping reads the five finger chains of all 14 nodes (hand_rope.py; until 11-26
# the position set of every node and the max set of the five pads over the lone-ball ways).
HAND_DIRECTION_SEGMENTS = ("DP",)
HAND_GATE_SEGMENTS = ("DP",)


def node_set_mask(nodes, segments) -> list[int]:
    """1 per node of ``nodes`` (HandNodes) whose segment is one of ``segments``, 0 otherwise; refused if empty."""
    mask = [int(segment in segments) for segment in nodes.segments]
    if not any(mask):
        raise ValueError(f"No node of the segments {segments}.")
    return mask


def node_sets(nodes) -> dict[str, list[int]]:
    """The masks of the two node sets (HAND_*_SEGMENTS, read at the call): direction, gate."""
    return {"direction": node_set_mask(nodes, HAND_DIRECTION_SEGMENTS),
            "gate": node_set_mask(nodes, HAND_GATE_SEGMENTS)}


# The npz keys read from the fingertip table (way_excess_*_v2*.npz, the DP nodes; finger axis thumb .. pinky) and the
# node table (node_way_*.npz, every other node; its node axis).
TIP_TABLE_KEYS = ("target_ids", "has", "origin", "shape", "offset", "spacing", "unit", "data", "centre", "focal_dp",
                  "dp_links")
NODE_TABLE_KEYS = ("target_ids", "has", "origin", "shape", "offset", "spacing", "unit", "data", "centre",
                   "node_finger", "node_segment", "node_link", "node_offset_link_m", "node_radius_m")
HAND_NODE_RULE = {
    "kind": "finger_node_free_way_and_link_rotation_in_the_object_frame",
    "nodes": "thumb_PP_DP_index_middle_ring_pinky_PP_MP_DP_balls_fixed_to_their_links_DP_the_fingertip_balls",
    "way": ("W_k=|x_k-c_k|+E_k(x_k), x_k=p_link+R_link*o_k_in_the_object_frame_simulated, c_k=the_way_tables_centre_the_"
            "node_centre_under_the_reference_grasp_moved_into_free_space, E_k_the_per_target_node_detour_excess_grid_"
            "free_way_v2_lookup_trilinear_inside_the_box_outside_at_the_segment_entry_point"),
    "angle": ("theta_k=rotation_angle_between_the_node_links_orientation_and_its_orientation_under_the_reference_grasp_"
              "reference_joints_at_the_reference_palm_pose_both_in_the_object_frame_urdf_forward_kinematics_once_per_"
              "target"),
    "shaping": ("best_so_far_linear_raw_quantities_best_progress_mean_f_D_f_max_f_D_f_the_distal_pads_mean_and_max_"
                "theta_D_f_the_rope_value_of_finger_chain_f_with_the_beads_depth_charge_hand_rope_rule_Xc_logged"),
    "gate": ("every_node_of_the_gate_set_W_k<=the_same_ticks_node_position_limit_and_theta_k<=its_node_angle_limit_"
             "the_node_way_band_geometric_from_the_constant_reference_to_its_own_final_2cm_the_node_angle_band_"
             f"{PAD_ANGLE_BAND_RULE}_where_the_rows_pad_gate_flag_the_worst_node_of_the_gate_set"),
}


def _sha256(path) -> str:
    """The file's sha256 (computed once per file version: the tables are large and both the loader and the contract
    record them)."""
    stat = Path(path).stat()
    return _sha256_of(str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=None)
def _sha256_of(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def bind_way_tables(target_set_digest: str, node_table_path, tip_table_path, provenance=()) -> None:
    """Write the two way tables' headers (offline, where a TargetSet's tables are published: NODE_WAY_TABLE_KIND /
    TIP_WAY_TABLE_KIND, bound to ``target_set_digest``, the digest each file's streamed sha256)."""
    from manipulation.tasks.functional_grasping.core.targets.derived_inputs import write_assembled_header

    for path, kind in ((node_table_path, NODE_WAY_TABLE_KIND), (tip_table_path, TIP_WAY_TABLE_KIND)):
        write_assembled_header(path, kind, target_set=target_set_digest, provenance=provenance)


def hand_node_contract(state_cfg) -> dict:
    """The stage contract's record of the node term of a task-state configuration: the rule, the two node sets, the
    node file, both way tables, the rope field (its TorchScript and lookup by content, its checks.json's name, steps,
    noise and digests) and the objects' signed-distance file by content (None for a path the configuration leaves empty
    - such a run refuses at its setup, AdjustOnTableTaskState.hand_node_way), the rope field's rule, detour weight
    (hand_rope_detour_weight), noise standard deviation (hand_rope_noise_std), normalisation (hand_rope_normalisation)
    and node excess weight, and the beads' depth charge."""
    from .hand_rope import CHECK_KEYS, ROPE_FIELD_RULE, field_files, read_checks

    from manipulation.tasks.functional_grasping.core.artifacts import read_bound_sidecar

    def digest(path):
        return _sha256(path) if path else None

    def table_digest(path, kind):
        # The way table's file sha256 from its header (bound to the run's set at HandNodeWay's load; checked offline).
        return read_bound_sidecar(path, kind).digest if path else None

    directory = state_cfg.hand_rope_field_path
    files = field_files(directory) if directory else {}
    checks = read_checks(directory) if directory else {}
    nodes = load_hand_nodes(state_cfg.hand_nodes_path)
    return {**HAND_NODE_RULE, "node_names": list(nodes.names),
            "node_sets": {name: [node for node, member in zip(nodes.names, mask) if member]
                          for name, mask in node_sets(nodes).items()},
            "nodes_sha256": digest(state_cfg.hand_nodes_path),
            "node_way_table_sha256": table_digest(state_cfg.hand_node_way_table_path, NODE_WAY_TABLE_KIND),
            "tip_way_table_sha256": table_digest(state_cfg.hand_tip_way_table_path, TIP_WAY_TABLE_KIND),
            "rope_field": {**ROPE_FIELD_RULE, "detour_weight": float(state_cfg.hand_rope_detour_weight),
                           "noise_std": float(state_cfg.hand_rope_noise_std),
                           "normalisation": str(state_cfg.hand_rope_normalisation),
                           "node_excess_weight": float(state_cfg.hand_rope_node_excess_weight),
                           "field_sha256": digest(files.get("field")), "lookup_sha256": digest(files.get("lookup")),
                           "checks": {key: checks[key] for key in CHECK_KEYS} if checks else None},
            "bead_depth": {**BEAD_DEPTH_RULE, "sdf_sha256": digest(state_cfg.hand_rope_sdf_path)}}


@dataclass(frozen=True)
class HandNodes:
    """The node definition (hand_nodes_usd.json): per node its name, finger, segment, link, centre offset in the link
    frame [m] (NODE_COUNT, 3) and radius [m]."""

    names: tuple[str, ...]
    fingers: tuple[str, ...]
    segments: tuple[str, ...]
    links: tuple[str, ...]
    offsets_m: np.ndarray
    radii_m: np.ndarray
    sha256: str


def load_hand_nodes(path: str | Path = HAND_NODES_PATH) -> HandNodes:
    """The node file, refused unless it holds exactly the agreed nodes in their order (NODE_SEGMENTS)."""
    path = Path(path)
    content = json.loads(path.read_text())
    nodes = content["nodes"]
    expected = [(finger, segment) for finger in FINGERS for segment in NODE_SEGMENTS[finger]]
    found = [(node["finger"], node["segment"]) for node in nodes]
    if found != expected:
        raise ValueError(f"{path}: the nodes {found} are not the agreed {expected}.")
    for node in nodes:
        if node["link"] != f"right_{node['finger']}_{node['segment']}":
            raise ValueError(f"{path}: node {node['name']} sits on {node['link']}.")
    offsets = np.asarray([node["offset_link_m"] for node in nodes], dtype=np.float64)
    radii = np.asarray([node["radius_m"] for node in nodes], dtype=np.float64)
    if offsets.shape != (NODE_COUNT, 3) or not np.isfinite(offsets).all() or not (np.isfinite(radii) & (radii > 0)).all():
        raise ValueError(f"{path}: every node needs a finite offset and a positive radius.")
    return HandNodes(tuple(node["name"] for node in nodes), tuple(node["finger"] for node in nodes),
                     tuple(node["segment"] for node in nodes), tuple(node["link"] for node in nodes), offsets, radii,
                     _sha256(path))


@wp.func
def _target_slot(targets: wp.array(dtype=wp.int64), goal: wp.int64):
    """The row of ``goal`` in the sorted ``targets`` (binary search), -1 when absent."""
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


@wp.func
def rotation_angle(q: wp.quat):
    """The rotation angle in [0, pi] of a unit quaternion: 2 atan2(|v|, |w|)."""
    return 2.0 * wp.atan2(wp.length(wp.vec3(q[0], q[1], q[2])), wp.abs(q[3]))


@wp.kernel
def hand_node_terms(
    goal: wp.array(dtype=wp.int64), targets: wp.array(dtype=wp.int64), node_body: wp.array(dtype=int),
    node_offset: wp.array(dtype=wp.vec3), field: wp.array2d(dtype=int), reference: wp.array2d(dtype=wp.quat),
    origin: wp.array(dtype=wp.vec3), centre: wp.array(dtype=wp.vec3), shape: wp.array2d(dtype=int),
    offset: wp.array(dtype=int), spacing: float, unit: float, data: wp.array(dtype=wp.int16),
    poses: wp.array3d(dtype=float), objects: wp.array2d(dtype=float), in_gate: wp.array(dtype=int),
    node_chain: wp.array(dtype=int), node_point: wp.array(dtype=int),
    node_radius: wp.array(dtype=float), extra_body: wp.array(dtype=int), extra_offset: wp.array(dtype=wp.vec3),
    extra_chain: wp.array(dtype=int), extra_point: wp.array(dtype=int), extra_radius: wp.array(dtype=float),
    chain_reference: wp.array(dtype=wp.vec3),
    target_object: wp.array(dtype=wp.int64), point_valid: wp.array2d(dtype=int), sdf_origin: wp.array(dtype=wp.vec3),
    sdf_shape: wp.array2d(dtype=int), sdf_offset: wp.array(dtype=wp.int64), sdf_spacing: float,
    sdf_data: wp.array(dtype=float), palm_position: wp.array(dtype=wp.vec3), palm_quaternion: wp.array(dtype=wp.quat),
    shared_points: wp.array(dtype=wp.vec3), grasp_points: wp.array(dtype=wp.vec3), grasp_start: wp.array(dtype=int),
    slot_grasp: wp.array(dtype=int), approach: wp.array(dtype=wp.vec3), origins: wp.array2d(dtype=float),
    table_height: float, way: wp.array2d(dtype=float), angle: wp.array2d(dtype=float), way_max: wp.array(dtype=float),
    angle_max: wp.array(dtype=float), approach_angle: wp.array(dtype=float), height: wp.array(dtype=float),
    chain_points: wp.array(dtype=wp.vec3), chain_points_reference: wp.array(dtype=wp.vec3),
    chain_object: wp.array(dtype=wp.int64), chain_straight: wp.array(dtype=float),
    chain_charged: wp.array(dtype=float), chain_ok: wp.array2d(dtype=int), chain_excess: wp.array(dtype=float),
    node_index: wp.array2d(dtype=int), target_row: wp.array(dtype=wp.int64), field_nodes: wp.array(dtype=wp.vec3),
    field_row: wp.array(dtype=wp.int64)):
    """The node term of environment n (module docstring): W_k, theta_k (way, angle) of every node, the gate set's maxima
    (way_max / angle_max), the reference hand's signed height h, and the inputs of its five finger chains (hand_rope.py):
    the chain points x_k in the object frame - the node centres at their chain points (``node_chain`` /
    ``node_point``) and the chains' other points (``extra_*``: each a body, a link-frame offset, its chain, its place
    and its radius - the roots at their link origins and the rigid fingertips) - each padded point (``point_valid`` 0)
    repeating the point before it, the target's reference chains (``chain_reference`` (targets x 5 x 5,) vec3) and
    local object row (``target_object``), per valid point (``point_valid`` (5, 5)) its straight distance s_k =
    |x_k - x_ref,k| (``chain_straight``), its charged distance s_k + depth_k (``chain_charged``), depth_k = max(0, r_k -
    sd(x_k)) of the point's radius (``node_radius`` / ``extra_radius``) and the object's signed distance
    (object_sdf.bead_depth on the object row's cropped grid ``sdf_*``) and a node's way-table detour excess
    (``chain_excess``; flat (environments x 5 x 5,) arrays, 0 for the padding), and the chain's validity (every point
    finite and a bound target; an invalid chain's points are its reference - finite inputs of the field - and its
    distances 0); the rope field's inputs: each valid chain point at its field node ``node_index`` (5, 5) in
    ``field_nodes`` (flat (environments x FIELD_NODES,)) and the target row's grasp row ``target_row`` (0 without a bound
    target) in ``field_row``.
    Poses xyzw like the free-way kernels; ``node_body[k]`` the index of node k's link in ``poses``' second axis;
    ``field`` (targets, nodes) the grid of each (target row, node); ``reference`` its link orientation under the
    reference grasp in the object frame; ``in_gate`` (nodes,) 1 for the gate set's members (HAND_GATE_SEGMENTS; until
    11-29 also the reference fingers' gate maxima of the reach row's fine witness). The reference hand's signed height h above the table top (``height``, reference_depth.reference_hand_height; the
    seated depth D_s = max(0, gap - h) follows in the fused tick): per target row its reference palm pose in the object
    frame (``palm_position`` / ``palm_quaternion``) and grasp (``slot_grasp``),
    the shared palm-frame points, the grasps' object-frame points (grasp g's at ``grasp_start[g]`` ..
    ``grasp_start[g + 1]``) and the table top ``origins[n, 2] + table_height`` (the environment origins (envs, 3)). The
    approach angle (``approach_angle``, reference_depth.reference_approach_angle of the row's object-frame approach
    direction ``approach``; the two-way approach excess; until 11-27 also the reference-reachable row's cone)."""
    n = wp.tid()
    slot = _target_slot(targets, goal[n])
    oq = wp.quat(objects[n, 3], objects[n, 4], objects[n, 5], objects[n, 6])
    op = wp.vec3(objects[n, 0], objects[n, 1], objects[n, 2])
    oq_inverse = wp.quat_inverse(oq)
    chains = chain_ok.shape[1]
    points = point_valid.shape[1]
    # The chains' references and object row (zeros / row 0 without a bound target); every point starts at its reference,
    # its straight distance, charged distance and way excess at 0.
    obj_row = wp.int64(0)
    if slot >= 0:
        obj_row = target_object[slot]
    for c in range(chains):
        chain_object[n * chains + c] = obj_row
        for p in range(points):
            r = wp.vec3(0.0, 0.0, 0.0)
            if slot >= 0:
                r = chain_reference[(slot * chains + c) * points + p]
            i = (n * chains + c) * points + p
            chain_points_reference[i] = r
            chain_points[i] = r
            chain_straight[i] = 0.0
            chain_charged[i] = 0.0
            chain_excess[i] = 0.0
    bad = int(0)                                          # bit c: chain c has a non-finite point
    if slot < 0:
        bad = (1 << chains) - 1
    count = node_body.shape[0]
    gate_valid = bool(True)
    worst_way = float(0.0)
    worst_angle = float(0.0)
    for k in range(count):
        gate_member = in_gate[k] != 0
        w = float(wp.nan)
        theta = float(wp.nan)
        if slot >= 0:
            b = node_body[k]
            bq = wp.quat(poses[n, b, 3], poses[n, b, 4], poses[n, b, 5], poses[n, b, 6])
            bp = wp.vec3(poses[n, b, 0], poses[n, b, 1], poses[n, b, 2])
            local = wp.quat_rotate(oq_inverse, bp + wp.quat_rotate(bq, node_offset[k]) - op)
            c = node_chain[k]
            p = node_point[k]
            if wp.isfinite(local[0]) and wp.isfinite(local[1]) and wp.isfinite(local[2]):
                chain_points[(n * chains + c) * points + p] = local
                if point_valid[c, p] != 0:
                    # The bead's straight distance to its reference point and its intrusion depth (per bead; S_f
                    # from the same |x_k - x_ref,k|, so an uncharged chain has C_f = S_f bit for bit).
                    s = wp.length(local - chain_points_reference[(n * chains + c) * points + p])
                    charge = bead_depth(int(obj_row), local, node_radius[k], sdf_origin, sdf_shape, sdf_offset,
                                        sdf_spacing, sdf_data)
                    chain_straight[(n * chains + c) * points + p] = s
                    chain_charged[(n * chains + c) * points + p] = s + charge
            else:
                bad = bad | (1 << c)
            f = field[slot, k]
            if f >= 0:
                e = way_excess(f, local, origin, centre, shape, offset, spacing, unit, data)
                w = wp.length(local - centre[f]) + e
                theta = rotation_angle(wp.quat_inverse(reference[slot, k]) * (oq_inverse * bq))
                # The node's way-table detour excess at its chain point (hand_rope.rope_hand_terms' k w_k).
                if point_valid[c, p] != 0 and wp.isfinite(e):
                    chain_excess[(n * chains + c) * points + p] = e
        way[n, k] = w
        angle[n, k] = theta
        finite = wp.isfinite(w) and wp.isfinite(theta)
        if gate_member:
            if finite:
                worst_way = wp.max(worst_way, w)
                worst_angle = wp.max(worst_angle, theta)
            else:
                gate_valid = False
    # The chains' other points (the roots and the fingertips): their centres, straight distances and charges.
    if slot >= 0:
        for m in range(extra_body.shape[0]):
            xb = extra_body[m]
            xq = wp.quat(poses[n, xb, 3], poses[n, xb, 4], poses[n, xb, 5], poses[n, xb, 6])
            xp = wp.vec3(poses[n, xb, 0], poses[n, xb, 1], poses[n, xb, 2])
            xl = wp.quat_rotate(oq_inverse, xp + wp.quat_rotate(xq, extra_offset[m]) - op)
            xc = extra_chain[m]
            xi = (n * chains + xc) * points + extra_point[m]
            if wp.isfinite(xl[0]) and wp.isfinite(xl[1]) and wp.isfinite(xl[2]):
                chain_points[xi] = xl
                xs = wp.length(xl - chain_points_reference[xi])
                xd = bead_depth(int(obj_row), xl, extra_radius[m], sdf_origin, sdf_shape, sdf_offset, sdf_spacing,
                                sdf_data)
                chain_straight[xi] = xs
                chain_charged[xi] = xs + xd
            else:
                bad = bad | (1 << xc)
    # The chains' padding (each padded point repeats the point before it, as the padded references; its distances 0)
    # and validity; an invalid chain goes back to its reference points with every distance 0 (the composition
    # aggregates the points, hand_rope.rope_hand_terms); the field's nodes and grasp row.
    field_count = field_nodes.shape[0] // chain_ok.shape[0]
    for c in range(chains):
        ok = (bad & (1 << c)) == 0
        for p in range(points):
            i = (n * chains + c) * points + p
            if not ok:
                chain_points[i] = chain_points_reference[i]
                chain_straight[i] = 0.0
                chain_charged[i] = 0.0
                chain_excess[i] = 0.0
            elif point_valid[c, p] == 0 and p > 0:
                chain_points[i] = chain_points[i - 1]
            j = node_index[c, p]
            if j >= 0:
                field_nodes[n * field_count + j] = chain_points[i]
        valid = int(0)
        if ok:
            valid = 1
        chain_ok[n, c] = valid
    row = wp.int64(0)
    if slot >= 0:
        row = target_row[slot]
    field_row[n] = row
    if not gate_valid:
        worst_way = float(wp.nan)
        worst_angle = float(wp.nan)
    way_max[n] = worst_way
    angle_max[n] = worst_angle
    h = reference_hand_height(slot, op, oq, origins[n, 2] + table_height, palm_position, palm_quaternion, shared_points,
                              grasp_points, grasp_start, slot_grasp)
    height[n] = h
    approach_angle[n] = reference_approach_angle(slot, oq, approach)


class HandNodeWay:
    """The node term's tables on the device for the run's targets (sorted ids ``targets``): per (target, node) the grid
    field (``field`` (T, NODE_COUNT); DP nodes from the fingertip table, the others from the node table; the tables are
    per grasp, in the object frame, so a target reads the grids of its grasp ``grasp_ids[target]`` - another rest pose
    of the same grasp shares them - and every distinct grid is held once), per field its origin, centre c_k, shape and
    offset into ``data`` (int16 in ``unit`` m; one cell size ``spacing`` for both tables), per (target, node) the link
    orientation under the reference grasp in the object frame (``reference`` (T, NODE_COUNT, 4) xyzw), the nodes' robot
    bodies, link-frame offsets and radii, the two node sets' masks and the nodes' places in their finger chains; the
    rope field of the rows (``field_path``, hand_rope.HandRopeField: exported for the run's target set ``scene_digest``
    of the grasp set ``grasp_digest``) and the signed-distance grids of the rows' objects (``sdf_path``,
    object_sdf.ObjectSDF). Refused unless both tables describe these nodes (the fingertip table's focal_dp / dp_links,
    the node table's node_link / node_offset_link_m / node_radius_m), share a cell size and unit, and hold every (grasp,
    node) of the run's targets, the rope field every target, the SDF file every object, with a crop clearance of at
    least every chain point radius. ``targets_data``: the run's TargetSet targets
    (their reference joints in SHARPA_JOINT_NAMES order, reference palm pose in the object frame); ``grasp_ids``: per
    target id its grasp's id (TargetSet.grasp_ids); ``robot``: the articulation (body names, joint names). The reference
    hand's depth points (reference_depth.reference_hand_points of the sorted targets: ``depth_points``, on the device
    the shared palm-frame points ``shared_points``, the grasps' object-frame points ``grasp_points`` with
    ``grasp_start`` / ``slot_grasp``, the reference palm pose ``reference_palm_position`` / ``_quaternion``).
    ``__call__(tracker)``: the node kernel (the tracker's node buffers, the reference hand's height and the chains' inputs),
    then the rope field's forward and composition (the chain values D_f and Xc) at the detour weight ``detour_weight``,
    the normalisation ``normalisation`` and the node excess weight ``node_excess_weight`` (hand_rope.HandRopeField);
    ``reset(env_ids, count)``: the field's noise (standard deviation ``noise_std``) of those environments drawn afresh. The chains' points other than the
    nodes (hand_rope.chain_extra_points: the roots and fingertips) are the kernel's extra points (``extra_*``: robot
    body, link-frame offset, chain, place, radius)."""

    def __init__(self, nodes: HandNodes, node_table_path, tip_table_path, targets_data, grasp_ids, robot, device,
                 field_path, sdf_path, scene_digest, grasp_digest, detour_weight: float = DETOUR_WEIGHT,
                 normalisation: str = NORMALISATION, node_excess_weight: float = 0.0, noise_std: float = NOISE_STD):
        from manipulation.robots import SHARPA_JOINT_NAMES
        from manipulation.tasks.functional_grasping.core.sensing.hand_kinematics import HandLinkKinematics

        from .hand_rope import HandRopeField, chain_extra_points, chain_layout
        from .object_sdf import ObjectSDF

        self.device = torch.device(device)
        self.nodes = nodes
        self.node_table_path, self.tip_table_path = str(node_table_path), str(tip_table_path)
        targets_data = sorted(targets_data, key=lambda target: int(target.target_id))
        ids = [int(target.target_id) for target in targets_data]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("The hand node term needs the run's distinct target ids.")
        tip = self._read(tip_table_path, TIP_TABLE_KEYS, TIP_WAY_TABLE_KIND, scene_digest)
        node = self._read(node_table_path, NODE_TABLE_KEYS, NODE_WAY_TABLE_KIND, scene_digest)
        if [str(link) for link in tip["dp_links"]] != [f"right_{finger}_DP" for finger in FINGERS]:
            raise ValueError(f"The fingertip way table's DP links {tip['dp_links'].tolist()} are not thumb .. pinky.")
        others = [k for k, segment in enumerate(nodes.segments) if segment != "DP"]
        if [str(link) for link in node["node_link"]] != [nodes.links[k] for k in others]:
            raise ValueError(f"The node way table's nodes {node['node_link'].tolist()} are not the node file's.")
        # The tables' nodes are the file's to float32 (the offsets the builders used).
        tip_offsets = np.asarray(tip["focal_dp"], dtype=np.float32)
        for k, (finger, segment) in enumerate(zip(nodes.fingers, nodes.segments)):
            expected = tip_offsets[FINGERS.index(finger)] if segment == "DP" else \
                np.asarray(node["node_offset_link_m"], dtype=np.float32)[others.index(k)]
            if not np.allclose(np.float32(nodes.offsets_m[k]), expected, rtol=0.0, atol=1e-8):
                raise ValueError(f"Node {nodes.names[k]}: the way table's offset {expected} differs from the node file's.")
        if not np.allclose(np.float32(nodes.radii_m[others]), np.asarray(node["node_radius_m"], dtype=np.float32),
                           rtol=0.0, atol=1e-8):
            raise ValueError("The node way table's radii differ from the node file's.")
        spacing = {float(tip["spacing"]), float(node["spacing"])}
        unit = {float(tip["unit"]), float(node["unit"])}
        if len(spacing) != 1 or len(unit) != 1:
            raise ValueError(f"The fingertip and node way tables need one cell size and unit, got {spacing} / {unit}.")
        self.spacing, self.unit = spacing.pop(), unit.pop()
        if not (math.isfinite(self.spacing) and self.spacing > 0 and math.isfinite(self.unit) and self.unit > 0):
            raise ValueError("The way tables need a finite positive spacing and unit.")
        rows = {"tip": {int(t): i for i, t in enumerate(tip["target_ids"].tolist())},
                "node": {int(t): i for i, t in enumerate(node["target_ids"].tolist())}}
        tables = {"tip": tip, "node": node}
        # A target reads its grasp's grids (the tables are per grasp, in the object frame; a target that is a case of another
        # grasp - another rest pose of it - reads that grasp's), each distinct grid once on the device.
        unique, field, absent = {}, [], []
        for target in ids:
            grasp = int(grasp_ids[target])
            for k, (finger, segment) in enumerate(zip(nodes.fingers, nodes.segments)):
                name, column = ("tip", FINGERS.index(finger)) if segment == "DP" else ("node", others.index(k))
                row = rows[name].get(grasp)
                if row is None or not bool(tables[name]["has"][row, column]):
                    absent.append((target, grasp, nodes.names[k]))
                    continue
                field.append(unique.setdefault((name, row, column), len(unique)))
        if absent:
            raise ValueError(f"The hand node term has no way grid for {absent[:8]}{' ...' if len(absent) > 8 else ''} "
                             f"({len(absent)} (target, grasp, node) triples) in {node_table_path} / {tip_table_path}.")
        sources = list(unique)
        shapes = np.asarray([tables[name]["shape"][row, column] for name, row, column in sources],
                            dtype=np.int64).reshape(-1, 3)
        if (shapes < 2).any():
            raise ValueError("Every way grid needs at least two cells per axis.")
        sizes = shapes.prod(1)
        pieces = []
        for (name, row, column), size in zip(sources, sizes):
            start = int(tables[name]["offset"][row, column])
            if start < 0 or start + int(size) > len(tables[name]["data"]):
                raise ValueError(f"A way grid of the {name} table lies outside its data.")
            pieces.append(tables[name]["data"][start:start + int(size)])
        data = np.concatenate(pieces)
        if len(data) >= 2 ** 31 or int(data.max()) > np.iinfo(np.int16).max:
            raise ValueError("The way grids exceed the int16 cells / int32 offsets of the lookup kernel.")
        def per_field(key):
            rows_of = [tables[name][key][row, column] for name, row, column in sources]
            return torch.tensor(np.asarray(rows_of, dtype=np.float32).reshape(-1, 3), device=self.device)

        self.origin, self.centre = per_field("origin"), per_field("centre")
        if not (bool(torch.isfinite(self.origin).all()) and bool(torch.isfinite(self.centre).all())):
            raise ValueError("The way grids need finite origins and centres.")
        self.shape = torch.tensor(shapes, dtype=torch.int32, device=self.device)
        self.offset = torch.tensor(np.concatenate([[0], np.cumsum(sizes)[:-1]]), dtype=torch.int32, device=self.device)
        self.data = torch.from_numpy(data.astype(np.int16)).to(self.device)
        self.targets = torch.tensor(ids, dtype=torch.int64, device=self.device)
        self.field = torch.tensor(field, dtype=torch.int32, device=self.device).reshape(len(ids), NODE_COUNT)
        body_names = list(robot.body_names)
        missing = [link for link in nodes.links if link not in body_names]
        if missing:
            raise ValueError(f"The robot has no node links {missing}.")
        self.node_body = torch.tensor([body_names.index(link) for link in nodes.links], dtype=torch.int32,
                                      device=self.device)
        self.node_offset = torch.tensor(nodes.offsets_m, dtype=torch.float32, device=self.device)
        # The gate set's mask (HAND_GATE_SEGMENTS).
        self.in_gate = torch.tensor(node_sets(nodes)["gate"], dtype=torch.int32, device=self.device)
        # The finger chains (hand_rope.py): each node's chain, its place there and its radius (the bead's depth
        # charge); the rope field of the rows in this term's (sorted) order and the signed distance of their objects,
        # in the field's local object rows; the chains' other points (roots, fingertips, hand_rope.chain_extra_points).
        node_chain, node_point = chain_layout(nodes)
        self.node_chain, self.node_point = (torch.tensor(column, dtype=torch.int32, device=self.device)
                                            for column in (node_chain, node_point))
        self.node_radius = torch.tensor(nodes.radii_m, dtype=torch.float32, device=self.device)
        self.field_path, self.sdf_path = str(field_path), str(sdf_path)
        self.rope_grasps = [int(grasp_ids[target]) for target in ids]
        self.rope = HandRopeField(field_path, ids, self.rope_grasps, scene_digest, grasp_digest, self.device,
                                  detour_weight, normalisation, node_excess_weight, noise_std)
        self.chain_reference = self.rope.reference.reshape(-1, 3).contiguous()           # (T x 5 x 5, 3)
        extra = []
        for c, p, link, offset, radius in chain_extra_points():
            if link not in body_names:
                raise ValueError(f"The robot has no chain link {link}.")
            extra.append((body_names.index(link), offset, c, p, radius))
        self.extra_body = torch.tensor([e[0] for e in extra], dtype=torch.int32, device=self.device)
        self.extra_offset = torch.tensor(np.asarray([e[1] for e in extra], np.float32).reshape(-1, 3), device=self.device)
        self.extra_chain, self.extra_point = (torch.tensor([e[j] for e in extra], dtype=torch.int32, device=self.device)
                                              for j in (2, 3))
        self.extra_radius = torch.tensor([e[4] for e in extra], dtype=torch.float32, device=self.device)
        self.sdf = ObjectSDF(sdf_path, self.rope.object_slot, self.device)
        largest = max(float(nodes.radii_m.max()), max((e[4] for e in extra), default=0.0))
        if self.sdf.clearance_m < largest:
            raise ValueError(f"The object SDF file {sdf_path} is cropped at {self.sdf.clearance_m} m, below the largest "
                             f"chain point radius {largest} m.")
        # The node links' orientations under the reference grasp, once per target: the URDF forward kinematics of the
        # reference joints on the reference palm pose (object frame).
        self.kinematics = HandLinkKinematics(robot, nodes.links, len(ids), self.device)
        hand_columns, found = robot.find_joints(list(SHARPA_JOINT_NAMES), preserve_order=True)
        if list(found) != list(SHARPA_JOINT_NAMES):
            raise RuntimeError(f"The hand joints resolve to {found}.")
        width = int(max(max(hand_columns), int(self.kinematics._joint.max()))) + 1
        joints = torch.zeros(len(ids), width, device=self.device)
        joints[:, torch.as_tensor(list(hand_columns), device=self.device)] = torch.tensor(
            [list(target.hand_q_rad) for target in targets_data], dtype=torch.float32, device=self.device)
        palm = torch.tensor([[*target.palm_position_object_m, *target.palm_quaternion_object_xyzw]
                             for target in targets_data], dtype=torch.float32, device=self.device)
        palm[:, 3:] = palm[:, 3:] / torch.linalg.vector_norm(palm[:, 3:], dim=-1, keepdim=True)
        self.reference_link_pose = self.kinematics(joints, palm).clone()      # (T, NODE_COUNT, 7), object frame
        self.reference = self.reference_link_pose[..., 3:].contiguous()
        # The reference hand's depth points (reference_depth.py): the shared palm-frame set, per grasp its object-frame
        # set, per target row its grasp and reference palm pose.
        self.depth_points = reference_hand_points(targets_data)
        points = self.depth_points

        def device_tensor(value, dtype=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=self.device).contiguous()

        self.shared_points, self.grasp_points = device_tensor(points.shared), device_tensor(points.points)
        if len(points.points) >= 2 ** 31:
            raise ValueError("The reference hand's grasp points exceed the kernel's int32 offsets.")
        self.grasp_start = device_tensor(points.start, torch.int32)
        self.slot_grasp = device_tensor(points.slot_grasp, torch.int32)
        self.reference_palm_position = device_tensor(points.palm_position)
        self.reference_palm_quaternion = device_tensor(points.palm_quaternion)
        # The reference approach direction per target row in the object frame (reference_depth.approach_axis_palm by the
        # reference palm rotation, at load).
        self.reference_approach = device_tensor(points.approach)
        # The seated exposure's points (seated_exposure.py, arm 3): the palm / bracket / link7 subsample in the palm
        # frame and per grasp the five fingers' subsamples in the object frame (grasp g, finger f at (g * 5 + f) * P).
        exposure = exposure_points(targets_data, points)
        self.exposure_palm_points = device_tensor(exposure.palm)
        self.exposure_palm_weights = device_tensor(exposure.palm_weights, torch.int32)
        self.exposure_finger_points = device_tensor(exposure.fingers.reshape(-1, 3))
        self.exposure_finger_weights = device_tensor(exposure.finger_weights.reshape(-1), torch.int32)
        self.exposure_per_finger = int(exposure.fingers.shape[2])
        self._launch = None
        self._rows_launch = None                     # a restore's row subset (rows): its own argument cache
        if self.device.type == "cuda":
            from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch

            self._launch = CachedLaunch(hand_node_terms, self.device)
            self._rows_launch = CachedLaunch(hand_node_terms, self.device)

    @staticmethod
    def _read(path, keys, kind, target_set) -> dict:
        """The table's ``keys`` mapped in place (only the grids the run's grasps read are copied) after its header's
        binding (``kind``, the run's TargetSet ``target_set``; the digest is checked offline)."""
        from manipulation.tasks.functional_grasping.core.targets.derived_inputs import read_bound
        from manipulation.tasks.functional_grasping.core.targets.stored_arrays import map_stored_npz

        read_bound(path, kind, target_set=target_set)
        members = map_stored_npz(path)
        missing = [key for key in keys if key not in members]
        if missing:
            raise ValueError(f"The way table {path} lacks {missing}.")
        return {key: members[key] for key in keys}

    def arguments(self, goal, poses, objects, origins, table_height, outputs, chains, node_body=None):
        """The kernel's arguments (``origins`` (envs, 3) the environment origins and ``table_height`` [m] the table
        surface height over them: the table top origins[:, 2] + table_height; ``outputs``: way, angle, way_max,
        angle_max, approach angle, signed height; ``chains``: chain buffers of the rows, hand_rope.HandRopeField.bind /
        chain_buffers)."""
        sdf = self.sdf
        return (goal, self.targets, self.node_body if node_body is None else node_body, self.node_offset, self.field,
                self.reference, self.origin, self.centre, self.shape, self.offset, self.spacing, self.unit, self.data,
                poses, objects, self.in_gate,
                self.node_chain, self.node_point, self.node_radius, self.extra_body, self.extra_offset,
                self.extra_chain, self.extra_point, self.extra_radius, self.chain_reference,
                self.rope.target_object, self.rope.chain_valid, sdf.origin, sdf.shape, sdf.offset, sdf.spacing,
                sdf.data, self.reference_palm_position, self.reference_palm_quaternion, self.shared_points,
                self.grasp_points, self.grasp_start, self.slot_grasp, self.reference_approach,
                origins, float(table_height), *outputs,
                chains["points"].view(-1, 3), chains["reference"].view(-1, 3), chains["object"],
                chains["straight"].view(-1), chains["charged"].view(-1), chains["ok"], chains["excess"].view(-1),
                self.rope.node_index, self.rope.target_row, chains["nodes"].view(-1, 3), chains["row"])

    def run(self, arguments, count: int, cached: bool = False) -> None:
        if not count:
            return
        if cached and self._launch is not None:
            self._launch(count, arguments)
            return
        dtypes = [arg.type.dtype if hasattr(arg.type, "dtype") else None for arg in hand_node_terms.adj.args]
        inputs = [wp.from_torch(value.contiguous(), dtype=dtype) if isinstance(value, torch.Tensor) else value
                  for value, dtype in zip(arguments, dtypes)]
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        wp.launch(hand_node_terms, dim=count, inputs=inputs, device=str(self.device), stream=stream)

    def __call__(self, tracker) -> None:
        """This tick's node term of every environment into the tracker's buffers: the node kernel (the ways, angles,
        gate maxima, the reference hand's signed height tracker.target_reference_height_m over the table top of
        tracker._sample_object_clearance - the scene's environment origins' z plus cfg.table_surface_height_m - and the
        chains' and the field's inputs), then the rope field (hand_rope.HandRopeField: the composition into the chain
        values D_f and Xc; its forward over every row at the control step's last substep, the tracker's endpoint tick
        tracker._endpoint_sample, else over the rows a reset changed) - no host synchronisation."""
        outputs = (tracker.target_node_way_m, tracker.target_node_angle_rad, tracker.target_node_way_max_m,
                   tracker.target_node_angle_max_rad, tracker.target_approach_angle_rad,
                   tracker.target_reference_height_m)
        count = outputs[0].shape[0]
        chains = self.rope.bind(count)
        arguments = self.arguments(tracker.episode_goal_index, tracker._robot.data.body_link_pose_w.torch,
                                   tracker._asset.data.root_link_pose_w.torch, tracker._env.scene.env_origins,
                                   tracker.cfg.table_surface_height_m, outputs, chains)
        self.run(arguments, count, cached=True)
        self.rope(tracker.target_chain_value_m, tracker.target_node_excess_max_m, tracker._endpoint_sample)

    def rows(self, tracker, env_ids: torch.Tensor) -> None:
        """The node term of the environments ``env_ids`` (M,) int64 only (a restore's rows): the node kernel over their
        gathered inputs into fresh M-row outputs and chain buffers, their rope value (hand_rope.HandRopeField.
        rows_value: the rows' own noise), written into the tracker's rows - each row's bits as __call__'s (a row reads
        only its own inputs; the field's forward up to its batch-size dependence); the other rows untouched. The
        launches and the gathers / writes, no host synchronisation."""
        count = len(env_ids)
        if not count:
            return
        self.rope.bind(len(tracker.episode_goal_index))
        targets = (tracker.target_node_way_m, tracker.target_node_angle_rad, tracker.target_node_way_max_m,
                   tracker.target_node_angle_max_rad, tracker.target_approach_angle_rad,
                   tracker.target_reference_height_m, tracker.target_chain_value_m, tracker.target_node_excess_max_m)
        outputs = tuple(torch.empty((count, *target.shape[1:]), dtype=target.dtype, device=self.device)
                        for target in targets)
        chains = self.rope.chain_buffers(count)
        arguments = self.arguments(tracker.episode_goal_index[env_ids].contiguous(),
                                   tracker._robot.data.body_link_pose_w.torch[env_ids].contiguous(),
                                   tracker._asset.data.root_link_pose_w.torch[env_ids].contiguous(),
                                   tracker._env.scene.env_origins[env_ids].contiguous(),
                                   tracker.cfg.table_surface_height_m, outputs[:6], chains)
        if self._rows_launch is not None:
            self._rows_launch(count, arguments)
        else:
            self.run(arguments, count)
        self.rope.rows_value(chains, env_ids, outputs[6], outputs[7])
        for target, output in zip(targets, outputs, strict=True):
            target.index_copy_(0, env_ids, output)

    def reset(self, env_ids, count: int) -> None:
        """The rope field's noise of the environments ``env_ids`` (of ``count``) drawn afresh (every reset and restore,
        before the episode's first values: hand_rope.HandRopeField.reset)."""
        self.rope.reset(env_ids, count)

    def exposure_tables(self) -> tuple:
        """The seated exposure's tables (seated_exposure.seated_exposure; the best-so-far launch reads them once per
        control step): the sorted target ids, the reference palm pose per target row, the palm / tool points and
        weights, the fingers' points and weights, each target row's grasp and the points per finger."""
        return (self.targets, self.reference_palm_position, self.reference_palm_quaternion, self.exposure_palm_points,
                self.exposure_palm_weights, self.exposure_finger_points, self.exposure_finger_weights, self.slot_grasp,
                self.exposure_per_finger)

    def gate_errors(self, goal: torch.Tensor, poses: torch.Tensor, objects: torch.Tensor, origins: torch.Tensor,
                    table_height: float):
        """(max_G W_k, max_G theta_k, h) (M,) of M live rows (h the reference hand's signed height above the table top,
        for the seated depth) - ``goal`` (M,) int64 target ids,
        ``poses`` (M, bodies, 7) the articulation's link poses, ``objects`` (M, 7) the object root poses (xyzw),
        ``origins`` (M, 3) their environment origins and ``table_height`` [m] the table surface height over them - by
        one launch of the node kernel over these rows (the live rule, bit for bit per row; the ladder's start band,
        task_state.start_errors)."""
        count = len(goal)
        empty = torch.zeros(count, device=self.device)
        if not count:
            return empty, empty.clone(), empty.clone()
        outputs = (torch.empty(count, NODE_COUNT, device=self.device), torch.empty(count, NODE_COUNT, device=self.device),
                   empty.clone(), empty.clone(), empty.clone(), empty.clone())
        # Only the gate maxima and the height are read: the chains and the approach go unused.
        arguments = self.arguments(goal.to(self.device, torch.int64).contiguous(),
                                   poses.to(self.device, torch.float32).contiguous(),
                                   objects.to(self.device, torch.float32).contiguous(),
                                   origins.to(self.device, torch.float32).contiguous(), table_height, outputs,
                                   self.rope.chain_buffers(count))
        self.run(arguments, count)
        return outputs[2], outputs[3], outputs[5]


class FinalBandNodeReference:
    """The worst gate node's errors (max_G W_k, max_G theta_k) at the episode's first tick with finite ones: where the
    critic's final-band hand progress starts (observations.FinalBandNodeProgress; core/task_state/final_band.
    FinalBandReference's reset errors for the palm). A plain object, reset at every reset and restore."""

    def __init__(self, num_envs: int, device, dtype=torch.float32) -> None:
        self.reset_way_m = torch.zeros(num_envs, dtype=dtype, device=device)
        self.reset_angle_rad = torch.zeros_like(self.reset_way_m)
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids=None) -> None:
        from manipulation.tensor_rows import fill_rows, row_index

        fill_rows(self.pending, row_index(env_ids), True)

    def observe(self, way: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
        """Latch the pending episodes' first finite errors; returns which episodes have their reset errors."""
        ready = self.pending & torch.isfinite(way) & torch.isfinite(angle)
        self.reset_way_m.copy_(torch.where(ready, way.to(self.reset_way_m.dtype), self.reset_way_m))
        self.reset_angle_rad.copy_(torch.where(ready, angle.to(self.reset_angle_rad.dtype), self.reset_angle_rad))
        self.pending &= ~ready
        return ~self.pending


__all__ = ["FINGERS", "FinalBandNodeReference", "HAND_DIRECTION_SEGMENTS", "HAND_GATE_SEGMENTS",
           "HAND_NODES_PATH", "HAND_NODE_RULE", "HAND_NODE_WAY_TABLE_PATH", "HAND_TIP_WAY_TABLE_PATH",
           "HandNodeWay", "HandNodes", "NODE_COUNT", "NODE_SEGMENTS", "NODE_TABLE_KEYS", "NODE_WAY_TABLE_KIND",
           "TIP_TABLE_KEYS", "TIP_WAY_TABLE_KIND", "bind_way_tables",
           "WAY_TABLE_DIR", "hand_node_contract", "hand_node_terms", "load_hand_nodes", "node_set_mask", "node_sets",
           "rotation_angle"]
