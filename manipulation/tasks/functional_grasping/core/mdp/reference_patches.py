"""N guidance (11-12): the hand-side patch of every validated reference contact, built OFFLINE at the reference grasp.

User 11-12 (on K11, whose direction factor came from the measured finger force): "你没有受力的时候其实是没有引导的 ... 你的接触点
肯定可以找到手的对应点，那个点的法向肯定可以找出来，这样就算不接触其实也可以引导接近，不然你接触一半断开了受力信号不就没了", "当然未必是一个点
可以是那一块区域"; per finger ONE region, the one nearest the finger pad: "一个手指应该是用点最密集的那一部分吧", then "应该取最靠近
指腹的（也就是软垫）的那一块吧".

For every validated row r of a TargetSet's reference table (core/targets/reference_contacts.py,
derived/reference_contacts.json: the v3 grasp labels since main0v3, 11-14 - a448410, user 11-10 "直接换成v3，统一用v3"; object
point p_r, outward object normal n_r, finger f; validated = the label's bit, a finger, a body with accepted faces - the
ReferenceTable's rows), at the target's reference grasp - the TargetSet's palm pose in the object frame and hand_q_rad
(the label row the table builder checked against the target; the grasp the v3 contacts were carried to), forward
kinematics of the deployment URDF from the palm link right_hand_C_MC:

1. body b_r: the row's own link; its surface for a fingertip row (link *_DP) ALWAYS the DP's pad (the pad shape of the
   DP body; v4, Newton port 12-18: until then a pad body of its own) - user 11-12: "硬壳不可能比软垫更近，毕竟
   指腹的中心应当就是软垫表面的中心" (the reference grasp is squeezed: the object point lies under the pad surface, 1.6-3.9 mm
   from it, so the 11-04 table's 2 mm eligibility favoured the rigid shell for 11 fingertip regions, which are on the pad
   all the same); for any other row (MP / PP / MCP_VL / MC) the link's accepted faces (the v3 rows carry no per-body
   eligibility or accepted distance);
2. x_r: the point of that surface closest to p_r (b_r's frame) - for the pad its accepted PALMAR faces, else the
   link's accepted (palmar / side) faces; a pad row whose x_r is farther than RIM_DISTANCE_M from p_r is flagged
   (``rim``), not dropped;
3. the row's calibrated facing direction h*_r: the reversed object normal -n_r at the reference grasp expressed in b_r's
   frame (user 11-12: minimise the orientation error that the coarse pad facets leave even at the reference grasp; the
   runtime angle is between R_b h*_r and -R_obj n_r, so it is exactly 0 at the reference grasp, smooth and independent
   of the patch triangles). The mesh agreement - the angle between the outward normal of the triangle containing x_r
   (ties within TIE_TOLERANCE_M: the smallest angle) and -n_r - is kept only as a report (``normal_angle_deg``);
4. the row's own patch: the surface's accepted triangles (a fingertip row: the pad's) whose distance to x_r is <=
   PATCH_RADIUS_M (the triangle containing x_r always), as ids of b_r's accepted triangles; it serves the distance only;
5. regions of a finger: its rows on the same body whose x_r lie pairwise within PATCH_RADIUS_M (complete link);
6. ONE region per finger, fixed here: (1) the most distal body - the DP (its pad), then MP, then PP, then MCP_VL, then
   MC (thumb: DP, PP, MC); (2) the region whose points are nearest the finger's pad centre (the area-weighted centroid
   of the pad's accepted surface, at the reference grasp); (3) more rows; (4) the smaller mean |x_r - p_r|;
7. the region's patch: the union of its rows' own patches (what the runtime reads, with each used row's h*_r); the
   finger's other rows are unused. Each row also records its distance to its region's patch at the reference grasp
   (``reference_distance_mm``, the runtime's d_r there).

The runtime (reference_contact.ReferencePatches / ReferencePatchScore) reads only the file this module writes; the URDF
and the TargetSet are needed only to rebuild it. Since the merge with the 60 Hz line (2026-11-17) every TargetSet has its
own table, built from its own reference rows by the same procedure (CPU only; the default set's is the former
core/sensing/data/reference_contact_patches.json, byte for byte) and stored as its derived input next to its reference
table, the header bound to the set's digest (reference_contact.PATCH_KIND). Since v5 (2026-12-20) the file holds only
the runtime's columns (patch_arrays: one uncompressed .npz a training start maps in place) and binds the reference
table by its header digest; the per-row report (distances, regions, mesh agreement) comes from the rebuild (--report):

    python -m manipulation.tasks.functional_grasping.core.mdp.reference_patches --target-set <name>            # write
    python -m manipulation.tasks.functional_grasping.core.mdp.reference_patches --target-set <name> --check    # == file
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np

from ..sensing.palmar_contacts import ANNOTATION_PATH
from .reference_contact import (FINGERS, PATCH_FILE_NAME, PATCH_KIND, PATCH_RADIUS_M, PATCH_SCHEMA,
                                PATCH_TIE_TOLERANCE_M, _sha256, accepted_surfaces)

# The distal order of a finger's bodies (body name right_<finger>_<suffix>): the fingertip (DP with its pad) first.
DISTAL_RANK = {"DP": 0, "MP": 1, "PP": 2, "MCP_VL": 3, "MC": 4}
REGION_RULE = ("rows_on_the_same_hand_body_with_hand_points_pairwise_within_the_patch_radius_complete_link; one_"
               "region_per_finger: most_distal_body(DP<MP<PP<MCP_VL<MC), then_nearest_the_pad_centre(area_weighted_"
               "accepted_pad_surface_centroid_at_the_reference_grasp), then_more_rows, then_smaller_mean_distance; "
               "other_rows_of_the_finger_unused")
PATCH_RULE = ("every_row_on_its_link; fingertip_DP_rows_always_the_DP_pad_surface_x_r=closest_pad_palmar_surface_point_"
              "to_p_r; other_rows_x_r=closest_accepted_surface_point_of_the_link; at_the_reference_grasp; own_patch="
              "accepted_triangles_of_that_surface_within_the_radius_of_x_r_incl_the_containing_one_as_ids_of_the_links_"
              "accepted_triangles; region_patch=union_of_its_rows_own_patches")
FACING_RULE = "h*_r=-n_r_in_the_hand_body_frame_at_the_reference_grasp"
# A pad row whose closest palmar point is farther than this from p_r is listed (the pad's rim), and still used.
RIM_DISTANCE_M = 0.005
REFERENCE_GRASP = ("target_set_palm_pose_in_the_object_frame_and_hand_q_rad(the_v3_label_row_the_table_builder_"
                   "checked); urdf_forward_kinematics_from_right_hand_C_MC")


# -- geometry (float64) --------------------------------------------------------------------------------------------------
def closest_points(point, triangles):
    """Distances (m,) and closest points (m, 3) of one point to each triangle (m, 3, 3): the plane projection where it
    falls inside the triangle, else the nearest edge point (faces, edges and vertices)."""
    p = np.asarray(point, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.float64)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    plane = p - (((p - a) * normal).sum(-1) / (normal * normal).sum(-1))[:, None] * normal
    v = plane - a
    aa, bb, cc = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    ad, cd = (v * ab).sum(-1), (v * ac).sum(-1)
    den = aa * cc - bb * bb
    u, w = (cc * ad - bb * cd) / den, (aa * cd - bb * ad) / den
    inside = (u >= 0) & (w >= 0) & (u + w <= 1)
    candidates = [plane]
    squared = [np.where(inside, ((p - plane) ** 2).sum(-1), np.inf)]
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = np.clip(((p - start) * edge).sum(-1) / (edge * edge).sum(-1), 0.0, 1.0)
        q = start + t[:, None] * edge
        candidates.append(q)
        squared.append(((p - q) ** 2).sum(-1))
    squared = np.stack(squared, -1)
    best = squared.argmin(-1)
    closest = np.stack(candidates, 1)[np.arange(len(tri)), best]
    return np.sqrt(squared.min(-1)), closest


def facing_angle(distances, normals, reversed_normal, tie=PATCH_TIE_TOLERANCE_M):
    """(index, angle [rad]) of the closest triangle: among those within ``tie`` of the smallest distance (a closest point
    on an edge or vertex several triangles share), the one whose outward normal is nearest ``reversed_normal`` (-n_r)."""
    distances = np.asarray(distances, dtype=np.float64)
    tied = np.flatnonzero(distances <= distances.min() + tie)
    cosine = np.clip(np.asarray(normals, dtype=np.float64)[tied] @ np.asarray(reversed_normal, dtype=np.float64), -1, 1)
    k = int(np.argmax(cosine))
    return int(tied[k]), float(np.arccos(cosine[k]))


def hand_patch(triangles, point, radius=PATCH_RADIUS_M, surface=None, patch_surface=None):
    """The hand side of one reference row on one body (all in the body frame): ``triangles`` (m, 3, 3) the body's
    accepted triangles, ``point`` p_r, ``surface`` (m,) the triangles x_r may lie on (default all; the pad's palmar
    faces for a fingertip row), ``patch_surface`` (m,) the triangles the patch may hold (default all; the pad's for a
    fingertip row). Returns (x_r, index of the triangle containing x_r (the first closest on ``surface``), |x_r - p_r|,
    sorted indices of the ``patch_surface`` triangles within ``radius`` of x_r - always including the containing
    one)."""
    distances, closest = closest_points(point, triangles)
    allowed = np.ones(len(triangles), dtype=bool) if surface is None else np.asarray(surface, dtype=bool)
    if not allowed.any():
        raise ValueError("No triangle of the surface x_r must lie on.")
    k = int(np.argmin(np.where(allowed, distances, np.inf)))
    x = closest[k]
    to_x, _ = closest_points(x, triangles)
    within = to_x <= radius
    if patch_surface is not None:
        within &= np.asarray(patch_surface, dtype=bool)
    patch = sorted(set(np.flatnonzero(within).tolist()) | {k})
    return x, k, float(distances[k]), patch


def complete_link_regions(bodies, points, radius=PATCH_RADIUS_M):
    """Regions of one finger's rows (in their order): rows on the same body whose points lie pairwise within ``radius``.
    Each row joins the first region it fits completely, else opens a new one. Returns lists of row positions."""
    regions = []
    for i, (body, point) in enumerate(zip(bodies, points)):
        for region in regions:
            if bodies[region[0]] == body and all(np.linalg.norm(np.asarray(points[j]) - point) <= radius for j in region):
                region.append(i)
                break
        else:
            regions.append([i])
    return regions


def distal_rank(body: str, finger: int) -> int:
    prefix = f"right_{FINGERS[finger]}_"
    if not body.startswith(prefix) or body[len(prefix):] not in DISTAL_RANK:
        raise ValueError(f"{body} is not a body of the {FINGERS[finger]}.")
    return DISTAL_RANK[body[len(prefix):]]


def choose_region(candidates) -> int:
    """The region a finger keeps: ``candidates`` dicts with rank, pad_centre_distance_mm, rows, mean_distance_mm (the
    mean |x_r - p_r|; in region order); the lexicographic minimum of (rank, pad-centre distance, -rows, mean distance),
    the first on a complete tie."""
    keys = [(c["rank"], c["pad_centre_distance_mm"], -len(c["rows"]), c["mean_distance_mm"]) for c in candidates]
    return min(range(len(keys)), key=lambda i: keys[i])


# -- reference grasp kinematics -----------------------------------------------------------------------------------------
def _rpy(values):
    r, p, y = values
    cx, sx, cy, sy, cz, sz = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def quaternion_matrix(q_xyzw):
    x, y, z, w = np.asarray(q_xyzw, dtype=np.float64) / np.linalg.norm(q_xyzw)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def link_transforms(urdf_path, root_link, palm_position, palm_quaternion_xyzw, joint_positions):
    """4x4 transforms of every URDF link in the frame the palm pose is given in (the object frame), the root link at the
    palm pose, revolute joints at ``joint_positions`` (name -> rad; every revolute joint must be given)."""
    joints = []
    for joint in ElementTree.parse(urdf_path).getroot().findall("joint"):
        origin, axis = joint.find("origin"), joint.find("axis")
        transform = np.eye(4)
        if origin is not None:
            transform[:3, :3] = _rpy([float(v) for v in origin.get("rpy", "0 0 0").split()])
            transform[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        kind = joint.get("type")
        if kind not in ("fixed", "revolute"):
            raise ValueError(f"Unsupported URDF joint type {kind!r}.")
        direction = np.array([0.0, 0.0, 1.0])
        if kind == "revolute":
            direction = np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else direction
            direction = direction / np.linalg.norm(direction)
        joints.append((joint.get("name"), kind, joint.find("parent").get("link"), joint.find("child").get("link"),
                       transform, direction))
    root = np.eye(4)
    root[:3, :3], root[:3, 3] = quaternion_matrix(palm_quaternion_xyzw), palm_position
    frames = {root_link: root}
    remaining = list(joints)
    while remaining:
        ready = [entry for entry in remaining if entry[2] in frames]
        if not ready:
            break
        for name, kind, parent, child, origin, u in ready:
            motion = np.eye(4)
            if kind == "revolute":
                angle = float(joint_positions[name])
                skew = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
                motion[:3, :3] = np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)
            frames[child] = frames[parent] @ origin @ motion
            remaining.remove((name, kind, parent, child, origin, u))
    return frames


def accepted_geometry(path=ANNOTATION_PATH):
    """Per annotated body: (accepted triangles (m, 3, 3), their outward unit normals (m, 3), whether each is a palmar
    face (m,), whether each is on the pad (m,)) in the body frame, in the order of reference_contact.accepted_surfaces
    (a DP's rigid shell, then its pad)."""
    names, triangles, normals, palmar, pad, ranges = accepted_surfaces(path)
    return {name: tuple(column[start:start + count] for column in (triangles, normals, palmar, pad))
            for name, (start, count) in zip(names, ranges.tolist())}


def pad_centre(triangles):
    """Area-weighted centroid of a pad's accepted triangles (its frame)."""
    area = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    return (triangles.mean(1) * area[:, None]).sum(0) / area.sum()


# -- the build -----------------------------------------------------------------------------------------------------------
def build(table_payload, geometry, grasps, urdf_path, root_link, *, table_digest, radius=PATCH_RADIUS_M,
          provenance=None):
    """The patch payload of a TargetSet reference table (``table_payload``, its header digest ``table_digest``).
    ``geometry``: accepted_geometry(); ``grasps``: target id -> (palm position (3,), palm quaternion xyzw (4,), {joint
    name: rad})."""
    targets = []
    for entry in sorted(table_payload["targets"], key=lambda row: int(row["target_id"])):
        target = int(entry["target_id"])
        position, quaternion, joints = grasps[target]
        frames = link_transforms(urdf_path, root_link, position, quaternion, joints)
        rows = []
        for j, contact in enumerate(entry["contacts"]):
            finger = int(contact["finger"])
            # The ReferenceTable's validated rows: the label's bit, a finger and a body with accepted faces.
            if not contact["validated"] or finger < 0 or contact["link"] not in geometry:
                continue
            p = np.asarray(contact["point_object"], dtype=np.float64)
            n = np.asarray(contact["normal_object"], dtype=np.float64)
            n /= np.linalg.norm(n)
            fingertip = contact["link"].endswith("_DP")
            # Every row on its link; a fingertip row always on the DP's pad, x_r on its palmar faces.
            body = contact["link"]
            triangles, normals, palmar, pad = geometry[body]
            if fingertip and not pad.any():
                raise ValueError(f"{body} has no accepted pad faces.")
            frame = frames[body]
            local = frame[:3, :3].T @ (p - frame[:3, 3])
            surface = palmar & pad if fingertip else np.ones(len(triangles), dtype=bool)
            x, triangle, distance, patch = hand_patch(triangles, local, radius, surface=surface,
                                                      patch_surface=pad if fingertip else None)
            reversed_normal = -(frame[:3, :3].T @ n)
            # The mesh agreement at x_r (report only): x_r's triangle and the triangles sharing that closest point.
            to_x = closest_points(x, triangles)[0]
            mesh_triangle, angle = facing_angle(np.where(surface, to_x, np.inf), normals, reversed_normal)
            shell = None
            if fingertip and (~pad).any():
                # The rigid shell's distance at the reference grasp (report only; the 11-04 table carried it).
                shell = {"body": body, "distance_mm": float(closest_points(local, triangles[~pad])[0].min()) * 1e3}
            rows.append({"row": j, "finger": finger, "link": contact["link"], "body": body,
                         "rank": distal_rank(body, finger), "point_body_m": x.tolist(),
                         "point_object_m": (frame[:3, :3] @ x + frame[:3, 3]).tolist(),
                         "distance_mm": distance * 1000.0, "rim": bool(fingertip and distance > RIM_DISTANCE_M),
                         "facing_body": (reversed_normal / np.linalg.norm(reversed_normal)).tolist(),
                         "normal_angle_deg": math.degrees(angle), "triangle": mesh_triangle, "patch": patch,
                         "shell": shell})
        fingers = []
        for finger in sorted({row["finger"] for row in rows}):
            own = [row for row in rows if row["finger"] == finger]
            groups = complete_link_regions([row["body"] for row in own], [np.asarray(row["point_body_m"]) for row in own],
                                           radius)
            distal = f"right_{FINGERS[finger]}_DP"
            distal_frame, (distal_triangles, _, _, pad) = frames[distal], geometry[distal]
            centre = distal_frame[:3, :3] @ pad_centre(distal_triangles[pad]) + distal_frame[:3, 3]
            candidates = []
            for group in groups:
                members = [own[i] for i in group]
                candidates.append({
                    "body": members[0]["body"], "rank": members[0]["rank"], "rows": [m["row"] for m in members],
                    "pad_centre_distance_mm": float(np.mean([np.linalg.norm(np.asarray(m["point_object_m"]) - centre)
                                                             for m in members]) * 1000.0),
                    "mean_distance_mm": float(np.mean([m["distance_mm"] for m in members]))})
            chosen = choose_region(candidates)
            used = candidates[chosen]["rows"]
            for k, group in enumerate(groups):
                union = sorted(set().union(*(set(own[i]["patch"]) for i in group)))
                body_triangles = geometry[own[group[0]]["body"]][0]
                frame = frames[own[group[0]]["body"]]
                for i in group:
                    own[i]["region"], own[i]["used"] = k, k == chosen
                    # The runtime's d_r at the reference grasp: p_r to the region's union patch.
                    point = np.asarray(entry["contacts"][own[i]["row"]]["point_object"], dtype=np.float64)
                    local = frame[:3, :3].T @ (point - frame[:3, 3])
                    own[i]["reference_distance_mm"] = float(closest_points(local, body_triangles[union])[0].min()) * 1e3
            fingers.append({"finger": finger, "regions": candidates, "chosen_region": chosen,
                            "body": candidates[chosen]["body"],
                            "patch": sorted(set().union(*(set(row["patch"]) for row in own if row["used"]))),
                            "rows_used": used, "rows_unused": [row["row"] for row in own if not row["used"]]})
        targets.append({"target_id": target, "rows": rows, "fingers": fingers})
    return {"schema": PATCH_SCHEMA, "reference_table_digest": table_digest, "geometry_sha256": _sha256(ANNOTATION_PATH),
            "patch_radius_m": radius, "tie_tolerance_m": PATCH_TIE_TOLERANCE_M, "rim_distance_m": RIM_DISTANCE_M,
            "patch_rule": PATCH_RULE, "facing_rule": FACING_RULE,
            "region_rule": REGION_RULE, "reference_grasp": REFERENCE_GRASP, "provenance": provenance or {},
            "targets": targets}


def patch_provenance(target_set) -> dict:
    """The payload's provenance: the set by its name (its directory's, without the digest suffix) and digest, whatever
    path or name the caller used, and the deployment URDF."""
    from manipulation.robots.sharpa_kinematics import SHARPA_ROOT_LINK_NAME, SHARPA_URDF_PATH

    name, suffix = target_set.path.name, f"-{target_set.digest[:12]}"
    return {"target_set": name.removesuffix(suffix), "target_set_digest": target_set.digest,
            "urdf": str(Path(SHARPA_URDF_PATH).relative_to(Path(SHARPA_URDF_PATH).parents[4])),
            "urdf_sha256": _sha256(SHARPA_URDF_PATH), "root_link": SHARPA_ROOT_LINK_NAME}


def build_for(target_set_name: str):
    """The payload for a TargetSet's own reference table (read_reference_table), this repository's geometry and the
    deployment URDF; ``target_set_name`` as the run names it (``--target-set``), recorded in the provenance."""
    from manipulation.robots.sharpa_kinematics import SHARPA_ROOT_LINK_NAME, SHARPA_URDF_PATH

    from ..targets.reference_contacts import read_reference_table
    from ..targets.target_set import load as load_target_set

    target_set = load_target_set(target_set_name)
    table_payload, table_digest = read_reference_table(target_set.path)
    names = list(target_set.metadata["joint_names"])
    slots = {int(t): i for i, t in enumerate(target_set.arrays["target_id"].tolist())}
    grasps = {}
    for entry in table_payload["targets"]:
        slot = slots[int(entry["target_id"])]
        grasps[int(entry["target_id"])] = (target_set.arrays["palm_position_object_m"][slot],
                                           target_set.arrays["palm_quaternion_object_xyzw"][slot],
                                           dict(zip(names, target_set.arrays["hand_q_rad"][slot].tolist())))
    provenance = patch_provenance(target_set)
    return build(table_payload, accepted_geometry(), grasps, SHARPA_URDF_PATH, SHARPA_ROOT_LINK_NAME,
                 table_digest=table_digest, provenance=provenance)


def build_default():
    """The payload for the default TargetSet (core/targets/defaults.DEFAULT_TARGET_SET)."""
    from ..targets.defaults import DEFAULT_TARGET_SET

    return build_for(DEFAULT_TARGET_SET)


def patch_arrays(payload) -> dict[str, np.ndarray]:
    """The patch table file's members (reference_contact.PATCH_MEMBERS) from build's payload: what the runtime reads
    (ReferencePatches), contiguous over the targets in id order - per target its validated rows (row index, finger, body,
    facing h*_r) and its fingers in payload order (finger, body, the number of its unused rows, its region patch's local
    triangle ids, the rows it keeps), each list with (n + 1,) first indices; a body is an index into the metadata's
    ``body_names``. The metadata: every payload field but the targets."""
    targets = sorted(payload["targets"], key=lambda entry: int(entry["target_id"]))
    rows = [row for entry in targets for row in entry["rows"]]
    fingers = [finger for entry in targets for finger in entry["fingers"]]
    bodies = sorted({row["body"] for row in rows} | {finger["body"] for finger in fingers})
    body = {name: k for k, name in enumerate(bodies)}

    def first(counts):
        return np.concatenate(([0], np.cumsum(np.asarray(counts, dtype=np.int64)))).astype(np.int64)

    metadata = {**{key: value for key, value in payload.items() if key != "targets"}, "body_names": bodies}
    return {"metadata": np.array(json.dumps(metadata, sort_keys=True)),
            "target_ids": np.asarray([int(entry["target_id"]) for entry in targets], dtype=np.int64),
            "row_first": first([len(entry["rows"]) for entry in targets]),
            "row_index": np.asarray([int(row["row"]) for row in rows], dtype=np.int32),
            "row_finger": np.asarray([int(row["finger"]) for row in rows], dtype=np.int8),
            "row_body": np.asarray([body[row["body"]] for row in rows], dtype=np.int16),
            "row_facing": np.asarray([row["facing_body"] for row in rows], dtype=np.float64).reshape(-1, 3),
            "finger_first": first([len(entry["fingers"]) for entry in targets]),
            "finger_id": np.asarray([int(finger["finger"]) for finger in fingers], dtype=np.int8),
            "finger_body": np.asarray([body[finger["body"]] for finger in fingers], dtype=np.int16),
            "finger_unused": np.asarray([len(finger["rows_unused"]) for finger in fingers], dtype=np.int32),
            "patch_first": first([len(finger["patch"]) for finger in fingers]),
            "patch_local": np.asarray([int(k) for finger in fingers for k in finger["patch"]], dtype=np.int32),
            "used_first": first([len(finger["rows_used"]) for finger in fingers]),
            "used_rows": np.asarray([int(j) for finger in fingers for j in finger["rows_used"]], dtype=np.int32)}


def patch_table_path(target_set_name: str) -> Path:
    """Where a TargetSet's patch table lives: ``<set>/derived/reference_contact_patches.npz`` (next to its reference
    table)."""
    from ..targets.target_set import load as load_target_set

    return load_target_set(target_set_name).path / "derived" / PATCH_FILE_NAME


def write_patch_table(target_set_name: str, arrays: dict) -> Path:
    """Write ``arrays`` (patch_arrays of build_for's payload) as the TargetSet's derived input (one uncompressed .npz,
    stored_arrays.write_stored_npz, plus a header bound to the set's digest); a different existing table is never
    replaced silently."""
    from ..targets.derived_inputs import write_assembled_header
    from ..targets.stored_arrays import stored_arrays_equal, write_stored_npz
    from ..targets.target_set import load as load_target_set

    target_set = load_target_set(target_set_name)
    metadata = json.loads(str(arrays["metadata"]))
    if metadata.get("provenance", {}).get("target_set_digest") != target_set.digest:
        raise ValueError("The patch table was built for another TargetSet.")
    path = patch_table_path(target_set_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not stored_arrays_equal(path, arrays):
        raise FileExistsError(f"Refusing to replace a different patch table: {path}")
    write_stored_npz(path, arrays)
    write_assembled_header(path, PATCH_KIND, target_set=target_set.digest, provenance=(
        {"producer": "core/mdp/reference_patches.py build_for", "inputs": {"target_set": target_set_name},
         "parameters": {"patch_radius_m": PATCH_RADIUS_M, "tie_tolerance_m": PATCH_TIE_TOLERANCE_M,
                        "reference_table_digest": metadata["reference_table_digest"]}},))
    return path


def report(payload) -> str:
    """Per target: each validated row's body, |x_r - p_r| and reference angle; per finger the regions and the chosen one."""
    lines = []
    for target in payload["targets"]:
        unused = sum(len(f["rows_unused"]) for f in target["fingers"])
        lines.append(f"target {target['target_id']}: {len(target['rows'])} validated rows, {unused} unused")
        for finger in target["fingers"]:
            regions = "; ".join(f"[{k}] {c['body'].removeprefix('right_')} rows {c['rows']} pad {c['pad_centre_distance_mm']:.1f} mm"
                                for k, c in enumerate(finger["regions"]))
            lines.append(f"  {FINGERS[finger['finger']]:6s} chosen [{finger['chosen_region']}] "
                         f"{finger['body'].removeprefix('right_')} rows {finger['rows_used']} patch "
                         f"{len(finger['patch'])} triangles | unused {finger['rows_unused']} | regions: {regions}")
        for row in target["rows"]:
            flag = "  MESH_ANGLE>30" if row["normal_angle_deg"] > 30.0 else ""
            flag += "  RIM>5mm" if row["rim"] else ""
            moved = ""
            if row["shell"] is not None:
                moved = f"  (shell {row['shell']['distance_mm']:.3f} mm)"
            lines.append(f"    row {row['row']:2d} {FINGERS[row['finger']]:6s} {row['body'].removeprefix('right_'):18s} "
                         f"|x-p| {row['distance_mm']:.3f} mm  d_ref {row['reference_distance_mm']:.3f} mm  mesh angle "
                         f"{row['normal_angle_deg']:5.1f} deg  own patch {len(row['patch'])}  "
                         f"{'used' if row['used'] else 'unused'}{flag}{moved}")
    return "\n".join(lines)


def main(argv=None):
    from ..targets.defaults import DEFAULT_TARGET_SET
    from ..targets.stored_arrays import stored_arrays_equal

    parser = argparse.ArgumentParser(description="Build or check a TargetSet's derived/reference_contact_patches.npz.")
    parser.add_argument("--target-set", default=DEFAULT_TARGET_SET, help="the TargetSet (name or path)")
    parser.add_argument("--check", action="store_true", help="only compare the rebuild with the committed file")
    parser.add_argument("--report", action="store_true", help="print the per-target table")
    args = parser.parse_args(argv)
    payload = build_for(args.target_set)
    arrays = patch_arrays(payload)
    if args.report:
        print(report(payload))
    path = patch_table_path(args.target_set)
    if args.check:
        same = path.exists() and stored_arrays_equal(path, arrays)
        print(f"{path}: {'identical to the rebuild' if same else 'DIFFERS from the rebuild'}")
        return 0 if same else 1
    write_patch_table(args.target_set, arrays)
    print(f"wrote {path} (sha256 {_sha256(path)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
