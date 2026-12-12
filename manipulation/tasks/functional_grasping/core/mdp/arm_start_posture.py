"""The near start's posture rule at the reset (review 12-01 item 1, round 2): the published table's acceptance rule on
the arm the reset writes.

A near cell of the published start table passed (a) the generator's own checks at the cell centre's solution
(scripts/functional_grasping/adjustontable/derive_arm_starts.py): the plane rule - every collider point of links
PLANE_LINKS and of the adapter (link8 frame) at most PLANE_TOLERANCE_M below the table top's plane - and the arm-object
rule - links ARM_OBJECT_LINKS a positive distance from every convex piece of the object (bounding spheres first, GJK's
certified lower bound) - and (b) the user's posture rule r1-r5 (11-26), folded in as the union of its S2 evaluation
(logs/analysis/fr3_s2mount_20261201/posture.py) and its Rev-D-equivalent one (posture_revd.py: the rules were fitted on
the Rev D mount; at one palm pose the two mounts differ only in link8's position). The reset writes another placement
than the cell centre (the in-cell jitter) at another table height (dh), and its IK meets the palm target within 2 mm /
1 deg, so every clause is evaluated again on what it writes - each candidate's joints ``q``, its object pose and its
palm target, all in the FR3 base frame at the episode's dh (the table top ARM_CELL_TABLE_TOP_M - the base height + dh):

  plane  min z(links 4..7, adapter) - top < -PLANE_TOLERANCE_M (exact, float32), or that value as the fold's float16
         label (r3) below it;
  arm    links 1..6 touch the object's pieces;
  r1     reach_phi >= 135 deg: the solved palm's approach axis (palm +z; link8 x mount) vs the outward horizontal radial
         base -> solved palm;
  r2     |a_xy| >= 0.5 and reach_phi >= 80 deg and (wrist_behind >= 20 mm, or its Rev D value >= 20 mm): wrist_behind =
         |flange_xy| - |object_xy| of the solved flange, the Rev D value + |p8_revd,xy| - |p8_s2,xy| of the palm
         target's flange positions on the two mounts;
  r4     flange_y . r_hat > 0.78 on either mount (the palm target's link8 orientation, r_hat the unit horizontal radial
         base -> that mount's flange);
  r5     z(link7 origin) - z(palm) < -0.090 m: the solved arm's (S2), or the palm target's on the Rev D mount.

The clauses the fold read from the generator's stored labels (reach_phi, |a_xy|, wrist_behind, the lowest plane point,
the link7 origin's height) are thresholded on their float16 values as the fold did (labels are float16 in the
candidate files: e.g. a lowest point at -9.99991 mm reads -10.0021 mm and was rejected); the others on float32 values,
as the fold computed them. The reset thus writes only a start the published table's rule accepts at its own placement.

``NearStartPosture.check``: one Warp launch over the problems (the arm's link frames, the clauses, the arm-object rule
only where every other clause holds), returning per problem the bits of the clauses it breaks (RULE_BITS; 0: keeps the
rule), no host read.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import warp as wp

from manipulation.controllers.fr3_kinematics import (COLLISION_HULLS_PATH, ArmChain, SelfCollision, _frame_position,
                                                     _frame_rotation, _gjk_distance, _link_frames, vec7)
from manipulation.robots import fr3_sharpa_geometry as geometry
from manipulation.robots.fr3_sharpa_cfg import FR3_BASE_POSITION_M

from .arm_starts import ARM_CELL_TABLE_TOP_M

wp.set_module_options({"enable_backward": False})

# Links whose every collider point stays above the top's plane at a near start, less PLANE_TOLERANCE_M (user 11-26: no
# arm part below the table top, even past its edge; links 1..3 sit at the mount and are exempt; the gallery accepted
# -5 / -9 mm and rejected -13 / -14 mm) - with the adapter (link8 frame).
PLANE_LINKS = (4, 5, 6, 7)
PLANE_TOLERANCE_M = 0.010
# The links checked against the object (the rigid tool, link7 and the adapter, is checked once per target by the
# generator: it is fixed to the palm, so to the object).
ARM_OBJECT_LINKS = (1, 2, 3, 4, 5, 6)
# The user's posture rule (11-26, fitted on the 40-tile gallery; posture.py): r1's approach limit, r2's side approach
# (|a_xy|, reach_phi) with the wrist beyond the object, r4's flange facing, r5's link7 origin below the palm.
R1_REACH_PHI_DEG = 135.0
R2_WRIST_BEHIND_M = 0.020
R2_APPROACH_XY = 0.5
R2_REACH_PHI_DEG = 80.0
R4_FLANGE_FACING = 0.78
R5_LINK7_BELOW_PALM_M = -0.090
# The Rev D mount the rule was fitted on (posture_revd.py: sweep_v2's tilted mount, roll 135 deg, tilt 90 deg, standoff
# 45 mm, lateral 40 mm, palm offset 31.5 mm); the Rev-D-equivalent clauses need its rotation to be the running mount's.
REVD_MOUNT_ARGS = (135.0, 90.0, 0.045, 0.04, 0.0315)
# The bits of the clauses a candidate breaks (check's result).
RULE_BITS = {"plane": 1, "arm_object": 2, "r1": 4, "r2": 8, "r4": 16, "r5": 32}
# The link frame index of the adapter in fr3_kinematics._link_frames (link0 .. link7, then link8 at the flange).
_LINK8_FRAME = 8
# GJK's early stop: a pair whose certified lower bound reaches it is clear (any positive distance is).
_CLEAR_STOP_M = 1.0e-6


@wp.struct
class PlaneShapes:
    """The plane rule's shapes on their link frames (``_link_frames`` index), each with a bounding sphere."""

    frame: wp.array(dtype=wp.int32)
    start: wp.array(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)
    center: wp.array(dtype=wp.vec3)
    radius: wp.array(dtype=wp.float32)
    vertices: wp.array(dtype=wp.vec3)


@wp.func
def _label(value: float):
    """A value as the fold read it from a float16 label."""
    return wp.float32(wp.float16(value))


@wp.func
def _horizontal_norm(v: wp.vec3):
    return wp.sqrt(v[0] * v[0] + v[1] * v[1])


@wp.func
def _facing(rot8: wp.quat, flange: wp.vec3):
    """flange_y . r_hat: link8's y axis against the unit horizontal radial base -> ``flange``."""
    y = wp.quat_rotate(rot8, wp.vec3(0.0, 1.0, 0.0))
    return (y[0] * flange[0] + y[1] * flange[1]) / wp.max(_horizontal_norm(flange), 1.0e-9)


@wp.kernel
def near_start_posture_kernel(
    q: wp.array(dtype=vec7), table_offset: wp.array(dtype=wp.float32), object_position: wp.array(dtype=wp.vec3),
    object_rotation: wp.array(dtype=wp.quat), object_slot: wp.array(dtype=wp.int32),
    palm_position: wp.array(dtype=wp.vec3), palm_rotation: wp.array(dtype=wp.quat), chain: ArmChain,
    revd_mount_pos: wp.vec3, plane: PlaneShapes, shapes: SelfCollision, link_count: int,
    piece_first: wp.array(dtype=wp.int32), piece_count: wp.array(dtype=wp.int32), top: float,
    failed: wp.array(dtype=wp.int32),
):
    """Per problem the bits (RULE_BITS) of the clauses (module docstring) that joints ``q`` break with the table top
    ``top`` + ``table_offset`` (base frame), the object (slot, pose in the base frame) and the palm target (base frame);
    the arm-object clause only where every other one holds."""
    n = wp.tid()
    positions, rotations = _link_frames(q[n], chain)
    bits = int(0)
    # plane: the lowest point of links 4..7 and the adapter (a shape whose sphere cannot lower the minimum is skipped).
    lowest = float(1.0e9)
    for s in range(plane.start.shape[0]):
        pos = _frame_position(positions, plane.frame[s])
        rot = _frame_rotation(rotations, plane.frame[s])
        if (pos + wp.quat_rotate(rot, plane.center[s]))[2] - plane.radius[s] < lowest:
            for k in range(plane.count[s]):
                lowest = wp.min(lowest, (pos + wp.quat_rotate(rot, plane.vertices[plane.start[s] + k]))[2])
    below = lowest - (top + table_offset[n])
    if below < -PLANE_TOLERANCE_M or _label(below) < -PLANE_TOLERANCE_M:
        bits = bits | 1
    # The solved arm: link8 (the flange), the palm (link8 x mount), the approach axis (palm +z), the link7 origin.
    flange = _frame_position(positions, 8)
    rot8 = _frame_rotation(rotations, 8)
    palm = flange + wp.quat_rotate(rot8, chain.mount_pos)
    approach = wp.quat_rotate(rot8 * chain.mount_rot, wp.vec3(0.0, 0.0, 1.0))
    approach_xy = _horizontal_norm(approach)
    cos_phi = (approach[0] * palm[0] + approach[1] * palm[1]) / wp.max(_horizontal_norm(palm), 1.0e-9) \
        / wp.max(approach_xy, 1.0e-9)
    phi = _label(wp.acos(wp.clamp(cos_phi, -1.0, 1.0)) * 57.29577951308232)
    approach_xy = _label(approach_xy)
    behind = _label(_horizontal_norm(flange) - _horizontal_norm(object_position[n]))
    link7_low = _label(_frame_position(positions, 7)[2] - palm[2])
    # The palm target's link8 on the two mounts (one rotation; posture.py / posture_revd.py).
    target = palm_position[n]
    rot8_target = palm_rotation[n] * wp.quat_inverse(chain.mount_rot)
    flange_s2 = target - wp.quat_rotate(rot8_target, chain.mount_pos)
    flange_revd = target - wp.quat_rotate(rot8_target, revd_mount_pos)
    behind_revd = behind + _horizontal_norm(flange_revd) - _horizontal_norm(flange_s2)
    if phi >= R1_REACH_PHI_DEG:
        bits = bits | 4
    if approach_xy >= R2_APPROACH_XY and phi >= R2_REACH_PHI_DEG and (behind >= R2_WRIST_BEHIND_M
            or behind_revd >= R2_WRIST_BEHIND_M):
        bits = bits | 8
    if _facing(rot8_target, flange_s2) > R4_FLANGE_FACING or _facing(rot8_target, flange_revd) > R4_FLANGE_FACING:
        bits = bits | 16
    link7_revd = (flange_revd - wp.quat_rotate(rot8_target, chain.flange))[2] - target[2]
    if link7_low < R5_LINK7_BELOW_PALM_M or link7_revd < R5_LINK7_BELOW_PALM_M:
        bits = bits | 32
    # arm-object: links 1..6 against the object's pieces (only where every other clause holds).
    if bits == 0:
        slot = object_slot[n]
        pos_o = object_position[n]
        rot_o = object_rotation[n]
        for a in range(link_count):
            pos_a = _frame_position(positions, shapes.shape_frame[a])
            rot_a = _frame_rotation(rotations, shapes.shape_frame[a])
            center_a = pos_a + wp.quat_rotate(rot_a, shapes.shape_center[a])
            for k in range(piece_count[slot]):
                b = piece_first[slot] + k
                gap = wp.length(pos_o + wp.quat_rotate(rot_o, shapes.shape_center[b]) - center_a) \
                    - shapes.shape_radius[a] - shapes.shape_radius[b]
                if bits == 0 and gap <= 0.0:
                    if _gjk_distance(shapes, a, rot_a, pos_a, b, rot_o, pos_o, _CLEAR_STOP_M) <= 0.0:
                        bits = bits | 2
    failed[n] = bits


def _sphere(vertices: np.ndarray) -> tuple[np.ndarray, float]:
    """The generator's bounding sphere of a point set: the box centre and the farthest point's distance."""
    center = 0.5 * (vertices.min(0) + vertices.max(0))
    return center, float(np.linalg.norm(vertices - center, axis=1).max())


class NearStartPosture:
    """The near start's posture rule (module docstring) on one device for the objects of ``geometry_paths`` (one
    target-set geometry file per object slot: ``piece_points_m`` / ``piece_sizes``, the object frame), with the FR3
    chain ``chain`` (FR3PalmKinematics.chain)."""

    def __init__(self, geometry_paths: Sequence[str], chain, device) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        wp_device = str(self.device)
        self.chain = chain
        with np.load(COLLISION_HULLS_PATH) as hulls:
            links = {index: np.array(hulls[f"fr3_link{index}_vertices_m"], dtype=np.float64) for index in range(1, 8)}
        # The plane rule's shapes: links 4..7 on their frames, the adapter's pieces on link8's.
        plane = [(index, links[index]) for index in PLANE_LINKS]
        plane += [(_LINK8_FRAME, np.asarray(vertices, dtype=np.float64))
                  for _, vertices, _ in geometry.adapter_pieces()]
        model = PlaneShapes()
        counts = [len(vertices) for _, vertices in plane]
        spheres = [_sphere(vertices) for _, vertices in plane]
        model.frame = wp.array([frame for frame, _ in plane], dtype=wp.int32, device=wp_device)
        model.start = wp.array(np.cumsum([0] + counts[:-1]), dtype=wp.int32, device=wp_device)
        model.count = wp.array(counts, dtype=wp.int32, device=wp_device)
        model.center = wp.array(np.asarray([c for c, _ in spheres], dtype=np.float32), dtype=wp.vec3, device=wp_device)
        model.radius = wp.array([r for _, r in spheres], dtype=wp.float32, device=wp_device)
        model.vertices = wp.array(np.concatenate([v for _, v in plane]).astype(np.float32), dtype=wp.vec3,
                                  device=wp_device)
        self.plane = model
        # The arm-object rule's shapes: links 1..6 first, then every object's pieces (object slot order).
        pieces, piece_first, piece_count = [], [], []
        for path in geometry_paths:
            with np.load(path, allow_pickle=False) as data:
                points = np.asarray(data["piece_points_m"], dtype=np.float64)
                sizes = np.asarray(data["piece_sizes"])
            piece_first.append(len(ARM_OBJECT_LINKS) + len(pieces))
            piece_count.append(len(sizes))
            pieces += np.split(points, np.cumsum(sizes)[:-1])
        arm_object = [links[index] for index in ARM_OBJECT_LINKS] + pieces
        shapes = SelfCollision()
        counts = [len(vertices) for vertices in arm_object]
        spheres = [_sphere(vertices) for vertices in arm_object]
        shapes.vertices = wp.array(np.concatenate(arm_object).astype(np.float32), dtype=wp.vec3, device=wp_device)
        shapes.shape_frame = wp.array(list(ARM_OBJECT_LINKS) + [0] * len(pieces), dtype=wp.int32, device=wp_device)
        shapes.shape_start = wp.array(np.cumsum([0] + counts[:-1]), dtype=wp.int32, device=wp_device)
        shapes.shape_count = wp.array(counts, dtype=wp.int32, device=wp_device)
        shapes.shape_center = wp.array(np.asarray([c for c, _ in spheres], dtype=np.float32), dtype=wp.vec3,
                                       device=wp_device)
        shapes.shape_radius = wp.array([r for _, r in spheres], dtype=wp.float32, device=wp_device)
        shapes.pair_a = wp.zeros(1, dtype=wp.int32, device=wp_device)
        shapes.pair_b = wp.zeros(1, dtype=wp.int32, device=wp_device)
        shapes.margin = 0.0
        self.shapes = shapes
        self.piece_first = wp.array(piece_first, dtype=wp.int32, device=wp_device)
        self.piece_count = wp.array(piece_count, dtype=wp.int32, device=wp_device)
        # The table top in the base frame at dh = 0.
        self.top_m = float(ARM_CELL_TABLE_TOP_M - FR3_BASE_POSITION_M[2])
        # The Rev D mount's link8 -> palm translation; its rotation must be the running mount's (posture_revd.py).
        revd_rotation, revd_translation = geometry._tilted_mount(*REVD_MOUNT_ARGS)
        if not np.allclose(revd_rotation, geometry.mount_transform()[0], atol=1.0e-6):
            raise ValueError("The posture rule's Rev-D-equivalent clauses need the running mount's rotation to be the "
                             "Rev D mount's (posture_revd.py).")
        self.revd_mount_pos = wp.vec3(*(float(v) for v in revd_translation))

    def check(self, q: torch.Tensor, table_offset: torch.Tensor, object_position_base: torch.Tensor,
              object_quaternion_xyzw: torch.Tensor, object_slot: torch.Tensor, palm_position_base: torch.Tensor,
              palm_quaternion_xyzw: torch.Tensor) -> torch.Tensor:
        """(n,) int32: the RULE_BITS of the clauses arm joints ``q`` (n, 7) break (0: the rule holds), with the table
        top ``table_offset`` (n,) higher in the base frame, the object (slot ``object_slot`` (n,)) at
        ``object_position_base`` (n, 3) / ``object_quaternion_xyzw`` (n, 4) and the palm target at
        ``palm_position_base`` (n, 3) / ``palm_quaternion_xyzw`` (n, 4), all in the base frame. One launch, no host
        read."""
        count = q.shape[0]
        failed = torch.empty(count, dtype=torch.int32, device=self.device)
        if count:
            f32 = lambda value: value.to(self.device, torch.float32).contiguous()  # noqa: E731
            unit = lambda value: (f32(value) / torch.linalg.vector_norm(f32(value), dim=-1,  # noqa: E731
                                                                         keepdim=True)).contiguous()
            cuda = self.device.type == "cuda"
            stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if cuda else None
            wp.launch(near_start_posture_kernel, dim=count,
                      inputs=[wp.from_torch(f32(q), dtype=vec7), wp.from_torch(f32(table_offset)),
                              wp.from_torch(f32(object_position_base), dtype=wp.vec3),
                              wp.from_torch(unit(object_quaternion_xyzw), dtype=wp.quat),
                              wp.from_torch(object_slot.to(self.device, torch.int32).contiguous()),
                              wp.from_torch(f32(palm_position_base), dtype=wp.vec3),
                              wp.from_torch(unit(palm_quaternion_xyzw), dtype=wp.quat), self.chain,
                              self.revd_mount_pos, self.plane, self.shapes, len(ARM_OBJECT_LINKS), self.piece_first,
                              self.piece_count, self.top_m],
                      outputs=[wp.from_torch(failed)], device=str(self.device), stream=stream)
        return failed


__all__ = ["ARM_OBJECT_LINKS", "NearStartPosture", "PLANE_LINKS", "PLANE_TOLERANCE_M", "R1_REACH_PHI_DEG",
           "R2_APPROACH_XY", "R2_REACH_PHI_DEG", "R2_WRIST_BEHIND_M", "R4_FLANGE_FACING", "R5_LINK7_BELOW_PALM_M",
           "REVD_MOUNT_ARGS", "RULE_BITS", "near_start_posture_kernel"]
