"""Contact direction against the reference grasp and the same-side rule R (AdjustOnTable from stage 11; 2026-11-11).

Settled between the user, Claude and Codex (gpt-6-astra) in logs/coupled_20261107/codex_dialog_contactnormal_20261111
(rounds 2, 5 and 6; n8_design_20261111/SPEC.md sections 3 and 4). Target 111 (a mug held by its handle) was certified on
the table with the thumb pressing DOWN on top of the handle instead of pushing up from inside the loop: the loaded finger
identities matched the reference, the pushing directions did not, and that grasp can never lift.

Direction score of a reference finger f, reduced inside the palmar contact walk (palmar_contacts.py, no host copy):
over the contacts i of f that the palmar / side classifier accepts, F_i = |fn_i| |raw_normal_i| and u_i the unit push
on the object (object frame, with the object pose of that contact sample),

    a_i = max over f's validated reference rows r of u_i . (-n_r)          (n_r: the row's outward object normal)
    c_f = sum_i F_i a_i / sum_i F_i                                        (load-weighted; no maximum over contacts)

Direction-qualified possession: at least two validated reference fingers loaded (the aggregate 0.1 N possession
threshold, never 0.1 N per contact point) and c_f >= 0 for EVERY loaded validated reference finger - a disagreeing
loaded finger vetoes, it is not silently dropped. A target with fewer than two validated reference fingers (none in
the v3 tables) keeps the generic physical-S2 fallback without a direction veto. A sample whose object pose or contact
buffers are not valid never passes - also not through that fallback: the sample's health bit applies after the
covered / uncovered selection (round-9 review P1-1).

Same-side rule R (round 5; replaces the withdrawn live support cone). With a_r the unit outward reference normals of a
row set S (object frame), u the world up direction in the object frame and theta = atan(1/2) = 26.565 deg:

    bad(S, u)  <=>  some unit d has d . u > 0 and d . a_r >= cos(theta) for every r in S

("the loaded reference fingers all push from one side and from above"). The rule is gravity-specific. For 111,
{index, middle} alone - both pushing down on the handle's top - is bad at the upright / certifying orientations measured
in this lineage (refused in 68/68, 111/112, 79/79, 57/57, 39/39 and 16/16 of the recorded AdjustOnTable certificates), but only
at about 29 % of the settled-pose bank's resting mugs: lying on its side the two rows are not one-sided against up.
R is ACTIVE when the target's full validated row set is
not bad at that orientation, and then the rows of the loaded validated fingers V must not be bad; a full set that is bad
bypasses R only (logged as the R fallback). theta is an angular design constant recorded in the contract - the
equivalent mu = 2 is no physical friction and no estimate of a grasp's capacity. Exact closed form, no solver: over the
spherical-cap intersection d . u is largest at u itself, at a cap boundary's point nearest u, or at a crossing of two cap
boundaries; checking those O(m^2) candidates against the m caps decides bad(S, u) (codex_scratch/r5/R_gpu.py, zero
disagreements on 5787 cases against K64 inner / outer pyramid NNLS; self_held_20261111/cap_test.py one_sided is the same
form in numpy). Two caps further apart than 2 theta (a_i . a_j < cos 2 theta = 0.6) already certify an empty
intersection. Every validated row is used (214 has 12): the row count is not capped.

Side-realized witnesses (exp/side-lift-20261115; logs/analysis/grasp_certificate_20261114/MERGE_SPEC.md change 2,
AGREED_PACKAGE.md change 2, the side branch exp/side-contact-20261114 46ee625): ONE per-contact comparison with the
finger's validated reference rows serves two roles. CONTRADICTION is the veto above (c_f < 0 on a loaded finger,
unchanged). WITNESS is positive evidence: per accepted contact i of finger f (p_i its point and nu_i = -u_i the object's
outward normal there, object frame of the same contact sample)

    sigma_i = (p_i - p_j*) . n_j*     j* the finger's row nearest to p_i in position
    wrong side  <=>  sigma_i < -REFERENCE_SIDE_OFFSET_M  AND  max_r nu_i . n_r < cos(REFERENCE_SIDE_CONE_RAD)

(max_r nu_i . n_r is a_i, the direction score's own best row agreement); otherwise the contact's load is side-matched.
A side-realized finger carries at least the possession threshold (0.1 N) of accepted AND side-matched load; a finger
without reference rows has none. The witness gates (AdjustOnTable's possession_semantics) count side-realized
reference fingers where the identity gates count loaded ones. Everything in between - a missing or shifted reference
contact - is tolerated (user 11-14: "允许一定的调整空间"). The offline definition is the study's harness/contacts_eval5.py
with the accepted and matched intersection taken per contact (reference_side_np). Known limits (AGREED_PACKAGE.md):
features thinner than the offset, cavities, nearest-row switching between several rows of one finger.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import warp as wp

from manipulation.tensor_constants import constant

from .possession import POSSESSION_MIN_FINGERS

wp.init()

# R's cap half-angle (round 5): theta = atan(1 / 2), the angular meaning of "same side".
SAME_SIDE_ANGLE_RAD = math.atan(0.5)
SAME_SIDE_ANGLE_DEG = math.degrees(SAME_SIDE_ANGLE_RAD)
_COS = math.cos(SAME_SIDE_ANGLE_RAD)
_SIN = math.sin(SAME_SIDE_ANGLE_RAD)
# Two caps of half-angle theta are disjoint beyond 2 theta: cos(2 theta) = 0.6.
_DISJOINT_COS = math.cos(2.0 * SAME_SIDE_ANGLE_RAD)
# Numerical slack of the closed form (R_gpu.py): on d . u > 0 and on the cap constraints.
SAME_SIDE_TOLERANCE = 1.0e-6
# The direction score's veto threshold (round 2: c = 0, not 0.5).
DIRECTION_SCORE_MIN = 0.0
# The world up direction (gravity along world -z in this scene).
WORLD_UP = (0.0, 0.0, 1.0)
# The side test of the side-realized witnesses (AGREED_PACKAGE.md change 2): behind the nearest row's face by more than
# 5 mm AND more than 45 deg from every row normal of the finger is the wrong side.
REFERENCE_SIDE_OFFSET_M = 0.005
REFERENCE_SIDE_CONE_RAD = math.radians(45.0)

_COS_WP = wp.constant(_COS)
_SIN_WP = wp.constant(_SIN)
_DISJOINT_COS_WP = wp.constant(_DISJOINT_COS)
_TOLERANCE_WP = wp.constant(SAME_SIDE_TOLERANCE)


@wp.func
def _qualifies(d: wp.vec3, up: wp.vec3, normals: wp.array2d(dtype=wp.vec3), bits: wp.array2d(dtype=wp.int32),
               slot: int, mask: int, width: int):
    good = bool(True)
    if wp.dot(d, up) <= _TOLERANCE_WP:
        good = False
    for i in range(width):
        if (bits[slot, i] & mask) != 0:
            if wp.dot(d, normals[slot, i]) < _COS_WP - _TOLERANCE_WP:
                good = False
    return good


@wp.func
def _cap_bad(up: wp.vec3, normals: wp.array2d(dtype=wp.vec3), bits: wp.array2d(dtype=wp.int32), slot: int, mask: int,
             width: int):
    """bad(rows of slot whose finger bit is in mask, up). No such row: the empty intersection is the whole sphere, bad."""
    for i in range(width):
        if (bits[slot, i] & mask) != 0:
            for j in range(i + 1, width):
                if (bits[slot, j] & mask) != 0:
                    if wp.dot(normals[slot, i], normals[slot, j]) < _DISJOINT_COS_WP - _TOLERANCE_WP:
                        return False
    if _qualifies(up, up, normals, bits, slot, mask, width):
        return True
    for i in range(width):
        if (bits[slot, i] & mask) != 0:
            ai = normals[slot, i]
            t = up - wp.dot(ai, up) * ai
            tl = wp.length(t)
            if tl > 1.0e-6:
                if _qualifies(_COS_WP * ai + _SIN_WP * t / tl, up, normals, bits, slot, mask, width):
                    return True
            for j in range(i + 1, width):
                if (bits[slot, j] & mask) != 0:
                    aj = normals[slot, j]
                    g = wp.dot(ai, aj)
                    den = 1.0 - g * g
                    if den > 1.0e-8:
                        center = (_COS_WP / (1.0 + g)) * (ai + aj)
                        rest = 1.0 - wp.dot(center, center)
                        if rest >= -1.0e-6:
                            delta = wp.sqrt(wp.max(rest, 0.0) / den) * wp.cross(ai, aj)
                            if _qualifies(center + delta, up, normals, bits, slot, mask, width):
                                return True
                            if _qualifies(center - delta, up, normals, bits, slot, mask, width):
                                return True
    return False


@wp.kernel
def same_side_kernel(normals: wp.array2d(dtype=wp.vec3), bits: wp.array2d(dtype=wp.int32),
                     covered: wp.array(dtype=wp.int32), full_masks: wp.array(dtype=wp.int32),
                     slots: wp.array(dtype=wp.int32), up: wp.array(dtype=wp.vec3), masks: wp.array(dtype=wp.int32),
                     width: int, active: wp.array(dtype=wp.int32), passed: wp.array(dtype=wp.int32)):
    """One environment: R active (covered target, full validated row set not bad at its up) and R's own verdict for the
    loaded validated fingers ``masks`` (bit f = finger f), computed whether or not R is active (for the logs)."""
    e = wp.tid()
    slot = slots[e]
    u = up[e]
    is_active = int(0)
    is_passed = int(0)
    if wp.isfinite(u[0]) and wp.isfinite(u[1]) and wp.isfinite(u[2]) and wp.length(u) > 0.5:
        u = wp.normalize(u)
        if covered[slot] != 0 and not _cap_bad(u, normals, bits, slot, full_masks[slot], width):
            is_active = 1
        if not _cap_bad(u, normals, bits, slot, masks[e], width):
            is_passed = 1
    active[e] = is_active
    passed[e] = is_passed


class SameSideRule:
    """R over a reference table (per target row: validated outward normals, their finger bits, coverage), batched on
    the table's device (Warp; the CPU device runs the same kernel)."""

    def __init__(self, normals: torch.Tensor, fingers: torch.Tensor, valid: torch.Tensor, covered: torch.Tensor):
        if normals.ndim != 3 or normals.shape[-1] != 3 or fingers.shape != normals.shape[:2] or valid.shape != fingers.shape:
            raise ValueError("The same-side rule needs (targets, rows, 3) normals and (targets, rows) fingers / valid.")
        device = normals.device
        self.device = device
        length = torch.linalg.vector_norm(normals, dim=-1)
        if bool((valid & (~torch.isfinite(length) | (length < 0.5))).any()):
            raise ValueError("A validated reference row has no unit outward normal.")
        unit = torch.where(valid[..., None], normals / length.clamp_min(1.0e-12)[..., None], torch.zeros_like(normals))
        self.normals = unit.float().contiguous()
        bit = torch.where(valid & (fingers >= 0), torch.ones_like(fingers).bitwise_left_shift(fingers.clamp_min(0)),
                          torch.zeros_like(fingers))
        self.bits = bit.to(torch.int32).contiguous()
        self.full_masks = torch.zeros(len(fingers), dtype=torch.int32, device=device)
        for k in range(fingers.shape[1]):
            self.full_masks.bitwise_or_(self.bits[:, k])
        self.covered = covered.to(torch.int32).contiguous()
        self.width = int(fingers.shape[1])
        self._wp_device = "cpu" if device.type == "cpu" else str(device)

    def __call__(self, slots: torch.Tensor, up_object: torch.Tensor, masks: torch.Tensor):
        """(active, passed) of each environment: ``slots`` its table row, ``up_object`` (N, 3) the world up in its object
        frame, ``masks`` (N,) the loaded validated fingers V as bits."""
        n = len(slots)
        active = torch.zeros(n, dtype=torch.int32, device=self.device)
        passed = torch.zeros_like(active)
        if n:
            stream = (wp.stream_from_torch(torch.cuda.current_stream(self.device))
                      if self.device.type == "cuda" else None)
            wp.launch(same_side_kernel, dim=n,
                      inputs=[wp.from_torch(self.normals, dtype=wp.vec3), wp.from_torch(self.bits),
                              wp.from_torch(self.covered), wp.from_torch(self.full_masks),
                              wp.from_torch(slots.to(device=self.device, dtype=torch.int32).contiguous()),
                              wp.from_torch(up_object.to(device=self.device, dtype=torch.float32).contiguous(),
                                            dtype=wp.vec3),
                              wp.from_torch(masks.to(device=self.device, dtype=torch.int32).contiguous()), self.width],
                      outputs=[wp.from_torch(active), wp.from_torch(passed)], device=self._wp_device, stream=stream)
        return active.bool(), passed.bool()


def same_side_bad(normals, up) -> bool:
    """bad(S, u) in numpy (the same closed form; reference and audits): ``normals`` (m, 3) outward unit normals of S,
    ``up`` (3,) the world up in the object frame."""
    a = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    u = np.asarray(up, dtype=np.float64)
    u = u / np.linalg.norm(u)
    m = len(a)
    for i in range(m):
        for j in range(i + 1, m):
            if a[i] @ a[j] < _DISJOINT_COS - SAME_SIDE_TOLERANCE:
                return False
    candidates = [u]
    for i in range(m):
        t = u - (a[i] @ u) * a[i]
        if np.linalg.norm(t) > 1.0e-6:
            candidates.append(_COS * a[i] + _SIN * t / np.linalg.norm(t))
        for j in range(i + 1, m):
            g = a[i] @ a[j]
            den = 1.0 - g * g
            if den > 1.0e-8:
                center = (_COS / (1.0 + g)) * (a[i] + a[j])
                rest = 1.0 - center @ center
                if rest >= -1.0e-6:
                    delta = math.sqrt(max(rest, 0.0) / den) * np.cross(a[i], a[j])
                    candidates += [center + delta, center - delta]
    for d in candidates:
        if d @ u > SAME_SIDE_TOLERANCE and (m == 0 or (a @ d >= _COS - SAME_SIDE_TOLERANCE).all()):
            return True
    return False


def rotate_inverse_xyzw(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """vector (N, 3) or (3,) from the world into the frame of the xyzw ``quaternion`` (N, 4)."""
    q = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1.0e-12)
    xyz, w = -q[..., :3], q[..., 3:]
    v = vector.to(q.dtype).expand(q.shape[:-1] + (3,))
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


def direction_scores(sums: torch.Tensor, loads: torch.Tensor) -> torch.Tensor:
    """c_f = sum_i F_i a_i / sum_i F_i of each finger (0 where it carries no accepted load)."""
    return torch.where(loads > 0.0, sums / loads.clamp_min(1.0e-12), torch.zeros_like(sums))


def sample_health(contacts: torch.Tensor, scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """A direction sample's health (N,) from its own fields, where the contact walk's own bit is not at hand (a stored
    state, a restored start): every loaded finger (any finger with a possession contact bit) carries a valid, finite
    score - the walk marks every loaded finger of an unhealthy sample invalid."""
    return ~(contacts.bool() & (~valid.bool() | ~torch.isfinite(scores))).any(-1)


def direction_possession(contacts: torch.Tensor, scores: torch.Tensor, valid: torch.Tensor,
                         reference_fingers: torch.Tensor, covered: torch.Tensor, physical: torch.Tensor,
                         healthy: torch.Tensor, witnesses: torch.Tensor | None = None):
    """Direction-qualified possession (N,) and the loaded validated reference fingers V (N, 5). ``contacts`` (N, 5) the
    possession contact bits (aggregate >= 0.1 N), ``scores`` / ``valid`` (N, 5) c_f and its validity, ``reference_fingers``
    (N, 5) each environment's validated reference fingers, ``covered`` (N,) at least two of them, ``physical`` (N,)
    physical S2 - the fallback of an uncovered target, ``healthy`` (N,) the sample's health (the contact walk's
    ``direction_valid``, or sample_health). The health bit applies AFTER the covered / uncovered selection: an
    unhealthy sample never passes, also not through the fallback (round-9 review P1-1), while a healthy uncovered
    target keeps its physical-S2 fallback. ``witnesses`` (N, 5): the fingers whose evidence counts toward the two -
    the loaded ones (V; the identity count, by default) or the side-realized ones (the side-realized witness gates,
    exp/side-lift-20261115); the veto always reads every LOADED validated finger and V stays the loaded set (R's)."""
    loaded = contacts.bool() & reference_fingers.bool()
    counted = loaded if witnesses is None else witnesses.bool() & reference_fingers.bool()
    disagree = loaded & (~valid.bool() | ~torch.isfinite(scores) | (scores < DIRECTION_SCORE_MIN))
    passed = (counted.sum(-1) >= POSSESSION_MIN_FINGERS) & ~disagree.any(-1)
    return torch.where(covered.bool(), passed, physical.bool()) & healthy.bool(), loaded


def reference_side_np(points, normals, rows_points, rows_normals, *, offset_m=REFERENCE_SIDE_OFFSET_M,
                      cone_rad=REFERENCE_SIDE_CONE_RAD):
    """The side test in numpy (float64; reference and audits, harness/contacts_eval5.py's rule): per contact (M, 3)
    points and unit object normals nu (object frame) against ONE finger's validated rows (R, 3) points and unit outward
    normals - True where the contact is on the wrong side (sigma below -offset at the nearest row AND every row normal
    more than the cone angle away). No rows: no contact is on the wrong side (the finger has no matched load either)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    nu = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    rp = np.asarray(rows_points, dtype=np.float64).reshape(-1, 3)
    rn = np.asarray(rows_normals, dtype=np.float64).reshape(-1, 3)
    if not len(rp):
        return np.zeros(len(p), dtype=bool)
    nearest = np.argmin(((p[:, None] - rp[None]) ** 2).sum(-1), axis=1)
    sigma = ((p - rp[nearest]) * rn[nearest]).sum(-1)
    alignment = (nu @ rn.T).max(1)
    return (sigma < -offset_m) & (alignment < math.cos(cone_rad))


def finger_bits(mask: torch.Tensor) -> torch.Tensor:
    """(N, 5) bool -> (N,) int32 bits, bit f = finger f."""
    weights = constant((1, 2, 4, 8, 16), dtype=torch.int32, device=mask.device)
    return (mask.to(torch.int32) * weights).sum(-1).to(torch.int32)


DIRECTION_CONTRACT = {
    "score": "load_weighted_mean_over_accepted_contacts_of_max_over_finger_validated_rows_of_push_dot_minus_row_normal",
    "push": "minus_sign_fn_raw_normal_unit_object_frame_of_the_contact_sample",
    "load": "abs_fn_times_raw_normal_length",
    "loaded": "aggregate_finger_load_ge_0p1n",
    "veto": "every_loaded_validated_reference_finger_score_ge_0",
    "minimum_fingers": POSSESSION_MIN_FINGERS,
    "fallback": "fewer_than_two_validated_reference_fingers_physical_S2_no_veto",
    "invalid_sample": "never_passes",
}
SAME_SIDE_CONTRACT = {
    "rule": "bad_iff_unit_d_with_d_dot_up_gt_0_and_d_dot_row_normal_ge_cos_theta_for_every_row",
    "angle_rad": SAME_SIDE_ANGLE_RAD, "angle_deg": SAME_SIDE_ANGLE_DEG, "angle": "atan_one_half",
    "rows": "every_validated_row_of_the_loaded_validated_fingers_no_cap",
    "active": "covered_target_and_full_validated_row_set_not_bad_at_this_orientation",
    "fallback": "full_set_bad_bypasses_R_only",
    "closed_form": "candidates_up_cap_boundary_nearest_up_pairwise_boundary_crossings_disjoint_caps_beyond_2_theta",
    "tolerance": SAME_SIDE_TOLERANCE, "up": "world_plus_z_in_the_object_frame_of_the_contact_sample",
}
# The side-realized witnesses (exp/side-lift-20261115): recorded by the stage contracts that count them.
SIDE_WITNESS_CONTRACT = {
    "wrong_side": ("offset_from_the_nearest_validated_row_of_the_finger_below_minus_offset_and_object_normal_more_than_"
                   "the_cone_angle_from_every_validated_row_normal_of_the_finger"),
    "offset_m": REFERENCE_SIDE_OFFSET_M, "cone_rad": REFERENCE_SIDE_CONE_RAD,
    "point": "contact_point_object_frame_of_the_contact_sample",
    "normal": "minus_the_push_unit_object_frame_the_object_outward_normal_alignment_the_direction_scores_best_row",
    "witness": "validated_reference_finger_with_accepted_and_side_matched_load_ge_0p1n",
    "minimum_witnesses": POSSESSION_MIN_FINGERS,
    "non_reference_finger": "no_matched_load",
    "invalid_sample": "no_matched_load_fail_closed",
}


__all__ = ["DIRECTION_CONTRACT", "DIRECTION_SCORE_MIN", "REFERENCE_SIDE_CONE_RAD", "REFERENCE_SIDE_OFFSET_M",
           "SAME_SIDE_ANGLE_DEG", "SAME_SIDE_ANGLE_RAD", "SAME_SIDE_CONTRACT", "SAME_SIDE_TOLERANCE",
           "SIDE_WITNESS_CONTRACT", "SameSideRule", "WORLD_UP", "direction_possession", "direction_scores",
           "finger_bits", "reference_side_np", "rotate_inverse_xyzw", "same_side_bad", "same_side_kernel",
           "sample_health"]
