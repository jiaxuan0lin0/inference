"""Contact direction against the reference grasp (2026-11-11) and the side-realized witnesses.

Settled between the user, Claude and Codex (gpt-6-astra) in logs/coupled_20261107/codex_dialog_contactnormal_20261111
(rounds 2, 5 and 6; n8_design_20261111/SPEC.md sections 3 and 4). Target 111 (a mug held by its handle) was certified on
the table with the thumb pressing DOWN on top of the handle instead of pushing up from inside the loop: the loaded finger
identities matched the reference, the pushing directions did not, and that grasp can never lift.

Direction score of a reference finger f, reduced inside the palmar contact walk (palmar_contacts.py, no host copy):
over the contacts i of f that the palmar / side classifier accepts, F_i = |fn_i| |raw_normal_i| and u_i the unit push
on the object (object frame, with the object pose of that contact sample),

    a_i = max over f's validated reference rows r of u_i . (-n_r)          (n_r: the row's outward object normal)
    c_f = sum_i F_i a_i / sum_i F_i                                        (load-weighted; no maximum over contacts)

The scores feed B3's direction-aware recall (core/mdp/reference_contact.py, best_progress.py). Until 12-02 they also
gave the direction-qualified possession (a veto by any loaded validated reference finger with c_f < 0) and the
same-side rule R (the loaded fingers' rows one-sided against up at atan(1/2)) of the lift preparation C0; both removed
with C0 by the user ("看看还有没有哪里有C0、方向条件、同侧规则，有的话都给我删掉").

Side-realized witnesses (exp/side-lift-20261115; logs/analysis/grasp_certificate_20261114/MERGE_SPEC.md change 2,
AGREED_PACKAGE.md change 2, the side branch exp/side-contact-20261114 46ee625): a per-contact comparison with the
finger's validated reference rows gives positive evidence: per accepted contact i of finger f (p_i its point and nu_i =
-u_i the object's outward normal there, object frame of the same contact sample)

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

from .possession import POSSESSION_MIN_FINGERS

# The side test of the side-realized witnesses (AGREED_PACKAGE.md change 2): behind the nearest row's face by more than
# 5 mm AND more than 45 deg from every row normal of the finger is the wrong side.
REFERENCE_SIDE_OFFSET_M = 0.005
REFERENCE_SIDE_CONE_RAD = math.radians(45.0)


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


# The direction score (B3's direction-aware recall reads it; until 12-02 also the direction condition's veto).
DIRECTION_CONTRACT = {
    "score": "load_weighted_mean_over_accepted_contacts_of_max_over_finger_validated_rows_of_push_dot_minus_row_normal",
    "push": "minus_sign_fn_raw_normal_unit_object_frame_of_the_contact_sample",
    "load": "abs_fn_times_raw_normal_length",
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


__all__ = ["DIRECTION_CONTRACT", "REFERENCE_SIDE_CONE_RAD", "REFERENCE_SIDE_OFFSET_M", "SIDE_WITNESS_CONTRACT",
           "direction_scores", "reference_side_np", "rotate_inverse_xyzw"]
