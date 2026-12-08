"""Reference-contact guidance: pull a target grasp's reference fingers to their dataset contact points.

History (r16e2 line, 11-04/05): 213's reference grasp is an index+middle clamp while the policy settled on a thumb+index
pinch at the 8.1 contact practice. User 11-04: "可以利用数据里面的contact point相关接触的手引导他们的距离", "8.1这里不需要力闭合";
scheme agreed with Codex in round 3 (arm B) and combined with the absorbing failure settlement in round 4 (arm D, which
solved 213; core/mdp/absorbing_failure.py). User 11-06: port both parts ("两个都要移植"); first to Contact and
AdjustOnTable ("contact和AOT都加"), then, after the from-scratch Contact with the settlement waited for the time-out in
95 % of its episodes at iteration 60 (S_acc: 48 % successes), Contact without them ("Contact 两项都去掉后重跑").

Reference recall of an episode::

    Q = mean over the validated reference fingers f of (0.5 + 0.5 L_f) / (1 + d_f / l)

with ``d_f`` the smallest distance from f's reference points (the TargetSet's reference table,
core/targets/reference_contacts.py: the v3 grasp labels' valid contacts at hand_qpos_grasp_rad; a DP annotation is the
rigid DP shell or the same finger's elastomer pad) to that link's accepted (palmar / side) surface, ``L_f`` the finger's
current possession contact bit (>= 0.1 N Object load), ``l`` the episode's palm position tolerance. Non-reference fingers
neither pay nor cost; a target with fewer than two validated fingers (none in the v3 tables of 11-10) is not covered and
keeps the native guidance.

Auxiliary potential ``A``, settled as ``gamma A' - A`` by its own signed ledger (A = 0 at every ending and at a reset, a
continuation restore installs the restored state's A, gamma = the PPO discount). Where it applies is the stage tracker's
``reference_contact_scope`` (``core/task_state/tracker.py``; AdjustOnTable overrides it):

AdjustOnTable (arm D): ``A = 2 (Q - U)`` from the 8.1 contact practice through stage 13, ``U`` the generic second-finger
proximity preview where it reaches the hold potential (the preview episodes outside the 8.1..10 contact memory). The
hold potential's weight is 2, so the recall replaces the preview there.

AdjustOnTable's Q is direction-aware since 11-11 (N8; SPEC n8_design_20261111 section 7, Codex round 2, user: guidance from
8.1 - the thumb of 111 settled on top of the mug's handle, a wrong-side touch the identity recall paid in full)::

    D_f   = min over f's validated rows r, each row's own alias bodies b (its link, a DP's pad) and their accepted
            triangles of sqrt(d(p_r, triangle)^2 + l^2 (1 + n_r . h_triangle) / 2)
    Q_new = (1 / |F|) sum over the distinct validated reference fingers f of (0.5 + 0.25 L_f (1 + c_f)) / (1 + D_f / l)

``h`` the triangle's outward normal and ``n_r`` the row's outward object normal (the point distance and the normal term
of the SAME row, body and triangle candidate, never minimised apart), ``c_f`` the finger's load-weighted direction score
(core/sensing/reference_direction.py; L_f = 0 takes the finite 0.5 branch, an invalid loaded score earns no direction
credit), ``l`` the recall's own length (the episode palm tolerance, not a preparation band). With every minimising face
against its row normal and c_f = 1 for every loaded finger it is the plain recall's value. Contact keeps the plain
recall.

K11 (11-12; user decisions on top of codex_dialog_contactnormal_20261111/codex_scratch/r13/K_EXPLORATION_SPEC.md). The
recall above zeroes its endpoint at every ending, so a stage-10 or stage-11 success paid the same whichever side the
thumb was on. At the episode's FROZEN stage >= 11 (AdjustOnTable; the tracker's ``reference_contact_endpoint_scope``)
the recall auxiliary is replaced by K, a worst-finger contact-direction quality whose endpoint is KEPT::

    a_f = 0.5 + 0.5 (1 - theta_f / pi),  theta_f = arccos(clamp(c_f, -1, 1))   if f is loaded, its score valid and finite
    a_f = 0.5                                                                   otherwise (unloaded or invalid)
    q_f = a_f l / (l + D_f)                       (D_f, l exactly as Q_new's; an unavailable / non-finite D_f gives 0)
    h   = min over the FIXED set F of distinct validated reference fingers (unloaded ones included) of q_f
    A_K = 4 h - 2 U                               (U the recall scope's preview; identically 0 from stage 11 on)

a_f is 1 at 0 deg, 0.75 at 90 deg, 0.5 at 180 deg and for an unloaded finger: no direction penalty. A_K is live from the
episode's start until the control boundary that publishes the certificate C (lift.LiftState.certified, set by that
boundary's physics tick, which the tracker processes in sync_latest before any reward term runs); this term samples the
live value at that boundary and HOLDS it to the episode's end (no K credit or debit after C). Its own ledger
(RetainedAuxiliaryCredit, unclipped, gamma) keeps the endpoint - the held value, or the live one without C - at a
success and a time-out, and zeroes it at a native failure (core/mdp/potential.failure_terminations, failure first: the
pose / hand ledger's classification and precedence; no drop ending since 11-22). Targets with fewer than two validated reference
fingers get no K (none in the v3 tables; 212 under the 11-04 one). Frozen stages 8.1-10 keep the recall, its formula
and its terminal-zero ledger unchanged. A continuation restore (pre-C snapshots only) installs the recomputed current
A_K as K's previous value, never a held one.

N (11-12; K11's per-finger score replaced, everything else of K11 kept). User: "你没有受力的时候其实是没有引导的 ... 你的接触点
肯定可以找到手的对应点，那个点的法向肯定可以找出来，这样就算不接触其实也可以引导接近，不然你接触一半断开了受力信号不就没了", "当然未必是一个点可以是
那一块区域"; one region per finger, the one nearest the pad ("应该取最靠近指腹的（也就是软垫）的那一块吧"). The direction comes from
GEOMETRY and needs no contact: built offline once per TargetSet (reference_patches.py -> the set's
derived/reference_contact_patches.json since 2026-11-17, at the reference grasp) every validated row r has a hand body b_r - for a fingertip row always the finger's elastomer pad
("硬壳不可能比软垫更近，毕竟指腹的中心应当就是软垫表面的中心"; x_r on its palmar faces), else its own link -, the surface point
x_r closest to p_r, the accepted triangles of b_r within PATCH_RADIUS_M (10 mm) of x_r and a CALIBRATED facing direction
h*_r = -n_r expressed in b_r's frame at the reference grasp (the user asked to remove the orientation error the coarse
pad facets leave even at the reference grasp); a finger keeps ONE region (its rows on one body with their x_r pairwise
within the radius; the most distal body first, then the one nearest the elastomer pad centre, then more rows, then the
smaller distance), whose patch is the union of its rows' patches. Per control step, for every row of the chosen regions
(ReferencePatchScore: one Warp kernel per batch)::

    d_r     = min over the region's patch triangles (current body pose) of the distance from p_r (current object pose)
    theta_r = angle in [0, pi] between R_b(t) h*_r and -R_obj(t) n_r: exactly 0 at the reference grasp, pi when the
              hand body is turned to face away; smooth, independent of the patch triangles, needs no contact
    s_r     = (0.5 + 0.5 (1 - theta_r / pi)) l / (l + d_r)       (l K11's; a non-finite s_r is 0)
    q_f     = mean over the finger's chosen-region rows of s_r  (a dense pair must both be matched)
    h       = min over the fixed set F of distinct validated reference fingers of q_f;   A_K = 4 h - 2 U

No load and no force-direction term anywhere in h (the stage-11 certificate still checks the measured force direction,
untouched; the logs keep the force angle and the load as monitoring). Scope, C hold, ledger, endings, restore rule and
coverage: K11's above.

exp/side-lift-20261115 (logs/analysis/grasp_certificate_20261114/MERGE_SPEC.md change 1; user 11-15: the lift line's
N already forms direction and distance into ONE potential, s_r = facing(theta_r) l / (l + d_r) - the side term goes
inside it, no second term). Two reward params of the kept-endpoint scopes, their defaults the guidance above:

* ``guidance_distance`` (GUIDANCE_DISTANCES; the side branch exp/side-contact-20261114 7421673): "unsigned" is N's d_r;
  "side_aware_v1" scores each row with, in place of d_r::

      sigma_r = (x*_r - p_r) . n_r       x*_r the patch point realising d_r, n_r the row's outward object normal
                                         (> 0 in front of the reference face, < 0 behind it)
      D_r     = d_r + 2 max(0, -sigma_r) (SIDE_WEIGHT 2: a fixed objective weight, not fitted; user 11-14 U2)

  - exactly d_r in front of the face; sigma comes from the same kernel launch as d_r and theta_r
  (reference_contact_warp.contact_patch_distance_angles). Facing factor, region mean, worst finger, weight, U, ledger,
  kept endpoint, C hold and restore rule are unchanged. The k_* log adds the per-finger signed offset and the
  behind-5 mm share.
* ``kept_endpoint_stages`` (KEPT_ENDPOINT_STAGES; its values named as N81n 1d1e687 names its scope in the kept_endpoint
  contract's "applies"): "frozen_stage_ge_11" keeps the recall Q_new (terminal-zero ledger) at the frozen stages 8.1-10
  and N from 11 (recall_stages "frozen_stage_8.1_through_10"); "frozen_stage_8.1_through_13" is N81n's scope - N
  replaces the recall in every guided AdjustOnTable episode, so Q_new applies to no AdjustOnTable episode
  (recall_stages "none", as N81n and the n81 line record it). Below stage 11 there is no certificate: A_K = 4 h - 2 U is live for the whole episode, its endpoint kept at a
  success and a time-out and zeroed at a native failure (K11's ledger); at the 8.1 practice tick
  U > 0 and the native hold potential's 2 U with the same ending rule sums with it to a 4 h ledger. From stage 11 on the
  C hold exactly as above. (The param is not recall_stages=none: a Hydra override parses an unquoted none as null.)

The term returns the settled increment / dt at weight 1.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg

from manipulation.tensor_checks import require
from manipulation.tensor_rows import fill_rows, row_index

from ..constants import DISCOUNT
from ..rl.smoothness_lanes import training_lanes
from ..sensing.palmar_contacts import ANNOTATION_PATH
from ..targets.reference_contacts import read_reference_table
from ..task_state.tracker import get_task_state
from .potential import failure_terminations

REFERENCE_WEIGHT = 2.0
TERM_NAME = "reference_contact_auxiliary"
# The reward term's params["scope"]; the stage tracker's reference_contact_scope_name() must agree.
SCOPES = {"episode": "whole_episode; no_preview_replacement; final_palm_position_tolerance",
          "practice_through_final": ("practice_8.1_through_final_13; replaces_the_effective_second_finger_proximity_"
                                     "preview; episode_palm_position_tolerance")}
# Scopes whose recall is the direction-aware Q_new (AdjustOnTable, 11-11); Contact's "episode" keeps the plain recall.
DIRECTION_SCOPES = frozenset({"practice_through_final"})
DIRECTION_KERNEL = ("mean_distinct_validated_reference_fingers[(0.5+0.25*possession_contact_f*(1+direction_score_f))/"
                    "(1+point_normal_distance_f/palm_position_tolerance)]; unloaded_0p5_branch; "
                    "invalid_loaded_score_no_direction_credit")
DIRECTION_DISTANCE = ("min_over_rows_own_alias_bodies_accepted_triangles_sqrt(d(p_r,triangle)^2+l^2*(1+n_r.h_triangle)/2)_"
                      "same_row_body_triangle_candidate; DP_union_elastomer; object_points_already_scaled")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# K11 (11-12): the scopes whose frozen stage >= 11 episodes take K in place of the recall (the stage tracker's
# reference_contact_endpoint_scope says which episodes), K's weight and the weight of the preview U it cancels (the
# contact hold potential's 2, at which U reaches the reward - as in the recall's 2 (Q - U)).
KEPT_ENDPOINT_SCOPES = frozenset({"practice_through_final"})
KEPT_WEIGHT = 4.0
KEPT_PREVIEW_WEIGHT = 2.0
# N (11-12): the offline hand-patch table (reference_patches.py builds it at the reference grasp), its radius and the
# distance tolerance within which several triangles count as the closest one (a shared edge or vertex; only the build's
# reported mesh agreement uses it). v2: fingertip rows on the pad, the calibrated facing direction per row. v3 (main0v3,
# 11-14): built from the default TargetSet's v3 reference table (a448410) and bound to its sha256; the v3 rows carry no
# per-body eligibility, so a non-fingertip row is on its own link and the file keeps no table-eligibility fields.
# Since the merge with the 60 Hz line (2026-11-17) the table is a TargetSet's derived input like its reference table
# (``derived_input/reference_contact_patches``, ``<set>/derived/reference_contact_patches.json``, its header bound to
# the set's digest; built by reference_patches.py from that set's own reference rows): a run of any TargetSet reads its
# own. Until then one file (core/sensing/data/reference_contact_patches.json) bound to the default set's table, which
# refused every other set.
PATCH_KIND = "derived_input/reference_contact_patches"
PATCH_FILE_NAME = "reference_contact_patches.json"
PATCH_SCHEMA = "reference_contact_patches_v3"
PATCH_RADIUS_M = 0.010
PATCH_TIE_TOLERANCE_M = 1.0e-6
# Where the recall (Q_new, terminal-zero ledger) still applies in the kept-endpoint scopes.
RECALL_STAGES = "frozen_stage_8.1_through_10"
KEPT_CONTRACT = {
    "kind": "worst_reference_finger_hand_patch_proximity_and_facing_kept_endpoint",
    "applies": "frozen_stage_ge_11_covered_targets_replaces_the_recall_auxiliary_there; frozen_stages_8.1_10_keep_the_recall",
    "fingers": "fixed_set_of_distinct_validated_reference_fingers_coverage_at_least_two",
    "region": ("one_per_finger_fixed_offline: rows_on_the_same_hand_body_with_hand_points_pairwise_within_the_patch_"
               "radius_complete_link; most_distal_body(elastomer_pad<MP<PP<MCP_VL<MC), then_nearest_the_elastomer_pad_"
               "centre, then_more_rows, then_smaller_mean_distance; other_rows_unused"),
    "patch": ("at_the_reference_grasp: fingertip_DP_rows_always_the_elastomer_pad_x_r=closest_pad_palmar_surface_point_"
              "to_p_r; other_rows_their_own_link_x_r=closest_accepted_surface_point; accepted_triangles_within_the_patch_"
              "radius_of_x_r_incl_the_containing_one; region_patch=union_over_its_rows"),
    "patch_radius_m": PATCH_RADIUS_M,
    "facing": "calibrated_h*_r=-n_r_in_the_hand_body_frame_at_the_reference_grasp",
    "row_score": ("s_r=(0.5+0.5*(1-theta_r/pi))*l/(l+d_r); d_r=min_distance_from_p_r_to_the_region_patch_triangles; "
                  "theta_r=angle_in_[0,pi]_between_R_body*h*_r_and_-R_object*n_r_0_at_the_reference_grasp_independent_of_"
                  "the_patch_triangles; nonfinite_s_r_0"),
    "quality": "q_f=mean_over_the_chosen_region_rows_of_s_r",
    "aggregation": "min_over_the_fixed_set",
    "force_term": "none_no_load_no_force_direction",
    "length": "episode_palm_position_tolerance",
    "potential": "A_K=4*h-2*U; U_the_recall_scope_preview_value_identically_0_from_stage_11",
    "weight": KEPT_WEIGHT, "preview_weight": KEPT_PREVIEW_WEIGHT,
    "phase": ("live_from_the_episode_start_until_the_control_boundary_publishing_C_sampled_there_after_the_lift_update_"
              "held_constant_to_the_ending; no_credit_or_debit_after_C; no_terminal_bonus"),
    "ledger": ("signed_unclipped; gamma=discount; endpoint_kept_at_success_and_time_out; zero_at_a_native_failure_failure_"
               "first; reset_baseline=0; restore_baseline=recomputed_current_A_K_ungated_no_held_value"),
    "gamma": float(DISCOUNT)}
# exp/side-lift-20261115 (module docstring): the kept-endpoint scopes' reward params, their values and what each
# non-default value changes in the kept-endpoint contract (the defaults are the contract above).
GUIDANCE_DISTANCES = ("unsigned", "side_aware_v1")
SIDE_WEIGHT = 2.0
# The k_<finger>_behind_5mm diagnostic: a finger's mean signed offset below -5 mm at the ending.
SIDE_BEHIND_M = 0.005
KEPT_SIDE_RULE = {
    "kind": "worst_reference_finger_hand_patch_side_aware_proximity_and_facing_kept_endpoint",
    "row_score": ("s_r=(0.5+0.5*(1-theta_r/pi))*l/(l+D_r); D_r=d_r+side_weight*max(0,-sigma_r); "
                  "d_r=min_distance_from_p_r_to_the_region_patch_triangles; sigma_r=(x*_r-p_r).n_r_x*_r_the_patch_point_"
                  "realising_d_r_n_r_the_row_outward_object_normal_rotated_with_the_object; theta_r=angle_in_[0,pi]_"
                  "between_R_body*h*_r_and_-R_object*n_r_0_at_the_reference_grasp_independent_of_the_patch_triangles; "
                  "nonfinite_s_r_0"),
    "side_weight": SIDE_WEIGHT}
# N's stages in the kept-endpoint scopes (params["kept_endpoint_stages"]) and the recall_stages each leaves the recall.
KEPT_ENDPOINT_STAGES = ("frozen_stage_ge_11", "frozen_stage_8.1_through_13")
KEPT_ENDPOINT_RECALL_STAGES = {"frozen_stage_ge_11": RECALL_STAGES, "frozen_stage_8.1_through_13": "none"}
# N81n's scope (1d1e687): N over the whole recall scope, no certificate below stage 11.
KEPT_PRACTICE_RULE = {
    "applies": ("frozen_stage_8.1_through_13_covered_targets_the_whole_recall_scope_replaces_the_recall_auxiliary_"
                "everywhere"),
    "potential": ("A_K=4*h-2*U; U_the_recall_scope_preview_value_nonzero_only_at_the_8.1_practice_tick_identically_0_from_"
                  "stage_11"),
    "phase": ("frozen_stage_ge_11: live_from_the_episode_start_until_the_control_boundary_publishing_C_sampled_there_after_"
              "the_lift_update_held_constant_to_the_ending_no_credit_or_debit_after_C; frozen_stages_8.1_10: no_"
              "certificate_live_for_the_whole_episode; no_terminal_bonus")}


def _variant(params, key, values, default):
    value = params.get(key, default)
    if value not in values:
        raise ValueError(f"{key} must be one of {values}, got {value!r}.")
    if value != default and params.get("scope") not in KEPT_ENDPOINT_SCOPES:
        raise ValueError(f"{key}={value!r} applies to the kept-endpoint scopes only.")
    return value


def guidance_distance_of(params) -> str:
    """The reward term's params["guidance_distance"] (N's "unsigned" when absent), validated."""
    return _variant(params, "guidance_distance", GUIDANCE_DISTANCES, "unsigned")


def kept_endpoint_stages_of(params) -> str:
    """The reward term's params["kept_endpoint_stages"] (N from stage 11, "frozen_stage_ge_11", when absent),
    validated."""
    return _variant(params, "kept_endpoint_stages", KEPT_ENDPOINT_STAGES, KEPT_ENDPOINT_STAGES[0])


def recall_stages_of(params) -> str:
    """Where the recall still applies in the kept-endpoint scopes under these params (the contract's recall_stages)."""
    return KEPT_ENDPOINT_RECALL_STAGES[kept_endpoint_stages_of(params)]


def kept_endpoint_rule(params) -> dict:
    """The kept-endpoint contract of a configuration: KEPT_CONTRACT with the side-aware row score and / or N81n's scope
    where the params select them."""
    rule = dict(KEPT_CONTRACT)
    if guidance_distance_of(params) == "side_aware_v1":
        rule.update(KEPT_SIDE_RULE)
    if kept_endpoint_stages_of(params) == "frozen_stage_8.1_through_13":
        rule.update(KEPT_PRACTICE_RULE)
    return rule


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contact_bodies(link: str) -> tuple[str, ...]:
    """A DP annotation denotes both the rigid DP shell and its separate pad."""
    return (link, link[:-3] + "_elastomer") if link.endswith("_DP") else (link,)


class ReferenceTable:
    """Per target: the reference points (object frame, scaled), their candidate bodies, finger and validation bit.
    ``target_ids``: the rows to hold - the run's targets (a rank-local AdjustOnTable rank's own; each must have a row);
    None holds every row of the table (the contract's view of the whole file)."""

    def __init__(self, payload: dict, body_names, device="cpu", *, target_ids=None):
        if payload.get("schema") != "reference_contact_guidance_v1":
            raise ValueError("Unsupported reference contact table.")
        self.body_names = tuple(body_names)
        rows = sorted(payload["targets"], key=lambda row: int(row["target_id"]))
        ids = [int(row["target_id"]) for row in rows]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Reference target ids must be nonempty and unique.")
        if target_ids is not None:
            wanted = {int(target) for target in target_ids}
            missing = sorted(wanted - set(ids))
            if missing:
                raise ValueError(f"Every selected target needs a reference contact table row; none for {missing[:8]}.")
            rows = [row for row, target in zip(rows, ids) if target in wanted]
            ids = [int(row["target_id"]) for row in rows]
        self.target_ids = torch.tensor(ids, dtype=torch.long, device=device)
        width = max(1, max(len(row["contacts"]) for row in rows))
        shape = (len(rows), width)
        self.points = torch.zeros((*shape, 3), device=device)
        # The rows' unit outward object normals (the direction score and the same-side rule, reference_direction.py).
        self.normals = torch.zeros((*shape, 3), device=device)
        self.bodies = torch.full((*shape, 2), -1, dtype=torch.long, device=device)
        self.fingers = torch.full(shape, -1, dtype=torch.long, device=device)
        self.valid = torch.zeros(shape, dtype=torch.bool, device=device)
        self.coverage_fingers = []
        for i, row in enumerate(rows):
            fingers = set()
            for j, contact in enumerate(row["contacts"]):
                point = contact["point_object"]
                if len(point) != 3 or not all(math.isfinite(float(x)) for x in point):
                    raise ValueError("Nonfinite or malformed reference point.")
                link, finger = contact["link"], int(contact["finger"])
                if type(contact["validated"]) is not bool or not -1 <= finger < 5:
                    raise ValueError("Malformed validation or finger field.")
                if finger >= 0 and not link.startswith("right_" + FINGERS[finger] + "_"):
                    raise ValueError("A reference link belongs to another finger.")
                candidates = [self.body_names.index(body) for body in contact_bodies(link) if body in self.body_names]
                self.points[i, j] = torch.tensor(point, device=device)
                self.fingers[i, j] = finger
                for k, body in enumerate(candidates):
                    self.bodies[i, j, k] = body
                good = contact["validated"] and finger >= 0 and bool(candidates)
                self.valid[i, j] = good
                if good:
                    normal = [float(x) for x in contact["normal_object"]]
                    length = math.sqrt(sum(x * x for x in normal))
                    if len(normal) != 3 or not math.isfinite(length) or length < 0.5:
                        raise ValueError("A validated reference row needs a finite unit outward normal.")
                    self.normals[i, j] = torch.tensor(normal, device=device) / length
                    fingers.add(finger)
            self.coverage_fingers.append(sorted(fingers))
        self.covered = torch.tensor([len(f) >= 2 for f in self.coverage_fingers], device=device, dtype=torch.bool)
        # Each target's validated reference fingers (N, 5): reference possession's and the direction gate's mask.
        self.finger_mask = torch.zeros((len(rows), 5), dtype=torch.bool, device=device)
        good = self.valid & (self.fingers >= 0)
        index = torch.arange(len(rows), device=device)[:, None].expand_as(self.fingers)
        self.finger_mask[index[good], self.fingers[good]] = True

    def slots(self, target_ids: torch.Tensor):
        """Table rows of these target ids and whether each is known and covered."""
        raw = torch.searchsorted(self.target_ids, target_ids)
        slots = raw.clamp(max=len(self.target_ids) - 1)
        known = (raw < len(self.target_ids)) & (self.target_ids[slots] == target_ids)
        return slots, known & self.covered[slots]


def reference_recall(distance_m, fingers, valid, loaded, length_m):
    """Mean over the reference fingers of ``(0.5 + 0.5 L_f) / (1 + min_j d_fj / l)``; zero below two fingers. No cap, no
    distance cutoff, nothing for non-reference fingers."""
    n = distance_m.shape[0]
    if loaded.shape != (n, 5) or fingers.shape != distance_m.shape or valid.shape != distance_m.shape:
        raise ValueError("Reference kernel shape mismatch.")
    mask = valid & (fingers >= 0) & (fingers < 5)
    d = torch.where(mask, distance_m, torch.inf)
    per_finger = torch.full((n, 5), torch.inf, device=d.device, dtype=d.dtype)
    per_finger.scatter_reduce_(1, fingers.clamp(0, 4), d, reduce="amin", include_self=True)
    present = torch.zeros((n, 5), device=d.device, dtype=torch.int32)
    present.scatter_reduce_(1, fingers.clamp(0, 4), mask.int(), reduce="amax", include_self=True)
    count = present.sum(-1)
    phi = length_m[:, None] / (length_m[:, None] + per_finger)
    value = ((0.5 + 0.5 * loaded.to(d.dtype)) * phi * present).sum(-1) / count.clamp_min(1)
    return torch.where(count >= 2, value, torch.zeros_like(value))


def direction_reference_recall(distance_m, fingers, valid, loaded, scores, score_valid, length_m):
    """Q_new (AdjustOnTable, SPEC section 7 as corrected by the round-8 review): over the set F of DISTINCT validated
    reference fingers (unloaded ones included; not rows, not only loaded fingers, not all five), for |F| >= 2,

        Q_new = (1 / |F|) sum_f [(0.5 + 0.25 L_f (1 + c_f)) / (1 + D_f / l)]

    with ``D_f`` the smallest point-normal distance over f's rows (``distance_m``: ReferenceDistance with ``length_m``)
    and ``c_f`` its direction score (reference_direction.py). An unloaded finger takes the explicit finite branch 0.5
    (its score is never read, no 0 x NaN); a loaded finger whose score is not a valid measurement (``score_valid``, a
    non-finite score) earns no direction credit either - the same 0.5, never the 0.75 a zero score would give. With
    c_f = 1 and the minimising faces exactly against their row normals (D_f = d_f) this is the plain recall's value.
    Zero below two fingers; no cap, nothing for non-reference fingers."""
    if scores.shape != loaded.shape or score_valid.shape != loaded.shape:
        raise ValueError("Direction scores and their validity need the loaded fingers' shape (N, 5).")
    measured = loaded.bool() & score_valid.bool() & torch.isfinite(scores)
    finite = torch.where(measured, scores.to(distance_m.dtype), torch.zeros_like(scores, dtype=distance_m.dtype))
    agreement = torch.where(measured, (1.0 + finite) / 2.0, torch.zeros_like(finite))
    # reference_recall's load factor (0.5 + 0.5 L_f) with L_f weighted by the agreement: 0.5 + 0.25 L_f (1 + c_f).
    return reference_recall(distance_m, fingers, valid, agreement, length_m)


def direction_factor(loaded, scores, score_valid):
    """K11's per-finger force-direction factor (N, 5), linear in the error angle and without a penalty:
    ``a_f = 0.5 + 0.5 (1 - theta_f / pi)``, ``theta_f = arccos(clamp(c_f, -1, 1))`` where the finger's direction is
    measured (loaded, a valid score, finite), else 0.5 (unloaded, or a loaded finger whose score is not a valid
    measurement - never the 0.75 a zero score would give). Returns (a_f, theta_f [rad], measured); theta_f is 0 where
    not measured (its value is never read there). N reads only theta_f / measured, for its monitoring log."""
    if scores.shape != loaded.shape or score_valid.shape != loaded.shape:
        raise ValueError("Direction scores and their validity need the loaded fingers' shape (N, 5).")
    measured = loaded.bool() & score_valid.bool() & torch.isfinite(scores)
    cosine = torch.where(measured, scores, torch.ones_like(scores)).clamp(-1.0, 1.0)
    theta = torch.arccos(cosine)
    factor = torch.where(measured, 0.5 + 0.5 * (1.0 - theta / math.pi), torch.full_like(theta, 0.5))
    return factor, theta, measured


def patch_quality(distance_m, angle_rad, fingers, used, length_m):
    """N's h from the per-row patch distances d_r and facing angles theta_r (N, W) of ReferencePatchScore: per used row
    ``s_r = (0.5 + 0.5 (1 - theta_r / pi)) l / (l + d_r)`` (a non-finite or negative-distance row scores 0), per finger
    ``q_f`` = the mean of s_r over its used rows (the chosen region's), ``h = min_f q_f`` over the fixed set F of fingers
    with used rows (= the validated reference fingers), 0 below two fingers. No load and no force direction. Returns
    (h (N,), q (N, 5), present (N, 5) = F, d_f (N, 5) and theta_f (N, 5) = the means of d_r / theta_r over f's used rows;
    q is 0, d_f +inf and theta_f 0 outside F)."""
    n = distance_m.shape[0]
    if (angle_rad.shape != distance_m.shape or fingers.shape != distance_m.shape or used.shape != distance_m.shape
            or length_m.shape != (n,)):
        raise ValueError("Patch kernel shape mismatch.")
    mask = used.bool() & (fingers >= 0) & (fingers < 5)
    length = length_m.to(distance_m.dtype)[:, None]
    score = (0.5 + 0.5 * (1.0 - angle_rad / math.pi)) * length / (length + distance_m)
    usable = mask & torch.isfinite(score) & (distance_m >= 0.0)
    index = fingers.clamp(0, 4)
    zeros = torch.zeros((n, 5), device=distance_m.device, dtype=distance_m.dtype)
    count = zeros.clone().scatter_add_(1, index, mask.to(zeros.dtype))
    total = zeros.clone().scatter_add_(1, index, torch.where(usable, score, torch.zeros_like(score)))
    present = count > 0
    rows = count.clamp_min(1.0)
    quality = torch.where(present, total / rows, zeros)
    mean_distance = zeros.clone().scatter_add_(1, index, torch.where(mask, distance_m, torch.zeros_like(distance_m))) / rows
    mean_angle = zeros.clone().scatter_add_(1, index, torch.where(mask, angle_rad, torch.zeros_like(angle_rad))) / rows
    worst = torch.where(present, quality, torch.full_like(quality, torch.inf)).amin(-1)
    h = torch.where(present.sum(-1) >= 2, worst, torch.zeros_like(worst))
    return (h, quality, present, torch.where(present, mean_distance, torch.full_like(mean_distance, torch.inf)),
            torch.where(present, mean_angle, zeros))


def side_aware_distance(distance_m, signed_m):
    """Side-aware N's per-row distance ``D_r = d_r + SIDE_WEIGHT max(0, -sigma_r)`` (MERGE_SPEC.md change 1a): exactly
    d_r with the patch in front of the reference face, d_r + 2 |sigma_r| behind it. A non-finite sigma gives a
    non-finite D (the row then scores 0 in patch_quality)."""
    return distance_m + SIDE_WEIGHT * torch.clamp(-signed_m, min=0.0)


def finger_row_means(values, fingers, used):
    """Per finger (N, 5): the mean of ``values`` (N, W) over the finger's used rows, +inf outside the fixed set
    (patch_quality's d_f rule, for any per-row quantity)."""
    mask = used.bool() & (fingers >= 0) & (fingers < 5)
    index = fingers.clamp(0, 4)
    zeros = torch.zeros((values.shape[0], 5), device=values.device, dtype=values.dtype)
    count = zeros.clone().scatter_add_(1, index, mask.to(zeros.dtype))
    total = zeros.clone().scatter_add_(1, index, torch.where(mask, values, torch.zeros_like(values)))
    return torch.where(count > 0, total / count.clamp_min(1.0), torch.full_like(total, torch.inf))


# The kept-endpoint per-target log (KeptEndpointLog; K11's, N's values): one value per target and logger update,
# averaged over the K episodes (kept scope, covered target) that ENDED since the previous update. Per ending: the
# endpoint the ledger settled (the value held from C, or the live one without C; 0 at a failure), the value held from C
# (episodes that reached C), the term's total reward of the episode (its settled increments, the endpoint's included),
# the live h at the ending, which reference finger is the worst (argmin q_f), per reference finger the mean patch
# distance d [mm] and the mean facing angle theta [deg] over its chosen-region rows (finite only), its load bit and its
# measured FORCE-direction angle (where measured; both monitoring only, h reads neither), and whether every reference
# finger's facing angle is below 90 deg. Fingers outside the target's reference set are skipped (count 0).
# exp/side-lift-20261115 adds, per reference finger: with the side-aware distance only, the mean signed offset sigma [mm]
# over its region rows and whether it is below -SIDE_BEHIND_M (behind the reference face); wherever the tracker measures
# reference sides (AdjustOnTable, every arm: tracker.current_reference_side_loads), whether the finger is side-realized,
# plus per ending two side-realized reference fingers (k_side_c2) and a reference finger loaded on the wrong side
# (wrong-side load >= the threshold and >= its matched load) - the side branch's tags.
KEPT_LOG_FIELDS = ("k_ending_value", "k_value_at_c", "k_episode_credit", "k_worst_score",
                   *(f"k_worst_is_{finger}" for finger in FINGERS),
                   *(f"k_{finger}_{name}" for name in ("distance_mm", "loaded", "angle_deg", "force_angle_deg")
                     for finger in FINGERS),
                   "k_all_fingers_within_90deg",
                   *(f"k_{finger}_{name}" for name in ("signed_offset_mm", "behind_5mm", "side_realized")
                     for finger in FINGERS),
                   "k_side_c2", "k_wrong_side_loaded")
# Totals rather than means (pooled over the ranks): the K episodes that ended, and the loaded reference-finger samples
# whose force direction was not a valid measurement while K was live (every control step before and at C; monitoring).
KEPT_LOG_TOTALS = ("k_episodes", "k_invalid_measurements")


class KeptEndpointLog:
    """K11's per-target episode log on the device: [sum, count] per (target, field) - each field with its own count -
    and two totals per target, drained once per logger update (one host copy) into the logger's [sum, count] pairs
    (core/rl/episode_metrics.local_episode_totals), which the distributed logger pools over the ranks exactly. A field
    without a counted ending in the update is skipped (no tag). Totals are reported for every logged target with the
    count 1 / world size, so the pooled value is the sum over the ranks."""

    def __init__(self, target_ids, logged, device="cpu"):
        self.target_ids = [int(t) for t in target_ids]
        self.logged = [bool(x) for x in logged]
        if len(self.logged) != len(self.target_ids):
            raise ValueError("One logged flag per target.")
        shape = (len(self.target_ids), len(KEPT_LOG_FIELDS))
        self.sums = torch.zeros(shape, dtype=torch.float64, device=device)
        self.counts = torch.zeros_like(self.sums)
        self.totals = torch.zeros((len(self.target_ids), len(KEPT_LOG_TOTALS)), dtype=torch.float64, device=device)

    def add(self, slots, values, counted) -> None:
        """Endings of a step: ``slots`` (N,) table rows, ``values`` / ``counted`` (N, len(KEPT_LOG_FIELDS)); rows with
        nothing counted add nothing (no host synchronisation)."""
        counted = counted.bool()
        values = torch.where(counted, values.to(self.sums.dtype), torch.zeros_like(values, dtype=self.sums.dtype))
        self.sums.index_add_(0, slots, values)
        self.counts.index_add_(0, slots, counted.to(self.counts.dtype))

    def add_totals(self, slots, values) -> None:
        self.totals.index_add_(0, slots, values.to(self.totals.dtype))

    def clear(self) -> None:
        self.sums.zero_()
        self.counts.zero_()
        self.totals.zero_()

    def drain(self) -> dict[str, list[float]]:
        sums, counts, totals = (value.cpu().tolist() for value in (self.sums, self.counts, self.totals))
        self.clear()
        world = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world = torch.distributed.get_world_size()
        result = {}
        for slot, target in enumerate(self.target_ids):
            if not self.logged[slot]:
                continue
            prefix = f"Metrics/target/{target}/"
            for name, total, count in zip(KEPT_LOG_FIELDS, sums[slot], counts[slot]):
                if count > 0:
                    result[prefix + name] = [total, count]
            for name, total in zip(KEPT_LOG_TOTALS, totals[slot]):
                result[prefix + name] = [total, 1.0 / world]
        return result


class RetainedAuxiliaryCredit:
    """K11's ledger: unclipped ``gamma A(next) - A(previous)`` whose endpoint is KEPT at every non-failure ending (the
    success, a time-out) and 0 at a native failure ending, a failure taking precedence over a
    simultaneous success - the ending semantics of the pose / hand ledger (potential.AbsolutePotentialCredit.settle),
    without its [0, upper bound] clamp (A_K = 4 h - 2 U may be negative)."""

    def __init__(self, n, device="cpu", discount=DISCOUNT, dtype=torch.float32):
        if not math.isfinite(discount) or not 0 < discount <= 1:
            raise ValueError("Invalid discount.")
        self.discount = discount
        self.previous = torch.zeros(n, device=device, dtype=dtype)
        self.cached = torch.zeros_like(self.previous)
        self.last_step = None

    def reset(self, ids=slice(None)):
        ids = row_index(ids)
        fill_rows(self.previous, ids, 0.0)
        fill_rows(self.cached, ids, 0.0)

    def install(self, ids, value):
        self.previous[ids] = value
        fill_rows(self.cached, row_index(ids), 0.0)

    def settle(self, step, value, terminal, failed):
        if self.last_step == step:
            return self.cached
        if self.last_step is not None and step < self.last_step:
            raise ValueError("The auxiliary ledger's step moved backwards.")
        if (value.shape != self.previous.shape or terminal.shape != value.shape or failed.shape != value.shape
                or terminal.dtype != torch.bool or failed.dtype != torch.bool):
            raise ValueError("Auxiliary ledger shape or type mismatch.")
        require(~(failed & ~terminal), ValueError, "A failure must be a terminal transition.")
        endpoint = torch.where(failed, torch.zeros_like(value), value)
        self.cached.copy_(self.discount * endpoint - self.previous)
        self.previous.copy_(endpoint)
        self.last_step = step
        return self.cached


class SignedAuxiliaryCredit:
    """Unclipped ``gamma A(next) - A(previous)`` with ``A = 0`` at every environment ending."""

    def __init__(self, n, device="cpu", discount=DISCOUNT, dtype=torch.float32):
        if not math.isfinite(discount) or not 0 < discount <= 1:
            raise ValueError("Invalid discount.")
        self.discount = discount
        self.previous = torch.zeros(n, device=device, dtype=dtype)
        self.cached = torch.zeros_like(self.previous)
        self.last_step = None

    def reset(self, ids=slice(None)):
        ids = row_index(ids)
        fill_rows(self.previous, ids, 0.0)
        fill_rows(self.cached, ids, 0.0)

    def install(self, ids, value):
        self.previous[ids] = value
        fill_rows(self.cached, ids, 0.0)

    def settle(self, step, value, terminal):
        if self.last_step == step:
            return self.cached
        if self.last_step is not None and step < self.last_step:
            raise ValueError("The auxiliary ledger's step moved backwards.")
        if value.shape != self.previous.shape or terminal.shape != value.shape or terminal.dtype != torch.bool:
            raise ValueError("Auxiliary ledger shape or type mismatch.")
        endpoint = torch.where(terminal, torch.zeros_like(value), value)
        self.cached.copy_(self.discount * endpoint - self.previous)
        self.previous.copy_(endpoint)
        self.last_step = step
        return self.cached


def geometry_arrays(path):
    """Accepted (palmar / side) triangles in body frames, per annotated body."""
    data = json.loads(Path(path).read_text())
    names, triangles, ranges = [], [], []
    for body in data["bodies"]:
        mesh = data["meshes"][body["mesh"]]
        faces = np.asarray(mesh["faces"], dtype=np.int64)
        vertices = np.asarray(mesh["vertices_local"], dtype=np.float32)
        keep = np.isin(mesh["face_labels"], ["palmar", "side"])
        tri = vertices[faces[keep]]
        if not len(tri):
            continue
        names.append(body["body_name"])
        ranges.append((len(triangles), len(tri)))
        triangles.extend(tri.tolist())
    return names, np.asarray(triangles, dtype=np.float32), np.asarray(ranges, dtype=np.int32)


def accepted_triangle_normals(path):
    """The outward unit normals (body frames) of geometry_arrays' triangles, in its order: each face's cooked collision
    polygon plane (the palmar classifier's normals, palmar_contacts.load_annotation_geometry)."""
    data = json.loads(Path(path).read_text())
    normals = []
    for body in data["bodies"]:
        mesh = data["meshes"][body["mesh"]]
        keep = np.isin(mesh["face_labels"], ["palmar", "side"])
        if not keep.any():
            continue
        planes = {int(polygon["id"]): polygon["plane"] for polygon in mesh["polygons"]}
        face = np.asarray([planes[int(i)][:3] for i in mesh["face_polygon_ids"]], dtype=np.float64)[keep]
        length = np.linalg.norm(face, axis=1)
        if not np.isfinite(face).all() or (length < 1.0e-12).any():
            raise ValueError("Invalid cooked collision polygon plane in the accepted geometry.")
        normals.extend((face / length[:, None]).tolist())
    return np.asarray(normals, dtype=np.float32)


def quat_matrix(q):
    """Rotation matrices of xyzw quaternions."""
    x, y, z, w = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(*q.shape[:-1], 3, 3)


def point_triangle_distances(points, tri):
    """CPU reference implementation: every point / triangle pair, faces and edges."""
    p = points[:, None]
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    ab, ac = b - a, c - a
    normal = torch.linalg.cross(ab, ac)
    plane = p - (((p - a) * normal).sum(-1) / (normal * normal).sum(-1))[..., None] * normal
    v = plane - a
    aa, bb, cc = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    ad, cd = (v * ab).sum(-1), (v * ac).sum(-1)
    den = aa * cc - bb * bb
    u, w = (cc * ad - bb * cd) / den, (aa * cd - bb * ad) / den
    inside = (u >= 0) & (w >= 0) & (u + w <= 1)
    distances = [torch.where(inside, ((p - plane) ** 2).sum(-1), torch.inf)]
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = (((p - start) * edge).sum(-1) / (edge * edge).sum(-1)).clamp(0, 1)
        distances.append(((p - (start + t[..., None] * edge)) ** 2).sum(-1))
    return torch.stack(distances).amin(0).sqrt()


class ReferenceDistance:
    """Distance of every reference point of the given table rows to its link's accepted surface (Warp on CUDA). With
    ``length_m`` (the direction-aware recall, AdjustOnTable) the point-normal distance D of the same row and triangle."""

    def __init__(self, geometry_path, device="cpu"):
        names, tri, ranges = geometry_arrays(geometry_path)
        self.body_names = names
        self.device = torch.device(device)
        self.triangles = torch.tensor(tri, device=device)
        self.triangle_normals = torch.tensor(accepted_triangle_normals(geometry_path), device=device)
        if self.triangle_normals.shape != self.triangles.shape[:1] + (3,):
            raise ValueError("Every accepted triangle needs its outward normal.")
        self.ranges = torch.tensor(ranges, device=device, dtype=torch.int32)
        if self.device.type == "cuda":
            import warp as wp

            from .reference_contact_warp import contact_distances, contact_point_normal_distances

            self.wp = wp
            self.kernel = contact_distances
            self.point_normal_kernel = contact_point_normal_distances

    def __call__(self, table, slots, body_poses, object_poses, length_m=None):
        slots = slots.to(torch.int32).contiguous()
        if self.device.type == "cuda":
            wp = self.wp
            out = torch.empty((len(slots), table.points.shape[1]), device=self.device)
            common = [wp.from_torch(table.bodies.to(torch.int32).contiguous(), dtype=wp.int32),
                      wp.from_torch(table.valid.to(torch.int32).contiguous(), dtype=wp.int32),
                      wp.from_torch(body_poses.float().contiguous(), dtype=wp.float32),
                      wp.from_torch(object_poses.float().contiguous(), dtype=wp.float32),
                      wp.from_torch(self.triangles.contiguous(), dtype=wp.vec3)]
            if length_m is None:
                inputs = [wp.from_torch(slots, dtype=wp.int32), wp.from_torch(table.points.contiguous(), dtype=wp.vec3),
                          *common, wp.from_torch(self.ranges, dtype=wp.int32), wp.from_torch(out, dtype=wp.float32)]
                kernel = self.kernel
            else:
                inputs = [wp.from_torch(slots, dtype=wp.int32), wp.from_torch(table.points.contiguous(), dtype=wp.vec3),
                          wp.from_torch(table.normals.contiguous(), dtype=wp.vec3), *common,
                          wp.from_torch(self.triangle_normals.contiguous(), dtype=wp.vec3),
                          wp.from_torch(self.ranges, dtype=wp.int32),
                          wp.from_torch(length_m.float().contiguous(), dtype=wp.float32),
                          wp.from_torch(out, dtype=wp.float32)]
                kernel = self.point_normal_kernel
            wp.launch(kernel, dim=out.shape, inputs=inputs,
                      stream=wp.stream_from_torch(torch.cuda.current_stream(self.device)))
            return out
        n = len(slots)
        out = torch.full((n, table.points.shape[1]), torch.inf, device=self.device)
        rotation = quat_matrix(object_poses[:, 3:])
        for k in range(table.points.shape[1]):
            world = torch.einsum("nij,nj->ni", rotation, table.points[slots.long(), k]) + object_poses[:, :3]
            normal_world = torch.einsum("nij,nj->ni", rotation, table.normals[slots.long(), k])
            for alias in range(2):
                indices = table.bodies[slots.long(), k, alias]
                for body in range(len(self.body_names)):
                    selected = (indices == body) & table.valid[slots.long(), k]
                    pose = body_poses[selected, body]
                    if not len(pose):
                        continue
                    frame = quat_matrix(pose[:, 3:])
                    local = torch.einsum("nji,nj->ni", frame, world[selected] - pose[:, :3])
                    start, count = self.ranges[body].tolist()
                    d = point_triangle_distances(local, self.triangles[start:start + count])
                    if length_m is not None:
                        normal = torch.einsum("nji,nj->ni", frame, normal_world[selected])
                        agreement = normal @ self.triangle_normals[start:start + count].T
                        term = 0.5 * length_m[selected, None] ** 2 * (1.0 + agreement).clamp_min(0.0)
                        d = (d.square() + term).sqrt()
                    out[selected, k] = torch.minimum(out[selected, k], d.amin(-1))
        return out


class ReferencePatches:
    """N's offline hand patches (reference_contact_patches.json, built by reference_patches.py at the reference grasp)
    laid out on the ReferenceTable's rows: ``used`` (T, W) the rows of each finger's chosen region, ``body`` (T, W) their
    hand body (an index of the geometry bodies, -1 elsewhere), ``facing`` (T, W, 3) their calibrated facing direction
    h*_r (unit, body frame; 0 elsewhere), ``spans`` (T, W, 2) the region patch's [start, count] in ``indices`` (global
    triangle ids of ReferenceDistance.triangles; the rows of one region share one span) and ``padded`` (T, W, P) the
    same ids padded with -1 (the CPU path). Refused unless the payload was built for this table (``table_sha256``: the
    sha256 of the TargetSet reference table ``table`` was read from) and geometry at this radius, every fingertip row's
    body is its pad and every validated reference finger keeps exactly one region."""

    def __init__(self, payload: dict, table: ReferenceTable, body_names, ranges, device="cpu", *, table_sha256: str):
        if payload.get("schema") != PATCH_SCHEMA:
            raise ValueError("Unsupported reference patch table.")
        if payload["table_sha256"] != table_sha256 or payload["geometry_sha256"] != _sha256(ANNOTATION_PATH):
            raise ValueError("The reference patches were built for another reference table or palmar geometry.")
        if float(payload["patch_radius_m"]) != PATCH_RADIUS_M or float(payload["tie_tolerance_m"]) != PATCH_TIE_TOLERANCE_M:
            raise ValueError("The reference patches were built with another radius or tie tolerance.")
        entries = {int(entry["target_id"]): entry for entry in payload["targets"]}
        ids = table.target_ids.tolist()
        if len(entries) != len(payload["targets"]) or set(ids) - set(entries):
            raise ValueError("The reference patches cover other targets than the reference table.")
        # The file covers the whole table (its digest, table_sha256); the patches of the table's rows are held (the
        # run's targets, ReferenceTable(target_ids=...)).
        entries = {target: entries[target] for target in ids}
        names = list(body_names)
        ranges = torch.as_tensor(ranges).tolist()
        shape = tuple(table.fingers.shape)
        used = torch.zeros(shape, dtype=torch.bool)
        body = torch.full(shape, -1, dtype=torch.long)
        facing = torch.zeros((*shape, 3), dtype=torch.float32)
        spans = torch.zeros((*shape, 2), dtype=torch.int32)
        indices, patches = [], []
        self.rows_unused = {}
        for i, target in enumerate(ids):
            entry = entries[target]
            rows = {int(row["row"]): row for row in entry["rows"]}
            validated = {j for j in range(shape[1]) if bool(table.valid[i, j])}
            if set(rows) != validated:
                raise ValueError(f"{target}: the patch rows are not the table's validated rows.")
            if any(row["link"].endswith("_DP") and row["body"] != row["link"][:-3] + "_elastomer" for row in rows.values()):
                raise ValueError(f"{target}: a fingertip row is not on its elastomer pad.")
            fingers = set()
            for finger in entry["fingers"]:
                f = int(finger["finger"])
                b = names.index(finger["body"])
                start, count = ranges[b]
                local = [int(k) for k in finger["patch"]]
                if f in fingers or not local or min(local) < 0 or max(local) >= count or len(set(local)) != len(local):
                    raise ValueError(f"{target}: malformed region of finger {f}.")
                fingers.add(f)
                span = (len(indices), len(local))
                indices.extend(start + k for k in local)
                patches.append([start + k for k in local])
                if not finger["rows_used"]:
                    raise ValueError(f"{target}: finger {f} keeps no row.")
                for j in finger["rows_used"]:
                    row = rows[int(j)]
                    if row["body"] != finger["body"] or int(row["finger"]) != f or int(table.fingers[i, j]) != f:
                        raise ValueError(f"{target} row {j}: its region's body or finger differs.")
                    direction = torch.tensor(row["facing_body"], dtype=torch.float64)
                    if direction.shape != (3,) or not torch.isfinite(direction).all() or abs(direction.norm() - 1) > 1e-6:
                        raise ValueError(f"{target} row {j}: the facing direction is not a finite unit vector.")
                    used[i, j], body[i, j], facing[i, j] = True, b, direction.float()
                    spans[i, j] = torch.tensor(span, dtype=torch.int32)
            if fingers != {f for f in range(5) if bool(table.finger_mask[i, f])}:
                raise ValueError(f"{target}: the patch regions are not one per validated reference finger.")
            self.rows_unused[target] = sum(len(finger["rows_unused"]) for finger in entry["fingers"])
        width = max(1, max((len(p) for p in patches), default=1))
        padded = torch.full((*shape, width), -1, dtype=torch.int32)
        for i in range(shape[0]):
            for j in range(shape[1]):
                if used[i, j]:
                    start, count = spans[i, j].tolist()
                    padded[i, j, :count] = torch.tensor(indices[start:start + count], dtype=torch.int32)
        self.used, self.body, self.spans = used.to(device), body.to(device), spans.to(device)
        self.facing = facing.to(device)
        self.indices = torch.tensor(indices, dtype=torch.int32, device=device)
        self.padded = padded.to(device)


def point_triangle_distance_pairs(p, a, b, c):
    """Distance of each point to its own triangle (broadcast over the leading dimensions): the plane projection where
    it falls inside, else the nearest edge point - point_triangle_distances' arithmetic, elementwise."""
    ab, ac = b - a, c - a
    normal = torch.linalg.cross(ab, ac)
    plane = p - (((p - a) * normal).sum(-1) / (normal * normal).sum(-1))[..., None] * normal
    v = plane - a
    aa, bb, cc = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    ad, cd = (v * ab).sum(-1), (v * ac).sum(-1)
    den = aa * cc - bb * bb
    u, w = (cc * ad - bb * cd) / den, (aa * cd - bb * ad) / den
    inside = (u >= 0) & (w >= 0) & (u + w <= 1)
    best = torch.where(inside, ((p - plane) ** 2).sum(-1), torch.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = (((p - start) * edge).sum(-1) / (edge * edge).sum(-1)).clamp(0, 1)
        best = torch.minimum(best, ((p - (start + t[..., None] * edge)) ** 2).sum(-1))
    return best.sqrt()


def point_triangle_closest_pairs(p, a, b, c):
    """The closest point of each point's own triangle: point_triangle_distance_pairs' candidates (the plane projection
    where it falls inside, else the nearest edge point), returned as points (broadcast shape (..., 3))."""
    ab, ac = b - a, c - a
    normal = torch.linalg.cross(ab, ac)
    plane = p - (((p - a) * normal).sum(-1) / (normal * normal).sum(-1))[..., None] * normal
    v = plane - a
    aa, bb, cc = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    ad, cd = (v * ab).sum(-1), (v * ac).sum(-1)
    den = aa * cc - bb * bb
    u, w = (cc * ad - bb * cd) / den, (aa * cd - bb * ad) / den
    inside = (u >= 0) & (w >= 0) & (u + w <= 1)
    best = torch.where(inside, ((p - plane) ** 2).sum(-1), torch.inf)
    point = plane
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = (((p - start) * edge).sum(-1) / (edge * edge).sum(-1)).clamp(0, 1)
        candidate = start + t[..., None] * edge
        distance = ((p - candidate) ** 2).sum(-1)
        closer = distance < best
        best = torch.where(closer, distance, best)
        point = torch.where(closer[..., None], candidate, point)
    return point


def patch_distance_angles_torch(table, patches, triangles, slots, body_poses, object_poses, signed=False, active=None):
    """CPU path of ReferencePatchScore: (d (n, W) [m], theta (n, W) [rad]) of every used row of the given table rows -
    d the distance from the object point to the region patch, theta the angle between the row's calibrated facing
    direction (body frame) and the reversed object normal brought into the body frame; unused rows d = +inf, theta = 0.
    ``signed``: also sigma (n, W) [m] = (x* - p_r) . n_r with x* the patch point realising d (the first triangle at the
    minimum; side-aware N), 0 for unused rows. ``active`` (n,) bool (default every row): K's traversal mask
    (reference_contact_warp.kept_patch_distance_angles; stages/adjustontable/reference_guidance.py's torch reference) -
    an inactive row reads every table row as unused (+inf, 0, 0)."""
    s = slots.long()
    n = len(s)
    rotation = quat_matrix(object_poses[:, 3:])
    points = torch.einsum("nij,nwj->nwi", rotation, table.points[s]) + object_poses[:, None, :3]
    normals = torch.einsum("nij,nwj->nwi", rotation, table.normals[s])
    pose = body_poses[torch.arange(n, device=s.device)[:, None], patches.body[s].clamp_min(0)]
    frame = quat_matrix(pose[..., 3:])
    local = torch.einsum("nwji,nwj->nwi", frame, points - pose[..., :3])
    reversed_normal = -torch.einsum("nwji,nwj->nwi", frame, normals)
    index = patches.padded[s].long()
    present = index >= 0
    tri = triangles[index.clamp_min(0)]
    d = point_triangle_distance_pairs(local[..., None, :], tri[..., 0, :], tri[..., 1, :], tri[..., 2, :])
    masked = torch.where(present, d, torch.inf)
    best = masked.amin(-1)
    facing = patches.facing[s]
    # atan2(|a x b|, a . b): accurate near 0 and pi (the kernel's rule).
    angle = torch.atan2(torch.linalg.cross(facing, reversed_normal).norm(dim=-1), (facing * reversed_normal).sum(-1))
    used = patches.used[s]
    if active is not None:
        used = used & active.bool()[:, None]
    result = (torch.where(used, best, torch.inf), torch.where(used, angle, torch.zeros_like(angle)))
    if not signed:
        return result
    # The closest point of the first triangle at the minimum (the kernel keeps the first strict improvement).
    first = masked.argmin(-1, keepdim=True)
    chosen = tri.gather(-3, first[..., None, None].expand(*first.shape, 3, 3)).squeeze(-3)
    nearest = point_triangle_closest_pairs(local, chosen[..., 0, :], chosen[..., 1, :], chosen[..., 2, :])
    sigma = ((nearest - local) * -reversed_normal).sum(-1)
    return (*result, torch.where(used, sigma, torch.zeros_like(sigma)))


def patch_distance_angles_warp(table, patches, triangles, slots, body_poses, object_poses, signed=False):
    """ReferencePatchScore's Warp kernel (reference_contact_warp.contact_patch_distance_angles: one thread per
    environment and table row) on the tensors' device (CUDA in training; CPU in the tests). ``signed``: also the
    kernel's sigma (patch_distance_angles_torch)."""
    import warp as wp

    from .reference_contact_warp import contact_patch_distance_angles

    device = body_poses.device
    shape = (len(slots), table.points.shape[1])
    distance = torch.empty(shape, device=device)
    angle = torch.empty(shape, device=device)
    sigma = torch.empty(shape, device=device)
    inputs = [wp.from_torch(slots.to(torch.int32).contiguous(), dtype=wp.int32),
              wp.from_torch(table.points.contiguous(), dtype=wp.vec3),
              wp.from_torch(table.normals.contiguous(), dtype=wp.vec3),
              wp.from_torch(patches.body.to(torch.int32).contiguous(), dtype=wp.int32),
              wp.from_torch(patches.facing.float().contiguous(), dtype=wp.vec3),
              wp.from_torch(patches.spans.contiguous(), dtype=wp.int32),
              wp.from_torch(patches.indices.contiguous(), dtype=wp.int32),
              wp.from_torch(body_poses.float().contiguous(), dtype=wp.float32),
              wp.from_torch(object_poses.float().contiguous(), dtype=wp.float32),
              wp.from_torch(triangles.contiguous(), dtype=wp.vec3),
              wp.from_torch(distance, dtype=wp.float32), wp.from_torch(angle, dtype=wp.float32),
              wp.from_torch(sigma, dtype=wp.float32)]
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None
    wp.launch(contact_patch_distance_angles, dim=shape, inputs=inputs, device=str(device), stream=stream)
    return (distance, angle, sigma) if signed else (distance, angle)


class ReferencePatchScore:
    """N per control step: (d_r, theta_r) of the given table rows against their regions' hand patches and calibrated
    facing directions - the Warp kernel on CUDA, patch_distance_angles_torch on the CPU (same rule); ``signed`` adds
    side-aware N's sigma_r (one launch either way)."""

    def __init__(self, distance: ReferenceDistance, patches: ReferencePatches):
        self.device = distance.device
        self.triangles = distance.triangles
        self.patches = patches

    def __call__(self, table, slots, body_poses, object_poses, signed=False):
        run = patch_distance_angles_warp if self.device.type == "cuda" else patch_distance_angles_torch
        return run(table, self.patches, self.triangles, slots, body_poses, object_poses, signed=signed)


def read_reference_patches(target_set_path) -> tuple[dict, str]:
    """(payload, sha256 of its bytes) of a TargetSet's hand-patch table (PATCH_KIND); its header binds it to the set.
    A set without one refuses here (the table is built offline: reference_patches.py --target-set <name>)."""
    from ..targets.derived_inputs import read_assembled
    from ..targets.target_set import load

    target_set = load(target_set_path)
    _, data = read_assembled(target_set.derived_path(PATCH_KIND), PATCH_KIND, target_set=target_set.digest)
    payload = json.loads(data)
    if payload.get("provenance", {}).get("target_set_digest") != target_set.digest:
        raise ValueError("The hand-patch table was built for another TargetSet.")
    return payload, hashlib.sha256(data).hexdigest()


def load_reference_patches(table: ReferenceTable, distance: ReferenceDistance, table_sha256: str, target_set_path,
                           device="cpu") -> ReferencePatches:
    """The TargetSet's patch table (read_reference_patches) on ``table``'s rows and ``distance``'s geometry;
    ``table_sha256`` the sha256 of the same set's reference table ``table`` was read from (read_reference_table) - the
    patch table must have been built from exactly that table."""
    payload, _ = read_reference_patches(target_set_path)
    return ReferencePatches(payload, table, distance.body_names, distance.ranges.cpu(), device, table_sha256=table_sha256)


class ReferenceContactGuidance(ManagerTermBase):
    """Reward term ``reference_contact_auxiliary`` (weight 1): the reference-contact potential's settled increment."""

    # exp/side-lift-20261115: N's row distance (params["guidance_distance"]) and where the recall still applies in the
    # kept-endpoint scopes (params["kept_endpoint_stages"]); the defaults are the guidance before (module docstring).
    guidance_distance = "unsigned"
    kept_endpoint_stages = KEPT_ENDPOINT_STAGES[0]

    def __init__(self, cfg: RewardTermCfg, env) -> None:
        super().__init__(cfg, env)
        if float(cfg.weight) != 1.0:
            raise ValueError("reference_contact_auxiliary must have weight 1 (the term returns the increment / dt).")
        self.guidance_distance = guidance_distance_of(cfg.params)
        self.kept_endpoint_stages = kept_endpoint_stages_of(cfg.params)
        target_set_path = env.cfg.events.reset_scene.params["target_set_path"]
        payload, self.table_sha256 = read_reference_table(target_set_path)
        self.geometry_sha256 = _sha256(ANNOTATION_PATH)
        if self.geometry_sha256 != payload["geometry_sha256"]:
            raise ValueError("The palmar contact geometry differs from the one the reference table was validated on.")
        self.validation = payload["validation"]
        self.distance = ReferenceDistance(ANNOTATION_PATH, env.device)
        selected_ids = tuple(env.cfg.events.reset_scene.params["selected_target_ids"])
        # The run's targets' rows (each must have one).
        self.table = ReferenceTable(payload, self.distance.body_names, env.device, target_ids=selected_ids)
        selected = torch.as_tensor(list(selected_ids), dtype=torch.long, device=env.device)
        self.tracker = get_task_state(env)
        self.scope = cfg.params.get("scope")
        if self.scope not in SCOPES or self.scope != self.tracker.reference_contact_scope_name():
            raise ValueError(f"The reference-contact scope {self.scope!r} is not this stage's "
                             f"({self.tracker.reference_contact_scope_name()!r}).")
        robot_bodies = list(self.tracker._robot.body_names)
        self._fixed_body_ids = torch.tensor([robot_bodies.index(name) for name in self.distance.body_names],
                                            dtype=torch.long, device=env.device)
        if self.kept_scope:
            # N: the offline hand patches (per-target tables in a plain object - never walked by the codec).
            self.patches = load_reference_patches(self.table, self.distance, self.table_sha256, target_set_path,
                                                  env.device)
            self.patch_score = ReferencePatchScore(self.distance, self.patches)
        self._init_runtime(env.num_envs, env.device, logged_targets=selected)
        if getattr(self.tracker, "reference_contact_guidance", None) is not None:
            raise RuntimeError("The reference contact guidance is installed twice.")
        self.tracker.reference_contact_guidance = self

    def _init_runtime(self, n, device, logged_targets=None) -> None:
        """The ledgers, K11's certificate hold, the diagnostics and K11's per-target log. They live in plain objects: a
        continuation restore installs the restored state's values instead of restoring them (and the pool stores no
        frame from C on, so no held value ever exists in a snapshot), so no continuation snapshot binds them and the
        codec's per-environment walk (state_codec.unclassified_tensors) never sees them. ``logged_targets``: the run's
        selected target ids (K's per-target totals are reported for the covered ones; default every table target)."""
        self.credit = SignedAuxiliaryCredit(n, device, DISCOUNT)
        self.endpoint_credit = RetainedAuxiliaryCredit(n, device, DISCOUNT)
        flags = torch.zeros(n, dtype=torch.bool, device=device)
        values = torch.zeros(n, device=device)
        # K11: whether C has fixed the episode's value and the value sampled at C's boundary.
        self.hold = SimpleNamespace(latched=flags.clone(), value=values.clone())
        # recall / active: the recall's Q and where it applies; episode_credit: the term's settled reward of the running
        # episode (both ledgers; K11's log reports it at the ending).
        self.diagnostics = SimpleNamespace(recall=values.clone(), active=flags.clone(), episode_credit=values.clone())
        ids = self.table.target_ids.tolist()
        logged = set(ids if logged_targets is None else torch.as_tensor(logged_targets).tolist())
        self.kept_log = KeptEndpointLog(ids, [t in logged and c for t, c in zip(ids, self.table.covered.tolist())],
                                        device)

    @property
    def kept_scope(self) -> bool:
        """K11: this term's frozen stage >= 11 episodes take K (AdjustOnTable's scope; Contact's never)."""
        return self.scope in KEPT_ENDPOINT_SCOPES

    def _potentials(self, ids):
        """(recall A, live A_K, K episodes, C published, details) of these environments at the latest physics state: the
        recall's 2 (Q - U) where it applies (Contact; AdjustOnTable's frozen stages 8.1-10), N's live 4 h - 2 U where K
        applies (the frozen stage >= 11 of covered targets), before any hold; each kernel runs for its own environments
        only (the recall's Q is 0 in ``diagnostics.recall`` where K applies). ``details``: the table rows and N's
        per-finger values (h, q, mean patch distance and facing angle, F) with the load bit and the measured force angle
        (monitoring only), and with the side-aware distance the mean signed offset sigma_f (else None).
        exp/side-lift-20261115: kept_endpoint_stages "frozen_stage_8.1_through_13" makes every guided episode a K
        episode (AdjustOnTable: the frozen stages 8.1-13; C, from the tracker, still only from
        stage 11); side-aware N scores each row with D_r = d_r + 2 max(0, -sigma_r) in place of d_r
        (side_aware_distance)."""
        tracker = self.tracker
        n = len(ids)
        slots, covered = self.table.slots(tracker.episode_goal_index[ids])
        active, preview_value, tolerance = tracker.reference_contact_scope(ids)
        kept = torch.zeros(n, dtype=torch.bool, device=self.device)
        certified = torch.zeros_like(kept)
        if self.kept_scope:
            kept, certified = tracker.reference_contact_endpoint_scope(ids)
            kept = kept & active
        guided = active & covered
        recall = torch.zeros(n, device=self.device)
        if self.kept_scope and self.kept_endpoint_stages == "frozen_stage_8.1_through_13":
            kept = kept | active
        kept = guided & kept
        worst = torch.zeros_like(recall)
        quality = torch.zeros(n, 5, device=self.device)
        theta = torch.zeros_like(quality)
        force_theta = torch.zeros_like(quality)
        distance_f = torch.full_like(quality, torch.inf)
        present = torch.zeros(n, 5, dtype=torch.bool, device=self.device)
        measured = torch.zeros_like(present)
        loaded_f = torch.zeros_like(present)
        side_aware = self.guidance_distance == "side_aware_v1"
        signed_f = torch.full_like(quality, torch.inf) if side_aware else None
        selected = torch.nonzero(guided & ~kept, as_tuple=False).flatten()
        if len(selected):
            env_ids = ids[selected]
            body = tracker._robot.data.body_link_pose_w.torch[env_ids].index_select(1, self._fixed_body_ids)
            obj = tracker._asset.data.root_link_pose_w.torch[env_ids]
            rows = slots[selected]
            length = tolerance[selected].float()
            loaded = tracker.current_contact_signature[env_ids].bool()
            if self.scope in DIRECTION_SCOPES:
                # The direction-aware recall Q_new (SPEC section 7): point-normal distance, load factor weighted by
                # the finger's direction score; the length l stays the recall's own (the episode palm tolerance).
                distance = self.distance(self.table, rows, body, obj, length_m=length)
                scores = tracker.current_direction_score[env_ids]
                score_valid = tracker.current_direction_valid[env_ids]
                recall[selected] = direction_reference_recall(
                    distance, self.table.fingers[rows], self.table.valid[rows], loaded, scores, score_valid,
                    length.to(distance.dtype))
            else:
                distance = self.distance(self.table, rows, body, obj)
                recall[selected] = reference_recall(distance, self.table.fingers[rows], self.table.valid[rows], loaded,
                                                    length.to(distance.dtype))
        if self.kept_scope:
            selected = torch.nonzero(kept, as_tuple=False).flatten()
            if len(selected):
                env_ids = ids[selected]
                body = tracker._robot.data.body_link_pose_w.torch[env_ids].index_select(1, self._fixed_body_ids)
                obj = tracker._asset.data.root_link_pose_w.torch[env_ids]
                rows = slots[selected]
                length = tolerance[selected].float()
                fingers, used = self.table.fingers[rows], self.patches.used[rows]
                # N: geometry only - each chosen-region row's patch distance and facing angle (side-aware: and its
                # signed offset, from the same closest patch point; one kernel launch either way).
                if side_aware:
                    d_rows, theta_rows, sigma_rows = self.patch_score(self.table, rows, body, obj, signed=True)
                    h, q, mask, _, angle = patch_quality(side_aware_distance(d_rows, sigma_rows), theta_rows, fingers,
                                                         used, length.to(d_rows.dtype))
                    d_f = finger_row_means(d_rows, fingers, used)
                    signed_f[selected] = finger_row_means(sigma_rows, fingers, used).float()
                else:
                    d_rows, theta_rows = self.patch_score(self.table, rows, body, obj)
                    h, q, mask, d_f, angle = patch_quality(d_rows, theta_rows, fingers, used, length.to(d_rows.dtype))
                # Monitoring only (h reads neither): the load bit and the measured force-direction angle.
                loaded = tracker.current_contact_signature[env_ids].bool()
                _, force, ok = direction_factor(loaded, tracker.current_direction_score[env_ids],
                                                tracker.current_direction_valid[env_ids])
                worst[selected], quality[selected] = h.to(worst.dtype), q.float()
                distance_f[selected], theta[selected], force_theta[selected] = d_f.float(), angle.float(), force.float()
                present[selected], measured[selected], loaded_f[selected] = mask, ok & mask, loaded & mask
        preview = preview_value.to(recall.dtype)
        recall_value = torch.where(guided & ~kept, REFERENCE_WEIGHT * (recall - preview), torch.zeros_like(recall))
        live = torch.where(kept, KEPT_WEIGHT * worst - KEPT_PREVIEW_WEIGHT * preview, torch.zeros_like(worst))
        self.diagnostics.recall[ids] = recall
        self.diagnostics.active[ids] = guided & ~kept
        details = SimpleNamespace(slots=slots, h=worst, quality=quality, distance=distance_f, theta=theta,
                                  force_theta=force_theta, present=present, measured=measured, loaded=loaded_f,
                                  signed=signed_f)
        return recall_value, live, kept, certified & kept, details

    def value(self, ids=None) -> torch.Tensor:
        """The auxiliary potential of these environments (all by default) at the latest physics state: the recall's A
        where it applies, K11's LIVE A_K at the frozen stage >= 11 (the reward settles the value held from C instead)."""
        if ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).flatten()
        recall_value, live, _, _, _ = self._potentials(ids)
        return recall_value + live

    def __call__(self, env, scope: str | None = None, guidance_distance: str | None = None,
                 kept_endpoint_stages: str | None = None) -> torch.Tensor:
        # The reward manager passes every key of params (IsaacLab refuses a params key the call does not name; the side
        # branch's 7dde2b4); the constructor already matched params["scope"] to the stage and read the other two.
        self.tracker.sync_latest()
        step = int(env.common_step_counter)
        dones = env.termination_manager.dones
        ids = torch.arange(self.num_envs, device=self.device)
        recall_value, live, kept, certified, details = self._potentials(ids)
        increment = self.credit.settle(step, recall_value, dones)
        if not self.kept_scope:
            return increment / env.step_dt
        # K11. The C hold: ``certified`` is lift.LiftState.certified, which the boundary's physics tick set before this
        # term ran (tracker.sync_latest) - at the control step whose boundary publishes C the hold samples this step's
        # live value, and from the next step on the endpoint is that value. Once per control step (a repeated call in
        # the same step neither latches, logs nor pays again: both ledgers return their cached increment).
        fresh = self.endpoint_credit.last_step != step
        hold = self.hold
        if fresh:
            before = hold.latched.clone()
            newly = kept & certified & ~before
            hold.value.copy_(torch.where(newly, live, hold.value))
            hold.latched |= newly
        endpoint = torch.where(hold.latched, hold.value, live)
        failed = failure_terminations(env)
        kept_increment = self.endpoint_credit.settle(step, endpoint, dones, failed)
        total = increment + kept_increment
        if fresh:
            self.diagnostics.episode_credit += total
            # The per-target log reads the PPO training lanes only: the noise-free smoothness lanes
            # (core/rl/smoothness_lanes.py) feed no episode metric.
            logged = training_lanes(env)
            self._log_step(kept & ~before & logged, kept & dones & logged, details)
        return total / env.step_dt

    def _log_step(self, live_phase, ended, details) -> None:
        """The kept-endpoint per-target log of one control step: the loaded reference fingers whose force direction was
        not a valid measurement while K was live (every step before and at C; monitoring), and every K episode that ends
        at this step (before the reset)."""
        log, present, loaded, measured = self.kept_log, details.present, details.loaded, details.measured
        slots = details.slots
        invalid = (live_phase[:, None] & present & loaded & ~measured).sum(-1)
        log.add_totals(slots, torch.stack((ended.to(invalid.dtype), invalid), -1))
        right = math.pi / 2.0
        worst = torch.where(present, details.quality, torch.full_like(details.quality, torch.inf)).argmin(-1)
        is_worst = torch.nn.functional.one_hot(worst, 5).bool() & present
        within = (~present | (details.theta < right)).all(-1)
        e = ended[:, None]
        nothing = torch.zeros_like(present)
        # Side-aware N's signed offset per reference finger (with that distance only).
        signed = getattr(details, "signed", None)
        if signed is None:
            offset, behind, offset_counted = torch.zeros_like(details.distance), nothing, nothing
        else:
            finite = torch.isfinite(signed)
            offset = torch.where(finite, signed, torch.zeros_like(signed))
            behind, offset_counted = finite & (signed < -SIDE_BEHIND_M), e & present & finite
        # The witnesses' reference sides of the latest tick (the tracker's measurement; none where it measures none).
        sides = getattr(self.tracker, "current_reference_side_loads", None)
        if sides is None:
            realized, wrong, side_ended = nothing, nothing, torch.zeros_like(ended)
        else:
            realized, wrong = (value.bool() & present for value in sides)
            side_ended = ended
        values = torch.cat((
            torch.stack((self.endpoint_credit.previous, self.hold.value, self.diagnostics.episode_credit, details.h), -1),
            is_worst.float(), 1000.0 * details.distance, loaded.float(), torch.rad2deg(details.theta),
            torch.rad2deg(details.force_theta), within.float()[:, None], 1000.0 * offset, behind.float(),
            realized.float(), torch.stack(((realized.sum(-1) >= 2).float(), wrong.any(-1).float()), -1)), -1)
        counted = torch.cat((
            torch.stack((ended, ended & self.hold.latched, ended, ended), -1),
            e & present, e & present & torch.isfinite(details.distance), e & present,
            e & present & torch.isfinite(details.theta), e & present & measured, e, offset_counted, offset_counted,
            side_ended[:, None] & present, torch.stack((side_ended, side_ended), -1)), -1)
        log.add(slots, values, counted)

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.credit.reset(ids)
        self.endpoint_credit.reset(ids)
        ids = row_index(ids)
        fill_rows(self.hold.latched, ids, False)
        fill_rows(self.hold.value, ids, 0.0)
        fill_rows(self.diagnostics.episode_credit, ids, 0.0)

    def install(self, ids, gate: torch.Tensor) -> None:
        """After a continuation restore (physics forward, target binding and the native baseline): the restored state's
        recall A where the native progress is supported, else 0 (unchanged); K11's recomputed current A_K, ungated (a
        silently zeroed baseline would pay A_K as a restore bonus; pool records pass the native gate anyway - every one
        of its inputs is a stored column of a state that passed it at capture), and no held value (pre-C snapshots)."""
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).flatten()
        recall_value, live, _, _, _ = self._potentials(ids)
        self.credit.install(ids, torch.where(gate, recall_value, torch.zeros_like(recall_value)))
        if self.kept_scope:
            self.hold.latched[ids] = False
            self.hold.value[ids] = 0.0
            self.endpoint_credit.install(ids, live)


def reference_contact_contract(env) -> dict | None:
    """The guidance as the checkpoint records it, from the configuration and the table / geometry files, or None when the
    stage does not configure it (the term checks the target set against the table at construction)."""
    rewards = getattr(env.cfg, "rewards", None)
    term = getattr(rewards, TERM_NAME, None) if rewards is not None else None
    if term is None:
        return None
    func = term.func if isinstance(term.func, type) else type(term.func)
    if func is not ReferenceContactGuidance or float(term.weight) != 1.0 or term.params.get("scope") not in SCOPES:
        raise ValueError("reference_contact_auxiliary must be the ReferenceContactGuidance term at weight 1 with a scope.")
    recall_stages = recall_stages_of(term.params)
    kept_rule = kept_endpoint_rule(term.params)
    payload, table_sha256 = read_reference_table(env.cfg.events.reset_scene.params["target_set_path"])
    names, _, _ = geometry_arrays(ANNOTATION_PATH)
    table = ReferenceTable(payload, names)
    contract = {"kind": "reference_contact_recall_potential", "table_sha256": table_sha256,
                "geometry_sha256": _sha256(ANNOTATION_PATH), "target_set": payload["target_set"],
                "validation": payload["validation"],
                "covered_targets": [t for t, c in zip(table.target_ids.tolist(), table.covered.tolist()) if c],
                "kernel": "mean_reference_fingers[(0.5+0.5*possession_contact_f)/(1+min_point_distance_f/palm_position_tolerance)]",
                "distance": "exact_accepted_triangle_distance; DP_union_elastomer; object_points_already_scaled",
                "reference_weight": REFERENCE_WEIGHT, "scope": term.params["scope"],
                "scope_rule": SCOPES[term.params["scope"]],
                "ledger": "signed_unclipped; gamma=discount; terminal_auxiliary=0; reset_baseline=0; restore_baseline=current",
                "gamma": float(DISCOUNT), "weight": 1.0}
    if term.params["scope"] in DIRECTION_SCOPES:
        from ..sensing.reference_direction import DIRECTION_CONTRACT

        contract.update(kernel=DIRECTION_KERNEL, distance=DIRECTION_DISTANCE, direction_score=dict(DIRECTION_CONTRACT))
    if term.params["scope"] in KEPT_ENDPOINT_SCOPES:
        # K11 / N: the recall (kernel, weight, terminal-zero ledger above) covers the configured recall_stages only;
        # elsewhere in the scope the kept endpoint (N's hand-patch guidance - its row score and scope as configured,
        # kept_endpoint_rule -, the run's own TargetSet's patch table recorded by sha256).
        _, patches_sha256 = read_reference_patches(env.cfg.events.reset_scene.params["target_set_path"])
        contract.update(recall_stages=recall_stages,
                        kept_endpoint={**kept_rule, "patches_sha256": patches_sha256})
    return contract


__all__ = ["DIRECTION_SCOPES", "GUIDANCE_DISTANCES", "KEPT_CONTRACT", "KEPT_ENDPOINT_SCOPES", "KEPT_LOG_FIELDS",
           "KEPT_LOG_TOTALS", "KEPT_PRACTICE_RULE", "KEPT_PREVIEW_WEIGHT", "KEPT_SIDE_RULE", "KEPT_WEIGHT",
           "KeptEndpointLog", "PATCH_FILE_NAME", "PATCH_KIND", "PATCH_RADIUS_M", "PATCH_SCHEMA", "PATCH_TIE_TOLERANCE_M",
           "RECALL_STAGES", "read_reference_patches",
           "KEPT_ENDPOINT_RECALL_STAGES", "KEPT_ENDPOINT_STAGES", "REFERENCE_WEIGHT", "SCOPES", "SIDE_BEHIND_M",
           "SIDE_WEIGHT",
           "ReferenceContactGuidance", "ReferenceDistance", "ReferencePatchScore", "ReferencePatches", "ReferenceTable",
           "RetainedAuxiliaryCredit", "SignedAuxiliaryCredit", "TERM_NAME", "accepted_triangle_normals",
           "direction_factor", "direction_reference_recall", "finger_row_means", "guidance_distance_of",
           "kept_endpoint_stages_of",
           "kept_endpoint_rule", "load_reference_patches", "patch_distance_angles_torch", "patch_distance_angles_warp",
           "patch_quality", "point_triangle_closest_pairs", "point_triangle_distance_pairs", "recall_stages_of",
           "reference_contact_contract", "reference_recall", "side_aware_distance"]
