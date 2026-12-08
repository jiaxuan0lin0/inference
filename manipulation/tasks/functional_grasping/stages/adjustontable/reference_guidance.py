"""B3's K score of the lift and strict rows (logs/analysis/fr3_ladder_20261125/PLAN_C_v2.md section 5.4, appendix R2)
and the distal pad node columns, for the best-so-far shaping (best_progress.py; until 11-27 K and the recall 2Q were
potentials on their own ledgers), and B3's recall rows (ReferenceRecall: the best-so-far quantity
``reference_recall_direction``, the user 11-27; layout R, the user 11-29, has no plain recall).

K (B3's N as B3 ran it at stages 11 / 12, ``side_aware_v1``) on the rows whose LadderRow.kept flag is on (the lift and
strict rows). Per row r of the target's chosen hand-patch regions (the TargetSet's derived/reference_contact_patches.json,
v3, 10 mm)::

    D_r = d_r + 2 max(0, -sigma_r)                        (d_r to the region's patch, sigma_r its signed offset)
    s_r = (0.5 + 0.5 (1 - theta_r / pi)) l / (l + D_r)    (a non-finite s_r is 0)
    q_f = mean of s_r over the finger's region rows,   h = min_{f in F} q_f

with l the row's recall length (LadderRow.recall_length_m = ladder.KEPT_LENGTH_M: 2 cm, the user 11-25 - B3 ran 1 cm),
F the target's distinct validated reference fingers (h = 0 with fewer than two). h is a function of the current state at
every control step on the kept rows (no lock at C: the user 11-25, b2). Both launches are masked on the device BEFORE
any per-row work, by the row alone: an environment off the kept rows or of an uncovered target traverses no triangle and
scores no row (core/mdp/reference_contact_warp.kept_patch_distance_angles). The best-so-far ledger pays its new bests
(the quantity ``reference_kept``, at most 4).

The kernels' torch references (kept_rows_reference, kept_score_reference) are the readable specification; the kernels
evaluate the same float32 operations in the same order (fuse_fp off; the per-finger and per-row sums in finger / row
order; a division by a constant as a multiplication by its float32 reciprocal, core/kernels/warp_math.reciprocal_f32),
bit for bit (tests/functional_grasping/adjustontable/test_reference_guidance.py). A continuation restore evaluates the
restored environments alone (the kernels' install mode) before the ledger installs its bests.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import torch
import warp as wp
from warp._src.types import is_array

from ...core.kernels.launch import CachedLaunch
from ...core.kernels.warp_math import clamp_min_t, f32, reciprocal_f32
from ...core.mdp.reference_contact import (FINGERS, PATCH_KIND, PATCH_RADIUS_M, PATCH_SCHEMA, SIDE_WEIGHT,
                                           ReferenceDistance, _sha256, load_reference_patches,
                                           patch_distance_angles_torch, read_reference_patches)
from ...core.mdp.reference_contact_warp import kept_patch_distance_angles, recall_row_distances
from ...core.sensing.palmar_contacts import ANNOTATION_PATH
from ...core.targets.reference_contacts import read_reference_table
from ...core.task_state.tracker import reference_finger_table
from .hand_nodes import NODE_SEGMENTS
from .ladder import KEPT_LENGTH_M

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

# The arithmetic both kernels and their torch references follow (the contract records it).
ARITHMETIC = ("float32; fused_warp_kernels_bit_equal_to_their_torch_references_fuse_fp_off; "
              "sums_in_finger_or_row_order; "
              "division_by_a_constant_as_multiplication_by_its_float32_reciprocal_PyTorch_CUDA")


def distal_node_columns() -> tuple[int, ...]:
    """Per finger (thumb .. pinky) the column of its distal pad node in the tracker's node tables (hand_nodes'
    agreed node order: per finger NODE_SEGMENTS proximal -> distal; (1, 4, 7, 10, 13))."""
    columns, start = [], 0
    for finger in FINGERS:
        segments = NODE_SEGMENTS[finger]
        columns.append(start + segments.index("DP"))
        start += len(segments)
    return tuple(columns)


DISTAL_NODE_COLUMNS = distal_node_columns()
_vec5 = wp.types.vector(length=5, dtype=wp.float32)


class KernelLaunch:
    """``launch(dim, args)`` of one Warp kernel on a device: core/kernels/launch.CachedLaunch on CUDA (packed once,
    replayed on PyTorch's current stream), a plain wp.launch on Warp's CPU device (the tests). Array arguments are
    tensors of the kernel argument's dtype, the others Python numbers."""

    def __init__(self, kernel, device) -> None:
        self.kernel = kernel
        self.device = torch.device(device)
        self._cached = CachedLaunch(kernel, self.device) if self.device.type == "cuda" else None
        self._dtypes = [arg.type.dtype if is_array(arg.type) else None for arg in kernel.adj.args]
        self.launches = 0

    def __call__(self, dim, args) -> None:
        self.launches += 1
        if self._cached is not None:
            self._cached(dim, args)
            return
        inputs = [value if dtype is None else wp.from_torch(value, dtype=dtype)
                  for value, dtype in zip(args, self._dtypes, strict=True)]
        wp.launch(self.kernel, dim=dim, inputs=inputs, device=str(self.device))


# -- B3's K: the masked traversal launch, then the score ------------------------------------------------------------
@wp.kernel
def _kept_score_kernel(
    active: wp.array(dtype=int), slots: wp.array(dtype=int), row_fingers: wp.array2d(dtype=int),
    row_used: wp.array2d(dtype=wp.bool), distance: wp.array2d(dtype=float), angle: wp.array2d(dtype=float),
    signed_offset: wp.array2d(dtype=float), length: wp.array(dtype=float), include: wp.array(dtype=wp.bool),
    install: int, inv_pi: float, side_weight: float, value: wp.array(dtype=float)):
    """kept_score_reference per environment (its docstring); an inactive environment reads no row."""
    n = wp.tid()
    if install != 0:
        if not include[n]:
            return
    h = float(wp.nan)
    if active[n] != 0:
        slot = slots[n]
        l = length[n]
        totals = _vec5()
        counts = _vec5()
        for j in range(row_used.shape[1]):
            if row_used[slot, j]:
                f = row_fingers[slot, j]
                if f >= 0 and f < 5:
                    counts[f] = counts[f] + 1.0
                    reach = distance[n, j] + side_weight * clamp_min_t(-signed_offset[n, j], 0.0)
                    score = ((0.5 + 0.5 * (1.0 - angle[n, j] * inv_pi)) * l) / (l + reach)
                    if wp.isfinite(score) and reach >= 0.0:
                        totals[f] = totals[f] + score
        present = int(0)
        worst = float(wp.inf)
        for f in range(5):
            if counts[f] > 0.0:
                present = present + 1
                worst = wp.min(worst, totals[f] / counts[f])
        h = float(0.0)
        if present >= 2:
            h = worst
    value[n] = h


def kept_rows_reference(goals, target_ids, covered, kept, include, install: int, table, patches, triangles,
                        body_ids, link_poses, objects, distance, angle, signed_offset, active, slots) -> None:
    """The torch reference of the K traversal (core/mdp/reference_contact_warp.kept_patch_distance_angles), in place:
    ``active`` = kept (& include at an install) & a covered target, ``slots`` its table row (-1 when not
    active), the active environments' rows of ``distance`` / ``angle`` / ``signed_offset`` (N, W) from
    reference_contact.patch_distance_angles_torch (the kernel's rule; the subset kernel's values within its tolerance),
    every other row untouched."""
    raw = torch.searchsorted(target_ids, goals)
    clamped = raw.clamp(max=len(target_ids) - 1)
    known = (raw < len(target_ids)) & (target_ids[clamped] == goals)
    go = kept
    if install:
        go = go & include
    ok = go & known & covered[clamped]
    rows = patch_distance_angles_torch(table, patches, triangles, clamped, link_poses.index_select(1, body_ids),
                                       objects, signed=True, active=ok)
    for buffer, value in zip((distance, angle, signed_offset), rows, strict=True):
        buffer.copy_(torch.where(ok[:, None], value, buffer))
    active.copy_(ok.to(active.dtype))
    slots.copy_(torch.where(ok, clamped, -1).to(slots.dtype))


def kept_score_reference(active, slots, row_fingers, row_used, distance, angle, signed_offset, length, include,
                         install: int, inv_pi: float, side_weight: float, value) -> None:
    """K's score h after its traversal, in place - the torch reference of _kept_score_kernel (its arguments, in its
    order).

    h of the ``active`` environments (NaN elsewhere): per used row j of the bound table row ``slots``, D_j = d_j +
    side_weight * clamp(-sigma_j, min=0) and s_j = ((0.5 + 0.5 (1 - theta_j * inv_pi)) l) / (l + D_j) (inv_pi =
    reciprocal_f32(pi)), usable where finite and D_j >= 0; per finger q_f = (sum of its usable s_j in row order) /
    (its used rows), h = min over the fingers with used rows of q_f if at least two, else 0. ``install`` 1: only the
    environments of ``include`` are written."""
    act = active != 0
    rows = slots.clamp_min(0).long()
    fingers = row_fingers[rows].long()
    used = row_used[rows] & (fingers >= 0) & (fingers < 5)
    reach = distance + side_weight * torch.clamp(-signed_offset, min=0.0)
    score = ((0.5 + 0.5 * (1.0 - angle * inv_pi)) * length[:, None]) / (length[:, None] + reach)
    usable = used & torch.isfinite(score) & (reach >= 0.0)
    index = fingers.clamp(0, 4)
    zeros = torch.zeros(len(act), 5, dtype=score.dtype, device=score.device)
    # CPU scatter_add accumulates in row order (the kernel's order).
    counts = zeros.clone().scatter_add_(1, index, used.to(score.dtype))
    totals = zeros.clone().scatter_add_(1, index, torch.where(usable, score, 0.0))
    present = counts > 0.0
    quality = torch.where(present, totals / counts.clamp_min(1.0), 0.0)
    worst = torch.where(present, quality, torch.inf).amin(-1)
    h = torch.where(act, torch.where(present.sum(-1) >= 2, worst, 0.0), float("nan"))
    value.copy_(torch.where(include, h, value) if install else h)


def _require_selected_targets(env, table) -> None:
    """Every target the run selects needs a reference-table row (a configuration error otherwise; constructor only)."""
    selected = {int(t) for t in env.cfg.events.reset_scene.params["selected_target_ids"]}
    missing = selected - set(table.target_ids.tolist())
    if missing:
        raise ValueError(f"Targets without a reference contact table row: {sorted(missing)}.")


class ReferenceKeptScore:
    """B3's side-aware patch score h (module docstring) of every environment on the kept rows (11 / 12) - the
    best-so-far quantity ``reference_kept`` (best_progress.py) - in two Warp launches (the masked traversal
    core/mdp/reference_contact_warp.kept_patch_distance_angles, then _kept_score_kernel; their torch references
    kept_rows_reference / kept_score_reference). A plain object owned by the best-so-far ledger.

    Attributes:
        value: (N,) float32 h of the latest evaluation (NaN where not active).
        active: (N,) int32 a kept row of a covered target at the latest evaluation (the quantity's gate).
    """

    def __init__(self, env, tracker) -> None:
        target_set_path = env.cfg.events.reset_scene.params["target_set_path"]
        payload, table_sha256 = read_reference_table(target_set_path)
        if _sha256(ANNOTATION_PATH) != payload["geometry_sha256"]:
            raise ValueError("The palmar contact geometry differs from the one the reference table was validated on.")
        distance = ReferenceDistance(ANNOTATION_PATH, env.device)
        table, _ = reference_finger_table(tracker)
        if tuple(table.body_names) != tuple(distance.body_names):
            raise ValueError("The reference table and the patch geometry name different bodies.")
        _require_selected_targets(env, table)
        patches = load_reference_patches(table, distance, table_sha256, target_set_path, env.device)
        links = list(tracker._robot.body_names)
        n, device = env.num_envs, env.device
        self.tracker = tracker
        self.num_envs = n
        width = table.points.shape[1]
        self.value = torch.full((n,), float("nan"), device=device)
        self.active = torch.zeros(n, dtype=torch.int32, device=device)
        self._kernel = SimpleNamespace(
            rows=KernelLaunch(kept_patch_distance_angles, device), score=KernelLaunch(_kept_score_kernel, device),
            table=table, patches=patches, triangles=distance.triangles.float().contiguous(),
            body_links=torch.tensor([links.index(name) for name in distance.body_names], dtype=torch.int32,
                                    device=device),
            target_ids=table.target_ids.contiguous(), covered=table.covered.contiguous(),
            points=table.points.float().contiguous(), normals=table.normals.float().contiguous(),
            row_bodies=patches.body.to(torch.int32).contiguous(), facing=patches.facing.float().contiguous(),
            spans=patches.spans.to(torch.int32).contiguous(), indices=patches.indices.to(torch.int32).contiguous(),
            row_fingers=table.fingers.to(torch.int32).contiguous(), row_used=patches.used.contiguous(),
            include=torch.zeros(n, dtype=torch.bool, device=device),
            distance=torch.zeros(n, width, device=device), angle=torch.zeros(n, width, device=device),
            signed_offset=torch.zeros(n, width, device=device),
            slots=torch.full((n,), -1, dtype=torch.int32, device=device), inv_pi=reciprocal_f32(math.pi))

    def row_arguments(self, include, install: int) -> tuple:
        """kept_patch_distance_angles' arguments of every environment."""
        t, k = self.tracker, self._kernel
        return (t.episode_goal_index, k.target_ids, k.covered, t.episode_kept, include, install,
                k.points, k.normals, k.row_bodies, k.facing, k.spans, k.indices, k.body_links,
                t._robot.data.body_link_pose_w.torch, t._asset.data.root_link_pose_w.torch, k.triangles, k.distance,
                k.angle, k.signed_offset, self.active, k.slots)

    def score_arguments(self, include, install: int) -> tuple:
        """_kept_score_kernel's (and kept_score_reference's) arguments of every environment."""
        t, k = self.tracker, self._kernel
        return (self.active, k.slots, k.row_fingers, k.row_used, k.distance, k.angle, k.signed_offset,
                t.episode_recall_length_m, include, install, k.inv_pi, SIDE_WEIGHT, self.value)

    def evaluate(self, include: torch.Tensor | None = None) -> None:
        """h of every environment (``include`` None), or of the ``include`` (N,) bool environments only (a restore's
        install: only they traverse and score)."""
        k = self._kernel
        install = 0 if include is None else 1
        mask = k.include if include is None else include
        k.rows(tuple(k.distance.shape), self.row_arguments(mask, install))
        k.score(self.num_envs, self.score_arguments(mask, install))


# -- B3's recall: the rows' plain and point-normal distances (one masked launch), reduced by the best-so-far kernel --
# The recall's length l (the user 11-27: 1 cm everywhere; B3 used the episode palm tolerance).
RECALL_LENGTH_M = 0.01


def recall_rows_reference(goals, target_ids, covered, level, evaluated_rows, include, install: int, table,
                          distance_model, body_ids, link_poses, objects, length: float, distance, normal_distance,
                          active) -> None:
    """The torch reference of the recall rows' launch (core/mdp/reference_contact_warp.recall_row_distances), in place:
    ``active`` = a covered target at a bound row ``level`` with ``evaluated_rows`` on (& include at an install), its
    rows of ``distance`` / ``normal_distance`` (N, W) from B3's ReferenceDistance (``distance_model``; the plain and,
    with l = ``length``, the point-normal one; the CPU path's float32 point-triangle rule, within its tolerance of the
    kernel's), every other row untouched."""
    raw = torch.searchsorted(target_ids, goals)
    clamped = raw.clamp(max=len(target_ids) - 1)
    known = (raw < len(target_ids)) & (target_ids[clamped] == goals)
    ok = known & covered[clamped] & evaluated_rows[(level - 1).clamp(0, len(evaluated_rows) - 1)]
    if install:
        ok = ok & include
    if ok.any():
        ids = torch.nonzero(ok).flatten()
        poses = link_poses[ids].index_select(1, body_ids.long())
        lengths = torch.full((len(ids),), length, dtype=torch.float32, device=objects.device)
        distance[ids] = distance_model(table, clamped[ids], poses, objects[ids]).to(distance.dtype)
        normal_distance[ids] = distance_model(table, clamped[ids], poses, objects[ids],
                                              length_m=lengths).to(normal_distance.dtype)
    active.copy_(ok.to(active.dtype))


class ReferenceRecall:
    """B3's recall rows (2a03b80b core/mdp/reference_contact.py: reference_recall at row 0,
    direction_reference_recall on the other recall rows; the user 11-27) of every environment: per validated table row
    of the target the plain distance d (its link's - a DP's also its pad's - accepted surface) and the point-normal
    distance D of the same triangle candidate, l = RECALL_LENGTH_M, in one masked Warp launch (recall_row_distances;
    only the bound rows where a recall quantity's gate is open now or later, ``evaluated_rows``, and covered targets
    traverse). The best-so-far
    kernel reduces them per finger with the contact signature L_f and the direction score c_f to Q0 and Q
    (best_progress.py). A plain object owned by the best-so-far ledger.

    Attributes:
        distance, normal_distance: (N, W) float32 d and D of the latest evaluation (only the active rows are current).
        active: (N,) int32 the environment evaluated its rows at the latest evaluation.
        row_fingers: (T, W) int32 each table row's finger (-1 none); row_valid: (T, W) bool validated with a body.
    """

    def __init__(self, env, tracker, evaluated_rows: torch.Tensor) -> None:
        target_set_path = env.cfg.events.reset_scene.params["target_set_path"]
        payload, _ = read_reference_table(target_set_path)
        if _sha256(ANNOTATION_PATH) != payload["geometry_sha256"]:
            raise ValueError("The palmar contact geometry differs from the one the reference table was validated on.")
        model = ReferenceDistance(ANNOTATION_PATH, env.device)
        table, _ = reference_finger_table(tracker)
        if tuple(table.body_names) != tuple(model.body_names):
            raise ValueError("The reference table and the contact geometry name different bodies.")
        _require_selected_targets(env, table)
        links = list(tracker._robot.body_names)
        n, device = env.num_envs, env.device
        width = table.points.shape[1]
        self.tracker = tracker
        self.num_envs = n
        self.distance = torch.full((n, width), float("nan"), device=device)
        self.normal_distance = torch.full((n, width), float("nan"), device=device)
        self.active = torch.zeros(n, dtype=torch.int32, device=device)
        self.row_fingers = table.fingers.to(torch.int32).contiguous()
        self.row_valid = table.valid.contiguous()
        self._launch = KernelLaunch(recall_row_distances, device)
        self._kernel = SimpleNamespace(
            target_ids=table.target_ids.contiguous(), covered=table.covered.contiguous(),
            evaluated_rows=evaluated_rows.to(device=device, dtype=torch.bool).contiguous(),
            include=torch.zeros(n, dtype=torch.bool, device=device), points=table.points.float().contiguous(),
            normals=table.normals.float().contiguous(), bodies=table.bodies.to(torch.int32).contiguous(),
            valid=table.valid.contiguous(),
            body_links=torch.tensor([links.index(name) for name in model.body_names], dtype=torch.int32,
                                    device=device),
            triangles=model.triangles.float().contiguous(),
            triangle_normals=model.triangle_normals.float().contiguous(),
            ranges=model.ranges.to(torch.int32).contiguous(), length=f32(RECALL_LENGTH_M))

    def arguments(self, include, install: int) -> tuple:
        """recall_row_distances' arguments of every environment."""
        t, k = self.tracker, self._kernel
        return (t.episode_goal_index, k.target_ids, k.covered, t.episode_course_level, k.evaluated_rows, include,
                install, k.points, k.normals, k.bodies, k.valid, k.body_links, t._robot.data.body_link_pose_w.torch,
                t._asset.data.root_link_pose_w.torch, k.triangles, k.triangle_normals, k.ranges, k.length,
                self.distance, self.normal_distance, self.active)

    def evaluate(self, include: torch.Tensor | None = None) -> None:
        """The rows of every environment (``include`` None), or of the ``include`` (N,) bool environments only (an
        install: only they traverse)."""
        k = self._kernel
        install = 0 if include is None else 1
        mask = k.include if include is None else include
        self._launch(tuple(self.distance.shape), self.arguments(mask, install))


def recall_contract_record() -> dict:
    """B3's recall as the checkpoint contract records it (the best-so-far quantity reference_recall_direction,
    best_progress.py; layout R pays no plain recall, its distance d only validates a row)."""
    from ...core.mdp.reference_contact import DIRECTION_DISTANCE

    return {"kind": "b3_reference_recall_direction_aware_on_the_recall_rows_no_plain_recall",
            "row_validity": "d_f=min_over_fs_rows_and_alias_bodies_accepted_triangles_a_NaN_d_or_D_no_value",
            "direction": "Q=mean_F[(0.5+0.25*L_f*(1+c_f))*l/(l+D_f)]; unloaded_or_invalid_score_0p5_branch",
            "point_normal_distance": DIRECTION_DISTANCE,
            "fingers": "F_distinct_validated_reference_fingers; |F|<2:0; uncovered_target_no_value",
            "load": "L_f=tracker.current_contact_signature", "direction_score": "tracker.current_direction_score",
            "length_m": RECALL_LENGTH_M, "nonfinite_pose": "nan_no_value",
            "evaluated": "bound_rows_where_a_recall_gate_is_open_now_or_later_covered_targets_device_mask",
            "arithmetic": ARITHMETIC}


def contract_record(env) -> dict:
    """K's score as the checkpoint contract records it: the formula, the length, the scope, the reference table's sha256
    and the patch table (its TargetSet-relative path and sha256)."""
    from ...core.targets.target_set import load

    target_set_path = env.cfg.events.reset_scene.params["target_set_path"]
    _, table_sha256 = read_reference_table(target_set_path)
    target_set = load(target_set_path)
    patch_path = target_set.derived_path(PATCH_KIND)
    _, patches_sha256 = read_reference_patches(target_set_path)
    return {
        "kind": "worst_reference_finger_hand_patch_side_aware_proximity_and_facing_score",
        "guidance_distance": "side_aware_v1",
        "row_score": ("s_r=(0.5+0.5*(1-theta_r/pi))*l/(l+D_r); D_r=d_r+side_weight*max(0,-sigma_r); "
                      "d_r=min_distance_from_p_r_to_the_region_patch_triangles; sigma_r=(x*_r-p_r).n_r_x*_r_the_"
                      "patch_point_realising_d_r; theta_r=angle_in_[0,pi]_between_R_body*h*_r_and_-R_object*n_r; "
                      "nonfinite_s_r_0"),
        "side_weight": SIDE_WEIGHT,
        "quality": "q_f=mean_over_the_chosen_region_rows_of_s_r",
        "aggregation": "h=min_over_the_fixed_set_F_of_distinct_validated_reference_fingers; |F|<2:h=0",
        "length": "l=episode_recall_length_m=the_bound_row_LadderRow.recall_length_m=ladder.KEPT_LENGTH_M",
        "length_m": KEPT_LENGTH_M,
        "applies": "rows_with_LadderRow.kept_and_a_covered_target",
        "mask": "device_mask_by_row_before_any_per_row_work_outside_the_kept_rows_or_uncovered_no_traversal",
        "paid": "best_progress.reference_kept",
        "arithmetic": ARITHMETIC, "patch_schema": PATCH_SCHEMA, "patch_radius_m": PATCH_RADIUS_M,
        "patches": {"kind": PATCH_KIND, "path": Path(patch_path).relative_to(target_set.path).as_posix(),
                    "sha256": patches_sha256, "target_set_digest": target_set.digest},
        "reference_table_sha256": table_sha256, "geometry_sha256": _sha256(ANNOTATION_PATH)}


__all__ = ["ARITHMETIC", "DISTAL_NODE_COLUMNS", "KernelLaunch", "RECALL_LENGTH_M", "ReferenceKeptScore",
           "ReferenceRecall", "contract_record", "distal_node_columns", "kept_rows_reference", "kept_score_reference",
           "recall_contract_record", "recall_rows_reference"]
