"""The rope value of the finger chains from the whole-hand rope field: the hand column's position part and the chains'
detour excess Xc (PLAN_D's AdjustOnTable hand term; the user 11-26: the rope value from the start, so the early
shaping is not misled; the user 12-19 / 20 for the Newton run: the whole-hand field R21 replaces the per-chain rope v3
query).

A finger chain is CHAIN_POINTS points in proximal-to-distal order (rope v3, decided with the user 11-28 / 29):

    root   the finger's root joint: the PP link origin (MCP) - the thumb's MC link origin (CMC)
    PP, MP, DP   the node balls of hand_nodes_usd.json (the thumb has no MP)
    TIP    the fitted 6.2 mm front sphere, a fixed point of the DP link frame (TIP_OFFSETS_M)

(long fingers 5 points, the thumb 4, padded to 5 by repeating its TIP and masked), the points x_k in the OBJECT frame of
the simulated state (the node kernel's, hand_nodes.hand_node_terms). Its reference is the same chain under the target's
reference grasp. The chains' 24 valid points in chain-major order (thumb root, PP, DP, TIP, then index .. pinky root,
PP, MP, DP, TIP) are the field's 24 nodes (FIELD_NODES; NODE_INDEX maps a chain point to its node).

The field (a directory, env.actions.task_state.hand_rope_field_path; the target set's derived/hand_rope_field, written
by R21's export):

    field.ts     TorchScript: forward(nodes (B, 24, 3) object frame [m], rows (B,) int64 grasp rows, eps (B, 24)
                 float32) -> e (B, 24) [m], each node's learned EXCESS - its own remaining travel along the whole hand's
                 shortest route to the reference grasp minus its straight distance s_k (0 at the reference)
    lookup.pt    target_ids (G,) the grasp ids (increasing), scene_ids (S,) the set's target ids (increasing),
                 base_indices (S,) each target's grasp row, ref (G, 24, 3) the grasps' reference nodes, objects (O,)
                 the pack object ids (the signed-distance file's), ob (G,) each grasp's object row
    checks.json  name, steps, uses_noise, grasp / scene counts and grasp_digest / scene_digest (the base grasp set's
                 and the run's target set's digests)

eps is the field's noise, sigma times one standard-normal draw (24,) per environment and episode (sigma:
hand_rope_noise_std, NOISE_STD = 1 by default: the field's own noise; 0: eps = 0, the field's noise-free value): drawn
at every reset (the native starts and the continuation pool's restores, before the episode's first values; reset), held
over the episode, never stored by the pool (a restore draws its own and the best-so-far ledger installs the restored
state's values unpaid, best_progress.py) - a seeded device generator (the environment's seed, which includes the rank).

The chain value with the beads' depth charge (the user 11-26), over the chain's valid points k:

    s_k = |x_k - x_ref,k|                                (the straight distance, charge-free)
    v_k = s_k + depth_k + kappa e_k + k_w w_k            depth_k = max(0, r_k - sd(x_k)), the bead's intrusion depth
    D_f = mean_k v_k | sum_k v_k | max_k v_k             (env.actions.task_state.hand_rope_normalisation)

the detour weight kappa >= 0 (hand_rope_detour_weight; DETOUR_WEIGHT = 1 by default: the excess as the field gives it)
and the optional way excess w_k (hand_rope_node_excess_weight k_w, 0 by default: a lone-ball node's way-table detour
excess, hand_nodes; 0 for the roots and fingertips), all recorded in the stage contract (hand_nodes.hand_node_contract);
the best-so-far chain quantities' input (best_progress.py, the user 11-27: mean_f D_f and max_f D_f, linear), and
Xc = max over the valid chains of (D_f - the same aggregate of s_k) (0 without a valid chain; a log). A chain with a
non-finite point (an invalid simulated state, or an episode without a bound target) has no value (NaN): its
environment's chain quantities are then not finite and pay nothing.

Per tick: the node kernel writes the chains' points, references, object rows, per point s_k, s_k + depth_k and w_k,
validity, the field's nodes and each environment's grasp row (bind's buffers), then one composition launch
(rope_hand_terms) - no host synchronisation. The field's forward (the expensive part) runs once per control step
(the user 12-20): at the control step's last physics substep (the tracker's endpoint tick, ``fresh``) over every
environment; the earlier substep ticks and the observation refreshes compose their own s_k, depth_k and w_k with the
held e (``excess``), after the forward over the rows a reset or restore changed since (``pending``: reset marks them;
padded to row_bucket's sizes). Between the endpoint tick and the observation refresh only resets and restores move a
row's inputs, so a refresh's values are the full recompute's (a changed row's up to the field's batch-size rounding).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import KernelLaunch
from manipulation.tasks.functional_grasping.core.targets.defaults import HAND_ROPE_FIELD_FILES as FIELD_FILES
from manipulation.tensor_rows import row_index

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

CHAIN_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CHAIN_COUNT = len(CHAIN_FINGERS)
CHAIN_POINTS = 5
# The chain's points per finger (proximal -> distal): the root joint, the node segments of hand_nodes.NODE_SEGMENTS,
# the rigid fingertip.
CHAIN_SEGMENTS = {finger: ("root", "PP", "DP", "TIP") if finger == "thumb" else ("root", "PP", "MP", "DP", "TIP")
                  for finger in CHAIN_FINGERS}
# The chain points that are not nodes: the roots at their link origin, the fingertips' DP-frame offsets (the rope v3
# labels' fitted 6.2 mm front sphere, main/lp_rope_tip2.py), and their radii [m] - the values of the rope v3 files.
ROOT_RADIUS_M = 0.007
TIP_RADIUS_M = 0.0062
TIP_OFFSETS_M = {finger: (0.024482, -0.004191, 0.0) if finger == "thumb" else (0.020941, -0.002256, 0.000014)
                 for finger in CHAIN_FINGERS}
# The field's nodes: the chains' valid points, chain-major; NODE_INDEX (5, 5) a chain point's node, -1 for the padding.
CHAIN_VALID = np.asarray([[p < len(CHAIN_SEGMENTS[finger]) for p in range(CHAIN_POINTS)] for finger in CHAIN_FINGERS])
FIELD_NODES = int(CHAIN_VALID.sum())
NODE_INDEX = np.where(CHAIN_VALID, np.cumsum(CHAIN_VALID.ravel()).reshape(CHAIN_VALID.shape) - 1, -1)
# The field directory's files (FIELD_FILES, core/targets/defaults.HAND_ROPE_FIELD_FILES: the launcher checks them
# without importing this module) and the lookup's keys.
LOOKUP_KEYS = ("target_ids", "scene_ids", "base_indices", "ref", "objects", "ob")
CHECK_KEYS = ("name", "steps", "uses_noise", "grasp", "scene", "grasp_digest", "scene_digest")
# The noise generator's seed: the environment's (torch.initial_seed(), set from the environment seed with its rank)
# plus this offset, so the draws are not the default generator's.
NOISE_SEED_OFFSET = 21
# The composition's defaults (a configuration's own values: env.actions.task_state.hand_rope_detour_weight /
# hand_rope_noise_std / hand_rope_normalisation): the detour weight kappa (1: the field's excess as it is), the noise's
# standard deviation sigma (1: the field's standard-normal noise; 0: eps = 0) and the aggregation over the chain's
# valid points (NORMALISATIONS: "mean", "sum", "max").
DETOUR_WEIGHT = 1.0
NOISE_STD = 1.0
NORMALISATIONS = ("mean", "sum", "max")
NORMALISATION = "sum"
ROPE_FIELD_RULE = {
    "kind": "whole_hand_rope_field_per_node_excess_in_the_object_frame",
    "chains": ("thumb_root_CMC_PP_DP_TIP_padded_with_the_TIP_masked_index_middle_ring_pinky_root_MCP_PP_MP_DP_TIP_the_"
               "points_x_k_of_the_simulated_state_root_the_PP_link_origin_thumb_the_MC_link_origin_TIP_the_fitted_"
               "front_sphere_fixed_in_the_DP_link_frame_against_the_reference_grasps_chain"),
    "field": ("e=field.ts(the_24_valid_chain_points_chain_major, the_grasp_row_of_the_episodes_target_lookup_pt, eps)_"
              "per_node_remaining_travel_along_the_whole_hands_route_minus_s_k_in_metres, eps_standard_normal_24_per_"
              "environment_drawn_at_every_reset_held_over_the_episode_not_stored_by_the_pool"),
    "node_excess": ("w_k=a_lone_ball_nodes_way_table_detour_excess_at_its_chain_point_the_free_way_lookup_of_hand_"
                    "nodes_0_for_roots_and_fingertips, added_as_k*w_k_k_the_node_excess_weight"),
    "value": ("D_f=mean_k|sum_k|max_k(v_k)_the_normalisation, v_k=s_k+depth_k+kappa*e_k+k*w_k, kappa_the_detour_"
              "weight, s_k=|x_k-x_ref_k|_over_the_chains_valid_points, depth_k=max(0,r_k-sd(x_k))_the_beads_intrusion_"
              "depth"),
    "composition": ("best_so_far_mean_f_D_f_and_max_f_D_f, Xc=max_over_valid_chains(D_f-the_same_aggregate_of_s_k)_0_"
                    "without_any_a_log, a_chain_with_a_nonfinite_point_has_no_value_NaN"),
    "evaluation": ("e_at_the_control_steps_last_physics_substep_and_for_the_rows_a_reset_or_restore_changed_held_by_the_"
                   "earlier_substep_ticks_and_the_observation_refreshes, s_k_depth_k_w_k_and_D_f_composed_at_every_tick"),
}
# The row calls' batch sizes (a reset's or restore's rows, padded with their last row): powers of two from this one, so
# the field meets a few fixed shapes (TorchScript specializes per shape).
ROW_BUCKET_MIN = 16


def row_bucket(count: int) -> int:
    """The padded batch of ``count`` rows: the next power of two, at least ROW_BUCKET_MIN."""
    return max(ROW_BUCKET_MIN, 1 << (count - 1).bit_length())


def chain_link(finger: str, segment: str) -> str:
    """The link a chain point is fixed to: the root on the PP link (its origin, the MCP) - the thumb's on the MC link
    (the CMC) - the TIP on the DP link, a node on its own segment's link."""
    if segment == "root":
        return "right_thumb_MC" if finger == "thumb" else f"right_{finger}_PP"
    return f"right_{finger}_{'DP' if segment == 'TIP' else segment}"


def chain_layout(nodes) -> tuple[list[int], list[int]]:
    """(chain, point) per node of ``nodes`` (hand_nodes.HandNodes): its finger's chain index and its place in the chain
    (CHAIN_SEGMENTS: proximal to distal; the root and the TIP are the chain's own points, not nodes)."""
    chain, point = [], []
    for finger, segment in zip(nodes.fingers, nodes.segments):
        if segment not in CHAIN_SEGMENTS[finger]:
            raise ValueError(f"The {finger} chain has no {segment} point.")
        chain.append(CHAIN_FINGERS.index(finger))
        point.append(CHAIN_SEGMENTS[finger].index(segment))
    return chain, point


def chain_extra_points() -> list[tuple[int, int, str, tuple[float, float, float], float]]:
    """The chains' points that are not nodes, (chain, point, link, link-frame offset [m], radius [m]) each: the roots
    at their link origin and the fingertips (TIP_OFFSETS_M)."""
    extra = []
    for c, finger in enumerate(CHAIN_FINGERS):
        extra.append((c, 0, chain_link(finger, "root"), (0.0, 0.0, 0.0), ROOT_RADIUS_M))
        tip = CHAIN_SEGMENTS[finger].index("TIP")
        extra.append((c, tip, chain_link(finger, "TIP"), TIP_OFFSETS_M[finger], TIP_RADIUS_M))
    return extra


def field_files(directory) -> dict[str, Path]:
    """The field directory's three files by role (FIELD_FILES)."""
    return {role: Path(directory) / name for role, name in FIELD_FILES.items()}


def read_checks(directory) -> dict:
    """checks.json of the field directory, refused unless it carries CHECK_KEYS."""
    path = field_files(directory)["checks"]
    checks = json.loads(path.read_text())
    missing = [key for key in CHECK_KEYS if key not in checks]
    if missing:
        raise ValueError(f"The rope field's {path} lacks {missing}.")
    return checks


def load_lookup(directory) -> dict:
    """lookup.pt of the field directory as int64 / float32 CPU tensors, refused unless it holds LOOKUP_KEYS of
    consistent shapes: strictly increasing grasp and scene ids, every base index a grasp row, every grasp's object row
    in range, finite (G, FIELD_NODES, 3) references."""
    path = field_files(directory)["lookup"]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    missing = [key for key in LOOKUP_KEYS if key not in payload]
    if missing:
        raise ValueError(f"The rope field's {path} lacks {missing}.")
    out = {key: torch.as_tensor(payload[key]) for key in LOOKUP_KEYS}
    for key in ("target_ids", "scene_ids", "base_indices", "objects", "ob"):
        out[key] = out[key].to(torch.int64).reshape(-1)
    out["ref"] = out["ref"].to(torch.float32)
    grasps, scenes, objects = len(out["target_ids"]), len(out["scene_ids"]), len(out["objects"])
    if (tuple(out["ref"].shape) != (grasps, FIELD_NODES, 3) or len(out["base_indices"]) != scenes
            or len(out["ob"]) != grasps or not bool(torch.isfinite(out["ref"]).all())
            or not bool((out["target_ids"].diff() > 0).all()) or not bool((out["scene_ids"].diff() > 0).all())
            or not bool(((out["base_indices"] >= 0) & (out["base_indices"] < grasps)).all())
            or not bool(((out["ob"] >= 0) & (out["ob"] < objects)).all())):
        raise ValueError(f"The rope field's {path} is not a lookup of increasing grasp and scene ids, base indices into "
                         f"the grasps, object rows in range and finite (grasps, {FIELD_NODES}, 3) references.")
    return out


@wp.kernel
def rope_hand_terms(excess: wp.array2d(dtype=float), node_index: wp.array2d(dtype=int),
                    straight: wp.array(dtype=float), charged: wp.array(dtype=float), detour_weight: float,
                    node_excess: wp.array(dtype=float), node_excess_weight: float, chain_ok: wp.array2d(dtype=int),
                    aggregation: int, value: wp.array2d(dtype=float), excess_max: wp.array(dtype=float)):
    """Environment n: per valid point k of each valid chain f (``node_index`` (5, 5) its field node j, -1 for the
    padding) its value v_k = c_k + kappa e_j + k w_k (``charged`` c_k = s_k + depth_k, ``straight`` s_k, ``excess``
    (environments, FIELD_NODES) the field's e, ``detour_weight`` kappa, ``node_excess`` w_k the node's way-table detour
    excess, ``node_excess_weight`` k; flat (environments x chains x points,) arrays), the chain value D_f = mean_k /
    sum_k / max_k v_k (``aggregation`` 0 / 1 / 2) into ``value`` (NaN for an invalid chain - the best-so-far chain
    quantities' input, best_progress.py) and Xc = max over the valid chains of D_f - the same aggregate of s_k (0
    without any; a log) into ``excess_max``."""
    n = wp.tid()
    chains = chain_ok.shape[1]
    points = node_index.shape[1]
    xc = float(0.0)
    for f in range(chains):
        d = float(wp.nan)
        if chain_ok[n, f] != 0:
            total = float(0.0)
            total_s = float(0.0)
            top = float(-1.0e30)
            top_s = float(-1.0e30)
            count = float(0.0)
            for k in range(points):
                j = node_index[f, k]
                if j >= 0:
                    i = (n * chains + f) * points + k
                    v = charged[i] + detour_weight * excess[n, j] + node_excess_weight * node_excess[i]
                    total = total + v
                    total_s = total_s + straight[i]
                    top = wp.max(top, v)
                    top_s = wp.max(top_s, straight[i])
                    count = count + 1.0
            s = total_s
            d = total
            if aggregation == 0:
                d = total / count
                s = total_s / count
            elif aggregation == 2:
                d = top
                s = top_s
            xc = wp.max(xc, d - s)
        value[n, f] = d
    excess_max[n] = xc


class HandRopeField:
    """The rope field of one rank's target rows on the device. ``target_ids`` (T,) the node term's sorted target ids,
    ``grasp_ids`` (T,) each one's grasp id (TargetSet.grasp_ids), ``scene_digest`` / ``grasp_digest`` the run's target
    set's digest and its parent's (the base grasp set's) - refused (ValueError) unless checks.json records both, the
    lookup's scene ids hold every target and its grasp row is the target's grasp; ``detour_weight``: the composition's
    kappa (finite, >= 0, so v_k >= s_k + depth_k up to the field's rounding); ``normalisation``: the aggregation over
    the chain's points, "mean", "sum" or "max" (``aggregation`` 0 / 1 / 2); ``node_excess_weight``: k (finite, >= 0);
    ``noise_std``: sigma of the noise draw (finite, >= 0; 0: eps = 0). ``target_row`` (T,) each row's grasp row in the field, ``object_slot`` the pack object ids of the rows' objects
    (ascending, the signed-distance file's), ``target_object`` (T,) each row's local object row, ``reference`` (T, 5, 5,
    3) its padded reference chains, ``chain_valid`` / ``node_index`` (5, 5) int32 the point validity and each point's
    field node. ``bind(count)``: the environments' chain buffers (the node kernel writes points / reference / object,
    per point straight / charged / excess, ok, the field's nodes and grasp rows) and noise; ``reset(env_ids, count)``:
    a fresh noise draw of those environments; ``__call__``: the per-tick forward + composition; ``rows_value``: a row
    subset's."""

    def __init__(self, directory, target_ids, grasp_ids, scene_digest, grasp_digest, device,
                 detour_weight: float = DETOUR_WEIGHT, normalisation: str = NORMALISATION,
                 node_excess_weight: float = 0.0, noise_std: float = NOISE_STD):
        self.device = torch.device(device)
        self.path = str(directory)
        noise_std = float(noise_std)
        if not math.isfinite(noise_std) or noise_std < 0.0:
            raise ValueError(f"The rope field's noise standard deviation must be finite and non-negative, got {noise_std}.")
        self.noise_std = noise_std
        detour_weight = float(detour_weight)
        if not math.isfinite(detour_weight) or detour_weight < 0.0:
            raise ValueError(f"The rope value's detour weight must be finite and non-negative, got {detour_weight}.")
        self.detour_weight = detour_weight
        if normalisation not in NORMALISATIONS:
            raise ValueError(f"The rope value's normalisation must be one of {NORMALISATIONS}, got {normalisation!r}.")
        self.normalisation = normalisation
        self.aggregation = NORMALISATIONS.index(normalisation)          # 0 mean, 1 sum, 2 max over the points
        node_excess_weight = float(node_excess_weight)
        if not math.isfinite(node_excess_weight) or node_excess_weight < 0.0:
            raise ValueError(f"The node excess weight must be finite and non-negative, got {node_excess_weight}.")
        self.node_excess_weight = node_excess_weight
        self.checks = read_checks(directory)
        if (self.checks["scene_digest"], self.checks["grasp_digest"]) != (scene_digest, grasp_digest):
            raise ValueError(f"The rope field {directory} was exported for the target set {self.checks['scene_digest']} "
                             f"of the grasp set {self.checks['grasp_digest']}, not the run's {scene_digest} of "
                             f"{grasp_digest}.")
        lookup = load_lookup(directory)
        if (len(lookup["target_ids"]), len(lookup["scene_ids"])) != (int(self.checks["grasp"]),
                                                                     int(self.checks["scene"])):
            raise ValueError(f"The rope field {directory}: its lookup's grasps and scenes differ from checks.json.")
        targets = torch.as_tensor(np.asarray(target_ids, dtype=np.int64).reshape(-1))
        scenes = lookup["scene_ids"]
        at = torch.searchsorted(scenes, targets).clamp_max(len(scenes) - 1)
        absent = targets[scenes[at] != targets]
        if len(absent):
            raise ValueError(f"The rope field {directory} has no rows for {len(absent)} targets of the run: "
                             f"{absent[:8].tolist()}{' ...' if len(absent) > 8 else ''}.")
        rows = lookup["base_indices"][at]
        grasps = torch.as_tensor(np.asarray(grasp_ids, dtype=np.int64).reshape(-1))
        wrong = targets[lookup["target_ids"][rows] != grasps]
        if len(wrong):
            raise ValueError(f"The rope field {directory} maps {len(wrong)} targets of the run to another grasp: "
                             f"{wrong[:8].tolist()}{' ...' if len(wrong) > 8 else ''}.")
        pack = lookup["objects"][lookup["ob"][rows]]
        object_slot, local = torch.unique(pack, return_inverse=True)
        self.object_slot = object_slot.numpy()                                        # pack object ids, ascending
        self.object_count = len(self.object_slot)
        self.target_row = rows.to(self.device)
        self.target_object = local.reshape(-1).to(self.device)
        reference = torch.zeros(len(rows), CHAIN_COUNT, CHAIN_POINTS, 3)
        valid = torch.as_tensor(CHAIN_VALID)
        reference[:, valid] = lookup["ref"][rows]
        reference[:, 0, CHAIN_POINTS - 1] = reference[:, 0, CHAIN_POINTS - 2]          # the thumb's padding: its TIP
        self.reference = reference.to(self.device)
        self.chain_valid = torch.as_tensor(CHAIN_VALID.astype(np.int32), device=self.device)
        self.node_index = torch.as_tensor(NODE_INDEX.astype(np.int32), device=self.device)
        del lookup
        self.field = torch.jit.load(str(field_files(directory)["field"]), map_location=self.device).eval()
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(torch.initial_seed() + NOISE_SEED_OFFSET)
        self._compose = KernelLaunch(rope_hand_terms, self.device)
        self._rows_compose = KernelLaunch(rope_hand_terms, self.device)     # a row subset's (rows_value)
        self.count = None

    def chain_buffers(self, count: int) -> dict:
        """Fresh chain buffers of ``count`` environments (the node kernel's chain outputs and the field's inputs)."""
        chains = count * CHAIN_COUNT
        return {"points": torch.zeros(chains, CHAIN_POINTS, 3, device=self.device),
                "reference": torch.zeros(chains, CHAIN_POINTS, 3, device=self.device),
                "object": torch.zeros(chains, dtype=torch.int64, device=self.device),
                "straight": torch.zeros(chains, CHAIN_POINTS, device=self.device),
                "charged": torch.zeros(chains, CHAIN_POINTS, device=self.device),
                "ok": torch.zeros(count, CHAIN_COUNT, dtype=torch.int32, device=self.device),
                "excess": torch.zeros(chains, CHAIN_POINTS, device=self.device),
                "nodes": torch.zeros(count, FIELD_NODES, 3, device=self.device),
                "row": torch.zeros(count, dtype=torch.int64, device=self.device)}

    def bind(self, count: int) -> dict:
        """The environments' persistent chain buffers, noise and held excess (allocated on the first call; the noise 0
        until a reset draws it; every row pending until a forward covers it)."""
        if self.count != count:
            self.buffers = self.chain_buffers(count)
            self.eps = torch.zeros(count, FIELD_NODES, device=self.device)
            self.excess = torch.zeros(count, FIELD_NODES, device=self.device)
            self.pending = [torch.arange(count, device=self.device)]
            self.count = count
        return self.buffers

    def reset(self, env_ids, count: int) -> None:
        """A fresh noise draw sigma x N(0, 1) (FIELD_NODES,) for each environment ``env_ids`` (None: all; an index
        tensor) of ``count`` (a reset: held over the episode) - one draw of every row, the addressed rows kept (no host
        read); sigma = 0 draws nothing (eps stays 0). The rows are pending: the next tick or refresh runs the field's
        forward over them."""
        self.bind(count)
        rows = row_index(env_ids)
        self.pending.append(torch.arange(count, device=self.device)[rows] if isinstance(rows, slice)
                            else torch.as_tensor(rows, device=self.device).long())
        if self.noise_std == 0.0:
            return
        self.eps[rows] = (self.noise_std * torch.randn(self.eps.shape, generator=self.generator, device=self.device))[rows]

    def _excess(self, buffers: dict, eps: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.field(buffers["nodes"], buffers["row"], eps)

    def _row_excess(self, nodes: torch.Tensor, rows: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """The field's forward over M rows, padded with the last row to row_bucket(M) rows (M from the shape)."""
        count = nodes.shape[0]
        bucket = row_bucket(count)
        if bucket > count:
            index = torch.arange(bucket, device=self.device).clamp_max_(count - 1)
            nodes, rows, eps = nodes[index], rows[index], eps[index]
        with torch.no_grad():
            return self.field(nodes, rows, eps)[:count]

    def _flush(self, buffers: dict) -> None:
        """The held excess of the pending rows from their current nodes, grasp rows and noise (the chain buffers the
        node kernel just wrote)."""
        if not self.pending:
            return
        ids = self.pending[0] if len(self.pending) == 1 else torch.cat(self.pending)
        self.pending = []
        if not len(ids):
            return
        self.excess.index_copy_(0, ids, self._row_excess(buffers["nodes"][ids], buffers["row"][ids], self.eps[ids]))

    def _arguments(self, excess, buffers, value, excess_max) -> tuple:
        return (excess, self.node_index, buffers["straight"].view(-1), buffers["charged"].view(-1), self.detour_weight,
                buffers["excess"].view(-1), self.node_excess_weight, buffers["ok"], self.aggregation, value, excess_max)

    def __call__(self, value: torch.Tensor, excess_max: torch.Tensor, fresh: bool) -> None:
        """This tick's chain values of the bound environments from the chain buffers the node kernel wrote: ``fresh``
        (the control step's last substep) the field's forward over every row into the held excess, else the forward
        over the pending rows only; then the composition (one launch) with the held excess into ``value`` (N, 5) D_f
        and ``excess_max`` (N,) Xc."""
        b = self.buffers
        if fresh:
            self.excess.copy_(self._excess(b, self.eps))
            self.pending = []
        else:
            self._flush(b)
        self._compose(self.count, self._arguments(self.excess, b, value, excess_max))

    def rows_value(self, buffers: dict, env_ids: torch.Tensor, value: torch.Tensor, excess_max: torch.Tensor) -> None:
        """The chain values of the environments ``env_ids`` (M,) (``buffers``: chain_buffers of M rows, which the node
        kernel wrote over those rows): the forward on their nodes, rows and noise (padded to row_bucket(M)) into the
        held excess of those rows and the composition of __call__ into ``value`` (M, 5) D_f and ``excess_max`` (M,) Xc -
        each row's bits as in the full batch up to the field's batch-size dependence."""
        count = value.shape[0]
        if not count:
            return
        excess = self._row_excess(buffers["nodes"], buffers["row"], self.eps[env_ids])
        self.excess.index_copy_(0, env_ids, excess)
        self._rows_compose(count, self._arguments(excess, buffers, value, excess_max))


__all__ = ["CHAIN_COUNT", "CHAIN_FINGERS", "CHAIN_POINTS", "CHAIN_SEGMENTS", "CHAIN_VALID", "CHECK_KEYS",
           "DETOUR_WEIGHT", "FIELD_FILES", "FIELD_NODES", "HandRopeField", "LOOKUP_KEYS", "NODE_INDEX",
           "NORMALISATION", "NORMALISATIONS", "ROOT_RADIUS_M", "ROPE_FIELD_RULE", "TIP_OFFSETS_M", "TIP_RADIUS_M",
           "chain_extra_points", "chain_layout", "chain_link", "field_files", "load_lookup", "read_checks",
           "rope_hand_terms"]
