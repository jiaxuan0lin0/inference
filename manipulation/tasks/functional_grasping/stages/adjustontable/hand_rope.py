"""The learned rope value of the finger chains: the hand column's position part and the chains' detour excess Xc
from one learned function per finger chain instead of the lone-ball node ways (PLAN_D's AdjustOnTable hand term; the
user 11-26: the rope value from the start, so the early shaping is not misled).

Rope v3 (11-29, decided with the user 11-28 / 29: no RMS anywhere; the chain's root keeps its side of an obstacle; the
fingertip is a rigid node of the distal phalanx). A finger chain is NODES points in proximal-to-distal order (the data
file's chain_links / chain_offsets):

    root   the finger's root joint: the PP link origin (MCP) - the thumb's MC link origin (CMC)
    PP, MP, DP   the node balls of hand_nodes_usd.json (the thumb has no MP)
    TIP    the fitted 6.2 mm front sphere, a fixed point of the DP link frame

(long fingers 5 points, the thumb 4, padded to 5 by repeating its TIP and masked), the points x_k in the OBJECT frame of
the simulated state (the node kernel's, hand_nodes.hand_node_terms). Its reference is the same chain under the target's
reference grasp. The rope v3 line (logs/analysis/rope_accuracy_20261126/main/ropev3: lp_v3.py / lp_ropenet5.py) trained,
on GPU roadmap labels of the rigid-tip ROPE relaxation (main/lp_rope_tip2.py: the chain's balls and balls along the
point-point segments, full radius, the root rigid with the PP node on the long fingers and the TIP with the DP, the
path metric the SUM over the chain's points of each point's own travel; 1000 targets, 100 objects, all five fingers),
the chain query

    raw_f = ChainQuery5(object volume, x, x_ref, the chain's identity or geometry)

a cached per-object feature volume (the object encoder ran once per object when the data file was written) read
trilinearly at the chain's query points - the file's layout (LAYOUTS): its nodes and link_points points per link with
point / radius / link-bound embeddings ("generic"), or one token per node with a (finger, node) identity embedding and
link_samples samples along the segment to the next node ("nodes") -, and at NS samples along each query point's
straight segment to its reference point (t = k / (NS + 1), k = 1 .. NS; a per-sample MLP [lookup, t] -> 32 -> 32, max
and mean pooled into the point's token), a token MLP, FiLM by the object latent, self-attention over the chain's tokens
with the padded points masked, a head on every NODE token (chain_query below; the fused CUDA forward
hand_rope_cuda.FusedChainQuery on the device). Its output is, per node k of the chain, the node's learned EXCESS in
metres (the coordinator's design 11-29) - the node's own remaining travel d_k along the roadmap's shortest route (the
labels' summed metric: sum_k d_k = D, the cost-to-go) minus its straight distance s_k, the detour the straight distance
misses, 0 at the reference -

    e_k = u relu(raw_k)                                  u the file's excess_unit (0.05 m)

The chain value with the beads' depth charge (the user 11-26), over the chain's valid points k (n_f of them):

    s_k = |x_k - x_ref,k|                                (the straight distance, charge-free)
    v_k = s_k + depth_k + kappa e_k + k_w w_k            depth_k = max(0, r_k - sd(x_k)), the bead's intrusion depth
    D_f = mean_k v_k | sum_k v_k | max_k v_k             (env.actions.task_state.hand_rope_normalisation)

one network for all three aggregations (the user 11-29: mean, sum and max to try; "sum" the default of the lift v2
lines, the user 11-29 - the straight part and the detour part summed over the finger's points the same way), the detour weight kappa >= 0
(hand_rope_detour_weight; DETOUR_WEIGHT = 1 by default: the detour not amplified) and the optional way excess w_k
(hand_rope_node_excess_weight k_w, 0 by default: a lone-ball node's way-table detour excess, hand_nodes; 0 for the roots
and fingertips), all recorded in the stage contract (hand_nodes.hand_node_contract),

the best-so-far chain quantities' input (best_progress.py, the user 11-27: mean_f D_f and max_f D_f, linear), and
Xc = max over the valid chains of (D_f - the same aggregate of s_k) (0 without a valid chain; a log). A chain with a
non-finite point (an invalid simulated state, or an episode without a bound target) has no value (NaN): its
environment's chain quantities are then not finite and pay nothing.

Per physics tick: the node kernel writes the chains' points, references, object rows, per point s_k, s_k + depth_k and
w_k, and validity (bind's buffers), then one fused query launch over every (environment, chain) and one composition launch (rope_hand_terms) -
no host synchronisation.

Rank-local: a HandRopeValue holds only the objects its rows reference (their volumes, boxes, latents and FiLM table),
the volume rows read from the file's uncompressed member through a memory map; the object rows of its targets are local.

The data file (format rope_chain_value/v3, written by the rope v3 line's lp_export_rope_value_v3.py from the trained
model; default rope_chain_value_v3.npz): the query configuration (grid, d, layers, heads, fourier, head,
volume_channels, samples, sample_width, layout, link_points, link_samples, excess_unit), the ChainQuery5 weights
(q.<name>), per object its
cached volume (G^3 x 16 learned channels), box and latent, per target (the target ids are grasp ids) its object row
and padded reference chains, per finger the chain geometry (point radii, link bounds x 10, validity), the point
validity and each point's link and link-frame offset (chain_links / chain_offsets).
"""

from __future__ import annotations

import math
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

from .hand_rope_cuda import LINK_POINT_FRACTIONS, SAMPLE_WIDTH

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

ROPE_VALUE_DIR = Path("/home/scc/pb24261876/ws/datasets/sharpa_rope_value")
ROPE_VALUE_PATH = str(ROPE_VALUE_DIR / "rope_chain_value_v3.npz")
ROPE_VALUE_FORMAT = "rope_chain_value/v3"
CHAIN_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CHAIN_COUNT = len(CHAIN_FINGERS)
CHAIN_POINTS = 5
# The chain's points per finger (proximal -> distal): the root joint, the node segments of hand_nodes.NODE_SEGMENTS,
# the rigid fingertip.
CHAIN_SEGMENTS = {finger: ("root", "PP", "DP", "TIP") if finger == "thumb" else ("root", "PP", "MP", "DP", "TIP")
                  for finger in CHAIN_FINGERS}
# The query's fixed structure (the rope v3 line's lp_ropenet5.ChainQuery5, the fused kernel's): 4 attention heads, 6
# Fourier octaves of the point features, the object latent's width, the learned volume channels; the token layout, the
# link points or link samples and the per-sample MLP's width are the file's / the kernel's (hand_rope_cuda.SAMPLE_WIDTH).
# LAYOUTS: "generic" - the chain's nodes and link_points points per link, each token with a learned point embedding
# and its node radius / link bound embedding; "nodes" - one token per node, a learned identity embedding per (finger,
# node) and link_samples samples along the segment to the next node (the coordinator's proposal 11-29; the user:
# Sharpa-specific tokens are fine).
QUERY_HEADS = 4
FOURIER_OCTAVES = 6
LATENT_WIDTH = 128
LEARNED_CHANNELS = 16
LAYOUTS = ("generic", "nodes")
# The composition's defaults (a configuration's own values: env.actions.task_state.hand_rope_detour_weight /
# hand_rope_normalisation): the detour weight kappa (1: the learned excess as it is) and the aggregation over the
# chain's valid points (NORMALISATIONS: "mean", "sum", "max").
DETOUR_WEIGHT = 1.0
NORMALISATIONS = ("mean", "sum", "max")
NORMALISATION = "sum"
ROPE_VALUE_RULE = {
    "kind": "learned_rope_value_per_finger_chain_in_the_object_frame",
    "chains": ("thumb_root_CMC_PP_DP_TIP_padded_with_the_TIP_masked_index_middle_ring_pinky_root_MCP_PP_MP_DP_TIP_the_"
               "points_x_k_of_the_simulated_state_root_the_PP_link_origin_thumb_the_MC_link_origin_TIP_the_fitted_"
               "front_sphere_fixed_in_the_DP_link_frame_against_the_reference_grasps_chain"),
    "format": ROPE_VALUE_FORMAT,
    "node_excess": ("w_k=a_lone_ball_nodes_way_table_detour_excess_at_its_chain_point_the_free_way_lookup_of_hand_"
                    "nodes_0_for_roots_and_fingertips, added_as_k*w_k_k_the_node_excess_weight"),
    "value": ("D_f=mean_k|sum_k|max_k(v_k)_the_normalisation, v_k=s_k+depth_k+kappa*e_k+k*w_k, kappa_the_detour_"
              "weight, s_k=|x_k-x_ref_k|_over_the_chains_valid_points, depth_k=max(0,r_k-sd(x_k))_the_beads_intrusion_"
              "depth, e_k=u*relu(raw_k)_the_learned_per_node_excess_in_metres_u_the_excess_unit, raw_k=the_learned_chain_"
              "query5_head_on_node_token_k_cached_per_object_feature_volume_trilinear_at_the_query_points_and_at_the_"
              "files_samples_along_each_points_straight_segment_to_its_reference_token_mlp_film_self_attention_masked, "
              "trained_on_the_rigid_tip_rope_roadmap_labels_per_node_remaining_travel_along_the_summed_metric_route_"
              "d_k-s_k_full_radius_root_rigid_with_PP_TIP_rigid_with_DP_1000_targets_100_objects_all_fingers"),
    "composition": ("best_so_far_mean_f_D_f_and_max_f_D_f, Xc=max_over_valid_chains(D_f-the_same_aggregate_of_s_k)_0_"
                    "without_any_a_log, a_chain_with_a_nonfinite_point_has_no_value_NaN"),
}
# The data file's arrays besides the query weights.
ROPE_VALUE_KEYS = ("format", "grid", "d", "layers", "heads", "fourier", "head", "volume_channels", "samples",
                   "sample_width", "layout", "link_points", "link_samples", "excess_unit", "q_names", "object_slot", "volume", "lo", "hi",
                   "latent", "target_ids", "target_object", "reference", "chain_geometry", "chain_valid", "chain_links",
                   "chain_offsets")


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


def query_weight_shapes(d: int, layers: int, channels: int, width: int, points: int, layout: str = "generic") -> dict:
    """The shapes of ChainQuery5's parameters (its state_dict names) at query width ``d`` with ``layers`` blocks,
    ``channels`` volume channels, the per-sample MLP's ``width``, ``points`` query points (the generic layout) or
    CHAIN_POINTS nodes and a link-sample MLP (the node layout)."""
    nodes = layout == "nodes"
    tokens = 9 + 3 * 6 * FOURIER_OCTAVES + channels + 1 + 2 * width * (2 if nodes else 1)
    shapes = {"cls": (1, 1, d), "tok.0.weight": (d, tokens), "tok.0.bias": (d,),
              "tok.2.weight": (d, d), "tok.2.bias": (d,), "film.weight": (2 * d, LATENT_WIDTH),
              "film.bias": (2 * d,)}
    if nodes:
        shapes.update({"id_emb": (CHAIN_COUNT, CHAIN_POINTS, d), "lnk.0.weight": (width, channels + 2),
                       "lnk.0.bias": (width,), "lnk.2.weight": (width, width), "lnk.2.bias": (width,)})
    else:
        shapes.update({"pt_emb": (points, d), "rad_emb.weight": (d, 1), "rad_emb.bias": (d,),
                       "len_emb.weight": (d, 1), "len_emb.bias": (d,)})
    for block in range(layers):
        p = f"blocks.{block}."
        shapes.update({p + "n1.weight": (d,), p + "n1.bias": (d,), p + "n2.weight": (d,), p + "n2.bias": (d,),
                       p + "qkv.weight": (3 * d, d), p + "qkv.bias": (3 * d,), p + "o.weight": (d, d),
                       p + "o.bias": (d,), p + "mlp.0.weight": (2 * d, d), p + "mlp.0.bias": (2 * d,),
                       p + "mlp.2.weight": (d, 2 * d), p + "mlp.2.bias": (d,)})
    shapes.update({"out_n.weight": (d,), "out_n.bias": (d,), "head.0.weight": (d, d), "head.0.bias": (d,),
                   "head.2.weight": (1, d), "head.2.bias": (1,), "smp.0.weight": (width, channels + 2),
                   "smp.0.bias": (width,), "smp.2.weight": (width, width), "smp.2.bias": (width,)})
    return shapes


def stored_array(path, name: str) -> np.memmap:
    """A read-only memory map of the array ``name`` of the npz file ``path``, stored uncompressed (np.savez): nothing
    is read until it is indexed."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(f"{name}.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"The rope value file {path} stores {name} compressed; it is read in place (np.savez).")
    with open(path, "rb") as handle:
        handle.seek(info.header_offset)
        local = handle.read(30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError(f"The rope value file {path} has no local header for {name}.")
        name_length, extra_length = struct.unpack("<HH", local[26:30])
        handle.seek(info.header_offset + 30 + name_length + extra_length)
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError(f"The rope value file {path} stores {name} in npy format {version}.")
        offset = handle.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


def load_rope_value(path) -> dict:
    """The data file's arrays (ROPE_VALUE_KEYS and the q.<name> weights; ``volume`` a memory map, stored_array),
    refused unless it is a rope_chain_value/v3 file of the query the fused kernel runs: a relu head, 4 heads, 6 Fourier
    octaves, the 16 learned volume channels, an even positive number of samples of width 32, 0 to 2 link points, a
    finite positive excess unit, strictly increasing target ids, the agreed chains (CHAIN_SEGMENTS: each finger's
    valid points a prefix, its links chain_link's, the roots at their link origin) and every array of the shape its
    configuration implies (the kernel reads them by raw pointer)."""
    with np.load(path, allow_pickle=False) as payload:
        missing = [key for key in ROPE_VALUE_KEYS if key not in payload.files]
        if missing:
            raise ValueError(f"The rope value file {path} lacks {missing}.")
        out = {key: payload[key] for key in ROPE_VALUE_KEYS if key != "volume"}
        names = [str(name) for name in out["q_names"]]
        absent = [name for name in names if f"q.{name}" not in payload.files]
        if absent:
            raise ValueError(f"The rope value file {path} lacks the query weights {absent}.")
        out["weights"] = {name: payload[f"q.{name}"] for name in names}
    out["volume"] = stored_array(path, "volume")
    if str(out["format"]) != ROPE_VALUE_FORMAT or str(out["head"]) != "relu":
        raise ValueError(f"{path} is a {out['format']} file with a {out['head']} head, not {ROPE_VALUE_FORMAT} / relu.")
    grid, d, layers, channels, samples, width, links, link_samples = (int(out[key]) for key in (
        "grid", "d", "layers", "volume_channels", "samples", "sample_width", "link_points", "link_samples"))
    unit, layout = float(out["excess_unit"]), str(out["layout"])
    points = CHAIN_POINTS + (CHAIN_POINTS - 1) * links
    structure = (int(out["heads"]) == QUERY_HEADS and int(out["fourier"]) == FOURIER_OCTAVES
                 and channels == LEARNED_CHANNELS and samples > 0 and samples % 2 == 0 and width == SAMPLE_WIDTH
                 and links in LINK_POINT_FRACTIONS and math.isfinite(unit) and unit > 0.0 and layout in LAYOUTS
                 and ((layout == "generic" and link_samples == 0)
                      or (layout == "nodes" and links == 0 and link_samples > 0 and link_samples % 2 == 0)))
    objects, targets = len(out["object_slot"]), len(out["target_ids"])
    arrays = {"volume": (objects, grid ** 3, channels), "lo": (objects, 3), "hi": (objects, 3),
              "latent": (objects, LATENT_WIDTH), "target_object": (targets,),
              "reference": (targets, CHAIN_COUNT, CHAIN_POINTS, 3),
              "chain_geometry": (CHAIN_COUNT, 3 * CHAIN_POINTS - 1), "chain_valid": (CHAIN_COUNT, CHAIN_POINTS),
              "chain_links": (CHAIN_COUNT, CHAIN_POINTS), "chain_offsets": (CHAIN_COUNT, CHAIN_POINTS, 3)}
    shapes = {name: tuple(value.shape) for name, value in out["weights"].items()}
    ids, rows = np.asarray(out["target_ids"], dtype=np.int64), np.asarray(out["target_object"], dtype=np.int64)
    if (not structure or shapes != query_weight_shapes(d, layers, channels, width, points, layout)
            or any(tuple(out[key].shape) != shape for key, shape in arrays.items())
            or not bool((np.diff(ids) > 0).all()) or not bool(((rows >= 0) & (rows < objects)).all())):
        raise ValueError(f"The rope value file {path} is not a {ROPE_VALUE_FORMAT} query of 4 heads, 6 octaves, "
                         f"{LEARNED_CHANNELS} channels, a generic layout with 0 - 2 link points or a node layout with an "
                         f"even number of link samples, a positive excess unit and an even number of samples of width "
                         f"{SAMPLE_WIDTH} whose arrays match its configuration (grid {grid}, d {d}, {layers} blocks, "
                         f"{channels} channels, {samples} samples, layout {layout}, {links} link points, {link_samples} "
                         f"link samples), with increasing target ids and their object rows in range.")
    valid = np.asarray(out["chain_valid"]).astype(bool)
    for c, finger in enumerate(CHAIN_FINGERS):
        segments = CHAIN_SEGMENTS[finger]
        expected = [chain_link(finger, segment) for segment in segments] + [""] * (CHAIN_POINTS - len(segments))
        if (valid[c].tolist() != [True] * len(segments) + [False] * (CHAIN_POINTS - len(segments))
                or [str(link) for link in out["chain_links"][c]] != expected
                or not np.all(np.asarray(out["chain_offsets"])[c, 0] == 0.0)
                or not np.isfinite(np.asarray(out["chain_offsets"])[c]).all()):
            raise ValueError(f"The rope value file {path}: the {finger} chain is not {list(segments)} on {expected} "
                             f"with its root at its link origin.")
    return out


# -- the reference forward (the rope v3 line's lp_ropenet5.ChainQuery5.forward), torch ---------------------------------

def fourier(x: torch.Tensor, count: int, scale: float = 40.0) -> torch.Tensor:
    """lp_model.fourier: (..., 3) -> (..., 6 count) sin / cos at the octaves scale x 2^k rad/m, per coordinate the sines
    then the cosines."""
    frequency = scale * (2.0 ** torch.arange(count, device=x.device, dtype=x.dtype))
    angle = x[..., None] * frequency
    return torch.cat([torch.sin(angle), torch.cos(angle)], -1).flatten(-2)


def trilinear_flat(volume, lo, hi, obj, points, grid: int) -> torch.Tensor:
    """lp_ropenet3.trilinear_flat: the cached volumes ``volume`` (objects x G^3, C) read trilinearly at ``points`` (B, m, 3)
    clamped into the object ``obj``'s box, and the distance outside the box (x 10 / m) as the last channel."""
    low, high = lo[obj][:, None], hi[obj][:, None]
    clamped = torch.minimum(torch.maximum(points, low), high)
    outside = torch.linalg.norm(points - clamped, dim=-1, keepdim=True) * 10.0
    cell = (clamped - low) / (high - low) * (grid - 1)
    corner = torch.clamp(torch.floor(cell).long(), 0, grid - 2)
    fraction = cell - corner.to(cell.dtype)
    base = (obj * grid ** 3)[:, None]
    value = 0.0
    for dx in (0, 1):
        wx = fraction[..., 0] if dx else 1.0 - fraction[..., 0]
        for dy in (0, 1):
            wy = fraction[..., 1] if dy else 1.0 - fraction[..., 1]
            for dz in (0, 1):
                wz = fraction[..., 2] if dz else 1.0 - fraction[..., 2]
                index = base + ((corner[..., 0] + dx) * grid + (corner[..., 1] + dy)) * grid + (corner[..., 2] + dz)
                value = value + (wx * wy * wz)[..., None] * volume[index]
    return torch.cat([value, outside], -1)


def _block(x, bias, w, prefix, heads):
    """lp_ropenet3.SelfBlock: pre-norm self-attention + MLP with the additive key mask."""
    count, tokens, width = x.shape
    head = width // heads
    y = F.layer_norm(x, (width,), w[prefix + "n1.weight"], w[prefix + "n1.bias"])
    q, k, v = F.linear(y, w[prefix + "qkv.weight"], w[prefix + "qkv.bias"]).reshape(
        count, tokens, 3, heads, head).permute(2, 0, 3, 1, 4)
    attention = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(head) + bias, -1)
    x = x + F.linear((attention @ v).transpose(1, 2).reshape(count, tokens, width), w[prefix + "o.weight"],
                     w[prefix + "o.bias"])
    y = F.layer_norm(x, (width,), w[prefix + "n2.weight"], w[prefix + "n2.bias"])
    return x + F.linear(F.gelu(F.linear(y, w[prefix + "mlp.0.weight"], w[prefix + "mlp.0.bias"])),
                        w[prefix + "mlp.2.weight"], w[prefix + "mlp.2.bias"])


def _pooled_samples(w, prefix, volume, lo, hi, obj, start, end, count, grid):
    """``count`` lookups along each point's segment start -> end (B, m, 3) at t = k / (count + 1), k = 1 .. count (t
    float32, divided on the CPU), the per-sample MLP ``prefix`` ([lookup, t] -> width -> width), max and mean pooled:
    (B, m, 2 width)."""
    t = (torch.arange(1, count + 1, dtype=torch.float32) / (count + 1)).to(device=start.device, dtype=start.dtype)
    chains, tokens = start.shape[:2]
    along = start[:, :, None] + t[None, None, :, None] * (end - start)[:, :, None]           # (B, m, count, 3)
    lookup = trilinear_flat(volume, lo, hi, obj, along.reshape(chains, tokens * count, 3), grid).reshape(
        chains, tokens, count, -1)
    sample = torch.cat([lookup, t[None, None, :, None].expand(chains, tokens, -1, 1)], -1)
    sample = F.linear(F.gelu(F.linear(sample, w[prefix + ".0.weight"], w[prefix + ".0.bias"])),
                      w[prefix + ".2.weight"], w[prefix + ".2.bias"])
    return torch.cat([sample.max(2).values, sample.mean(2)], -1)


def chain_query(weights: dict, config: dict, volume, lo, hi, latent, obj, points, reference, valid, geometry,
                finger=None):
    """raw (B,) of B chains (lp_ropenet5.ChainQuery5.forward): ``weights`` the query's parameters, ``config`` grid /
    layers / heads / fourier / samples / layout / link_points / link_samples, ``volume`` (objects x G^3, C), ``lo`` /
    ``hi`` (objects, 3), ``latent`` (objects, dz), ``obj`` (B,) int64 object rows, ``points`` / ``reference`` (B, n, 3)
    the chains' nodes, ``valid`` (B, n) bool, ``geometry`` (B, 3 n - 1) (node radii [m], link bounds x 10 [m],
    validity), ``finger`` (B,) int64 each chain's finger (the node layout). The query points are the n nodes and - the
    generic layout - ``link_points`` points per link (at the float32 fractions LINK_POINT_FRACTIONS); each also reads
    the volume at ``samples`` points along its straight segment to its reference point, t = k / (samples + 1) for k =
    1 .. samples; a per-sample MLP of [lookup (C + 1), t] max and mean pooled over the samples extends the point's
    token inputs; the node layout adds ``link_samples`` samples along each node's segment to the next node through a
    second MLP (zero where the next node is padding or absent) and replaces the point / radius / length embeddings by
    the (finger, node) identity embedding. The device's dtype throughout (float64 in the tests' references; the
    fractions are float32 constants, as the reference's buffers; t is divided on the CPU, correctly rounded as
    ChainQuery5's buffer and the fused kernel's - a CUDA tensor divided by a scalar is multiplied by its reciprocal, 1
    ulp off for some k)."""
    w = weights
    nodes = points.shape[1]
    links = int(config["link_points"])
    node_layout = str(config["layout"]) == "nodes"
    if links:
        fraction = torch.tensor(LINK_POINT_FRACTIONS[links], dtype=torch.float32, device=points.device).to(points.dtype)
        link_valid = valid[:, 1:] & valid[:, :-1]
        between = (points[:, :-1, None] + fraction[None, None, :, None]
                   * (points[:, 1:, None] - points[:, :-1, None])).flatten(1, 2)
        between_ref = (reference[:, :-1, None] + fraction[None, None, :, None]
                       * (reference[:, 1:, None] - reference[:, :-1, None])).flatten(1, 2)
        token_valid = torch.cat([valid, link_valid[:, :, None].expand(-1, -1, links).flatten(1)], 1)
        p, pr = torch.cat([points, between], 1), torch.cat([reference, between_ref], 1)
    else:
        token_valid, p, pr = valid, points, reference
    grid = int(config["grid"])
    local = trilinear_flat(volume, lo, hi, obj, p, grid)
    count = int(config["fourier"])
    feats = [p, pr, p - pr, fourier(p, count), fourier(pr, count), fourier(p - pr, count, 10.0), local,
             _pooled_samples(w, "smp", volume, lo, hi, obj, p, pr, int(config["samples"]), grid)]
    if node_layout:
        following = torch.cat([p[:, 1:], p[:, -1:]], 1)                                   # the next node (last: itself)
        keep = torch.cat([token_valid[:, 1:] & token_valid[:, :-1], torch.zeros_like(token_valid[:, :1])], 1)
        feats.append(_pooled_samples(w, "lnk", volume, lo, hi, obj, p, following, int(config["link_samples"]), grid)
                     * keep.to(p.dtype)[..., None])
    x = torch.cat(feats, -1)
    x = F.linear(F.gelu(F.linear(x, w["tok.0.weight"], w["tok.0.bias"])), w["tok.2.weight"], w["tok.2.bias"])
    if node_layout:
        x = x + w["id_emb"][finger]
    else:
        x = x + w["pt_emb"][None]
        radii = geometry[:, :nodes]
        embedded = [F.linear(radii[..., None] * 100.0, w["rad_emb.weight"], w["rad_emb.bias"])]
        if links:
            lengths = geometry[:, nodes:2 * nodes - 1]
            lengths = lengths[:, :, None].expand(-1, -1, links).flatten(1)
            embedded.append(F.linear(lengths[..., None] * 10.0, w["len_emb.weight"], w["len_emb.bias"]))
        x = x + torch.cat(embedded, 1)
    x = torch.cat([w["cls"].expand(len(x), -1, -1), x], 1)
    scale, shift = F.linear(latent[obj], w["film.weight"], w["film.bias"]).chunk(2, -1)
    x = x * (1.0 + scale[:, None]) + shift[:, None]
    mask = ~torch.cat([torch.ones_like(token_valid[:, :1]), token_valid], 1)
    bias = torch.where(mask, torch.full(mask.shape, -1e9, dtype=x.dtype, device=x.device),
                       torch.zeros(mask.shape, dtype=x.dtype, device=x.device))[:, None, None, :]
    for block in range(int(config["layers"])):
        x = _block(x, bias, w, f"blocks.{block}.", int(config["heads"]))
    x = F.layer_norm(x, (x.shape[-1],), w["out_n.weight"], w["out_n.bias"])
    node_tokens = x[:, 1:1 + nodes]                                       # the head on every node token
    return F.linear(F.gelu(F.linear(node_tokens, w["head.0.weight"], w["head.0.bias"])), w["head.2.weight"],
                    w["head.2.bias"])[..., 0]


# -- the composition ------------------------------------------------------------------------------------------------------

@wp.kernel
def rope_hand_terms(raw: wp.array(dtype=float), straight: wp.array(dtype=float), charged: wp.array(dtype=float),
                    excess_unit: float, detour_weight: float, node_excess: wp.array(dtype=float),
                    node_excess_weight: float, chain_ok: wp.array2d(dtype=int), point_valid: wp.array2d(dtype=int),
                    aggregation: int, value: wp.array2d(dtype=float), excess_max: wp.array(dtype=float)):
    """Environment n: per valid point k of each valid chain f its value v_k = c_k + kappa u relu(raw_k) + k w_k
    (``charged`` c_k = s_k + depth_k, ``straight`` s_k, ``raw`` the query's per-node output, ``excess_unit`` u,
    ``detour_weight`` kappa, ``node_excess`` w_k the node's way-table detour excess, ``node_excess_weight`` k; flat
    (environments x chains x points,) arrays), the chain value D_f = mean_k / sum_k / max_k v_k (``aggregation`` 0 / 1
    / 2) into ``value`` (NaN for an invalid chain - the best-so-far chain quantities' input, best_progress.py) and Xc
    = max over the valid chains of D_f - the same aggregate of s_k (0 without any; a log) into ``excess_max``."""
    n = wp.tid()
    chains = chain_ok.shape[1]
    points = point_valid.shape[1]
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
                if point_valid[f, k] != 0:
                    i = (n * chains + f) * points + k
                    r = raw[i]
                    if r < 0.0:
                        r = 0.0
                    v = charged[i] + detour_weight * (excess_unit * r) + node_excess_weight * node_excess[i]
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


class HandRopeValue:
    """The rope value of one rank's target rows on the device. ``grasp_ids`` (T,): per row of the node term's target
    table (its sorted target-id order) that row's grasp id (TargetSet.grasp_ids; the file's target ids are grasp ids);
    refused (ValueError) unless the file holds every one; ``detour_weight``: the composition's kappa (finite, >= 0, so
    v_k >= s_k + depth_k); ``normalisation``: the aggregation over the chain's points, "mean", "sum" or "max"
    (``aggregation`` 0 / 1 / 2); ``node_excess_weight``: k (finite, >= 0). Only the objects these rows reference are held: their cached volumes (read in place from the file), boxes,
    latents and FiLM table; ``object_rows`` the file's object row of each local object (ascending), ``object_slot`` its
    pack object id, ``target_object`` (T,) each row's local object row, ``reference`` (T, 5, 5, 3) its padded reference
    chains, ``chain_geometry`` (5, 14) / ``chain_valid`` (5, 5) int32 the per-finger chain geometry and point validity,
    ``chain_links`` / ``chain_offsets`` (5, 5) / (5, 5, 3) each point's link and link-frame offset. ``bind(count)``:
    the environments' chain buffers (the node kernel writes points / reference / object, per point straight /
    charged / excess, ok; the query raw per node); ``__call__``: the per-tick query + composition; ``query(buffers)``:
    the reference forward (raw (chains, 5))."""

    def __init__(self, path, grasp_ids, device, detour_weight: float = DETOUR_WEIGHT,
                 normalisation: str = NORMALISATION, node_excess_weight: float = 0.0):
        self.device = torch.device(device)
        self.path = str(path)
        detour_weight = float(detour_weight)
        if not math.isfinite(detour_weight) or detour_weight < 0.0:
            raise ValueError(f"The rope value's detour weight must be finite and non-negative, got {detour_weight}.")
        self.detour_weight = detour_weight
        if normalisation not in NORMALISATIONS:
            raise ValueError(f"The rope value's normalisation must be one of {NORMALISATIONS}, got {normalisation!r}.")
        self.normalisation = normalisation
        node_excess_weight = float(node_excess_weight)
        if not math.isfinite(node_excess_weight) or node_excess_weight < 0.0:
            raise ValueError(f"The node excess weight must be finite and non-negative, got {node_excess_weight}.")
        self.node_excess_weight = node_excess_weight
        data = load_rope_value(path)
        grasps = np.asarray(grasp_ids, dtype=np.int64).reshape(-1)
        stored = np.asarray(data["target_ids"], dtype=np.int64)
        rows = np.minimum(np.searchsorted(stored, grasps), len(stored) - 1)
        absent = np.unique(grasps[stored[rows] != grasps])
        if len(absent):
            raise ValueError(f"The rope value file {path} has no chains for {len(absent)} grasps of the run: "
                             f"{absent[:8].tolist()}{' ...' if len(absent) > 8 else ''}.")
        self.object_rows, local = np.unique(np.asarray(data["target_object"], dtype=np.int64)[rows],
                                            return_inverse=True)
        self.object_count = len(self.object_rows)
        self.object_slot = np.asarray(data["object_slot"], dtype=np.int64)[self.object_rows]       # pack object ids
        self.config = {key: int(data[key]) for key in ("grid", "d", "layers", "heads", "fourier", "samples",
                                                         "link_points", "link_samples")}
        self.config["layout"] = str(data["layout"])
        self.excess_unit = float(data["excess_unit"])

        def tensor(value, dtype=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=self.device)

        volume = np.asarray(data["volume"][self.object_rows], dtype=np.float32)                 # only these rows read
        self.volume = tensor(volume.reshape(-1, volume.shape[-1]))                        # (objects x G^3, channels)
        del volume
        self.lo, self.hi = tensor(data["lo"][self.object_rows]), tensor(data["hi"][self.object_rows])
        self.latent = tensor(data["latent"][self.object_rows])
        self.weights = {name: tensor(value) for name, value in data["weights"].items()}
        self.target_object = tensor(local.reshape(-1), torch.int64)
        self.reference = tensor(np.asarray(data["reference"], dtype=np.float32)[rows])          # (T, 5, 5, 3)
        self.chain_geometry = tensor(data["chain_geometry"])                                      # (5, 14)
        self.chain_valid = tensor(np.asarray(data["chain_valid"]).astype(np.int32), torch.int32)  # (5, 5)
        self.chain_links = [[str(link) for link in row] for row in data["chain_links"]]
        self.chain_offsets = np.asarray(data["chain_offsets"], dtype=np.float64)                  # (5, 5, 3)
        self.aggregation = NORMALISATIONS.index(normalisation)          # 0 mean, 1 sum, 2 max over the points
        del data                                                          # the file's arrays (and its map) released
        self.fused = None
        self._compose = None
        if self.device.type == "cuda":
            from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch

            from .hand_rope_cuda import FusedChainQuery

            self.fused = FusedChainQuery(self.weights, self.config["grid"], self.config["d"], self.config["layers"],
                                         self.config["samples"], CHAIN_POINTS, self.config["link_points"],
                                         self.config["link_samples"], self.volume, self.lo, self.hi, self.latent)
            self._compose = CachedLaunch(rope_hand_terms, self.device)
        self.count = None

    def chain_buffers(self, count: int) -> dict:
        """Fresh chain buffers of ``count`` environments (the node kernel's chain outputs and the query's inputs /
        output)."""
        chains = count * CHAIN_COUNT
        return {"points": torch.zeros(chains, CHAIN_POINTS, 3, device=self.device),
                "reference": torch.zeros(chains, CHAIN_POINTS, 3, device=self.device),
                "object": torch.zeros(chains, dtype=torch.int64, device=self.device),
                "straight": torch.zeros(chains, CHAIN_POINTS, device=self.device),
                "charged": torch.zeros(chains, CHAIN_POINTS, device=self.device),
                "ok": torch.zeros(count, CHAIN_COUNT, dtype=torch.int32, device=self.device),
                "excess": torch.zeros(chains, CHAIN_POINTS, device=self.device),
                "raw": torch.zeros(chains, CHAIN_POINTS, device=self.device),
                "value": torch.zeros(count, CHAIN_COUNT, device=self.device)}

    def bind(self, count: int) -> dict:
        """The environments' persistent chain buffers (allocated, and bound to the fused query, on the first call)."""
        if self.count != count:
            self.buffers = self.chain_buffers(count)
            self.valid = self.chain_valid.to(torch.uint8).repeat(count, 1).contiguous()      # (5 count, 5)
            self.geometry = self.chain_geometry.repeat(count, 1).contiguous()                # (5 count, 14)
            self.finger = torch.arange(CHAIN_COUNT, dtype=torch.int32, device=self.device).repeat(count)  # (5 count,)
            b = self.buffers
            if self.fused is not None:
                self.fused.bind(b["object"], b["points"], b["reference"], self.valid, self.geometry, self.finger,
                                b["raw"])
            self.count = count
        return self.buffers

    def query(self, buffers) -> torch.Tensor:
        """raw of the chains in ``buffers`` by the reference forward (chain_query in the buffers' dtype; the CPU path
        and the tests)."""
        count = buffers["points"].shape[0] // CHAIN_COUNT
        dtype = buffers["points"].dtype
        weights = {key: value.to(dtype) for key, value in self.weights.items()}
        finger = torch.arange(CHAIN_COUNT, device=self.device).repeat(count)
        return chain_query(weights, self.config, self.volume.to(dtype), self.lo.to(dtype), self.hi.to(dtype),
                           self.latent.to(dtype), buffers["object"], buffers["points"], buffers["reference"],
                           self.chain_valid.bool().repeat(count, 1), self.chain_geometry.repeat(count, 1).to(dtype),
                           finger)

    def __call__(self, value: torch.Tensor, excess_max: torch.Tensor) -> None:
        """This tick's chain values of the bound environments from the chain buffers the node kernel wrote: the query
        (one fused launch on CUDA), then the composition (one launch) into ``value`` (N, 5) D_f and ``excess_max`` (N,)
        Xc."""
        b = self.buffers
        args = (b["raw"].view(-1), b["straight"].view(-1), b["charged"].view(-1), self.excess_unit, self.detour_weight,
                b["excess"].view(-1), self.node_excess_weight, b["ok"], self.chain_valid, self.aggregation, value,
                excess_max)
        if self.fused is not None:
            self.fused()
            self._compose(self.count, args)
            return
        b["raw"].copy_(self.query(b))
        wp.launch(rope_hand_terms, dim=self.count,
                  inputs=[wp.from_torch(arg) if isinstance(arg, torch.Tensor) else arg for arg in args],
                  device=str(self.device))


__all__ = ["CHAIN_COUNT", "CHAIN_FINGERS", "CHAIN_POINTS", "CHAIN_SEGMENTS", "DETOUR_WEIGHT", "HandRopeValue", "LAYOUTS",
           "NORMALISATION", "NORMALISATIONS", "ROPE_VALUE_DIR", "ROPE_VALUE_FORMAT", "ROPE_VALUE_PATH",
           "ROPE_VALUE_RULE", "chain_layout", "chain_link", "chain_query", "load_rope_value", "query_weight_shapes",
           "rope_hand_terms", "stored_array"]
