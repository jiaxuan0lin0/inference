"""The place search (user 10-14): from a reference grasp that meets the table, find a nearby two-finger contact whose
hand stays above the table plane the object would rest on.

The search started as a put-down (user 10-14 ~11:40: the hand holds the object in the reference grasp 2 cm above the
table and puts it down in its rest orientation); the dataset grasps do not all hold the object in the air, and the user
recast it (user 10-14 ~15:15): "可以在空中直接固定方块然后让手开始探索，手的最低点不要比方块最低点的低 ... 调整过程中要把至少
两指接触的那个要求加上". Each episode fixes the object (kinematic, no gravity) in its catalog rest orientation at any yaw,
its lowest point PLACE_OBJECT_LIFT_M above the table top, and starts the hand in the target's exact reference grasp around
it, the hand joints commanded with the target's calibrated preload (the place start table; a reset otherwise commands
q* = q, and the dataset postures keep a gap of about 1 mm to their contacts). The hand then explores. The policy is only a
harvesting tool (user 10-14: "actor 可以用任何信息，我这个只为了拿到能初始的预备姿态，这个actor后面不会拿来训练的"; "我们的目标只是找到
一个有效的预抓取姿态，我们仅仅需要姿态"): its actor reads the same privileged context as the critic.

The certificate (every physics tick for 0.2 s, and still true at the control step's end): possession S2 (at least two
distinct fingers, each carrying CONTACT_FORCE_THRESHOLD_N of object load on its inner or side surfaces), force closure
q_FC >= PLACE_CLOSURE_MIN and rest compatibility h_rest >= 0 (user 10-14: strict), where

    h_rest = rest_height + min_{hand collision points x} u_rest . x^O

is the hand's lowest point above the table plane if the object stood at its catalog rest pose with the hand where it is
relative to it (u_rest: world +Z in the object frame at the rest pose; x^O: the point in the object frame) - "the hand's
lowest point not below the object's lowest point". The hand's collision geometry is per collision body the convex hull
of its colliders, Sharpa's high-fidelity hulls (data/hand_collision_hulls.json, 28 bodies, 958 vertices; written from
the FR3 hand's hull file by scripts/functional_grasping/pose_search/build_hand_collision_hulls.py), placed by the
simulator's body poses of the tick.

The force closure (user 10-14: "我觉得加入力闭合是一个比较好的方式 ... 两根手指侧面对夹这种也应该是力闭合的吧"; agreed with
gpt-6-astra, logs/training/place_search_20261014/codex_place rounds 7-11): q_FC is the certificate of
mdp/force_closure.py on the hand's accepted contacts of the tick (mdp/closure_contacts.py: finger inner and side surfaces,
the palm's grasping side, S2's finger floor; hard point contacts, mu 0.5, unit normal force, the object's frame), solved
at each control step's end and verified on every other tick (ClosureCertificate). PLACE_CLOSURE_MIN is an engineering
floor that excludes weak margins: on the fixed object the stably closed grasps keep 0.005-0.013, the sets on the closure
boundary (a two-point pinch, 211's reference) stay below 0.0024.

The running two-finger rule (user 10-14, "过程约束，容忍 50 ms"): the episode fails when S2 is not reached within
PLACE_S2_ACQUIRE_S of the reset, or once reached is missing for PLACE_S2_LOSS_TICKS consecutive physics ticks (0.05 s):
the search moves the reference grasp, it does not let go and grasp again elsewhere. The tolerance is the tracker's
``contact_place_s2_loss_ticks``; the gap arm (user 10-14, "对抓取保持的要求得放松一下") tolerates 0.5 s, long enough to let go
and grasp again - without the rule the hand let go at once and hovered until the time-out.

The guidance is one potential sampled at the end of every control step,

    p = G_c * psi(d) + omega(h_rest) * phi_FC  in [0, 2],    d = max(-h_rest, 0),

the tracker's AbsolutePotentialCredit receiving P = p / PLACE_POTENTIAL_NORMALIZATION in [0, 1] (its ledger clips to
[0, 1]; until 10-14 p went in unscaled and every closed grasp sat at the clip, whatever its height) with the reward weight
PLACE_POTENTIAL_WEIGHT = 8, i.e. 4 per unit of p (kept at a success and a time-out, zero at a failure):

* psi(d) = clip(ln((S + eps) / (d + eps)) / ln((S + eps) / eps), 0, 1) of the depth d of the hand below the table plane
  (S = 0.20 m, above the deepest reference 13.5 cm of 114; eps = 3 mm sets the slope near the plane): one at h_rest >= 0.
* G_c = min(n / 2, 1) of the number n of qualified fingers (the S2 contract): no credit without a finger on the object,
  half with one, full with two.
* phi_FC = g / 2 + clip(q_FC / PLACE_CLOSURE_MIN, 0, 1) / 2 of the step end's certificate: g = 1 - mean_j min(1, d_j)
  scores how closely the contacts reach the 12 axis wrenches (zero without contact; a one-sided touch already has some,
  an opposing contact raises it), the margin's half needs a positive q_FC and is full at the floor - nothing for pressing
  beyond it.
* omega(h) = 1 by default; the closure-gated arm (user 10-14: "在中间转移过程中可能并不需要力闭合"; agreed with gpt-6-astra,
  round 12) uses omega(h) = clip(1 + h / delta, 0, 1), delta = 1 cm: no closure term deeper than delta below the rest
  plane, where the hand may have to give the grasp up to climb, full at the plane, where the certificate needs it.
* The diagnostics also record the mean over the PLACE_PARTS (the five fingers and the palm; every collision body in one
  part) of psi(d_b), d_b the depth of part b's lowest point (gpt-6-astra rounds 15-16, the stapler probe); the potential
  reads the hand's minimum only.

The success pays 15 + 2 kappa, kappa = 1 / (1 + C) of the end grasp's distance from the reference,

    C = mean_i |p_i - p_i*|^2 / (3 cm)^2 + angle(n, n*)^2 / (30 deg)^2

over the five pad centres p_i (each elastomer link's URDF collision-vertex centroid, as the contact pool's
pad_contacts.py defined it) in the object frame and the palm's directed palmar normal n (palm +x): a small preference
for the nearer grasp, no running pull toward the reference. The hand control costs of Contact (over-limit commands, joint
load, feed-forward excess and fight) stay (user 10-14: "对超限以及力矩的那些惩罚还是保留").

This module has no simulator dependencies.
"""

from __future__ import annotations


import json
import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

# The potential: p in [0, 2] enters the ledger as p / PLACE_POTENTIAL_NORMALIZATION with the reward weight
# PLACE_POTENTIAL_WEIGHT (4 per unit of p).
PLACE_DEFICIT_SCALE_M = 0.20
PLACE_DEFICIT_EPSILON_M = 0.003
PLACE_CONTACT_FINGERS_FULL = 2
POTENTIAL_LEDGER_DIVISOR = 2.0
SEARCH_POTENTIAL_WEIGHT = 8.0
# The start: the fixed object's lowest point above the table top (the deepest reference hand reaches 13.5 cm below it).
OBJECT_HOVER_HEIGHT_M = 0.30
# The force closure's floor on q_FC (module docstring).
CLOSURE_MARGIN_FLOOR = 0.005
# The running two-finger rule: S2 within this time of the reset, then by default never missing for this many consecutive
# physics ticks (0.05 s at 240 Hz; the tracker's contact_place_s2_loss_ticks).
POSSESSION_ACQUIRE_S = 0.25
LOSS_CLOCK_INPUT_SCALE_TICKS = 12
# The success: 15 for the certificate, 2 kappa for the nearness of the end grasp to the reference.
PLACE_SUCCESS_REWARD = 15.0
PLACE_PAD_SCALE_M = 0.03
PLACE_PALM_NORMAL_SCALE_RAD = math.radians(30.0)
PLACE_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# The hand's parts for the per-part rest clearances: the five fingers (every collision body named after the finger,
# its metacarpal included), then the palm (every other body).
PLACE_PARTS = PLACE_FINGERS + ("palm",)
# The cooked PhysX collision hulls of the hand's collision bodies, in each rigid body's frame.
HAND_COLLISION_HULLS_PATH = Path(__file__).resolve().parent / "data" / "hand_collision_hulls.json"
HAND_COLLISION_HULLS_SCHEMA = 'sharpa_hand_collision_hulls'
# The shared actor/critic context: its columns, in order, and their encodings.
PLACE_CONTEXT_COLUMNS = (
    "thumb_qualified_force", "index_qualified_force", "middle_qualified_force", "ring_qualified_force",
    "pinky_qualified_force", "palm_object_force", "rest_clearance", "s2_reached", "s2_loss_ticks",
    "s2_acquire_time_left", "remaining_time", "certificate_window", "hold_record", "potential_baseline",
    "hand_object_body_max_force", "hand_object_sustained_ticks",
    *(f"closure_residual_{axis}_{sign}" for axis in ("fx", "fy", "fz", "tx", "ty", "tz") for sign in ("pos", "neg")),
    "closure_margin", "closure_certified",
)
SEARCH_CONTEXT_DIM = len(PLACE_CONTEXT_COLUMNS)
# The range-legality rule's context columns (mdp/contact_place_state.PLACE_RANGE_TOLERANCE_RAD's comment; gpt-6-astra
# round 50: joint positions alone do not show the support exemption), last in the context when the rule is on: one per
# hand joint in the hand action's order (the Sharpa hand's 22, model/action_mapping.HAND_FEEDFORWARD_DIM) - the latest
# tick's excess beyond the command range of each joint the object does not load, e / (e + PLACE_RANGE_COLUMN_SCALE_RAD)
# (zero inside the range or under support).
RANGE_CONTEXT_DIM = 22
PLACE_RANGE_COLUMN_SCALE_RAD = math.radians(1.0)
PLACE_FINGER_FORCE_SCALE_N = 1.0
PLACE_BODY_FORCE_SCALE_N = 25.0
PLACE_LENGTH_SCALE_M = 0.02
PLACE_SUSTAINED_TICKS_SCALE = 5.0


def rest_deficit_potential(rest_clearance_m: torch.Tensor) -> torch.Tensor:
    """psi in [0, 1] of the hand's depth below the table plane d = max(-h_rest, 0) (module docstring): one at
    h_rest >= 0, zero from S deep; an invalid clearance counts as zero."""
    scale, epsilon = PLACE_DEFICIT_SCALE_M, PLACE_DEFICIT_EPSILON_M
    valid = torch.isfinite(rest_clearance_m)
    deficit = (-torch.where(valid, rest_clearance_m, torch.zeros_like(rest_clearance_m))).clamp_min(0.0)
    value = torch.log((scale + epsilon) / (deficit + epsilon)) / math.log((scale + epsilon) / epsilon)
    return torch.where(valid, value.clamp(0.0, 1.0), torch.zeros_like(value))


def contact_factor(finger_contacts: torch.Tensor) -> torch.Tensor:
    """G_c = min(n / 2, 1) of the qualified fingers (N, 5) bool."""
    if finger_contacts.ndim != 2 or finger_contacts.shape[1] != len(PLACE_FINGERS):
        raise ValueError("The qualified fingers need shape (N, 5).")
    return (finger_contacts.sum(dim=-1).to(torch.float32) / PLACE_CONTACT_FINGERS_FULL).clamp(max=1.0)


def closure_potential(closure_margin: torch.Tensor, closure_guidance: torch.Tensor) -> torch.Tensor:
    """phi_FC in [0, 1] (module docstring): half the residual score g, half q_FC / PLACE_CLOSURE_MIN clipped to [0, 1];
    an uncertified -inf and any invalid value read zero."""
    guidance = torch.nan_to_num(closure_guidance.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
    margin = torch.nan_to_num(closure_margin.to(torch.float32) / CLOSURE_MARGIN_FLOOR, nan=0.0, posinf=0.0, neginf=0.0)
    return 0.5 * guidance + 0.5 * margin.clamp(0.0, 1.0)


def closure_margin_encoding(closure_margin: torch.Tensor) -> torch.Tensor:
    """The context's q_FC: q_FC / PLACE_CLOSURE_MIN clipped to [-1, 2]; uncertified (-inf) and invalid read -1."""
    ratio = torch.nan_to_num(closure_margin.to(torch.float32) / CLOSURE_MARGIN_FLOOR, nan=-1.0, posinf=2.0, neginf=-1.0)
    return ratio.clamp(-1.0, 2.0)


def closure_activation(rest_clearance_m: torch.Tensor, gate_m: float | None) -> torch.Tensor:
    """omega in [0, 1] of h_rest (module docstring): one everywhere without a gate; with ``gate_m`` = delta,
    clip(1 + h_rest / delta, 0, 1) - zero from delta below the rest plane, one at it; an invalid clearance reads zero."""
    if gate_m is None:
        return torch.ones_like(rest_clearance_m, dtype=torch.float32)
    valid = torch.isfinite(rest_clearance_m)
    clearance = torch.where(valid, rest_clearance_m, torch.zeros_like(rest_clearance_m)).to(torch.float32)
    return torch.where(valid, (1.0 + clearance / gate_m).clamp(0.0, 1.0), torch.zeros_like(clearance))


def part_mean_potential(part_clearance_m: torch.Tensor) -> torch.Tensor:
    """The mean over the parts (N, P) of psi of each part's depth below the rest plane (the diagnostics; module
    docstring); a part without a body (+inf) counts as clear, an invalid one as zero."""
    return rest_deficit_potential(part_clearance_m.clamp(max=0.0)).to(torch.float32).mean(dim=-1)


def height_potential(rest_clearance_m: torch.Tensor) -> torch.Tensor:
    """The height term's shape (N,): psi of the hand's depth below the rest plane."""
    return rest_deficit_potential(rest_clearance_m).to(torch.float32)


def placement_potential_terms(rest_clearance_m: torch.Tensor, finger_contacts: torch.Tensor,
                              closure_margin: torch.Tensor, closure_guidance: torch.Tensor,
                              gate_m: float | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The potential's terms, (N,) each: the height term G_c times ``height_potential``, phi_FC and its activation
    omega(h_rest)."""
    height = contact_factor(finger_contacts) * height_potential(rest_clearance_m)
    return height, closure_potential(closure_margin, closure_guidance), closure_activation(rest_clearance_m, gate_m)


def placement_potential(rest_clearance_m: torch.Tensor, finger_contacts: torch.Tensor, closure_margin: torch.Tensor,
                        closure_guidance: torch.Tensor, gate_m: float | None = None) -> torch.Tensor:
    """p = G_c H + omega(h_rest) phi_FC in [0, 2], (N,), H = psi(d); the credit receives
    p / PLACE_POTENTIAL_NORMALIZATION."""
    height, closure, activation = placement_potential_terms(rest_clearance_m, finger_contacts, closure_margin,
                                                            closure_guidance, gate_m)
    return height + activation * closure


def grasp_distance_cost(pads_object_m: torch.Tensor, reference_pads_object_m: torch.Tensor,
                        palm_normal_object: torch.Tensor, reference_palm_normal_object: torch.Tensor) -> torch.Tensor:
    """C of the end grasp against the reference (module docstring): pads (N, 5, 3) and palmar normals (N, 3) in the
    object frame; the normal angle is directed (opposite normals are 180 deg apart)."""
    if pads_object_m.shape[-2:] != (len(PLACE_FINGERS), 3) or reference_pads_object_m.shape != pads_object_m.shape:
        raise ValueError("The pad centres need shape (N, 5, 3) like their references.")
    pads = (pads_object_m - reference_pads_object_m).square().sum(dim=-1).mean(dim=-1) / PLACE_PAD_SCALE_M ** 2
    normal = torch.nn.functional.normalize(palm_normal_object, dim=-1)
    reference = torch.nn.functional.normalize(reference_palm_normal_object, dim=-1)
    # atan2 of the cross and dot products: accurate near 0 and 180 deg, where acos of a float32 dot loses ~3e-4 rad.
    angle = torch.atan2(torch.linalg.vector_norm(torch.cross(normal, reference, dim=-1), dim=-1),
                        (normal * reference).sum(dim=-1))
    return pads + (angle / PLACE_PALM_NORMAL_SCALE_RAD).square()


def grasp_closeness(cost: torch.Tensor) -> torch.Tensor:
    """kappa = 1 / (1 + C) in (0, 1]; an invalid cost counts as zero closeness."""
    return 1.0 / (1.0 + torch.nan_to_num(cost, nan=math.inf, posinf=math.inf, neginf=math.inf).clamp_min(0.0))


CLOSENESS_UTILITY_KIND = 'bounded_reciprocal_of_grasp_distance'


def closeness_utility(kappa: torch.Tensor, scale: float) -> torch.Tensor:
    """The success's bounded closeness utility U = 1 / (1 + C / scale) of kappa = 1 / (1 + C), written in kappa as
    scale kappa / (1 + (scale - 1) kappa): strictly increasing, U(0) = 0 (no or an invalid closeness), U(1) = 1, and
    U = 1/2 at C = scale (gpt-6-astra round 41: scale 20 spreads the distances 19-26 where the stapler families compete,
    which kappa compresses to 0.04-0.05). Non-finite or non-positive kappa counts as zero."""
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("The closeness utility needs a positive finite scale.")
    value = torch.nan_to_num(kappa, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
    return scale * value / (1.0 + (scale - 1.0) * value)


def softsign(value: torch.Tensor, scale: float) -> torch.Tensor:
    """value / sqrt(value^2 + scale^2) in (-1, 1), linear near zero; invalid values read zero."""
    value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    return value / torch.sqrt(value.square() + scale * scale)


def force_ratio(force_n: torch.Tensor, scale_n: torch.Tensor | float) -> torch.Tensor:
    """F / (F + F_s) in [0, 1); invalid or negative forces read zero."""
    force = torch.nan_to_num(force_n, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    return force / (force + scale_n)


@lru_cache(maxsize=2)
def load_hand_collision_hulls(path: str = str(HAND_COLLISION_HULLS_PATH)) -> dict[str, np.ndarray]:
    """The cooked hulls (data/hand_collision_hulls.json): body name -> vertices (K, 3) [m] in the body frame."""
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != HAND_COLLISION_HULLS_SCHEMA or payload.get("version") != 1:
        raise ValueError(f"{path} is not a version-1 hand collision hull table.")
    hulls = {}
    for name, vertices in payload["bodies"].items():
        array = np.asarray(vertices, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 3 or len(array) < 4 or not np.isfinite(array).all():
            raise ValueError(f"{path}: body {name} needs at least four finite vertices.")
        hulls[name] = array
    return hulls


@lru_cache(maxsize=1)
def _reference_hand_geometry():
    """Load the immutable URDF and hand collision meshes once per process."""
    from manipulation.robots.sharpa_hand_geometry import SharpaHandGeometry
    return SharpaHandGeometry()


@lru_cache(maxsize=1)
def pad_centres_local() -> np.ndarray:
    """(5, 3) [m]: each finger's elastomer link's URDF collision-vertex centroid in that link's frame (thumb first)."""
    geometry = _reference_hand_geometry()
    return np.stack([geometry.link_vertices[f"right_{finger}_elastomer"].mean(axis=0) for finger in PLACE_FINGERS])


def reference_grasp_features(hand_q_rad: Sequence[float], palm_position_object_m: Sequence[float],
                             palm_quaternion_object_xyzw: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """The reference grasp's five pad centres (5, 3) and palmar normal (3,) in the object frame (URDF kinematics)."""
    from manipulation.robots.sharpa_hand_geometry import quaternion_matrix

    frames = _reference_hand_geometry().link_frames(np.asarray(hand_q_rad, dtype=np.float64))
    palm = quaternion_matrix(palm_quaternion_object_xyzw)
    position = np.asarray(palm_position_object_m, dtype=np.float64)
    local = pad_centres_local()
    pads = []
    for index, finger in enumerate(PLACE_FINGERS):
        rotation, translation = frames[f"right_{finger}_elastomer"]
        pads.append(palm @ (rotation @ local[index] + translation) + position)
    return np.stack(pads), palm[:, 0].copy()


def reference_rest_clearance(hand_q_rad: Sequence[float], palm_position_object_m: Sequence[float],
                             palm_quaternion_object_xyzw: Sequence[float], rest_quaternion_xyzw: Sequence[float],
                             rest_height_m: float) -> float:
    """h_rest [m] of a grasp given by its joints and palm pose in the object frame (URDF kinematics, the cooked hulls):
    the hand's lowest point above the table plane with the object at its rest pose (origin ``rest_height_m`` up)."""
    from manipulation.robots.sharpa_hand_geometry import quaternion_matrix

    frames = _reference_hand_geometry().link_frames(np.asarray(hand_q_rad, dtype=np.float64))
    palm = quaternion_matrix(palm_quaternion_object_xyzw)
    position = np.asarray(palm_position_object_m, dtype=np.float64)
    up = quaternion_matrix(rest_quaternion_xyzw)[2, :]
    lowest = math.inf
    for name, vertices in load_hand_collision_hulls().items():
        rotation, translation = frames[name]
        lowest = min(lowest, float((((vertices @ rotation.T + translation) @ palm.T + position) @ up).min()))
    return float(rest_height_m) + lowest


class HandRestClearance:
    """h_rest of every environment (module docstring) from the simulator's hand body poses: per body the support of its
    cooked hull along the rest pose's up axis, the lowest body winning.

    ``body_vertices`` lists each collision body's hull vertices (K_b, 3) [m] in its frame, in the order of the body
    poses the call receives."""

    def __init__(self, body_vertices: Sequence[np.ndarray], device, dtype=torch.float32) -> None:
        if not body_vertices:
            raise ValueError("The hand rest clearance needs at least one body.")
        self._vertices = [torch.as_tensor(np.asarray(v), dtype=dtype, device=device).T.contiguous()
                          for v in body_vertices]
        self._cuda_vertices = None
        if self._vertices[0].is_cuda and dtype == torch.float32:
            sizes = [len(v) for v in body_vertices]
            self._cuda_vertices = torch.zeros(len(sizes), max(sizes), 3, dtype=dtype, device=device)
            for body, vertices in enumerate(body_vertices):
                self._cuda_vertices[body, :sizes[body]] = torch.as_tensor(np.asarray(vertices), device=device, dtype=dtype)
            self._cuda_sizes = torch.tensor(sizes, device=device, dtype=torch.int32)

    @property
    def body_count(self) -> int:
        return len(self._vertices)

    def heights(self, body_pose_w: torch.Tensor, object_pose_w: torch.Tensor, up_axis_object: torch.Tensor,
                rest_height_m: torch.Tensor) -> torch.Tensor:
        """Each body's lowest point above the rest plane (N, B) [m] of body poses (N, B, 7: position, xyzw quaternion),
        object poses (N, 7), the rest pose's up axis in the object frame (N, 3) and the object's rest height (N,)."""
        from isaaclab.utils.math import quat_apply, quat_apply_inverse

        if body_pose_w.ndim != 3 or body_pose_w.shape[1] != len(self._vertices) or body_pose_w.shape[-1] != 7:
            raise ValueError(f"The hand body poses need shape (N, {len(self._vertices)}, 7).")
        dtype = self._vertices[0].dtype
        if self._cuda_vertices is not None and body_pose_w.is_cuda:
            from manipulation.tasks.functional_grasping.core.scene.hull_support import hand_minimum
            return hand_minimum(body_pose_w.to(dtype), object_pose_w.to(dtype), up_axis_object.to(dtype),
                                rest_height_m.to(dtype), self._cuda_vertices, self._cuda_sizes)
        up_w = quat_apply(object_pose_w[:, 3:7].to(dtype), up_axis_object.to(dtype))
        heights = []
        for body, vertices in enumerate(self._vertices):
            pose = body_pose_w[:, body].to(dtype)
            direction = quat_apply_inverse(pose[:, 3:7], up_w)
            heights.append((direction @ vertices).amin(dim=-1)
                           + (up_w * (pose[:, :3] - object_pose_w[:, :3].to(dtype))).sum(-1))
        return rest_height_m.to(dtype)[:, None] + torch.stack(heights, dim=-1)

    def __call__(self, body_pose_w: torch.Tensor, object_pose_w: torch.Tensor, up_axis_object: torch.Tensor,
                 rest_height_m: torch.Tensor) -> torch.Tensor:
        """h_rest (N,) [m]: the lowest body's ``heights``."""
        return self.heights(body_pose_w, object_pose_w, up_axis_object, rest_height_m).amin(dim=-1)


def hand_part_index(body_name: str) -> int:
    """The PLACE_PARTS index of a hand collision body: the finger named in it (thumb first), else the palm."""
    name = body_name.lower()
    return next((index for index, finger in enumerate(PLACE_FINGERS) if finger in name), len(PLACE_FINGERS))


__all__ = [
    "HAND_COLLISION_HULLS_PATH",
    "HandRestClearance",
    "PLACE_BODY_FORCE_SCALE_N",
    "CLOSENESS_UTILITY_KIND",
    "CLOSURE_MARGIN_FLOOR",
    "PLACE_CONTACT_FINGERS_FULL",
    "PLACE_CONTEXT_COLUMNS",
    "SEARCH_CONTEXT_DIM",
    "PLACE_DEFICIT_EPSILON_M",
    "PLACE_DEFICIT_SCALE_M",
    "PLACE_FINGERS",
    "PLACE_FINGER_FORCE_SCALE_N",
    "PLACE_LENGTH_SCALE_M",
    "OBJECT_HOVER_HEIGHT_M",
    "PLACE_PAD_SCALE_M",
    "PLACE_PARTS",
    "PLACE_PALM_NORMAL_SCALE_RAD",
    "POTENTIAL_LEDGER_DIVISOR",
    "SEARCH_POTENTIAL_WEIGHT",
    "PLACE_RANGE_COLUMN_SCALE_RAD",
    "RANGE_CONTEXT_DIM",
    "POSSESSION_ACQUIRE_S",
    "LOSS_CLOCK_INPUT_SCALE_TICKS",
    "PLACE_SUCCESS_REWARD",
    "PLACE_SUSTAINED_TICKS_SCALE",
    "closure_activation",
    "closure_margin_encoding",
    "closure_potential",
    "contact_factor",
    "force_ratio",
    "closeness_utility",
    "grasp_closeness",
    "grasp_distance_cost",
    "hand_part_index",
    "height_potential",
    "load_hand_collision_hulls",
    "pad_centres_local",
    "part_mean_potential",
    "placement_potential",
    "placement_potential_terms",
    "reference_grasp_features",
    "reference_rest_clearance",
    "rest_deficit_potential",
    "softsign",
]










from isaaclab.utils.math import quat_apply_inverse









SEARCH_CONTEXT_KEY = "search_context"
