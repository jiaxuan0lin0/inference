"""Arm-feasible starts of the FR3-mounted hand (AdjustOnTable; user 11-20, composite near starts 11-26).

The hand, the Sharpa collar, the bracket, link8 and link7 are one rigid body that the grasp fixes to the object, so
whether the arm can start near the grasp depends on where and how the object rests. Cells per target: orientation x
``ARM_START_YAW_BINS`` yaw bins x object positions on an ``ARM_START_CELL_M`` grid over ``ARM_START_REGION_M``.

- Near starts (user 11-26, "把手和物体的结合体最低点刚好放到桌面"): the composite - the object and the hand at the
  target's reference palm pose (object frame) at one of ``START_LEVELS`` (the open hand 0 to the grasp hand 1) - is one
  rigid body. Its orientations: the object's own stable poses (the rest pose and the bank poses of the row's rest mode;
  KIND_SELF_STABLE) and, later, tilts about the support polygon (KIND_HAND_SUPPORTED). Per (orientation, level) the
  composite is lowered until its lowest collider point is on the table top: the object rests on the table when it is
  the lower body, otherwise the hand sits COMPOSITE_HAND_GAP_M above the top (the reset IK's tolerance) and holds the
  object clear of it (``lift_m`` > 0; ``touching``: object / hand / both within COMPOSITE_TOUCH_M). Geometric checks
  only: the hand-object penetration of the level within HAND_OBJECT_PENETRATION_M (signed distance), the rigid tool
  (adapter pieces, link7) clear of the object, and per cell the reset IK at the composite's palm pose
  (manipulation/controllers/fr3_kinematics.py: seeds, DLS, joint margin, 2 mm / 1 deg, the exact table clearance, no
  self collision) with links 1..6 clear of the object at the cell centre's solution; the object's whole hull inside
  the table edges over the cell's jitter range (ARM_START_EDGE_MARGIN_M). No lift requirement and no physics gate;
  the reachability of the final lift and the arm's local mobility are stored as diagnostics only.
- Hover starts (user 11-26, every row): the object in a stable pose of the row's own mode (its rest pose and in-mode
  bank poses) at any yaw bin and position where its hull fits on the table; the hand from the hover palm draw
  (core/mdp/arm_reset.py). Nothing is chosen for reach.

The table stores per target its orientations (bank index, float32 quaternion, rest height, kind), per (orientation,
level) the lift and the touching body and its near cells as a bit mask over the orientation's cells, and per stable
orientation the hover cells' mask - not the arm solutions: the reset recomputes a cell centre's solution with the
generator's computation (``centre_palm_targets``, ``cell_kinematics``, ``grasp_seeds``: the same float32 problem,
seeds and kernel), solves the jittered placement from it and home, and keeps the cell centre when the jittered solve
fails (core/mdp/arm_reset.py). Generator: scripts/functional_grasping/adjustontable/derive_arm_starts.py. No Isaac
dependency.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from isaaclab.utils.math import combine_frame_transforms, quat_mul

from ..targets.rest_rule import REST_MODE_TOLERANCE_DEG
from .wrap_starts import INTERPOLATION_LEVELS

ARM_START_TABLE_KIND = "derived_input/arm_start_table"
ARM_START_TABLE_SCHEMA = "fr3_arm_start_table"
ARM_START_TABLE_VERSION = 6
# The object centre's start region in the environment frame, ((x min, x max), (y min, y max)) [m] - the FR3 base sits
# 0.50 m behind the origin, so x is 0.40 .. 0.60 m in its frame (0.30 .. 0.50 m until 11-25, the base 0.40 m behind).
# Confirmed by the user 11-20.
ARM_START_REGION_M: tuple[tuple[float, float], tuple[float, float]] = ((-0.10, 0.10), (-0.15, 0.15))
ARM_START_CELL_M = 0.05
ARM_START_YAW_BINS = 16
# The final lift's reachability (a diagnostic of the generator; the lift command range's top, stages/adjustontable/
# course/course.py LIFT_RISE_RANGE_M, in 1 cm steps, each from the previous solution and LIFT_CHECK_PERTURBATIONS fixed
# perturbations (N(0, 0.15 rad), drawn once)).
LIFT_CHECK_STEP_M = 0.01
LIFT_CHECK_TOP_M = 0.15
LIFT_CHECK_PERTURBATIONS = 7
LIFT_CHECK_PERTURBATION_RAD = 0.15
LIFT_CHECK_MAX_JUMP_RAD = 0.5
LIFT_CHECK_SEED = 7
# The composite's hand frames: the wrap table's levels (0 = the open hand, 1 = the grasp hand).
START_LEVELS: tuple[float, ...] = INTERPOLATION_LEVELS
# The composite rule (user 11-26): the hand-object penetration a level may have (coal's signed distance of the convex
# colliders, EPA depth) - only gross overlaps, fingers opened through the object; the grasp hand's 2-4 mm against the
# convex pieces is the dataset's own and the physics filter judges it (the preview's filter accepted 107 of 147
# level-1.0 starts) - the gap the hand keeps above the top when it is the composite's lowest body (the reset IK's tolerance,
# 2 mm / 1 deg, leaves at most that commanded penetration in practice), and the tolerance of the touching label.
HAND_OBJECT_PENETRATION_M = 5.0e-3
COMPOSITE_HAND_GAP_M = 1.0e-3
COMPOSITE_TOUCH_M = 1.0e-3
# Codex review 11-20 (lead): the whole object stays on the table - over a cell's whole jitter range (its yaw bin and its
# square) the object's collision hull, at the cell's orientation, keeps this much room to every table edge; a cell
# that cannot is dropped (near and hover cells alike). A target whose rigid tool (the adapter pieces with the collar,
# and link7 - fixed relative to the palm, so to the object) penetrates the object's colliders gets no near start.
ARM_START_EDGE_MARGIN_M = 0.02
# The table top in the environment frame (the arm cell's box table, scene_cfg.ArmTabletopSceneCfg).
ARM_CELL_TABLE_TOP_M = 0.0
# The kinds of an orientation (the object rests by itself / the hand holds it tilted) and of a drawn start: a near
# start of either kind, or the hover start.
KIND_SELF_STABLE, KIND_HAND_SUPPORTED, KIND_HOVER = 0, 1, 2
# The touching label's bits.
TOUCH_OBJECT, TOUCH_HAND = 1, 2

def grid_bins(grid: dict) -> tuple[int, int]:
    """The number of position bins along x and y of a grid (``generation_parameters()`` or a table's metadata)."""
    (x0, x1), (y0, y1) = grid["region_m"]
    return int(round((x1 - x0) / grid["cell_m"])), int(round((y1 - y0) / grid["cell_m"]))


def cell_centres(yaw_bin: torch.Tensor, x_bin: torch.Tensor, y_bin: torch.Tensor, grid: dict):
    """Yaw [rad] in [-pi, pi) and object xy [m] (environment frame) at the centres of a grid's cells."""
    (x0, _), (y0, _) = grid["region_m"]
    width = 2.0 * math.pi / grid["yaw_bins"]
    yaw = -math.pi + (yaw_bin.to(torch.float32) + 0.5) * width
    xy = torch.stack((x0 + (x_bin.to(torch.float32) + 0.5) * grid["cell_m"],
                      y0 + (y_bin.to(torch.float32) + 0.5) * grid["cell_m"]), dim=-1)
    return yaw, xy


def lift_heights() -> tuple[float, ...]:
    return tuple(LIFT_CHECK_STEP_M * k for k in range(1, int(round(LIFT_CHECK_TOP_M / LIFT_CHECK_STEP_M)) + 1))


def lift_perturbations() -> torch.Tensor:
    """The fixed perturbations of the lift check's seeds (heights, LIFT_CHECK_PERTURBATIONS, 7), float32."""
    generator = torch.Generator().manual_seed(LIFT_CHECK_SEED)
    return LIFT_CHECK_PERTURBATION_RAD * torch.randn(len(lift_heights()), LIFT_CHECK_PERTURBATIONS, 7,
                                                     generator=generator)


def lift_steps(device) -> tuple[tuple[float, ...], torch.Tensor]:
    """The continuous lift check's steps: the heights (floats) and per step the seed offsets from the previous solution
    on a device (steps, 1 + LIFT_CHECK_PERTURBATIONS, 7: zero, then the fixed perturbations)."""
    heights = lift_heights()
    seeds = torch.cat((torch.zeros(len(heights), 1, 7), lift_perturbations()), 1)
    return heights, seeds.to(device)


def continuous_lift_ok(kinematics, palm_position, palm_quaternion, q, steps, table_offset=None) -> torch.Tensor:
    """The generator's continuous lift from grasp solutions ``q`` (n, 7) of palm targets (base frame), batched without a
    host read (FR3PalmKinematics.lift_ok): whether every 1 cm step up to LIFT_CHECK_TOP_M has a solution from the
    previous step's (or one of its fixed perturbations) within LIFT_CHECK_MAX_JUMP_RAD, clear of the table and itself.
    ``steps``: ``lift_steps``. Every problem runs every step (a failed one stays failed); each step's solve and choice
    are the generator's for the problems still lifting."""
    heights, seed_offsets = steps
    return kinematics.lift_ok(palm_position, palm_quaternion, q, heights, seed_offsets, LIFT_CHECK_MAX_JUMP_RAD,
                              table_offset)


def object_start_pose(orientation_xyzw: torch.Tensor, rest_height_m: torch.Tensor, spawn_clearance_m: torch.Tensor,
                      yaw: torch.Tensor, xy: torch.Tensor, table_top_w: torch.Tensor):
    """The object's reset pose (world frame of the environment): the resting orientation turned by ``yaw`` about the
    world z axis, its centre at ``xy`` and, resting, ``rest_height_m`` above the table top, spawned ``spawn_clearance_m``
    higher (core/mdp/settled_wrap.py's placement). Returns (position (n, 3), quaternion xyzw (n, 4), resting z (n,))."""
    half = 0.5 * yaw
    turn = torch.zeros_like(orientation_xyzw)
    turn[:, 2], turn[:, 3] = torch.sin(half), torch.cos(half)
    quaternion = quat_mul(turn, orientation_xyzw)
    resting_z = table_top_w + rest_height_m
    position = torch.cat((xy, (resting_z + spawn_clearance_m).unsqueeze(-1)), dim=-1)
    return position, quaternion, resting_z


def palm_target_in_base(object_position, object_quaternion, palm_position_object, palm_quaternion_object, base_position):
    """The target's palm pose in the FR3 base frame (the base at the identity orientation) for object poses."""
    position, quaternion = combine_frame_transforms(object_position, object_quaternion, palm_position_object,
                                                    palm_quaternion_object)
    return position - base_position, quaternion


def cell_kinematics(device):
    """The reset IK of the arm cell: the box table in the FR3 base frame (the base at FR3_BASE_POSITION_M, identity
    orientation, its mount at the table top), shared by the generator and the reset."""
    from manipulation.controllers.fr3_kinematics import FR3PalmKinematics, IKSettings
    from manipulation.robots.fr3_sharpa_cfg import FR3_BASE_POSITION_M
    from manipulation.tasks.functional_grasping.core.scene.scene_cfg import ARM_TABLE_X_BOUNDS_M, ARM_TABLE_Y_BOUNDS_M

    x, y, z = FR3_BASE_POSITION_M
    return FR3PalmKinematics(device, (ARM_TABLE_X_BOUNDS_M[0] - x, ARM_TABLE_X_BOUNDS_M[1] - x),
                             (ARM_TABLE_Y_BOUNDS_M[0] - y, ARM_TABLE_Y_BOUNDS_M[1] - y), ARM_CELL_TABLE_TOP_M - z,
                             IKSettings())


def base_position(device) -> torch.Tensor:
    from manipulation.robots.fr3_sharpa_cfg import FR3_BASE_POSITION_M

    return torch.tensor(FR3_BASE_POSITION_M, dtype=torch.float32, device=device)


def placement() -> dict:
    """The cell's placement in the environment frame - the FR3 base, the table's footprint and top - that a start or
    grasp-height table is built for and must match at load (11-25: the base moved 10 cm; a table built for another
    placement would load silently and its cells and heights would be wrong)."""
    from manipulation.robots.fr3_sharpa_cfg import FR3_BASE_POSITION_M
    from manipulation.tasks.functional_grasping.core.scene.scene_cfg import ARM_TABLE_X_BOUNDS_M, ARM_TABLE_Y_BOUNDS_M

    return {"base_position_m": [float(v) for v in FR3_BASE_POSITION_M],
            "x_bounds_m": [float(v) for v in ARM_TABLE_X_BOUNDS_M],
            "y_bounds_m": [float(v) for v in ARM_TABLE_Y_BOUNDS_M],
            "table_top_m": float(ARM_CELL_TABLE_TOP_M)}


def require_placement(built: dict, path, keys=("base_position_m", "x_bounds_m", "y_bounds_m", "table_top_m")) -> None:
    """Refuse a derived arm table ``path`` whose recorded placement ``built`` differs from the cell's in ``keys`` (of
    placement(); the grasp-height table's table has no edges, so it records the base and the top only)."""
    live = {key: placement()[key] for key in keys}
    if {key: built.get(key) for key in live} != live:
        raise ValueError(f"{path} was built for the cell placement {built}, not this one {live}: rebuild it "
                         "(scripts/functional_grasping/adjustontable/derive_arm_starts.py, then "
                         "derive_arm_grasp_heights.py).")


def centre_palm_targets(orientation_xyzw, rest_height_m, start_offset_m, yaw_bin, x_bin, y_bin, grid,
                        palm_position_object, palm_quaternion_object, base):
    """The cell centres' object poses in the environment frame (``object_start_pose``: resting, then raised by
    ``start_offset_m`` - the spawn clearance plus a composite's lift) and the target palm poses in the FR3 base frame
    (``base`` (3,) or (n, 3): ``base_position``) at those object poses - the near start's own pose; all float32, the
    generator's and the reset's one computation of a cell's IK problem."""
    yaw, xy = cell_centres(yaw_bin, x_bin, y_bin, grid)
    position, quaternion, resting_z = object_start_pose(orientation_xyzw, rest_height_m, start_offset_m, yaw, xy,
                                                        torch.full_like(yaw, ARM_CELL_TABLE_TOP_M))
    palm_position, palm_quaternion = palm_target_in_base(position, quaternion, palm_position_object,
                                                         palm_quaternion_object, base.expand(len(yaw), 3))
    return yaw, xy, position, quaternion, resting_z, palm_position, palm_quaternion


def seed_tensors(device) -> tuple[torch.Tensor, torch.Tensor]:
    """The generator's seed bases and spread seeds on a device (core/mdp/arm_reset.py)."""
    from manipulation.controllers.fr3_kinematics import IKSettings
    from .arm_reset import ARM_IK_SEED_BASES, spread_seeds

    return (torch.tensor(ARM_IK_SEED_BASES, dtype=torch.float32, device=device),
            spread_seeds(IKSettings().joint_margin_rad).to(device))


def _wxyz_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(*np.shape(w), 3, 3)


class HandKinematics:
    """The Sharpa hand's collider hulls in the palm (C_MC) frame at any hand joints, from the composed asset's joint
    tree (assets/fr3_sharpa/fr3_sharpa_collision_hulls.npz, written by build_fr3_sharpa_asset.py): body1 = body0 x
    (pos0, rot0) x Rz(q) x (pos1, rot1)^-1, float64, numpy. ``bodies``: one convex hull per body; ``blocks``: each of
    a body's colliders' hulls (the palm's 19, two on most phalanges)."""

    def __init__(self, path, joint_names: Sequence[str]) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.bodies = {name.removeprefix("hand_body_").removesuffix("_vertices_m"): np.array(data[name])
                           for name in data.files if name.startswith("hand_body_")}
            self.blocks = {name: np.split(np.array(data[f"hand_block_{name}_vertices_m"]),
                                          np.cumsum(data[f"hand_block_{name}_counts"])[:-1])
                           for name in self.bodies}
            self.joints = list(zip(data["hand_joint_names"].tolist(), data["hand_joint_parent"].tolist(),
                                   data["hand_joint_child"].tolist(), data["hand_joint_revolute"].tolist(),
                                   data["hand_joint_pos0_m"], _wxyz_matrix(data["hand_joint_rot0_wxyz"]),
                                   data["hand_joint_pos1_m"], _wxyz_matrix(data["hand_joint_rot1_wxyz"])))
        self.column = {name: k for k, name in enumerate(joint_names)}

    def body_frames(self, hand_q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Every hand body's frame in the palm frame for hand joints (L, joints): name -> (rotation (L, 3, 3),
        position (L, 3))."""
        hand_q = np.atleast_2d(np.asarray(hand_q, dtype=np.float64))
        count = len(hand_q)
        frames = {"right_hand_C_MC": (np.broadcast_to(np.eye(3), (count, 3, 3)), np.zeros((count, 3)))}
        pending = list(self.joints)
        while pending:
            left = []
            for joint in pending:
                name, parent, child, revolute, pos0, rot0, pos1, rot1 = joint
                if parent not in frames:
                    left.append(joint)
                    continue
                angle = hand_q[:, self.column[name]] if revolute else np.zeros(count)
                c, s = np.cos(angle), np.sin(angle)
                turn = np.zeros((count, 3, 3))
                turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1], turn[:, 2, 2] = c, -s, s, c, 1.0
                rotation, position = frames[parent]
                joint_rotation = rotation @ rot0 @ turn
                frames[child] = (joint_rotation @ rot1.T,
                                 position + rotation @ pos0 - (joint_rotation @ rot1.T) @ pos1)
            if len(left) == len(pending):
                raise ValueError("The hand joint tree does not reach every body from the palm.")
            pending = left
        return frames

    def body_vertices(self, hand_q: np.ndarray) -> dict[str, np.ndarray]:
        """Every hand body's hull vertices in the palm frame for hand joints (L, joints): name -> (L, V, 3)."""
        frames = self.body_frames(hand_q)
        return {name: np.einsum("lij,vj->lvi", frames[name][0], vertices) + frames[name][1][:, None]
                for name, vertices in self.bodies.items()}

    def block_vertices(self, hand_q: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """Every collider block's hull vertices in the palm frame for hand joints (L, joints): [(body name, (L, V, 3))],
        the bodies in ``bodies`` order."""
        frames = self.body_frames(hand_q)
        return [(name, np.einsum("lij,vj->lvi", frames[name][0], block) + frames[name][1][:, None])
                for name, blocks in self.blocks.items() for block in blocks]


def home_joints(device) -> torch.Tensor:
    """The FR3 ready pose (7,): a cell's solution is the successful seed nearest to it (lead, 11-20: the branch the home
    start lives on, not a twisted one with J1 / J3 far from 0)."""
    from manipulation.robots.fr3_sharpa_cfg import FR3_HOME_JOINT_POS_RAD

    return torch.tensor(FR3_HOME_JOINT_POS_RAD, dtype=torch.float32, device=device)


def grasp_seeds(palm_quaternion: torch.Tensor, seeds: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """The generator's IK seeds of palm targets: arm_reset.heading_seeds over ``seed_tensors``."""
    from .arm_reset import heading_seeds

    return heading_seeds(palm_quaternion, *seeds)


def generation_parameters() -> dict:
    """The cell rule as recorded in the table and in the derived-cache key."""
    return {"schema": ARM_START_TABLE_SCHEMA, "version": ARM_START_TABLE_VERSION,
            "region_m": [list(r) for r in ARM_START_REGION_M], "cell_m": ARM_START_CELL_M,
            "yaw_bins": ARM_START_YAW_BINS, "table_top_m": ARM_CELL_TABLE_TOP_M,
            "orientations": "rest_pose_and_bank_poses_of_the_targets_rest_mode_self_stable",
            "rest_mode_tolerance_deg": REST_MODE_TOLERANCE_DEG,
            "near": {"rule": "composite_object_and_hand_at_the_reference_palm_lowest_collider_point_on_the_table_top",
                     "levels": list(START_LEVELS), "hand_object_penetration_m": HAND_OBJECT_PENETRATION_M,
                     "hand_gap_m": COMPOSITE_HAND_GAP_M, "touch_m": COMPOSITE_TOUCH_M,
                     "tool_object": "adapter_pieces_and_link7_clear_of_the_object_pieces_else_no_near_start",
                     "arm_object": "links_1_to_6_clear_of_the_object_pieces_at_the_cell_centre_solution",
                     "ik_problem": "palm_pose_of_the_composite_placed_at_the_cell_centre_spawn_clearance_plus_lift",
                     "solution": "successful_seed_nearest_to_the_fr3_home_in_joint_space", "lift_check": None,
                     "physics": None},
            "hover": "stable_orientations_of_the_mode_every_yaw_bin_and_position_with_the_hull_on_the_table",
            "edge_margin_m": ARM_START_EDGE_MARGIN_M,
            "edge_rule": "collision_hull_over_the_cells_yaw_bin_and_square_inside_the_table_by_the_margin_else_dropped",
            "placement": "rest_height_plus_spawn_clearance_plus_lift_yaw_about_world_z"}


def _cos_range(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact (min, max) of cos over the intervals [a, b] (b - a < 2 pi)."""
    turn = 2.0 * math.pi
    contains = lambda c: torch.floor((b - c) / turn) >= torch.ceil((a - c) / turn)  # noqa: E731
    ca, cb = torch.cos(a), torch.cos(b)
    return (torch.where(contains(math.pi), -1.0, torch.minimum(ca, cb)),
            torch.where(contains(0.0), 1.0, torch.maximum(ca, cb)))


def footprint_inside(hulls_m: Sequence[np.ndarray], orientations_xyzw: Sequence[np.ndarray],
                     packed: Sequence[np.ndarray], grid: dict, margin_m: float = ARM_START_EDGE_MARGIN_M,
                     device="cpu") -> list:
    """Per target (its collision hull (V, 3, object frame), its resting orientations (O, 4), its packed cells) and per
    cell whether the hull at the cell's resting orientation - turned about world z by any yaw of the cell's bin, its
    origin anywhere in the cell's square: the reset's whole jitter range - keeps ``margin_m`` to every table edge.
    Exact (each vertex's extreme over the yaw interval, plus the square's); float64 tensors over every target's
    (orientation, vertex) and cell on ``device``, the yaw bins in a fixed loop."""
    from manipulation.tasks.functional_grasping.core.scene.scene_cfg import ARM_TABLE_X_BOUNDS_M, ARM_TABLE_Y_BOUNDS_M

    f64 = dict(dtype=torch.float64, device=device)
    counts = [len(np.asarray(q).reshape(-1, 4)) for q in orientations_xyzw]
    width_v = max(len(h) for h in hulls_m)
    # Every target's hull padded with its first vertex (no new extreme), one row per (target, orientation).
    hulls = torch.tensor(np.stack([np.concatenate((h, np.repeat(h[:1], width_v - len(h), 0))) for h in hulls_m]), **f64)
    q = torch.tensor(np.concatenate([np.asarray(q, dtype=np.float64).reshape(-1, 4) for q in orientations_xyzw]),
                     **f64)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    rows = torch.stack((torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
                        torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1)), 1)
    target_of_row = torch.repeat_interleave(torch.arange(len(counts), device=device),
                                            torch.tensor(counts, device=device))
    planar = torch.einsum("rij,rvj->rvi", rows, hulls[target_of_row])  # (rows, V, 2)
    radius, angle = torch.hypot(planar[..., 0], planar[..., 1]), torch.atan2(planar[..., 1], planar[..., 0])
    width = 2.0 * math.pi / grid["yaw_bins"]
    # Per (row, yaw bin) the hull's x / y offsets from the origin over the bin (cos for x, sin = cos - pi/2).
    extents = torch.empty(4, len(q), grid["yaw_bins"], **f64)
    for b in range(grid["yaw_bins"]):
        a = angle + (-math.pi + b * width)
        cos_lo, cos_hi = _cos_range(a, a + width)
        sin_lo, sin_hi = _cos_range(a - 0.5 * math.pi, a + width - 0.5 * math.pi)
        extents[:, :, b] = torch.stack(((radius * cos_lo).amin(-1), (radius * cos_hi).amax(-1),
                                        (radius * sin_lo).amin(-1), (radius * sin_hi).amax(-1)))
    sizes = [len(p) for p in packed]
    cells = torch.tensor(np.concatenate([np.asarray(p, dtype=np.int64) for p in packed]), device=device)
    first_row = torch.repeat_interleave(torch.tensor(np.cumsum([0] + counts[:-1]), device=device),
                                        torch.tensor(sizes, device=device))
    orientation, yaw_bin, x_bin, y_bin = unpack_cells(cells, grid)
    row = first_row + orientation
    (x0, _), (y0, _) = grid["region_m"]
    cell = grid["cell_m"]
    cx_lo, cy_lo = x0 + x_bin * cell, y0 + y_bin * cell
    dx_lo, dx_hi, dy_lo, dy_hi = extents[:, row, yaw_bin]
    (tx0, tx1), (ty0, ty1) = ARM_TABLE_X_BOUNDS_M, ARM_TABLE_Y_BOUNDS_M
    inside = ((cx_lo + dx_lo >= tx0 + margin_m) & (cx_lo + cell + dx_hi <= tx1 - margin_m)
              & (cy_lo + dy_lo >= ty0 + margin_m) & (cy_lo + cell + dy_hi <= ty1 - margin_m))
    return np.split(inside.cpu().numpy(), np.cumsum(sizes)[:-1])


def pack_cells(orientation, yaw_bin, x_bin, y_bin, grid: dict):
    """One cell index from the target's orientation index and the bins."""
    nx, ny = grid_bins(grid)
    return ((orientation * grid["yaw_bins"] + yaw_bin) * nx + x_bin) * ny + y_bin


def unpack_cells(cell, grid: dict):
    nx, ny = grid_bins(grid)
    y_bin = cell % ny
    x_bin = (cell // ny) % nx
    yaw_bin = (cell // (ny * nx)) % grid["yaw_bins"]
    return cell // (ny * nx * grid["yaw_bins"]), yaw_bin, x_bin, y_bin


# The table's per-target arrays (``t<target id>_<name>`` in the assembled .npz; O orientations, L = len(START_LEVELS)
# levels, C = cells_per_orientation(grid) cells per orientation, packed bits in np.packbits order, cell index
# (yaw bin x nx + x bin) x ny + y bin):
# - bank_index (O,) int32: the stable pose's bank index, REST_POSE_INDEX (-1) for the dataset rest pose; a tilted
#   orientation carries its source pose's (its grasp height is not that pose's: tilt_from marks it);
# - orientation_xyzw (O, 4) float32: the resting orientation at yaw 0 (world frame, table top at z = 0);
# - rest_height_m (O,) float32: the object origin's height above the top resting in it (-lowest hull point; the target's
#   rest height for the rest pose), before the spawn clearance and the lift;
# - orientation_kind (O,) int8: KIND_SELF_STABLE or KIND_HAND_SUPPORTED;
# - tilt_from (O,) int16: a tilted orientation's source orientation (its row in these arrays), -1 for a stable one;
# - tilt_feature (O,) int16: the source's support feature it tilts about (edges first, then vertices of the support
#   polygon), -1 for a stable one; tilt_deg (O,) float32: the tilt angle, 0 for a stable one;
# - lift_m (O, L) float32: the composite's lift above the resting placement (0: the object rests on the top);
# - touching (O, L) uint8: TOUCH_OBJECT | TOUCH_HAND, the bodies within COMPOSITE_TOUCH_M of the top;
# - near_mask (O, L, ceil(C / 8)) uint8: the near cells of (orientation, level) - every check passed;
# - hover_mask (O, ceil(C / 8)) uint8: the hover cells of a stable orientation (the hull on the table), zero for a tilt.
# The object's start pose at a cell: the orientation turned by the cell's yaw about world z, its centre at the cell's
# xy, at rest_height_m + spawn clearance + lift_m above the top; a near start's palm at the target's reference palm
# pose in that object frame and its hand at the level times the grasp hand.
TABLE_ARRAYS = ("bank_index", "orientation_xyzw", "rest_height_m", "orientation_kind", "tilt_from", "tilt_feature",
                "tilt_deg", "lift_m", "touching", "near_mask", "hover_mask")


def cells_per_orientation(grid: dict) -> int:
    nx, ny = grid_bins(grid)
    return grid["yaw_bins"] * nx * ny


def entry_bytes(entry: dict) -> bytes:
    """One target's cache payload (.npz, compressed): TABLE_ARRAYS, the per-level hand-object penetration and the
    per-reason counts."""
    buffer = io.BytesIO()
    np.savez_compressed(buffer, bank_index=np.asarray(entry["bank_index"], dtype=np.int32),
                        orientation_xyzw=np.asarray(entry["orientation_xyzw"], dtype=np.float32).reshape(-1, 4),
                        rest_height_m=np.asarray(entry["rest_height_m"], dtype=np.float32),
                        orientation_kind=np.asarray(entry["orientation_kind"], dtype=np.int8),
                        tilt_from=np.asarray(entry["tilt_from"], dtype=np.int16),
                        tilt_feature=np.asarray(entry["tilt_feature"], dtype=np.int16),
                        tilt_deg=np.asarray(entry["tilt_deg"], dtype=np.float32),
                        lift_m=np.asarray(entry["lift_m"], dtype=np.float32),
                        touching=np.asarray(entry["touching"], dtype=np.uint8),
                        near_mask=np.asarray(entry["near_mask"], dtype=np.uint8),
                        hover_mask=np.asarray(entry["hover_mask"], dtype=np.uint8),
                        level_penetration_m=np.asarray(entry["level_penetration_m"], dtype=np.float32),
                        counts=np.asarray(entry["counts"], dtype=np.int64))
    return buffer.getvalue()


def read_entry(data: bytes) -> dict:
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return {name: np.array(archive[name]) for name in archive.files}


def write_arm_start_table(path: str | Path, entries: dict[int, dict], metadata: dict) -> None:
    arrays = {}
    for target_id, entry in sorted(entries.items()):
        for name in TABLE_ARRAYS:
            arrays[f"t{int(target_id)}_{name}"] = entry[name]
    near = {str(int(t)): int(np.unpackbits(e["near_mask"]).sum()) for t, e in sorted(entries.items())}
    payload = {**metadata, **generation_parameters(), "target_ids": sorted(int(t) for t in entries),
               "near_cell_counts": near,
               "hover_cell_counts": {str(int(t)): int(np.unpackbits(e["hover_mask"]).sum())
                                     for t, e in sorted(entries.items())}}
    with open(path, "wb") as handle:
        np.savez_compressed(handle, metadata=np.array(json.dumps(payload)), **arrays)


def read_metadata(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["metadata"]))


def start_classes(path: str | Path, target_ids: Sequence[int]):
    """(near-capable, hover start only) in the given order: the targets with near cells and those without."""
    near = read_metadata(path)["near_cell_counts"]
    return (tuple(int(t) for t in target_ids if near[str(int(t))] > 0),
            tuple(int(t) for t in target_ids if near[str(int(t))] == 0))


# The set bits of every byte value, and the mask bits one decode step reads (the loader's bounded host memory: 16 Mi
# cells, 2 MiB of masks per step, whatever the rank's target count).
_BYTE_BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)
DECODE_STEP_BITS = 1 << 24


def _decode_step(masks: np.ndarray) -> int:
    return max(1, DECODE_STEP_BITS // max(1, 8 * masks.shape[1]))


def row_cell_counts(masks: np.ndarray, per: int) -> np.ndarray:
    """(rows,) int64: the set cells of every mask row (rows, ceil(per / 8)) uint8 among its first ``per`` bits
    (np.packbits order), in steps of DECODE_STEP_BITS."""
    counts = np.empty(len(masks), dtype=np.int64)
    step = _decode_step(masks)
    for start in range(0, len(masks), step):
        block = masks[start:start + step]
        if per % 8:
            block = block.copy()
            block[:, -1] &= np.uint8((0xFF << (8 - per % 8)) & 0xFF)
        counts[start:start + step] = _BYTE_BITS[block].sum(axis=1, dtype=np.int64)
    return counts


def decode_cells(masks: np.ndarray, row_base: np.ndarray, per: int, out: np.ndarray) -> None:
    """The set cells of every mask row (rows, ceil(per / 8)) uint8 among its first ``per`` bits (np.packbits order) into
    ``out`` (int32, their total: row_cell_counts) in row order, then cell order: ``row_base[r] * per + cell`` (pack_cells
    with the orientation field ``row_base[r]``). Per DECODE_STEP_BITS bits one search of the non-zero bytes and one
    unpack of those alone."""
    width, step, position = masks.shape[1], _decode_step(masks), 0
    for start in range(0, len(masks), step):
        block = masks[start:start + step]
        where = np.flatnonzero(block)
        byte, bit = np.nonzero(np.unpackbits(block.reshape(-1)[where][:, None], axis=1))
        flat = where[byte]
        row = flat // width
        cell = (flat - row * width) * 8 + bit
        if per % 8:
            keep = cell < per
            row, cell = row[keep], cell[keep]
        value = row_base[start:start + step][row] * per + cell
        out[position:position + len(value)] = value
        position += len(value)
    if position != len(out):
        raise RuntimeError(f"The arm start table's masks decode to {position} cells, their counts to {len(out)}.")


# The loader's tolerance on a stored quaternion's norm (float32 storage of unit quaternions) and its slack on the
# rest-mode cosine (the stored orientations are float32; the generator's rule is exact).
ARM_START_UNIT_TOLERANCE = 1.0e-5
ARM_START_MODE_SLACK = 1.0e-6


def read_table_columns(path, target_ids: Sequence[int], rest_quaternion_xyzw) -> tuple[dict, dict[str, list]]:
    """An arm start table's metadata and the targets' columns (TABLE_ARRAYS, ``target_ids``' order), refused unless the
    table is of this code's generation (schema, version, orientation rule, rest-mode tolerance) and placement, and every
    target's columns are drawable as the reset draws them (Codex r13 on v5, kept for the v6 layout: a NaN quaternion
    passed the mode check; a target without a drawable cell drew index -1): its orientation columns one length (one
    row per orientation, one per (orientation, level), one mask byte per 8 cells of an orientation), its quaternions
    finite unit ones, its rest heights and lifts finite (lifts non-negative), its orientations of the two kinds - every
    self-stable one in the target's rest mode (the up axes within REST_MODE_TOLERANCE_DEG of
    ``rest_quaternion_xyzw``'s, (T, 4) in ``target_ids``' order; Codex r11 P1, the generator's rule), every tilt from
    one of its own self-stable orientations and without hover cells - and at least one hover cell (the hover start and
    the near fallback draw one). The loader's and the schema-4 converter's check."""
    from manipulation.tasks.functional_grasping.core.targets.rest_rule import up_axes

    columns = {name: [] for name in TABLE_ARRAYS}
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        current = generation_parameters()
        for name in ("schema", "version", "orientations", "rest_mode_tolerance_deg"):
            if metadata.get(name) != current[name]:
                raise ValueError(f"The arm start table {path} was derived with {name} {metadata.get(name)!r}; this "
                                 f"code reads {current[name]!r} (regenerate it, derive_arm_starts.py).")
        controls = metadata["controls"]
        require_placement({"base_position_m": controls["robot"]["base_position_m"],
                           "x_bounds_m": controls["table"]["x_bounds_m"],
                           "y_bounds_m": controls["table"]["y_bounds_m"],
                           "table_top_m": metadata["table_top_m"]}, path)
        for target_id in target_ids:
            for name in TABLE_ARRAYS:
                columns[name].append(np.asarray(data[f"t{int(target_id)}_{name}"]))
    grid = {name: metadata[name] for name in ("region_m", "cell_m", "yaw_bins")}
    per = cells_per_orientation(grid)
    width, levels = (per + 7) // 8, len(START_LEVELS)
    rest = np.asarray(torch.as_tensor(rest_quaternion_xyzw).detach().cpu(), dtype=np.float64).reshape(-1, 4)
    if len(rest) != len(target_ids):
        raise ValueError("The arm start table needs one rest orientation per target.")
    bound = math.cos(math.radians(REST_MODE_TOLERANCE_DEG)) - ARM_START_MODE_SLACK
    # Every target's first failed check in the order shapes, values, kinds, rest mode, hover cell (0: none), then the
    # first target with one is refused. The shapes per target (array metadata); the values over the concatenated
    # columns of the targets whose shapes hold, per orientation row, reduced to its target.
    failed = np.zeros(len(target_ids), dtype=np.int64)
    counts = np.zeros(len(target_ids), dtype=np.int64)
    for k in range(len(target_ids)):
        entry = {name: columns[name][k] for name in TABLE_ARRAYS}
        count = counts[k] = len(entry["bank_index"])
        shapes = {"bank_index": (count,), "orientation_xyzw": (count, 4), "rest_height_m": (count,),
                  "orientation_kind": (count,), "tilt_from": (count,), "tilt_feature": (count,), "tilt_deg": (count,),
                  "lift_m": (count, levels), "touching": (count, levels), "near_mask": (count, levels, width),
                  "hover_mask": (count, width)}
        if (any(entry[name].shape != shape for name, shape in shapes.items())
                or any(entry[name].dtype.kind not in "iu" for name in ("bank_index", "orientation_kind", "tilt_from"))
                or any(entry[name].dtype != np.uint8 for name in ("near_mask", "hover_mask"))):
            failed[k] = 1
    shaped = np.flatnonzero(failed == 0)
    cosine = first_row = None
    if len(shaped):
        count = counts[shaped]
        row_target = np.repeat(np.arange(len(shaped)), count)
        first_row = np.concatenate(([0], np.cumsum(count)[:-1]))

        def joined(name):
            return np.concatenate([columns[name][k] for k in shaped.tolist()])

        quaternions = joined("orientation_xyzw").astype(np.float64)
        norm = np.linalg.norm(quaternions, axis=1)
        lift = joined("lift_m").astype(np.float64)
        bad_value = ~(np.isfinite(quaternions).all(1) & (np.abs(norm - 1.0) <= ARM_START_UNIT_TOLERANCE)
                      & np.isfinite(joined("rest_height_m")) & np.isfinite(lift).all(1) & (lift >= 0.0).all(1))
        kind, source = joined("orientation_kind").astype(np.int64), joined("tilt_from").astype(np.int64)
        stable, tilted = kind == KIND_SELF_STABLE, kind == KIND_HAND_SUPPORTED
        hover_cells = row_cell_counts(joined("hover_mask"), per)
        own_count = count[row_target]
        source_row = first_row[row_target] + source.clip(0, np.maximum(own_count - 1, 0))
        bad_kind = (~(stable | tilted) | (stable & (source != -1)) | (tilted & ((source < 0) | (source >= own_count)))
                    | (tilted & ~stable[source_row]) | (tilted & (hover_cells > 0)))
        with np.errstate(divide="ignore", invalid="ignore"):
            own = up_axes(rest[shaped] / np.linalg.norm(rest[shaped], axis=1, keepdims=True))
            cosine = np.einsum("ij,ij->i", up_axes(quaternions / norm[:, None]), own[row_target])
        bad_mode = stable & (cosine < bound)
        hover_total = np.concatenate(([0], np.cumsum(hover_cells)))
        no_hover = hover_total[first_row + count] == hover_total[first_row]
        found = np.zeros((4, len(shaped)), dtype=bool)
        for code, bad in enumerate((bad_value, bad_kind, bad_mode)):
            found[code] = np.bincount(row_target[bad], minlength=len(shaped)) > 0
        found[3] = no_hover
        failed[shaped] = np.where(found.any(0), found.argmax(0) + 2, 0)
    refused = np.flatnonzero(failed)
    if len(refused):
        k = int(refused[0])
        target_id, code = int(target_ids[k]), int(failed[k])
        if code == 1:
            raise ValueError(f"The arm start table {path} stores target {target_id}'s columns in other shapes than one "
                             f"row per orientation, one per (orientation, level) and one mask byte per 8 cells of an "
                             f"orientation.")
        if code == 2:
            raise ValueError(f"The arm start table {path} stores a non-finite or non-unit orientation, or a non-finite "
                             f"rest height or lift, of target {target_id}.")
        if code == 3:
            raise ValueError(f"The arm start table {path} stores an orientation of target {target_id} of another "
                             f"kind, a tilt not from one of its own self-stable orientations, or a tilt's hover cell.")
        if code == 4:
            j = int(np.searchsorted(shaped, k))
            rows = slice(int(first_row[j]), int(first_row[j] + counts[k]))
            worst = float(cosine[rows][columns["orientation_kind"][k].astype(np.int64) == KIND_SELF_STABLE].min())
            raise ValueError(f"The arm start table {path} stores an orientation of target {target_id} "
                             f"{math.degrees(math.acos(min(1.0, max(-1.0, worst)))):.1f} deg off its rest mode "
                             f"(tolerance {REST_MODE_TOLERANCE_DEG} deg).")
        raise ValueError(f"The arm start table {path} stores no hover cell of target {target_id} (the hover start and "
                         f"the near fallback draw one): rebuild it (derive_arm_starts.py).")
    return metadata, columns


class ArmStartTable:
    """The selected targets' starts on the device, 4 B per stored cell. Per target slot its near cells grouped by
    (orientation, level) pair - both kinds pooled; a near draw picks one of the slot's pairs uniformly, then one of its
    cells (user 11-26) - and its hover cells (the stable orientations' on-table cells, drawn uniformly). Stored cells are
    ``pack_cells`` indices with the orientation field orientation x levels + level (level 0 for hover cells). Per
    orientation its bank index (REST_POSE_INDEX: the dataset rest pose), quaternion, rest height and kind (the label);
    per (orientation, level) the composite's lift. ``grid`` is the table's own (region, cell size, yaw bins)."""

    def __init__(self, path, target_ids: Sequence[int], device, *, target_set: str, rest_quaternion_xyzw) -> None:
        """``rest_quaternion_xyzw``: (T, 4) the targets' rest orientations (TargetSet schema 4) in ``target_ids``' order -
        every self-stable orientation the table stores for a target must lie in its rest mode (read_table_columns)."""
        from manipulation.tasks.functional_grasping.core.targets.derived_inputs import read_assembled

        read_assembled(path, ARM_START_TABLE_KIND, target_set=target_set)
        self.metadata, columns = read_table_columns(path, target_ids, rest_quaternion_xyzw)
        self.grid = {name: self.metadata[name] for name in ("region_m", "cell_m", "yaw_bins")}
        self.levels = len(START_LEVELS)
        per = cells_per_orientation(self.grid)
        # One decode over the targets' rows (in slot order): the near rows (orientation x levels + level per target),
        # the hover rows (one per orientation, stored at level 0); a row's set cells in cell order.
        orientation_count = [len(index) for index in columns["bank_index"]]
        orientations = np.asarray(orientation_count, dtype=np.int64)
        near_rows = np.concatenate([mask.reshape(-1, mask.shape[-1]) for mask in columns.pop("near_mask")])
        hover_rows = np.concatenate(columns.pop("hover_mask"))
        near_row_cells, hover_row_cells = row_cell_counts(near_rows, per), row_cell_counts(hover_rows, per)
        near_bounds = np.concatenate(([0], np.cumsum(orientations * self.levels)))
        hover_bounds = np.concatenate(([0], np.cumsum(orientations)))

        def per_slot(values, bounds):
            total = np.concatenate(([0], np.cumsum(values)))
            return total[bounds[1:]] - total[bounds[:-1]]

        near_count, hover_count = per_slot(near_row_cells, near_bounds), per_slot(hover_row_cells, hover_bounds)
        # The (orientation, level) pairs with near cells, in slot then row order, and each slot's number of them.
        paired = near_row_cells > 0
        sizes = near_row_cells[paired]
        slot_pairs = per_slot(paired.astype(np.int64), near_bounds)
        first_cell = np.cumsum(np.concatenate(([0], sizes[:-1]))).astype(np.int64)
        # Near cells first (every slot's, in slot order), then the hover cells, then one 0.
        cell = np.zeros(int(near_count.sum()) + int(hover_count.sum()) + 1, dtype=np.int32)
        near_local = np.arange(len(near_rows)) - np.repeat(near_bounds[:-1], orientations * self.levels)
        decode_cells(near_rows, near_local, per, cell[:int(near_count.sum())])
        del near_rows, near_local
        hover_local = np.arange(len(hover_rows)) - np.repeat(hover_bounds[:-1], orientations)
        decode_cells(hover_rows, hover_local * self.levels, per, cell[int(near_count.sum()):-1])
        del hover_rows, hover_local
        as_long = dict(dtype=torch.long, device=device)
        self.pair_first = torch.tensor(first_cell, **as_long)
        self.pair_count = torch.tensor(sizes, **as_long)
        self.slot_pair_first = torch.tensor(np.cumsum(np.concatenate(([0], slot_pairs[:-1]))), **as_long)
        self.slot_pair_count = torch.tensor(slot_pairs, **as_long)
        self.slot_near_first = torch.tensor(np.cumsum(np.concatenate(([0], near_count[:-1]))), **as_long)
        self.slot_near_count = torch.tensor(near_count, **as_long)
        self._search_bits = int(max(1, int(near_count.max()) if len(near_count) else 1)).bit_length()
        self.slot_hover_first = torch.tensor(int(near_count.sum()) + np.cumsum(np.concatenate(([0], hover_count[:-1]))),
                                             **as_long)
        self.slot_hover_count = torch.tensor(hover_count, **as_long)
        self.slot_kind = torch.where(self.slot_pair_count > 0, KIND_SELF_STABLE, KIND_HOVER)
        self.slot_orientation_first = torch.tensor(np.cumsum([0] + orientation_count[:-1]), **as_long)
        self.cell = torch.from_numpy(cell).to(device)
        self.bank_index = torch.tensor(np.concatenate(columns["bank_index"]), **as_long)
        self.orientation_xyzw = torch.tensor(np.concatenate(columns["orientation_xyzw"]).reshape(-1, 4), device=device)
        self.rest_height_m = torch.tensor(np.concatenate(columns["rest_height_m"]), device=device)
        self.orientation_kind = torch.tensor(np.concatenate(columns["orientation_kind"]).astype(np.int64),
                                             device=device)
        self.lift_m = torch.tensor(np.concatenate(columns["lift_m"]).reshape(-1), device=device)
        self.level = torch.tensor(START_LEVELS, dtype=torch.float32, device=device)

    @property
    def near_capable(self) -> torch.Tensor:
        """(T,) bool: the target slots with a near cell."""
        return self.slot_pair_count > 0

    def draw(self, slots: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
        """One stored cell per draw (its index in ``cell``): where ``near`` (the slot must be near-capable), one of the
        slot's (orientation, level) pairs uniformly and one of its cells uniformly; else one of its hover cells
        uniformly. No host synchronization."""
        u = torch.rand(2, len(slots), device=slots.device, dtype=torch.float64)
        pairs = self.slot_pair_count[slots]
        pair = self.slot_pair_first[slots] + torch.minimum((u[0] * pairs).long(), (pairs - 1).clamp_min(0))
        pair = torch.where(near, pair, torch.zeros_like(pair)).clamp_max(max(len(self.pair_count) - 1, 0))
        size = self.pair_count[pair] if len(self.pair_count) else torch.zeros_like(pair)
        first = self.pair_first[pair] if len(self.pair_count) else torch.zeros_like(pair)
        near_index = first + torch.minimum((u[1] * size).long(), (size - 1).clamp_min(0))
        hovers = self.slot_hover_count[slots]
        hover_index = self.slot_hover_first[slots] + torch.minimum((u[1] * hovers).long(), (hovers - 1).clamp_min(0))
        return torch.where(near, near_index, hover_index)

    def cells(self, stored: torch.Tensor, slots: torch.Tensor):
        """The stored cells ``stored`` (``draw``) of the target slots ``slots``: (bank index, quaternion xyzw, rest
        height, yaw bin, x bin, y bin, orientation kind, level, lift [m], the orientation's row in the table's
        orientation arrays)."""
        packed, yaw_bin, x_bin, y_bin = unpack_cells(self.cell[stored].long(), self.grid)
        orientation, level = packed // self.levels, packed % self.levels
        row = orientation + self.slot_orientation_first[slots]
        return (self.bank_index[row], self.orientation_xyzw[row], self.rest_height_m[row], yaw_bin, x_bin, y_bin,
                self.orientation_kind[row], self.level[level], self.lift_m[row * self.levels + level], row)

    def stored_index(self, slots: torch.Tensor, orientation: torch.Tensor, level: torch.Tensor,
                     cell: torch.Tensor) -> torch.Tensor:
        """The stored near index of (slot, orientation index within the slot, level index, cell index within the
        orientation) - the near-start filter's override (-1 where the slot does not store that near cell). A search
        over the slot's sorted near cells; no host synchronization."""
        nx, ny = grid_bins(self.grid)
        per_yaw = nx * ny
        packed = pack_cells(orientation * self.levels + level, cell // per_yaw, (cell // ny) % nx, cell % ny,
                            self.grid).to(self.cell.dtype)
        first = self.slot_near_first[slots]
        count = self.slot_near_count[slots]
        index = torch.zeros_like(slots)
        for shift in reversed(range(self._search_bits)):
            step = index + (1 << shift)
            probe = (first + step - 1).clamp(0, len(self.cell) - 1)
            index = torch.where((step <= count) & (self.cell[probe] <= packed), step, index)
        found = (index > 0) & (self.cell[(first + index - 1).clamp(0, len(self.cell) - 1)] == packed)
        return torch.where(found, first + index - 1, torch.full_like(index, -1))


__all__ = [
    "ARM_CELL_TABLE_TOP_M", "ARM_START_CELL_M", "ARM_START_EDGE_MARGIN_M", "ARM_START_MODE_SLACK", "ARM_START_REGION_M",
    "ARM_START_TABLE_KIND", "ARM_START_TABLE_SCHEMA", "ARM_START_TABLE_VERSION", "ARM_START_UNIT_TOLERANCE",
    "ARM_START_YAW_BINS", "ArmStartTable", "COMPOSITE_HAND_GAP_M", "COMPOSITE_TOUCH_M", "HAND_OBJECT_PENETRATION_M",
    "HandKinematics", "KIND_HAND_SUPPORTED", "KIND_HOVER", "KIND_SELF_STABLE", "LIFT_CHECK_MAX_JUMP_RAD",
    "START_LEVELS", "TABLE_ARRAYS", "TOUCH_HAND", "TOUCH_OBJECT", "base_position", "cell_centres", "cell_kinematics",
    "cells_per_orientation", "centre_palm_targets", "continuous_lift_ok", "decode_cells", "entry_bytes",
    "footprint_inside", "generation_parameters", "grasp_seeds", "grid_bins", "home_joints", "lift_heights",
    "lift_perturbations", "lift_steps", "object_start_pose", "pack_cells", "palm_target_in_base", "placement",
    "read_entry", "read_metadata", "read_table_columns", "require_placement", "row_cell_counts", "seed_tensors",
    "start_classes", "unpack_cells", "write_arm_start_table",
]
