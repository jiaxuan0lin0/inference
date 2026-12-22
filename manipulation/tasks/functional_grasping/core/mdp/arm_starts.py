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
- Held-up near starts only from closed hands (v8, user 12-18): a (orientation, level) pair whose composite the hand
  holds up (``lift_m`` > 0) has near cells only at levels of at least SUSPENDED_START_MIN_LEVEL (the open hands
  below hold nothing up: 0 of 803 such smoke candidates held); the lower levels keep their on-table pairs.
- Initial hand feed-forward (v8, user 12-18): a held-up near start holds the object from its reset with the
  feed-forward ``ladder[rung]`` x ``feedforward_direction_nm`` clamped per joint to the hand's held feed-forward bound
  +-E (SharpaMITAction.set_reset_feedforward), constant from the reset's first tick (the near hold check applies the
  same): the direction the target's reference squeeze torque (the dataset's ``squeeze_joint_torque_nm`` of its build
  row; Dexonomy's J^T of 10 x the QP contact normal forces, per contact <= 1 and summed >= 1, for a 0.1 kg object),
  the rung per (orientation, level) and physics cell (``feedforward_rung`` (O, L, START_BINS), core/mdp/start_bins.py:
  the environment's object mass place x hand-object friction, a startup constant per environment) the smallest of the
  near hold check's ladder (metadata ``feedforward_ladder``) that holds the object at the cell's middle point (the
  median mass place of its mass bin, the median friction of its friction bin; start_bins.test_points), NO_RUNG where
  none does (the start is not drawn in that cell). A per-start and per-cell constant, never the episode's drawn mass;
  rung 0 (scale 0) on the table (lift 0) in every cell, folded in by fold_arm_start_rejects.py. The assembled table
  carries the direction, rung 0 on the table and NO_RUNG on the held-up pairs until folded (``assembled_entry``).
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
import warp as wp
from isaaclab.utils.math import combine_frame_transforms, quat_mul
from warp._src.types import is_array

from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

from ..kernels.launch import CachedLaunch
from ..targets.rest_rule import REST_MODE_TOLERANCE_DEG
from .start_bins import NO_RUNG
from .wrap_starts import INTERPOLATION_LEVELS

# The generator's per-target cache entries (derive_arm_starts.py, entry_bytes; the version is in their key).
ARM_START_TABLE_KIND = "derived_input/arm_start_table"
# The assembled table (write_arm_start_table): the targets' columns contiguous in one uncompressed .npz, read in place.
ARM_START_COLUMNS_KIND = "derived_input/arm_start_columns"
ARM_START_TABLE_LAYOUT = "per_target_contiguous_columns"
ARM_START_TABLE_SCHEMA = "fr3_arm_start_table"
ARM_START_TABLE_VERSION = 8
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
# Held-up near starts (lift > 0) only from levels at or above this (v8, user 12-18; module docstring).
SUSPENDED_START_MIN_LEVEL = 0.8
# The top-row cap (user 12-21): global B9 share 0.20 - native near starts at the ladder's top B row (B9: only the
# final hold and the lift left) make 0.20 of all native near starts. Per (physics bin, grasp) group with other near
# pairs the top-row share is capped at this value (ArmStartTable.cap_top_share; the freed weight to every other near
# pair in proportion, row-0 starts included); the groups with top-row pairs only keep theirs, so the cap is solved
# for the global share over the groups alike: (top-only groups + sum over the others of min(m, c)) / groups = 0.20
# over the training set's (bin, grasp) groups: c = 0.1880209802. Each (orientation, level) pair's start row from the
# near start row table (read_near_start_rows).
NEAR_TOP_ROW_SHARE_CAP = 0.18802
NEAR_START_ROWS_SCHEMA = "fr3_near_start_rows"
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


_CACHED_LAUNCHES: dict = {}


def launch_kernel(kernel, dim, args, device) -> None:
    """``kernel`` over ``dim`` with ``args`` (inputs then outputs: tensors for the array arguments - vector dtypes
    from their trailing dimension - scalars otherwise) on PyTorch's current stream: on CUDA a CachedLaunch
    (core/kernels/launch.py: packed once, an argument re-packed only when it changes; a plain wp.launch costs ~26 us
    plus ~7 us per tensor argument of host time), elsewhere wp.launch."""
    device = torch.device(device)
    if device.type == "cuda":
        key = (kernel, device.index)
        cached = _CACHED_LAUNCHES.get(key)
        if cached is None:
            cached = _CACHED_LAUNCHES[key] = CachedLaunch(kernel, device)
        cached(dim, args)
        return
    dtypes = [arg.type.dtype if is_array(arg.type) else None for arg in kernel.adj.args]
    wp.launch(kernel, dim=dim, inputs=[value if dtype is None else wp.from_torch(value, dtype=dtype)
                                       for value, dtype in zip(args, dtypes)], device=str(device))


@wp.func
def quat_mul_xyzw(a: wp.vec4, b: wp.vec4) -> wp.vec4:
    """isaaclab.utils.math.quat_mul (xyzw), term for term."""
    return wp.vec4(a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
                   a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                   a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
                   a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2])


@wp.func
def quat_apply_xyzw(q: wp.vec4, v: wp.vec3) -> wp.vec3:
    """isaaclab.utils.math.quat_apply (xyzw), term for term."""
    xyz = wp.vec3(q[0], q[1], q[2])
    t = wp.cross(xyz, v) * 2.0
    return v + q[3] * t + wp.cross(xyz, t)


@wp.kernel
def arm_cell_placement_kernel(
    orientation: wp.array(dtype=wp.vec4), rest_height: wp.array(dtype=wp.float32), offset: wp.array(dtype=wp.float32),
    yaw_bin: wp.array(dtype=wp.int64), x_bin: wp.array(dtype=wp.int64), y_bin: wp.array(dtype=wp.int64),
    jitter: wp.array(dtype=wp.vec3), centres: int, x0: float, y0: float, cell: float, yaw_width: float,
    table_top: float,
    palm_position_object: wp.array(dtype=wp.vec3), palm_quaternion_object: wp.array(dtype=wp.vec4),
    base: wp.array(dtype=wp.vec3),
    yaw_out: wp.array(dtype=wp.float32), xy_out: wp.array(dtype=wp.vec2), position_out: wp.array(dtype=wp.vec3),
    quaternion_out: wp.array(dtype=wp.vec4), resting_z_out: wp.array(dtype=wp.float32),
    palm_position_out: wp.array(dtype=wp.vec3), palm_quaternion_out: wp.array(dtype=wp.vec4),
):
    """``cell_placements`` per output row: rows below ``centres`` place draw ``row`` at its cell's centre, the others
    draw ``row - centres`` jittered by ``jitter`` (yaw bin and square fractions); the draw's palm inputs and base are
    row ``draw % len``. cell_centres, object_start_pose and palm_target_in_base in one thread."""
    r = wp.tid()
    d = r
    j = wp.vec3(0.0, 0.0, 0.0)
    if r >= centres:
        d = r - centres
        j = jitter[d]
    yaw = -wp.pi + (wp.float32(yaw_bin[d]) + 0.5) * yaw_width
    x = x0 + (wp.float32(x_bin[d]) + 0.5) * cell
    y = y0 + (wp.float32(y_bin[d]) + 0.5) * cell
    if r >= centres:
        yaw = yaw + j[0] * yaw_width
        x = x + j[1] * cell
        y = y + j[2] * cell
    half = 0.5 * yaw
    quaternion = quat_mul_xyzw(wp.vec4(0.0, 0.0, wp.sin(half), wp.cos(half)), orientation[d])
    resting_z = table_top + rest_height[d]
    position = wp.vec3(x, y, resting_z + offset[d])
    e = d % palm_position_object.shape[0]
    yaw_out[r] = yaw
    xy_out[r] = wp.vec2(x, y)
    position_out[r] = position
    quaternion_out[r] = quaternion
    resting_z_out[r] = resting_z
    palm_position_out[r] = position + quat_apply_xyzw(quaternion, palm_position_object[e]) - base[d % base.shape[0]]
    palm_quaternion_out[r] = quat_mul_xyzw(quaternion, palm_quaternion_object[e])


@wp.kernel
def arm_start_draw_kernel(
    u: wp.array2d(dtype=wp.float64), slots: wp.array(dtype=wp.int64), near: wp.array(dtype=wp.bool),
    bins: wp.array(dtype=wp.int64),
    slot_table_first: wp.array(dtype=wp.int64), slot_table_count: wp.array(dtype=wp.int64),
    table_pair: wp.array(dtype=wp.int64), bin_first: wp.array2d(dtype=wp.int64),
    bin_count: wp.array2d(dtype=wp.int64), bin_pair: wp.array(dtype=wp.int64),
    slot_table_top: wp.array(dtype=wp.int64), bin_top: wp.array2d(dtype=wp.int64),
    top_share: wp.array2d(dtype=wp.float64),
    pair_first: wp.array(dtype=wp.int64), pair_count: wp.array(dtype=wp.int64),
    slot_hover_first: wp.array(dtype=wp.int64), slot_hover_count: wp.array(dtype=wp.int64),
    stored: wp.array(dtype=wp.int64),
):
    """ArmStartTable.draw per draw: a near draw picks one of its slot's pairs usable in its physics bin - the slot's
    on-table pairs, then the bin's held-up pairs of the slot, each list with its top-row pairs last - by the class
    share ``top_share`` (b, s): the top-row class with that probability, else the other pairs, uniformly within the
    class (one uniform: its position inside the class's interval), then a cell of the pair; else a hover cell."""
    i = wp.tid()
    s = slots[i]
    zero = wp.int64(0)
    one = wp.int64(1)
    if near[i]:
        index = zero
        if pair_count.shape[0] > 0:
            b = bins[i]
            on_table = slot_table_count[s]
            held = bin_count[b, s]
            table_top = slot_table_top[s]
            held_top = bin_top[b, s]
            table_other = on_table - table_top
            held_other = held - held_top
            x = u[0, i]
            q = top_share[b, s]
            top = x < q
            k = zero
            if top:
                count = table_top + held_top
                k = wp.min(wp.int64(x / q * wp.float64(count)), wp.max(count - one, zero))
            else:
                count = table_other + held_other
                k = wp.min(wp.int64((x - q) / (wp.float64(1.0) - q) * wp.float64(count)), wp.max(count - one, zero))
            table_k = table_other
            held_k = held_other
            if top:
                table_k = table_top
                held_k = held_top
            pair = zero
            if k < table_k:
                offset = k
                if top:
                    offset = table_other + k
                pair = table_pair[wp.min(slot_table_first[s] + offset, wp.int64(table_pair.shape[0]) - one)]
            else:
                offset = k - table_k
                if top:
                    offset = held_other + k - table_k
                pair = bin_pair[wp.min(bin_first[b, s] + offset, wp.int64(bin_pair.shape[0]) - one)]
            size = pair_count[pair]
            index = pair_first[pair] + wp.min(wp.int64(u[1, i] * wp.float64(size)), wp.max(size - one, zero))
        stored[i] = index
    else:
        hovers = slot_hover_count[s]
        stored[i] = slot_hover_first[s] + wp.min(wp.int64(u[1, i] * wp.float64(hovers)),
                                                 wp.max(hovers - wp.int64(1), zero))


@wp.kernel
def arm_start_cells_kernel(
    stored: wp.array(dtype=wp.int64), slots: wp.array(dtype=wp.int64), cell: wp.array(dtype=wp.int32),
    yaw_bins: wp.int64, nx: wp.int64, ny: wp.int64, levels: wp.int64, slot_orientation_first: wp.array(dtype=wp.int64),
    bank_index: wp.array(dtype=wp.int64), orientation_xyzw: wp.array(dtype=wp.vec4),
    rest_height: wp.array(dtype=wp.float32), orientation_kind: wp.array(dtype=wp.int64),
    level_value: wp.array(dtype=wp.float32), lift: wp.array(dtype=wp.float32),
    bank_out: wp.array(dtype=wp.int64), orientation_out: wp.array(dtype=wp.vec4), rest_out: wp.array(dtype=wp.float32),
    yaw_bin_out: wp.array(dtype=wp.int64), x_bin_out: wp.array(dtype=wp.int64), y_bin_out: wp.array(dtype=wp.int64),
    kind_out: wp.array(dtype=wp.int64), level_out: wp.array(dtype=wp.float32), lift_out: wp.array(dtype=wp.float32),
    row_out: wp.array(dtype=wp.int64),
):
    """ArmStartTable.cells per draw: unpack_cells and the orientation / level gathers."""
    i = wp.tid()
    c = wp.int64(cell[stored[i]])
    y_bin_out[i] = c % ny
    x_bin_out[i] = (c / ny) % nx
    yaw_bin_out[i] = (c / (ny * nx)) % yaw_bins
    packed = c / (ny * nx * yaw_bins)
    level = packed % levels
    row = packed / levels + slot_orientation_first[slots[i]]
    bank_out[i] = bank_index[row]
    orientation_out[i] = orientation_xyzw[row]
    rest_out[i] = rest_height[row]
    kind_out[i] = orientation_kind[row]
    level_out[i] = level_value[level]
    lift_out[i] = lift[row * levels + level]
    row_out[i] = row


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
    generator's and the reset's one computation of a cell's IK problem (``cell_placements``: one launch)."""
    return cell_placements(orientation_xyzw, rest_height_m, start_offset_m, yaw_bin, x_bin, y_bin, grid,
                           palm_position_object, palm_quaternion_object, base)


def cell_placements(orientation_xyzw, rest_height_m, start_offset_m, yaw_bin, x_bin, y_bin, grid, palm_position_object,
                    palm_quaternion_object, base, jitter=None, centres=None):
    """The placements of D drawn cells (orientation (D, 4) xyzw, rest height, start offset, bins (D,)) and the target
    palm poses at them in the FR3 base frame, in one launch (arm_cell_placement_kernel): the first ``centres`` draws
    (default D) at their cell centres (``centre_palm_targets``), then with ``jitter`` (J, 3) (fractions of the yaw bin
    and the square, in [-0.5, 0.5)) the first J draws jittered. Draw d reads palm row d % len(palm_position_object) and
    base row d % len(base) (``base`` (3,) or (B, 3)). Returns (yaw (R,), xy (R, 2), object position (R, 3), quaternion
    xyzw (R, 4), resting z (R,), palm position (R, 3), palm quaternion (R, 4)) for R = centres + J rows; all float32,
    no host read."""
    count = len(yaw_bin) if centres is None else centres
    device = yaw_bin.device
    jittered = 0 if jitter is None else len(jitter)
    rows = count + jittered
    def f32(value, width=None):
        return value.to(device, torch.float32).reshape(-1, *(() if width is None else (width,))).contiguous()

    i64 = lambda value: value.to(device, torch.int64).contiguous()  # noqa: E731
    empty = lambda *shape: torch.empty(rows, *shape, dtype=torch.float32, device=device)  # noqa: E731
    out = (empty(), empty(2), empty(3), empty(4), empty(), empty(3), empty(4))
    (x0, _), (y0, _) = grid["region_m"]
    if rows:
        jitter = torch.zeros(1, 3, dtype=torch.float32, device=device) if jitter is None else f32(jitter, 3)
        launch_kernel(arm_cell_placement_kernel, rows,
                      [f32(orientation_xyzw, 4), f32(rest_height_m), f32(start_offset_m), i64(yaw_bin), i64(x_bin),
                       i64(y_bin), jitter, count, float(x0), float(y0), float(grid["cell_m"]),
                       2.0 * math.pi / grid["yaw_bins"], ARM_CELL_TABLE_TOP_M, f32(palm_position_object, 3),
                       f32(palm_quaternion_object, 4), f32(base, 3), *out], device)
    return out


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
    tree (assets/fr3_sharpa/fr3_sharpa_hifi_newton_collision_hulls.npz, written by
    build_fr3_sharpa_hifi_newton_asset.py): body1 = body0 x (pos0, rot0) x Rz(q) x (pos1, rot1)^-1, float64, numpy.
    ``bodies``: one convex hull per body; ``blocks``: each of a body's colliders' hulls (the palm's 19, two on most
    phalanges)."""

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
                     "held_up_min_level": SUSPENDED_START_MIN_LEVEL,
                     "tool_object": "adapter_pieces_and_link7_clear_of_the_object_pieces_else_no_near_start",
                     "arm_object": "links_1_to_6_clear_of_the_object_pieces_at_the_cell_centre_solution",
                     "ik_problem": "palm_pose_of_the_composite_placed_at_the_cell_centre_spawn_clearance_plus_lift",
                     "solution": "successful_seed_nearest_to_the_fr3_home_in_joint_space", "lift_check": None,
                     "physics": None},
            "hover": "stable_orientations_of_the_mode_every_yaw_bin_and_position_with_the_hull_on_the_table",
            "edge_margin_m": ARM_START_EDGE_MARGIN_M,
            "edge_rule": "collision_hull_over_the_cells_yaw_bin_and_square_inside_the_table_by_the_margin_else_dropped",
            "placement": "rest_height_plus_spawn_clearance_plus_lift_yaw_about_world_z",
            "initial_feedforward": {"direction": "dataset_squeeze_joint_torque_nm_of_the_targets_build_row",
                                    "rung": "per_orientation_level_and_physics_cell_smallest_hold_check_ladder_rung_"
                                            "stable_at_the_cells_middle_point_folded_in_zero_on_the_table_"
                                            "no_rung_where_none",
                                    "applied": "held_up_near_starts_only_ladder_of_the_rung_x_direction_clamped_per_"
                                               "joint_to_the_hand_feedforward_bound_constant_from_the_reset"}}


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


# A target's arrays (O orientations, L = len(START_LEVELS) levels, C = cells_per_orientation(grid) cells per
# orientation, packed bits in np.packbits order, cell index (yaw bin x nx + x bin) x ny + y bin):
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
# - hover_mask (O, ceil(C / 8)) uint8: the hover cells of a stable orientation (the hull on the table), zero for a tilt;
# - feedforward_rung (O, L, START_BINS) uint8 (v8): per physics cell (core/mdp/start_bins.py, mass-major) the held-up
#   near start's initial hand feed-forward rung into the metadata's ``feedforward_ladder`` (module docstring), NO_RUNG
#   where the start is not usable in that cell; 0 in every cell where lift_m is 0;
# - feedforward_direction_nm (J,) float32: the target's reference squeeze torque [N m] in SHARPA_JOINT_NAMES order.
# The object's start pose at a cell: the orientation turned by the cell's yaw about world z, its centre at the cell's
# xy, at rest_height_m + spawn clearance + lift_m above the top; a near start's palm at the target's reference palm
# pose in that object frame, its hand at the level times the grasp hand and its held feed-forward ladder[rung of the
# environment's cell] x feedforward_direction_nm. The generator's per-target cache entry holds GENERATED_ARRAYS; the
# assembly adds the feed-forward columns (assembled_entry). The metadata records the ladder (``feedforward_ladder``,
# float32 values ascending from 0) and the physics cells (``start_bins``, start_bins.start_bins_metadata).
# The assembled table (ARM_START_COLUMNS_KIND, layout ARM_START_TABLE_LAYOUT; one uncompressed .npz, stored_arrays.py):
# ``target_ids`` (T,) int64 ascending, ``orientation_first`` (T + 1,) int64 (target k's orientation rows
# orientation_first[k] .. orientation_first[k + 1] - 1), every ORIENTATION_ARRAYS column of all targets concatenated in
# that order along its first axis (R rows, the dtypes above), ``feedforward_direction_nm`` (T, J) and ``metadata``. A
# training start maps it and copies only its targets' rows.
GENERATED_ARRAYS = ("bank_index", "orientation_xyzw", "rest_height_m", "orientation_kind", "tilt_from", "tilt_feature",
                    "tilt_deg", "lift_m", "touching", "near_mask", "hover_mask")
FEEDFORWARD_ARRAYS = ("feedforward_rung", "feedforward_direction_nm")
TABLE_ARRAYS = GENERATED_ARRAYS + FEEDFORWARD_ARRAYS
# The per-orientation columns (the others are per target).
ORIENTATION_ARRAYS = GENERATED_ARRAYS + ("feedforward_rung",)
TABLE_MEMBERS = frozenset({"metadata", "target_ids", "orientation_first", *TABLE_ARRAYS})


def feedforward_metadata(mass_contract: dict, ladder=None) -> dict:
    """The table metadata of the feed-forward rungs: ``feedforward_ladder`` (``ladder``, default FEEDFORWARD_LADDER, as
    float32 values) and ``start_bins`` for the training's randomization (the pair-friction materials, the object mass
    model ``mass_contract`` - the target set's, object_density.target_set_mass_contract, or its recorded
    mass_model_record -, the friction factor ranges and classes) - the randomization the near hold check holds at."""
    from manipulation.physics.newton.pair_friction import PairFrictionCfg

    from ..scene.friction import CLASS_SURFACE, TRAINING_FRICTION_RANGES
    from .start_bins import FEEDFORWARD_LADDER, NO_RUNG, start_bins_metadata

    values = np.asarray(FEEDFORWARD_LADDER if ladder is None else ladder, dtype=np.float32)
    if not (values.ndim == 1 and len(values) and np.isfinite(values).all() and values[0] == 0.0
            and (np.diff(values) > 0.0).all() and len(values) <= NO_RUNG):
        raise ValueError("The feed-forward ladder must be distinct finite float32 scales ascending from 0.")
    return {"feedforward_ladder": [float(v) for v in values],
            "start_bins": start_bins_metadata(PairFrictionCfg().class_mu, mass_contract, TRAINING_FRICTION_RANGES,
                                              CLASS_SURFACE)}


def assembled_entry(entry: dict, direction_nm) -> dict:
    """A target's table columns from its generator entry (GENERATED_ARRAYS) and its reference squeeze torque [N m] (J,):
    rung 0 on the table (lift 0), NO_RUNG on the held-up pairs (the near hold check's rungs are folded in,
    fold_arm_start_rejects.py)."""
    from .start_bins import NO_RUNG, START_BINS

    direction = np.asarray(direction_nm, dtype=np.float32)
    if direction.shape != (len(SHARPA_JOINT_NAMES),) or not np.isfinite(direction).all():
        raise ValueError("A target's feed-forward direction needs one finite torque per Sharpa joint.")
    lift = np.asarray(entry["lift_m"])
    rung = np.where(lift[..., None] > 0.0, NO_RUNG, 0).astype(np.uint8)
    return {**{name: entry[name] for name in GENERATED_ARRAYS},
            "feedforward_rung": np.ascontiguousarray(np.broadcast_to(rung, lift.shape + (START_BINS,))),
            "feedforward_direction_nm": direction}


def feedforward_directions(target_set, dataset=None) -> dict[int, np.ndarray]:
    """Per target id its feed-forward direction [N m] (J,) float32: the dataset's ``squeeze_joint_torque_nm`` of the
    target's build row, the row verified against the target (core/targets/derive_dataset.resolve_dataset_rows: shard
    hashes, joint order, object, scale, grasp). ``dataset``: the build's recorded dataset directory by default."""
    from ..targets.derive_dataset import resolve_dataset_rows

    if dataset is None:
        events = [event for event in target_set.header.provenance if event.get("producer") == "target_set build"]
        if len(events) != 1 or "dataset" not in events[0].get("inputs", {}):
            raise ValueError("The TargetSet records no dataset build source; pass the dataset.")
        dataset = events[0]["inputs"]["dataset"]
    rows = resolve_dataset_rows(target_set, dataset, require_torque=True)
    return {int(target_id): np.asarray(row["squeeze_joint_torque_nm"], dtype=np.float32)
            for target_id, row in rows.items()}


def cells_per_orientation(grid: dict) -> int:
    nx, ny = grid_bins(grid)
    return grid["yaw_bins"] * nx * ny


def entry_bytes(entry: dict) -> bytes:
    """One target's cache payload (.npz, compressed): GENERATED_ARRAYS, the per-level hand-object penetration and the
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
    """The table file (ARM_START_TABLE_LAYOUT): every target's TABLE_ARRAYS, contiguous in target order, and the
    metadata (``metadata``, which carries the feed-forward ladder and the physics cells, feedforward_metadata, plus the
    generation parameters, the layout and the cell counts). Refused unless every target's columns have the first
    target's dtypes."""
    from ..targets.stored_arrays import write_stored_npz

    if not {"feedforward_ladder", "start_bins"} <= set(metadata):
        raise ValueError("The arm start table's metadata needs its feed-forward ladder and physics cells.")
    ordered = [(int(t), {name: np.asarray(entry[name]) for name in TABLE_ARRAYS}) for t, entry in sorted(entries.items())]
    if not ordered:
        raise ValueError("The arm start table needs a target.")
    dtypes = {name: ordered[0][1][name].dtype for name in TABLE_ARRAYS}
    if any(entry[name].dtype != dtypes[name] for _, entry in ordered for name in TABLE_ARRAYS):
        raise ValueError("Every target's arm start columns need one dtype per column.")
    counts = [len(entry["bank_index"]) for _, entry in ordered]
    arrays = {"target_ids": np.asarray([t for t, _ in ordered], dtype=np.int64),
              "orientation_first": np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
              "feedforward_direction_nm": np.stack([entry["feedforward_direction_nm"] for _, entry in ordered])}
    for name in ORIENTATION_ARRAYS:
        arrays[name] = np.concatenate([entry[name] for _, entry in ordered])
    payload = {**metadata, **generation_parameters(), "layout": ARM_START_TABLE_LAYOUT,
               "target_ids": [t for t, _ in ordered],
               "near_cell_counts": {str(t): int(np.unpackbits(e["near_mask"]).sum()) for t, e in ordered},
               "hover_cell_counts": {str(t): int(np.unpackbits(e["hover_mask"]).sum()) for t, e in ordered}}
    arrays["metadata"] = np.array(json.dumps(payload))
    write_stored_npz(path, arrays)


def _table_members(path) -> tuple[dict, dict]:
    """(metadata, members) of an assembled table: its members mapped (stored_arrays.map_stored_npz), refused unless they
    are the layout's (ARM_START_TABLE_LAYOUT) and its index columns hold: ascending target ids, orientation_first from 0
    non-decreasing to the column length R, every per-orientation column R rows, one direction per target."""
    from ..targets.stored_arrays import map_stored_npz

    members = map_stored_npz(path)
    metadata = json.loads(str(members["metadata"])) if "metadata" in members else {}
    if metadata.get("layout") != ARM_START_TABLE_LAYOUT or set(members) != TABLE_MEMBERS:
        raise ValueError(f"The arm start table {path} is not of the layout {ARM_START_TABLE_LAYOUT} (regenerate it: "
                         f"derive_arm_starts.py).")
    ids, first = np.asarray(members["target_ids"]), np.asarray(members["orientation_first"])
    rows = len(members["bank_index"])
    if (ids.dtype != np.int64 or ids.ndim != 1 or not len(ids) or (np.diff(ids) <= 0).any()
            or ids.tolist() != metadata["target_ids"]
            or first.dtype != np.int64 or first.shape != (len(ids) + 1,) or first[0] != 0 or (np.diff(first) < 0).any()
            or first[-1] != rows or any(len(members[name]) != rows for name in ORIENTATION_ARRAYS)
            or members["feedforward_direction_nm"].shape != (len(ids), len(SHARPA_JOINT_NAMES))):
        raise ValueError(f"The arm start table {path} stores inconsistent target or orientation index columns.")
    return metadata, members


def _target_rows(path, members, target_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(file target index (T,), orientation count (T,), orientation rows (sum,)) of ``target_ids`` in that order;
    refused for a target the table does not hold."""
    ids, first = np.asarray(members["target_ids"]), np.asarray(members["orientation_first"])
    wanted = np.asarray([int(t) for t in target_ids], dtype=np.int64)
    index = np.searchsorted(ids, wanted).clip(0, len(ids) - 1)
    missing = wanted[ids[index] != wanted]
    if len(missing):
        raise ValueError(f"The arm start table {path} has no columns of targets {missing[:8].tolist()}.")
    count = first[index + 1] - first[index]
    rows = np.repeat(first[index] - (np.cumsum(count) - count), count) + np.arange(int(count.sum()))
    return index, count, rows


def read_metadata(path: str | Path) -> dict:
    return _table_members(path)[0]


def read_entries(path: str | Path, target_ids: Sequence[int] | None = None) -> tuple[dict, dict[int, dict]]:
    """(metadata, per target id its TABLE_ARRAYS) of ``target_ids`` (default every target of the table), each array a
    copy - the tools' per-target view of the assembled table."""
    metadata, members = _table_members(path)
    targets = metadata["target_ids"] if target_ids is None else [int(t) for t in target_ids]
    index, count, rows = _target_rows(path, members, targets)
    columns = {name: np.asarray(members[name][rows]) for name in ORIENTATION_ARRAYS}
    bounds = np.concatenate(([0], np.cumsum(count)))
    entries = {}
    for k, target in enumerate(targets):
        entry = {name: columns[name][bounds[k]:bounds[k + 1]].copy() for name in ORIENTATION_ARRAYS}
        entry["feedforward_direction_nm"] = np.array(members["feedforward_direction_nm"][index[k]])
        entries[int(target)] = entry
    return metadata, entries


def start_classes(path: str | Path, target_ids: Sequence[int]):
    """(near-capable, hover start only) in the given order: the targets with near cells and those without."""
    near = read_metadata(path)["near_cell_counts"]
    return (tuple(int(t) for t in target_ids if near[str(int(t))] > 0),
            tuple(int(t) for t in target_ids if near[str(int(t))] == 0))


# The mask bits one decode step expands (the loader's bounded device memory: 16 Mi cells per step, whatever the rank's
# target count) and a byte's bit shifts in np.packbits order (the first cell in the high bit).
DECODE_STEP_BITS = 1 << 24
_PACKBITS_SHIFTS = (7, 6, 5, 4, 3, 2, 1, 0)


def _decode_step(masks: torch.Tensor) -> int:
    return max(1, DECODE_STEP_BITS // max(1, 8 * masks.shape[1]))


def _row_bits(block: torch.Tensor, per: int) -> torch.Tensor:
    """(rows, per) bool: the first ``per`` cells of every mask row (rows, ceil(per / 8)) uint8."""
    shifts = torch.tensor(_PACKBITS_SHIFTS, dtype=torch.uint8, device=block.device)
    return ((block[..., None] >> shifts) & 1).reshape(len(block), -1)[:, :per].bool()


def row_cell_counts(masks: torch.Tensor, per: int) -> torch.Tensor:
    """(rows,) int64 on the masks' device: the set cells of every mask row (rows, ceil(per / 8)) uint8 among its first
    ``per`` bits (np.packbits order), in steps of DECODE_STEP_BITS."""
    step = _decode_step(masks)
    return torch.cat([torch.zeros(0, dtype=torch.int64, device=masks.device)]
                     + [_row_bits(masks[start:start + step], per).sum(1) for start in range(0, len(masks), step)])


def decode_cells(masks: torch.Tensor, row_base: torch.Tensor, per: int) -> torch.Tensor:
    """int32 on the masks' device: the set cells of every mask row (rows, ceil(per / 8)) uint8 among its first ``per``
    bits (np.packbits order) in row order, then cell order, as ``row_base[r] * per + cell`` (pack_cells with the
    orientation field ``row_base[r]``, (rows,) int64), in steps of DECODE_STEP_BITS."""
    step, parts = _decode_step(masks), [torch.zeros(0, dtype=torch.int32, device=masks.device)]
    for start in range(0, len(masks), step):
        row, cell = _row_bits(masks[start:start + step], per).nonzero(as_tuple=True)
        parts.append((row_base[start:start + step][row] * per + cell).to(torch.int32))
    return torch.cat(parts)


# The loader's tolerance on a stored quaternion's norm (float32 storage of unit quaternions) and its slack on the
# rest-mode cosine (the stored orientations are float32; the generator's rule is exact).
ARM_START_UNIT_TOLERANCE = 1.0e-5
ARM_START_MODE_SLACK = 1.0e-6


def read_table_columns(path, target_ids: Sequence[int], rest_quaternion_xyzw,
                       device="cpu") -> tuple[dict, dict[str, np.ndarray]]:
    """An arm start table's metadata and the targets' columns: every ORIENTATION_ARRAYS column over the targets'
    orientation rows in ``target_ids``' order (copied from the mapped table: only these rows are read), their
    ``feedforward_direction_nm`` (T, J), ``orientation_count`` (T,) int64 and each row's hover cell count
    ``hover_row_cells`` (rows,) int64 (row_cell_counts on ``device``). Refused unless the table is of this code's
    layout, generation (schema, version, orientation rule, rest-mode tolerance) and placement, its columns one row per
    orientation, one per (orientation, level), one mask byte per 8 cells of an orientation and one direction torque per
    hand joint, and every target's columns are drawable as the reset draws them (Codex r13 on v5: a NaN quaternion passed
    the mode check; a target without a drawable cell drew index -1): its quaternions finite unit ones, its rest heights
    and lifts finite (lifts non-negative), its feed-forward rungs (v8) indices into the metadata's ladder or NO_RUNG and
    0 in every physics cell where the lift is 0, its direction finite, its orientations of the two kinds - every
    self-stable one in the target's rest mode (the up axes within REST_MODE_TOLERANCE_DEG of ``rest_quaternion_xyzw``'s,
    (T, 4) in ``target_ids``' order; Codex r11 P1, the generator's rule), every tilt from one of its own self-stable
    orientations and without hover cells - and at least one hover cell (the hover start and the near fallback draw
    one)."""
    from manipulation.tasks.functional_grasping.core.targets.rest_rule import up_axes

    from .start_bins import NO_RUNG, START_BINS

    metadata, members = _table_members(path)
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
    # v8: the ladder the rungs index (float32 values ascending from 0) and START_BINS physics cells.
    ladder = np.asarray(metadata.get("feedforward_ladder", []), dtype=np.float64)
    if not (ladder.ndim == 1 and 0 < len(ladder) <= NO_RUNG and np.isfinite(ladder).all() and ladder[0] == 0.0
            and (np.diff(ladder) > 0.0).all() and np.array_equal(ladder, ladder.astype(np.float32))
            and (metadata.get("start_bins") or {}).get("count") == START_BINS):
        raise ValueError(f"The arm start table {path} records no valid feed-forward ladder (float32 scales ascending "
                         f"from 0) or not {START_BINS} physics cells.")
    grid = {name: metadata[name] for name in ("region_m", "cell_m", "yaw_bins")}
    per = cells_per_orientation(grid)
    width, levels = (per + 7) // 8, len(START_LEVELS)
    rest = np.asarray(torch.as_tensor(rest_quaternion_xyzw).detach().cpu(), dtype=np.float64).reshape(-1, 4)
    if len(rest) != len(target_ids):
        raise ValueError("The arm start table needs one rest orientation per target.")
    bound = math.cos(math.radians(REST_MODE_TOLERANCE_DEG)) - ARM_START_MODE_SLACK
    # The columns' shapes and dtypes (array headers of the whole table), then every target's first failed check in the
    # order values, kinds, rest mode, hover cell (0: none) over its rows, the first target with one refused.
    rows = len(members["bank_index"])
    shapes = {"bank_index": (rows,), "orientation_xyzw": (rows, 4), "rest_height_m": (rows,),
              "orientation_kind": (rows,), "tilt_from": (rows,), "tilt_feature": (rows,), "tilt_deg": (rows,),
              "lift_m": (rows, levels), "touching": (rows, levels), "near_mask": (rows, levels, width),
              "hover_mask": (rows, width), "feedforward_rung": (rows, levels, START_BINS)}
    if (any(members[name].shape != shape for name, shape in shapes.items())
            or any(members[name].dtype.kind not in "iu" for name in ("bank_index", "orientation_kind", "tilt_from"))
            or any(members[name].dtype != np.uint8 for name in ("near_mask", "hover_mask", "feedforward_rung"))
            or members["feedforward_direction_nm"].dtype != np.float32):
        raise ValueError(f"The arm start table {path} stores its columns in other shapes than one row per orientation, "
                         f"one per (orientation, level) and one mask byte per 8 cells of an orientation.")
    index, count, selected = _target_rows(path, members, target_ids)
    columns = {name: np.asarray(members[name][selected]) for name in ORIENTATION_ARRAYS}
    columns["feedforward_direction_nm"] = np.asarray(members["feedforward_direction_nm"][index])
    columns["orientation_count"] = count
    row_target = np.repeat(np.arange(len(target_ids)), count)
    first_row = np.cumsum(count) - count
    quaternions = columns["orientation_xyzw"].astype(np.float64)
    norm = np.linalg.norm(quaternions, axis=1)
    lift = columns["lift_m"].astype(np.float64)
    # v8: a rung indexes the ladder or is NO_RUNG, 0 in every cell on the table; the direction finite (per row).
    rung = columns["feedforward_rung"].astype(np.int64)  # (rows, levels, cells)
    rung_ok = (((rung < len(ladder)) | (rung == NO_RUNG)).all((1, 2))
               & ((lift > 0.0) | (rung == 0).all(-1)).all(1))
    direction_ok = np.isfinite(columns["feedforward_direction_nm"]).all(1)
    bad_value = ~(np.isfinite(quaternions).all(1) & (np.abs(norm - 1.0) <= ARM_START_UNIT_TOLERANCE)
                  & np.isfinite(columns["rest_height_m"]) & np.isfinite(lift).all(1) & (lift >= 0.0).all(1)
                  & rung_ok & direction_ok[row_target])
    kind, source = columns["orientation_kind"].astype(np.int64), columns["tilt_from"].astype(np.int64)
    stable, tilted = kind == KIND_SELF_STABLE, kind == KIND_HAND_SUPPORTED
    hover_cells = row_cell_counts(torch.from_numpy(columns["hover_mask"]).to(device), per).cpu().numpy()
    columns["hover_row_cells"] = hover_cells
    own_count = count[row_target]
    source_row = first_row[row_target] + source.clip(0, np.maximum(own_count - 1, 0))
    bad_kind = (~(stable | tilted) | (stable & (source != -1)) | (tilted & ((source < 0) | (source >= own_count)))
                | (tilted & ~stable[source_row]) | (tilted & (hover_cells > 0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        own = up_axes(rest / np.linalg.norm(rest, axis=1, keepdims=True))
        cosine = np.einsum("ij,ij->i", up_axes(quaternions / norm[:, None]), own[row_target])
    bad_mode = stable & (cosine < bound)
    hover_total = np.concatenate(([0], np.cumsum(hover_cells)))
    no_hover = hover_total[first_row + count] == hover_total[first_row]
    found = np.zeros((4, len(target_ids)), dtype=bool)
    for code, bad in enumerate((bad_value, bad_kind, bad_mode)):
        found[code] = np.bincount(row_target[bad], minlength=len(target_ids)) > 0
    found[3] = no_hover
    failed = np.where(found.any(0), found.argmax(0) + 2, 0)
    refused = np.flatnonzero(failed)
    if len(refused):
        k = int(refused[0])
        target_id, code = int(target_ids[k]), int(failed[k])
        if code == 2:
            raise ValueError(f"The arm start table {path} stores a non-finite or non-unit orientation, a non-finite "
                             f"rest height or lift, a feed-forward rung outside its ladder or not 0 on the "
                             f"table, or a non-finite feed-forward direction, of target {target_id}.")
        if code == 3:
            raise ValueError(f"The arm start table {path} stores an orientation of target {target_id} of another "
                             f"kind, a tilt not from one of its own self-stable orientations, or a tilt's hover cell.")
        if code == 4:
            own_rows = slice(int(first_row[k]), int(first_row[k] + count[k]))
            worst = float(cosine[own_rows][stable[own_rows]].min())
            raise ValueError(f"The arm start table {path} stores an orientation of target {target_id} "
                             f"{math.degrees(math.acos(min(1.0, max(-1.0, worst)))):.1f} deg off its rest mode "
                             f"(tolerance {REST_MODE_TOLERANCE_DEG} deg).")
        raise ValueError(f"The arm start table {path} stores no hover cell of target {target_id} (the hover start and "
                         f"the near fallback draw one): rebuild it (derive_arm_starts.py).")
    return metadata, columns


def stored_orientation_rows(path, target_ids: Sequence[int]) -> int:
    """The number of stored orientation rows of the targets ``target_ids`` in the assembled table ``path`` (the row
    count of ArmStartTable's ``near_top``)."""
    with np.load(path, allow_pickle=False) as data:
        first, ids = np.asarray(data["orientation_first"]), np.asarray(data["target_ids"])
    index = np.searchsorted(ids, np.asarray(target_ids, dtype=ids.dtype))
    return int((first[index + 1] - first[index]).sum())


def read_near_start_rows(path, target_ids: Sequence[int], *, target_set: str) -> np.ndarray:
    """(O, L) bool per stored orientation row of the targets ``target_ids`` (in that order, each target's rows in the arm
    start table's order) and start level (START_LEVELS): whether a near start of that (orientation, level) pair starts
    at the ladder's top B row. The table (scripts/functional_grasping/newton_producers/near_start_rows.py) holds, per
    target of the set (ascending ids) its orientation rows' count and per row and level the scanned start row h0 of the
    near start the training's reset wrote at the pair's pinned cell (-1: no pair, or the hover fallback), and the top
    row's id. Refused: another schema, target set or level list, or a target missing; the arm start table refuses
    another row count."""
    with np.load(path, allow_pickle=False) as data:
        schema, digest, top_row = str(data["schema"]), str(data["target_set"]), int(data["top_row"])
        levels, ids, counts = np.asarray(data["levels"]), np.asarray(data["target_ids"]), np.asarray(
            data["orientation_count"])
        h0 = np.asarray(data["h0"])
    if schema != NEAR_START_ROWS_SCHEMA or digest != target_set:
        raise ValueError(f"The near start row table {path} is {schema!r} of target set {digest}; the reset needs "
                         f"{NEAR_START_ROWS_SCHEMA!r} of {target_set}.")
    if (not np.array_equal(levels, np.asarray(START_LEVELS, dtype=levels.dtype)) or len(counts) != len(ids)
            or h0.shape != (int(counts.sum()), len(levels))):
        raise ValueError(f"The near start row table {path} has other levels or a malformed row array.")
    wanted = np.asarray(target_ids, dtype=np.int64)
    index = np.minimum(np.searchsorted(ids, wanted), max(len(ids) - 1, 0))
    if len(ids) == 0 or not np.array_equal(ids[index], wanted):
        raise ValueError(f"The near start row table {path} misses targets of this run.")
    first = np.concatenate(([0], np.cumsum(counts)))[index]
    rows = np.repeat(first, counts[index]) + (np.arange(int(counts[index].sum()))
                                              - np.repeat(np.cumsum(counts[index]) - counts[index], counts[index]))
    return h0[rows] == top_row


class ArmStartTable:
    """The selected targets' starts on the device, 4 B per stored cell. Per target slot its near cells grouped by
    (orientation, level) pair - both kinds pooled; a near draw picks one of the slot's pairs uniformly, then one of its
    cells (user 11-26) - and its hover cells (the stable orientations' on-table cells, drawn uniformly). Stored cells are
    ``pack_cells`` indices with the orientation field orientation x levels + level (level 0 for hover cells). Per
    orientation its bank index (REST_POSE_INDEX: the dataset rest pose), quaternion, rest height and kind (the label);
    per (orientation, level) the composite's lift and per physics bin (start_bins.py, v8) the held-up start's
    feed-forward rung, per slot its feed-forward direction (initial_feedforward). A near draw takes only the pairs
    usable in the environment's bin: the on-table pairs and the bin's held-up ones (``near_weight`` (B, T): the slots
    with one). ``grid`` is the table's own (region, cell size, yaw bins)."""

    def __init__(self, path, target_ids: Sequence[int], device, *, target_set: str, rest_quaternion_xyzw,
                 near_top: np.ndarray) -> None:
        """``rest_quaternion_xyzw``: (T, 4) the targets' rest orientations (TargetSet schema 4) in ``target_ids``' order -
        every self-stable orientation the table stores for a target must lie in its rest mode (read_table_columns).
        ``near_top`` (O, L) bool per stored orientation row of the targets (in ``target_ids``' order, the table's rows)
        and level: a near start of that pair starts at the ladder's top B row (read_near_start_rows); the near draw's
        class share (``top_share``, cap_top_share) reads it."""
        from manipulation.tasks.functional_grasping.core.targets.derived_inputs import read_bound

        read_bound(path, ARM_START_COLUMNS_KIND, target_set=target_set)
        self.metadata, columns = read_table_columns(path, target_ids, rest_quaternion_xyzw, device)
        self.grid = {name: self.metadata[name] for name in ("region_m", "cell_m", "yaw_bins")}
        self.levels = len(START_LEVELS)
        per = cells_per_orientation(self.grid)
        # One decode over the targets' rows (in slot order) on the device: the near rows (orientation x levels + level
        # per target), the hover rows (one per orientation, stored at level 0); a row's set cells in cell order.
        orientations = columns["orientation_count"]
        orientation_count = orientations.tolist()
        near_mask = columns.pop("near_mask")
        near_rows = torch.from_numpy(near_mask.reshape(-1, near_mask.shape[-1])).to(device)
        hover_rows = torch.from_numpy(columns.pop("hover_mask")).to(device)
        near_row_cells, hover_row_cells = row_cell_counts(near_rows, per).cpu().numpy(), columns.pop("hover_row_cells")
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
        near_local = np.arange(len(near_rows)) - np.repeat(near_bounds[:-1], orientations * self.levels)
        hover_local = np.arange(len(hover_rows)) - np.repeat(hover_bounds[:-1], orientations)
        self.cell = torch.cat((decode_cells(near_rows, torch.from_numpy(near_local).to(device), per),
                               decode_cells(hover_rows, torch.from_numpy(hover_local * self.levels).to(device), per),
                               torch.zeros(1, dtype=torch.int32, device=device)))
        del near_rows, hover_rows, near_local, hover_local
        as_long = dict(dtype=torch.long, device=device)
        self.pair_first = torch.tensor(first_cell, **as_long)
        self.pair_count = torch.tensor(sizes, **as_long)
        self.slot_pair_first = torch.tensor(np.cumsum(np.concatenate(([0], slot_pairs[:-1]))), **as_long)
        self.slot_pair_count = torch.tensor(slot_pairs, **as_long)
        # Start choice v8 (user 12-18; start_bins.py): per (orientation, level) row and physics bin the held-up start's
        # feed-forward rung (NO_RUNG: no near start in that bin), the ladder's scales. Per slot its on-table pairs
        # (usable in every bin, rung 0) and per (bin, slot) its held-up pairs usable in the bin, both in pair order, each
        # array closed by one 0 (a launch reads no empty array); near_weight (B, T): whether a slot has a pair in a bin.
        rung = columns["feedforward_rung"].reshape(-1, columns["feedforward_rung"].shape[-1])
        slots_total, self.bins = len(orientations), rung.shape[1]
        pair_rows = np.flatnonzero(paired)
        pair_slot = np.repeat(np.arange(slots_total), slot_pairs)
        on_table = columns["lift_m"].reshape(-1)[pair_rows] == 0.0
        # Each pair's top-row class (its start row, near_top); every pair list keeps a slot's top-row pairs last
        # (the draw's two classes are two contiguous ranges).
        near_top = np.asarray(near_top, dtype=bool)
        if near_top.shape != (int(orientations.sum()), self.levels):
            raise ValueError(f"The near start rows need one flag per orientation row and level, "
                             f"({int(orientations.sum())}, {self.levels}); got {near_top.shape}.")
        pair_top = near_top.reshape(-1)[pair_rows]

        def slot_order(pairs):
            return pairs[np.lexsort((pair_top[pairs], pair_slot[pairs]))]

        table_pairs = slot_order(np.flatnonzero(on_table))
        table_count = np.bincount(pair_slot[table_pairs], minlength=slots_total).astype(np.int64)
        table_top = np.bincount(pair_slot[table_pairs[pair_top[table_pairs]]], minlength=slots_total).astype(np.int64)
        held = ~on_table[:, None] & (rung[pair_rows] != NO_RUNG)
        bin_pairs = [slot_order(np.flatnonzero(held[:, b])) for b in range(self.bins)]
        bin_top = np.stack([np.bincount(pair_slot[p[pair_top[p]]], minlength=slots_total) for p in bin_pairs]).astype(
            np.int64)
        bin_count = np.stack([np.bincount(pair_slot[p], minlength=slots_total) for p in bin_pairs]).astype(np.int64)
        bin_first = (np.cumsum(np.concatenate(([0], bin_count.reshape(-1)[:-1]))).reshape(self.bins, slots_total))
        self.slot_table_first = torch.tensor(np.cumsum(np.concatenate(([0], table_count[:-1]))), **as_long)
        self.slot_table_count = torch.tensor(table_count, **as_long)
        self.table_pair = torch.tensor(np.concatenate((table_pairs, [0])), **as_long)
        self.bin_first = torch.tensor(bin_first, **as_long)
        self.bin_count = torch.tensor(bin_count, **as_long)
        self.bin_pair = torch.tensor(np.concatenate(bin_pairs + [np.zeros(1, dtype=np.int64)]), **as_long)
        self.slot_table_top = torch.tensor(table_top, **as_long)
        self.bin_top = torch.tensor(bin_top, **as_long)
        self.near_weight = (self.slot_table_count[None] + self.bin_count > 0).to(torch.float64)
        # The near draw's top-row class share per (bin, slot): the pairs alike until cap_top_share.
        every = (self.slot_table_count[None] + self.bin_count).to(torch.float64)
        self.top_share = torch.where(every > 0, (self.slot_table_top[None] + self.bin_top) / every.clamp_min(1.0), 0.0)
        self.feedforward_rung = torch.from_numpy(np.ascontiguousarray(rung)).to(device)
        self.feedforward_ladder = torch.tensor(self.metadata["feedforward_ladder"], dtype=torch.float32, device=device)
        # The rungs' scales, NO_RUNG's (a pinned near start of a pair unusable in its bin) 0.
        self._rung_scale = torch.zeros(NO_RUNG + 1, dtype=torch.float32, device=device)
        self._rung_scale[:len(self.feedforward_ladder)] = self.feedforward_ladder
        self.slot_near_first = torch.tensor(np.cumsum(np.concatenate(([0], near_count[:-1]))), **as_long)
        self.slot_near_count = torch.tensor(near_count, **as_long)
        self._search_bits = int(max(1, int(near_count.max()) if len(near_count) else 1)).bit_length()
        self.slot_hover_first = torch.tensor(int(near_count.sum()) + np.cumsum(np.concatenate(([0], hover_count[:-1]))),
                                             **as_long)
        self.slot_hover_count = torch.tensor(hover_count, **as_long)
        self.slot_kind = torch.where(self.slot_pair_count > 0, KIND_SELF_STABLE, KIND_HOVER)
        self.slot_orientation_first = torch.tensor(np.cumsum([0] + orientation_count[:-1]), **as_long)
        self.bank_index = torch.tensor(columns["bank_index"], **as_long)
        # The float columns in float32 (TABLE_ARRAYS; the start kernels read float32).
        as_float = dict(dtype=torch.float32, device=device)
        self.orientation_xyzw = torch.tensor(columns["orientation_xyzw"].reshape(-1, 4), **as_float)
        self.rest_height_m = torch.tensor(columns["rest_height_m"], **as_float)
        self.orientation_kind = torch.tensor(columns["orientation_kind"].astype(np.int64),
                                             device=device)
        self.lift_m = torch.tensor(columns["lift_m"].reshape(-1), **as_float)
        # Per slot the held-up start's feed-forward direction (the rung's scale times it: initial_feedforward).
        self.feedforward_direction_nm = torch.tensor(columns["feedforward_direction_nm"], **as_float)
        self.level = torch.tensor(START_LEVELS, dtype=torch.float32, device=device)

    @property
    def near_capable(self) -> torch.Tensor:
        """(T,) bool: the target slots with a near cell (in some physics bin: every stored held-up pair is usable in
        one at least, read_table_columns)."""
        return self.slot_pair_count > 0

    def cap_top_share(self, grasp_of: torch.Tensor, grasps: int, cap: float) -> None:
        """The top-row cap (user 12-21: among native near starts, those starting at the top B row (B9, only the final
        hold and the lift left) at most ``cap`` of each (physics bin, grasp) group's near weight): with the slots of
        group (b, g) near-capable in b drawn alike and their pairs alike, the group's top-row mass is m = mean over its
        slots of the slot's top-row pair share f. Where m > cap and the group has another pair, every top-row pair's
        weight is scaled by cap / m and every other pair's by (1 - cap) / (1 - m) (proportional to their current
        weights): the slot's near weight becomes cap / m f + (1 - cap) / (1 - m) (1 - f) (``near_weight``, the row
        draw's) and its top-row class share the first term over it (``top_share``, the pair draw's), so the group's
        top-row mass is cap exactly. A group with top-row pairs only, or m <= cap, keeps its weights. ``grasp_of`` (T,)
        int64 each slot's grasp index of ``grasps``. Once, at the start (the row draw's tables are built at the first
        draw)."""
        if not 0.0 < cap < 1.0:
            raise ValueError(f"The top-row cap must lie in (0, 1); got {cap}.")
        device = self.slot_table_count.device
        every = (self.slot_table_count[None] + self.bin_count).to(torch.float64)
        top = (self.slot_table_top[None] + self.bin_top).to(torch.float64)
        capable = every > 0
        share = torch.where(capable, top / every.clamp_min(1.0), 0.0)
        groups = torch.zeros(self.bins, grasps, dtype=torch.float64, device=device)
        slots = groups.index_add(1, grasp_of, capable.to(torch.float64))
        mass = groups.index_add(1, grasp_of, share) / slots.clamp_min(1.0)
        mixed = groups.index_add(1, grasp_of, (capable & (top < every)).to(torch.float64)) > 0
        capped = mixed & (mass > cap)
        tiny = torch.finfo(torch.float64).tiny
        top_scale = torch.where(capped, cap / mass.clamp_min(tiny), 1.0)[:, grasp_of]
        other_scale = torch.where(capped, (1.0 - cap) / (1.0 - mass).clamp_min(tiny), 1.0)[:, grasp_of]
        weight = torch.where(capable, top_scale * share + other_scale * (1.0 - share), 0.0)
        self.near_weight = weight
        self.top_share = torch.where(capable, top_scale * share / weight.clamp_min(tiny), 0.0)

    def draw(self, slots: torch.Tensor, near: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
        """One stored cell per draw (its index in ``cell``): where ``near`` (the slot must be near-capable in the draw's
        physics bin ``bins``: ``near_weight``), one of the slot's (orientation, level) pairs usable in the bin - its
        on-table pairs and the bin's held-up ones - the top-row class with probability ``top_share`` (b, s), else the
        other pairs, uniformly within the class, and one of its cells uniformly; else one of its hover cells uniformly.
        One launch, no host synchronization."""
        u = torch.rand(2, len(slots), device=slots.device, dtype=torch.float64)
        stored = torch.empty(len(slots), dtype=torch.int64, device=slots.device)
        if len(slots):
            launch_kernel(arm_start_draw_kernel, len(slots),
                          [u, slots.to(torch.int64).contiguous(), near.contiguous(), bins.to(torch.int64).contiguous(),
                           self.slot_table_first, self.slot_table_count, self.table_pair, self.bin_first,
                           self.bin_count, self.bin_pair, self.slot_table_top, self.bin_top, self.top_share,
                           self.pair_first, self.pair_count, self.slot_hover_first, self.slot_hover_count, stored],
                          slots.device)
        return stored

    def cells(self, stored: torch.Tensor, slots: torch.Tensor):
        """The stored cells ``stored`` (``draw``) of the target slots ``slots``: (bank index, quaternion xyzw, rest
        height, yaw bin, x bin, y bin, orientation kind, level, lift [m], the orientation's row in the table's
        orientation arrays). One launch (arm_start_cells_kernel)."""
        count, device = len(stored), stored.device
        longs = [torch.empty(count, dtype=torch.int64, device=device) for _ in range(6)]
        floats = [torch.empty(count, dtype=torch.float32, device=device) for _ in range(3)]
        orientation = torch.empty(count, 4, dtype=torch.float32, device=device)
        bank, yaw_bin, x_bin, y_bin, kind, row = longs
        rest, level, lift = floats
        if count:
            nx, ny = grid_bins(self.grid)
            launch_kernel(arm_start_cells_kernel, count,
                          [stored.to(torch.int64).contiguous(), slots.to(torch.int64).contiguous(), self.cell,
                           self.grid["yaw_bins"], nx, ny, self.levels, self.slot_orientation_first, self.bank_index,
                           self.orientation_xyzw, self.rest_height_m, self.orientation_kind, self.level, self.lift_m,
                           bank, orientation, rest, yaw_bin, x_bin, y_bin, kind, level, lift, row], device)
        return bank, orientation, rest, yaw_bin, x_bin, y_bin, kind, level, lift, row

    def initial_feedforward(self, stored: torch.Tensor, slots: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
        """The held hand feed-forward [N m] (n, J) of the stored near cells ``stored`` of the target slots ``slots`` in
        the physics bins ``bins``: their (orientation, level) pair's rung in the bin - its ladder scale (0 on the table;
        0 for a pair unusable in the bin, which only a pin can place) - times the slot's direction. A hover cell
        decodes to its orientation's level 0: the caller keeps it for the near starts it writes. No host
        synchronization."""
        packed = unpack_cells(self.cell[stored].long(), self.grid)[0]
        pair = (packed // self.levels + self.slot_orientation_first[slots]) * self.levels + packed % self.levels
        scale = self._rung_scale[self.feedforward_rung[pair, bins].long()]
        return scale.unsqueeze(-1) * self.feedforward_direction_nm[slots]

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
    "ARM_START_COLUMNS_KIND", "ARM_START_TABLE_KIND", "ARM_START_TABLE_LAYOUT", "ARM_START_TABLE_SCHEMA",
    "ARM_START_TABLE_VERSION", "ARM_START_UNIT_TOLERANCE", "ORIENTATION_ARRAYS",
    "ARM_START_YAW_BINS", "ArmStartTable", "COMPOSITE_HAND_GAP_M", "COMPOSITE_TOUCH_M", "FEEDFORWARD_ARRAYS",
    "GENERATED_ARRAYS", "HAND_OBJECT_PENETRATION_M", "assembled_entry", "feedforward_directions",
    "HandKinematics", "KIND_HAND_SUPPORTED", "KIND_HOVER", "KIND_SELF_STABLE", "LIFT_CHECK_MAX_JUMP_RAD",
    "START_LEVELS", "TABLE_ARRAYS", "TOUCH_HAND", "TOUCH_OBJECT", "base_position", "cell_centres", "cell_kinematics",
    "cells_per_orientation", "centre_palm_targets", "continuous_lift_ok", "decode_cells", "entry_bytes",
    "footprint_inside", "generation_parameters", "grasp_seeds", "grid_bins", "home_joints", "lift_heights",
    "lift_perturbations", "lift_steps", "object_start_pose", "pack_cells", "palm_target_in_base", "placement",
    "read_entries", "read_entry", "read_metadata", "read_table_columns", "require_placement", "row_cell_counts",
    "seed_tensors",
    "start_classes", "unpack_cells", "write_arm_start_table",
]
