"""Contact sensing on Newton: every task contact quantity from one pass over the solver's contact rows per physics tick.

Data source (read from Newton 1.10 / MJWarp 4.1 source; measured 12-18 against Newton's SensorContact and m g, on a
minimal Newton scene and in the AdjustOnTable env):

- Newton's collision pipeline writes the contact rows from the pre-step state (``Contacts``): ``rigid_contact_shape0`` /
  ``shape1``, the body-frame points ``rigid_contact_point0`` / ``point1`` (plus ``rigid_contact_offset0`` / ``offset1``
  to the effective surface) and the world-frame unit normal ``rigid_contact_normal``, pointing from shape 0 to shape 1.
- SolverMuJoCo maps MuJoCo's constraint forces back onto those unchanged rows (``ObservableKind.CONTACT_F``,
  ``contact_f``; ``newton/_src/solvers/mujoco/kernels.py`` ``convert_mjw_contacts_to_newton_kernel``): the spatial
  vector's top is the force [N] on shape 0 from shape 1 in the world frame (its bottom is a torque about shape 0's COM,
  unused here). Shape 1 receives the opposite force.

So per row the compressive normal load is ``L = -f0 . n >= 0`` [N] (MuJoCo contacts never pull), the same for both
shapes, and the normal part of the force on shape 0 is ``-L n``. Friction (the tangential part) never enters a
quantity below.

Quantities (world frame, SI, the latest physics step; partner column 0 = Object, 1 = Table):

- ``hand_force_n`` (N, H, 2), ``arm_table_n`` (N, A), ``arm_object_total_n`` (N,): per robot row, the magnitude of the
  summed normal force its partner exerts on the row's shapes, ``|sum_i -L_i n_i|`` [N] (the row's net normal force).
  A row is a set of collision shapes (core: the 23 hard hand bodies, each with all its non-pad shapes, and the 5
  fingertip pads, which are shapes of their DP bodies; AdjustOnTable adds the FR3 link 4-7 and bracket bodies).
- ``object_table_force_w`` (N, 3) and ``object_table_force_n`` (N,): the summed normal force of the table on the
  object [N] (``+z`` when the object rests: ``m g`` at rest) and its magnitude (non-finite reads +inf).
- Palmar walk, per finger (the reviewed inner / side surfaces, core/sensing/palmar_contacts.py): every hand-object row
  with ``L > 1e-6`` N on a bound shape is located by its point in the hand body's frame and the hand's outward
  normal (the contact normal from the hand towards the object, rotated into the body frame) on the closest reviewed
  triangle; accepted loads sum per finger (``forces_n``; ``contacts`` at the threshold, ``contact_count``), per pad
  shape (``pad_contacts``, ``pad_pair``) and, bound to a reference table, into the direction and side reductions
  (core/sensing/reference_direction.py). The object point of the side test is the row's point on the object in the
  object's body frame.
- ``finger_support`` (N, 5): any strictly positive Object or Table point load on a row of the finger (dorsal and
  unbound links included, before the rows' vectors can cancel), or unknown data (a fault).
- ``contact_fault`` (N, 2): the tick's contacts with the partner are incomplete or invalid: the world's step set a
  bit of the solver's per-world OVERFLOW bitmask other than MJWarp's two iteration-limit bits (the collision
  pipeline's rows, MJWarp's ``nconmax``, its constraint rows, a bad ``qacc``, any unknown bit), a row carried a
  non-finite force, load, point or offset or a normal that is not unit (``|n| - 1`` beyond NORMAL_TOLERANCE), a
  reduction overflowed FP32 (a non-finite row magnitude or finger sum), or (palmar walk) the collision pose was
  invalid. A faulted partner's rows publish zero in ``hand_force_n`` / ``arm_table_n``; a faulted Object partner gives
  no grasp witness (``forces_n`` and the other walk outputs read zero); a faulted Table partner reads
  ``object_table_force_n`` as +inf; either makes ``finger_support`` True. The safety readers take
  ``safety_forces_n()``, where a faulted partner's rows read +inf (their non-finite latch). A solve that stopped at
  MJWarp's iteration cap (``ITERATIONS`` / ``LS_ITERATIONS``) keeps its contacts: it is counted
  (``nonconverged_env_ticks``), not faulted.

What changed against the PhysX readers:

- The normal comes from the contact geometry, not from the sign of a raw PhysX normal impulse; the load is the solver's
  force on the row, not an impulse divided by dt; there is no per-pair point capacity (an overflow of the solver's
  capacities faults the world instead of truncating it).
- The pose capture moves to the step: the points are in the shapes' body frames, and the world normal is rotated into
  the hand and object frames with the poses the step collided with, a snapshot of ``body_q`` taken right after the
  collision pipeline and before the solver integrates (``snapshot_collision_pose``, Isaac Lab's pre-actuator hook,
  recorded in the captured step): exact after a reset or a restore too.
- One table of rows for every reader (the safety, the split teacher, the critic, the lift, the arm, the support) instead
  of one sensor per body: the 35 PhysX sensors become rows of one kernel.
- The table is a static Newton shape; no dynamic axis-locked table (PhysX W1) is needed for a correct object reaction.

Per physics tick: ``sample`` launches two kernels (the scatter over the contact rows and the per-environment finalize,
which also clears the accumulators), the step one pose copy; no host synchronisation. ``drain`` reads the health
counters once per logger update.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp
from mujoco_warp import OverflowType

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.sensing.palmar_contacts import (
    _project_point,
    acceptance_regions,
    load_annotation_geometry,
)
from manipulation.tasks.functional_grasping.core.sensing.palmar_contract import PALMAR_BOUNDARY_TOLERANCE_M

wp.set_module_options({"enable_backward": False})

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
OBJECT = wp.constant(0)
TABLE = wp.constant(1)
LOADED_CONTACT_N = wp.constant(1.0e-6)
"""A row carries load above this [N]: the palmar walk locates it (as the PhysX walk did)."""
TENSILE_TOLERANCE_N = wp.constant(1.0e-3)
"""A row whose normal load is below minus this [N] counts as tensile in the health log (never expected from MuJoCo)."""
NORMAL_TOLERANCE = wp.constant(1.0e-3)
"""A contact normal is unit within this (Newton writes normalized FP32 normals, off by ~1e-7): a larger error would
scale the row's load."""
NONCONVERGED_BITS = wp.constant(int(OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS))
"""MJWarp's iteration-limit bits of the OVERFLOW bitmask: the solve (or its line search) stopped at its iteration cap.
No contact or constraint row is lost, so they are counted, not faulted; every other bit faults the world."""

HEALTH_COLUMNS = ("overflow_env_ticks", "nonconverged_env_ticks", "invalid_contacts", "invalid_poses",
                  "tensile_contacts")
"""Per update: environment ticks whose step set a faulting OVERFLOW bit and whose solve hit an iteration cap (rates over
the environment ticks), contact rows with invalid data, loaded palmar rows with an invalid collision pose, and rows
pulling by more than TENSILE_TOLERANCE_N (counts per tick)."""
_OVERFLOW = wp.constant(0)
_NONCONVERGED = wp.constant(1)
_INVALID = wp.constant(2)
_INVALID_POSE = wp.constant(3)
_TENSILE = wp.constant(4)
_ENV_TICK_COLUMNS = 2


@dataclass(frozen=True)
class ContactRow:
    """A robot contact row: the colliding shapes of one Newton body (leaf name ``body``) - for a pad row (``pad``) only
    the finger's pad shape, for another row every shape of the body that is not a pad. ``binding`` names the palmar
    annotation mesh (its faces in the carrier body's frame) the row's object contacts are located on; ``finger`` is the
    row's finger (-1: palm, arm)."""

    name: str
    body: str
    binding: str | None = None
    finger: int = -1
    pad: bool = False


def _finger_of(name: str) -> int:
    return next((i for i, finger in enumerate(FINGERS) if name.startswith(finger + "_") or name == finger), -1)


def hand_contact_rows(hard_names: Sequence[str], hard_bodies: Sequence[str], pad_names: Sequence[str],
                      distal_bodies: Sequence[str]) -> tuple[ContactRow, ...]:
    """The hand's rows: one per hard body (``hard_names[i]`` <- every non-pad shape of ``hard_bodies[i]``, located on
    the body's rigid reviewed surface when it has one), then one per fingertip pad (``pad_names[f]`` <- the pad shape on
    ``distal_bodies[f]``, located on the finger's reviewed pad surface, in the DP frame)."""
    bindings = load_annotation_geometry().bodies
    rigid = {b.body_name: b.mesh for b in bindings if b.surface == "rigid"}
    pad = {b.finger_index: b for b in bindings if b.surface == "pad"}
    rows = [ContactRow(name, body, rigid.get(body), _finger_of(body.removeprefix("right_")))
            for name, body in zip(hard_names, hard_bodies, strict=True)]
    for finger, (name, distal) in enumerate(zip(pad_names, distal_bodies, strict=True)):
        if pad[finger].body_name != distal:
            raise ValueError(f"The reviewed pad of finger {finger} is on {pad[finger].body_name}, not {distal}.")
        rows.append(ContactRow(name, distal, pad[finger].mesh, finger, pad=True))
    return tuple(rows)


@dataclass(frozen=True)
class ContactLayout:
    """Per-shape tables of a finalized Newton model (host arrays; :class:`ContactSensing` uploads them once)."""

    num_envs: int
    hand_rows: int
    arm_rows: int
    shape_row: np.ndarray
    """(S,) int32 robot row (hand rows first, then arm rows), -1 for other shapes."""
    shape_env: np.ndarray
    """(S,) int32 environment of each shape: its Newton world, 0 for every shape of a single-world model built without
    worlds (shape world -1); -1 only for a global (table) shape of a batch of worlds."""
    shape_partner: np.ndarray
    """(S,) int32 OBJECT / TABLE, -1 for other shapes."""
    shape_finger: np.ndarray
    """(S,) int32 finger of a shape whose object contacts the palmar walk locates, else -1."""
    shape_pad: np.ndarray
    """(S,) int32 finger of a fingertip pad shape, else -1."""
    shape_face: np.ndarray
    """(S, 2) int32 (first face, face count) of the shape's reviewed faces in ``triangles`` (count 0: none)."""
    row_finger: np.ndarray
    """(R,) int32 finger of each row (-1: palm, arm)."""
    object_body: np.ndarray
    """(N,) int32 the object body of each environment (world)."""
    triangles: np.ndarray
    """(F, 3, 3) float32 the reviewed triangles in their carrier bodies' frames [m]."""
    normals: np.ndarray
    """(F, 3) float32 their outward polygon normals."""
    regions: np.ndarray
    """(F,) int32 their acceptance regions (palmar_contacts.acceptance_regions)."""


def build_contact_layout(model, shape_table, hand: Sequence[ContactRow], arm: Sequence[ContactRow]) -> ContactLayout:
    """Assign every colliding shape of ``model`` (one environment per Newton world) to a robot row or a partner, with
    array operations over all worlds.

    ``shape_table`` is P1's shape classification (manipulation.physics.newton.contact_materials.classify_shapes, the
    solver's ``shape_table``): its OBJECT shapes (every variant's shapes of the object body) and TABLE shapes are the
    partners, its ``pad_ids`` (worlds, 5) the pad rows' shapes."""
    import newton
    from manipulation.physics.newton.contact_materials import FINGERS as TABLE_FINGERS
    from manipulation.physics.newton.contact_materials import SurfaceClass

    if tuple(TABLE_FINGERS) != FINGERS:
        raise RuntimeError("The shape table's finger order differs from the contact sensing's.")
    rows = (*hand, *arm)
    geometry = load_annotation_geometry()
    # A single-world model built without worlds keeps its shapes global (world -1): they form environment 0 (as in
    # P1's classify_shapes). In a batch of worlds only the table may be global.
    num_envs = max(int(model.world_count), 1)
    shape_count = int(model.shape_count)
    shape_body = model.shape_body.numpy()
    shape_world = model.shape_world.numpy()
    shape_env = (np.maximum(shape_world, 0) if int(model.world_count) <= 1 else shape_world).astype(np.int32)
    colliding = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
    body_leaf = np.char.rpartition(np.asarray(model.body_label, dtype=np.str_), "/")[:, 2]
    shape_class = np.asarray(shape_table.shape_class)

    shape_partner = np.full(shape_count, -1, np.int32)
    shape_partner[shape_class == SurfaceClass.OBJECT] = OBJECT
    shape_partner[shape_class == SurfaceClass.TABLE] = TABLE
    table_worlds = shape_env[(shape_partner == TABLE) & colliding]
    if not (table_worlds < 0).any() and np.setdiff1d(np.arange(num_envs), table_worlds).size:
        raise RuntimeError("Every world needs a colliding table shape (or a global one).")
    object_shapes = np.flatnonzero(shape_partner == OBJECT)
    if (shape_env[object_shapes] < 0).any():
        raise RuntimeError("An object shape is global; every object shape must belong to one world.")
    object_body = np.full(num_envs, -1, np.int32)
    object_body[shape_env[object_shapes]] = shape_body[object_shapes]
    if (object_body < 0).any() or (object_body[shape_env[object_shapes]] != shape_body[object_shapes]).any():
        raise RuntimeError("Every world needs exactly one object body.")
    if np.setdiff1d(np.arange(num_envs), shape_env[object_shapes[colliding[object_shapes]]]).size:
        raise RuntimeError("Every world needs a colliding object shape.")

    has_body = shape_body >= 0
    leaf = np.where(has_body, body_leaf[np.maximum(shape_body, 0)], "")
    pad_ids = np.asarray(shape_table.pad_ids, np.int64)
    if pad_ids.shape != (num_envs, len(FINGERS)) or (pad_ids < 0).any() or (pad_ids >= shape_count).any():
        raise RuntimeError(f"Expected one pad shape per finger and world, got pad_ids {pad_ids.shape}.")
    # Each pad id is the colliding PAD shape on its finger's DP body in its world (the pad rows name the DP bodies).
    pad_bodies = np.asarray([row.body for row in hand if row.pad], dtype=np.str_)
    if pad_bodies.shape != (len(FINGERS),) or not (
            (shape_class[pad_ids] == SurfaceClass.PAD).all() and colliding[pad_ids].all()
            and (shape_env[pad_ids] == np.arange(num_envs)[:, None]).all()
            and (leaf[pad_ids] == pad_bodies[None, :]).all()):
        raise RuntimeError("A pad id is not the colliding pad shape of its finger's DP body in its world.")
    shape_pad = np.full(shape_count, -1, np.int32)
    shape_pad[pad_ids] = np.arange(len(FINGERS), dtype=np.int32)[None, :]

    # Body rows: each (fixed, configured) row's body leaf over all shapes at once; pads go to their finger's pad row.
    shape_row = np.full(shape_count, -1, np.int32)
    for index, row in enumerate(rows):
        if row.pad:
            shape_row[shape_pad == row.finger] = index
        else:
            shape_row[colliding & (shape_pad < 0) & (leaf == row.body)] = index
    if ((shape_row >= 0) & (shape_partner >= 0)).any():
        raise RuntimeError("A shape is both a robot row and a partner.")
    robot = shape_row >= 0
    if (shape_env[robot] < 0).any():
        raise RuntimeError("A robot shape is global; every robot shape must belong to one world.")
    counts = np.zeros((num_envs, len(rows)), np.int64)
    np.add.at(counts, (shape_env[robot], shape_row[robot]), 1)
    missing = [rows[i].name for i in range(len(rows)) if (counts[:, i] == 0).any()]
    if missing:
        raise RuntimeError(f"Contact rows without shapes in some world: {missing}.")

    # Reviewed faces per bound row.
    row_face = np.zeros((len(rows), 2), np.int32)
    row_bound = np.full(len(rows), -1, np.int32)
    for index, row in enumerate(rows):
        if row.binding is not None:
            row_face[index] = geometry.mesh_ranges[row.binding]
            row_bound[index] = row.finger
    safe = np.maximum(shape_row, 0)
    shape_face = np.where(robot[:, None], row_face[safe], 0).astype(np.int32)
    shape_finger = np.where(robot, row_bound[safe], -1).astype(np.int32)
    return ContactLayout(num_envs, len(hand), len(arm), shape_row, shape_env, shape_partner, shape_finger, shape_pad,
                         shape_face, np.asarray([row.finger for row in rows], np.int32), object_body,
                         geometry.triangles.astype(np.float32), geometry.normals.astype(np.float32),
                         acceptance_regions(geometry.labels))


@wp.func
def _quat_valid(q: wp.quat):
    norm = wp.length(q)
    return wp.isfinite(norm) and norm >= 1.0e-12


@wp.func
def _finite3(v: wp.vec3):
    return wp.isfinite(v[0]) and wp.isfinite(v[1]) and wp.isfinite(v[2])


@wp.kernel
def _scatter_contacts(
    count: wp.array(dtype=wp.int32), shape0: wp.array(dtype=wp.int32), shape1: wp.array(dtype=wp.int32),
    point0: wp.array(dtype=wp.vec3), point1: wp.array(dtype=wp.vec3), offset0: wp.array(dtype=wp.vec3),
    offset1: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3), contact_f: wp.array(dtype=wp.spatial_vector),
    shape_body: wp.array(dtype=wp.int32), shape_env: wp.array(dtype=wp.int32),
    collision_q: wp.array(dtype=wp.transform),
    shape_row: wp.array(dtype=wp.int32), shape_partner: wp.array(dtype=wp.int32), shape_finger: wp.array(dtype=wp.int32),
    shape_pad: wp.array(dtype=wp.int32), shape_face: wp.array(dtype=wp.vec2i), row_finger: wp.array(dtype=wp.int32),
    triangles: wp.array2d(dtype=wp.vec3), face_normals: wp.array(dtype=wp.vec3), face_regions: wp.array(dtype=int),
    tolerance: float,
    reference_slots: wp.array(dtype=wp.int32), reference_normals: wp.array2d(dtype=wp.vec3),
    reference_fingers: wp.array2d(dtype=wp.int32), reference_points: wp.array2d(dtype=wp.vec3), directions_bound: int,
    sides_bound: int, side_offset: float, side_cos: float,
    row_force: wp.array3d(dtype=wp.vec3), object_table: wp.array(dtype=wp.vec3), finger_load: wp.array2d(dtype=float),
    pad_load: wp.array2d(dtype=float), finger_direction: wp.array2d(dtype=float), finger_matched: wp.array2d(dtype=float),
    finger_wrong: wp.array2d(dtype=float), fault: wp.array2d(dtype=wp.int32), support: wp.array2d(dtype=wp.int32),
    health: wp.array(dtype=wp.int32),
):
    """One thread per contact row: the row's normal force into its robot row or the object-table sum, a positive load
    into its finger's support bit, and a loaded hand-object row of a bound shape into the palmar walk's per-finger
    sums. Invalid data (a non-finite force, load, point or offset, a normal that is not unit, an invalid collision pose)
    marks its (environment, partner) faulted instead of entering a sum (an atomic OR: several rows may fault one
    word). ``collision_q`` holds the poses the step collided with (ContactSensing.snapshot_collision_pose)."""
    i = wp.tid()
    if i >= count[0] or i >= shape0.shape[0]:
        return
    a = shape0[i]
    b = shape1[i]
    if a < 0 or b < 0:
        return
    pa = shape_partner[a]
    pb = shape_partner[b]
    robot = int(-1)
    other = int(-1)
    side = int(0)
    if shape_row[a] >= 0 and pb >= 0:
        robot = a
        other = b
    elif shape_row[b] >= 0 and pa >= 0:
        robot = b
        other = a
        side = 1
    elif pa < 0 or pb < 0 or pa == pb:
        return
    # The row's environment and partner: the robot shape's world, or the object's for the object-table rows (the
    # table may be a global shape).
    env = int(0)
    partner = int(TABLE)
    if robot >= 0:
        env = shape_env[robot]
        partner = shape_partner[other]
    elif pa == OBJECT:
        env = shape_env[a]
    else:
        env = shape_env[b]
    f0 = wp.spatial_top(contact_f[i])
    n = normal[i]
    load = -wp.dot(f0, n)
    point_0 = point0[i] + offset0[i]
    point_1 = point1[i] + offset1[i]
    if not (_finite3(f0) and wp.isfinite(load) and _finite3(point_0) and _finite3(point_1)
            and wp.abs(wp.length(n) - 1.0) <= NORMAL_TOLERANCE):
        wp.atomic_max(fault, env, partner, 1)
        wp.atomic_add(health, _INVALID, 1)
        return
    if load < -TENSILE_TOLERANCE_N:
        wp.atomic_add(health, _TENSILE, 1)
    if robot < 0:
        # Object on table: the force on the object (shape 0, or shape 1 when shape 0 is the table).
        if pa == OBJECT:
            wp.atomic_add(object_table, env, -load * n)
        else:
            wp.atomic_add(object_table, env, load * n)
        return
    sign = 1.0
    if side == 1:
        sign = -1.0
    row = shape_row[robot]
    wp.atomic_add(row_force, env, row, partner, -sign * load * n)
    # Support: any positive point load of the finger's rows, before the rows' vectors can cancel.
    if row_finger[row] >= 0 and load > 0.0:
        wp.atomic_max(support, env, row_finger[row], 1)
    finger = shape_finger[robot]
    if partner != OBJECT or finger < 0 or not (load > LOADED_CONTACT_N):
        return
    # The hand's outward normal at the contact points from the hand towards the object.
    outward_w = sign * n
    hand_point = point_0
    object_point = point_1
    if side == 1:
        hand_point = point_1
        object_point = point_0
    hand_q = wp.transform_get_rotation(collision_q[shape_body[robot]])
    if not _quat_valid(hand_q):
        wp.atomic_max(fault, env, OBJECT, 1)
        wp.atomic_add(health, _INVALID_POSE, 1)
        return
    hand_q = wp.normalize(hand_q)
    face = shape_face[robot]
    result = _project_point(hand_point, wp.quat_rotate_inv(hand_q, outward_w), triangles, face_normals, face_regions,
                            face[0], face[1], tolerance)
    if result.label != 0:
        return
    wp.atomic_add(finger_load, env, finger, load)
    if shape_pad[robot] >= 0:
        wp.atomic_add(pad_load, env, finger, load)
    if directions_bound == 0:
        return
    object_q = wp.transform_get_rotation(collision_q[shape_body[other]])
    if not _quat_valid(object_q):
        wp.atomic_max(fault, env, OBJECT, 1)
        wp.atomic_add(health, _INVALID_POSE, 1)
        return
    object_q = wp.normalize(object_q)
    # The hand's outward normal is the push on the object; against each reference row's inward normal -n_r of this
    # finger, the best row (no maximum over contacts: their loads weight them).
    push = wp.quat_rotate_inv(object_q, outward_w)
    slot = reference_slots[env]
    sided = sides_bound != 0
    best = float(-2.0)
    nearest = float(wp.inf)
    offset = float(0.0)
    for row in range(reference_fingers.shape[1]):
        if reference_fingers[slot, row] == finger:
            best = wp.max(best, -wp.dot(push, reference_normals[slot, row]))
            if sided:
                delta = object_point - reference_points[slot, row]
                distance_sq = wp.dot(delta, delta)
                if distance_sq < nearest:
                    nearest = distance_sq
                    offset = wp.dot(delta, reference_normals[slot, row])
    if best > -2.0:
        wp.atomic_add(finger_direction, env, finger, load * best)
        if sided:
            # best = max_r nu . n_r with nu = -push the object's outward normal at the contact: the contact is on the
            # wrong side iff it lies more than side_offset behind the nearest row's face AND its normal is more than
            # the cone angle from every row normal of the finger.
            if offset < -side_offset and best < side_cos:
                wp.atomic_add(finger_wrong, env, finger, load)
            else:
                wp.atomic_add(finger_matched, env, finger, load)


@wp.kernel
def _finalize_contacts(
    row_force: wp.array3d(dtype=wp.vec3), object_table: wp.array(dtype=wp.vec3), finger_load: wp.array2d(dtype=float),
    pad_load: wp.array2d(dtype=float), finger_direction: wp.array2d(dtype=float), finger_matched: wp.array2d(dtype=float),
    finger_wrong: wp.array2d(dtype=float), fault: wp.array2d(dtype=wp.int32), support: wp.array2d(dtype=wp.int32),
    overflow: wp.array(dtype=wp.int32), hand_rows: int, threshold: float, arm_detection: float,
    object_body: wp.array(dtype=wp.int32), collision_q: wp.array(dtype=wp.transform), directions_bound: int,
    health: wp.array(dtype=wp.int32),
    hand_force: wp.array3d(dtype=float), arm_table: wp.array2d(dtype=float), arm_object_total: wp.array(dtype=float),
    arm_totals: wp.array(dtype=wp.float64), object_table_w: wp.array(dtype=wp.vec3), object_table_n: wp.array(dtype=float),
    forces: wp.array2d(dtype=float), contacts: wp.array2d(dtype=wp.bool), contact_count: wp.array(dtype=wp.int32),
    direction_sums: wp.array2d(dtype=float), direction_valid: wp.array(dtype=wp.bool),
    matched: wp.array2d(dtype=float), wrong: wp.array2d(dtype=float), side_realized: wp.array2d(dtype=wp.bool),
    pad_contacts: wp.array2d(dtype=wp.bool), pad_pair: wp.array(dtype=wp.bool), finger_support: wp.array2d(dtype=wp.bool),
    contact_fault: wp.array2d(dtype=wp.bool),
):
    """One thread per environment: the rows' magnitudes and the per-finger results of the tick; clears the sums.

    A world whose step set a faulting OVERFLOW bit (any but MJWarp's iteration-limit bits, in the solver's per-world
    bitmask or its global entry for the shared buffers) has incomplete or invalid rows: both partners are faulted; an
    iteration limit alone is counted. A reduction that overflowed FP32 (a row magnitude, a finger sum, the object-table
    vector) faults its partner too. A faulted partner's rows publish zero; a faulted Object partner yields no grasp
    witness (no finger contact, pad, side or direction); any fault makes every finger's support unknown (True); a
    faulted Table partner reads the object-table reaction as +inf (its vector as zero)."""
    env = wp.tid()
    bits = overflow[env] | overflow[overflow.shape[0] - 1]
    if (bits & NONCONVERGED_BITS) != 0:
        wp.atomic_add(health, _NONCONVERGED, 1)
    world_overflow = (bits & ~NONCONVERGED_BITS) != 0
    if world_overflow:
        wp.atomic_add(health, _OVERFLOW, 1)
    object_fault = world_overflow or fault[env, OBJECT] != 0
    table_fault = world_overflow or fault[env, TABLE] != 0
    fault[env, OBJECT] = 0
    fault[env, TABLE] = 0
    # The reductions' FP32 range (each overflow counts as invalid data).
    for r in range(row_force.shape[1]):
        if not wp.isfinite(wp.length(row_force[env, r, OBJECT])):
            object_fault = True
            wp.atomic_add(health, _INVALID, 1)
        if not wp.isfinite(wp.length(row_force[env, r, TABLE])):
            table_fault = True
            wp.atomic_add(health, _INVALID, 1)
    for finger in range(5):
        if not (wp.isfinite(finger_load[env, finger]) and wp.isfinite(pad_load[env, finger])
                and wp.isfinite(finger_direction[env, finger]) and wp.isfinite(finger_matched[env, finger])
                and wp.isfinite(finger_wrong[env, finger])):
            object_fault = True
            wp.atomic_add(health, _INVALID, 1)
    zero = wp.vec3(0.0, 0.0, 0.0)
    table = object_table[env]
    object_table[env] = zero
    table_magnitude = wp.length(table)
    if not wp.isfinite(table_magnitude):
        table_fault = True
        wp.atomic_add(health, _INVALID, 1)
    contact_fault[env, OBJECT] = object_fault
    contact_fault[env, TABLE] = table_fault
    for finger in range(5):
        finger_support[env, finger] = support[env, finger] != 0 or object_fault or table_fault
        support[env, finger] = 0
    arm_table_sum = float(0.0)
    arm_object_sum = float(0.0)
    arm_object_peak = float(0.0)
    for r in range(row_force.shape[1]):
        for p in range(2):
            magnitude = wp.length(row_force[env, r, p])
            row_force[env, r, p] = zero
            if (p == OBJECT and object_fault) or (p == TABLE and table_fault):
                magnitude = 0.0
            if r < hand_rows:
                hand_force[env, r, p] = magnitude
            elif p == TABLE:
                arm_table[env, r - hand_rows] = magnitude
                arm_table_sum = arm_table_sum + magnitude
            else:
                arm_object_sum = arm_object_sum + magnitude
                arm_object_peak = wp.max(arm_object_peak, magnitude)
    if row_force.shape[1] > hand_rows:
        arm_object_total[env] = arm_object_sum
        if not table_fault and arm_table_sum > arm_detection:
            wp.atomic_add(arm_totals, 0, wp.float64(1.0))
        if not object_fault and arm_object_peak > arm_detection:
            wp.atomic_add(arm_totals, 1, wp.float64(1.0))
    if table_fault:
        object_table_w[env] = zero
        object_table_n[env] = wp.inf
    else:
        object_table_w[env] = table
        object_table_n[env] = table_magnitude
    total = int(0)
    thumb_pad = bool(False)
    other_pad = bool(False)
    for finger in range(5):
        # Without an Object fault the walk's sums pass; with one every witness reads zero (selected, not multiplied).
        force = float(0.0)
        direction = float(0.0)
        hit = float(0.0)
        miss = float(0.0)
        pad_force = float(0.0)
        if not object_fault:
            force = finger_load[env, finger]
            direction = finger_direction[env, finger]
            hit = finger_matched[env, finger]
            miss = finger_wrong[env, finger]
            pad_force = pad_load[env, finger]
        forces[env, finger] = force
        contact = force >= threshold
        contacts[env, finger] = contact
        if contact:
            total += 1
        direction_sums[env, finger] = direction
        matched[env, finger] = hit
        wrong[env, finger] = miss
        side_realized[env, finger] = hit >= threshold
        pad = pad_force >= threshold
        pad_contacts[env, finger] = pad
        if finger == 0:
            thumb_pad = pad
        elif pad:
            other_pad = True
        finger_load[env, finger] = 0.0
        pad_load[env, finger] = 0.0
        finger_direction[env, finger] = 0.0
        finger_matched[env, finger] = 0.0
        finger_wrong[env, finger] = 0.0
    contact_count[env] = total
    pad_pair[env] = thumb_pad and other_pad
    object_q = wp.transform_get_rotation(collision_q[object_body[env]])
    direction_valid[env] = directions_bound != 0 and not object_fault and _quat_valid(object_q)


@wp.kernel
def _reset_outputs(
    ids: wp.array(dtype=wp.int64), mask: wp.array(dtype=wp.bool), mode: int,
    hand_force: wp.array3d(dtype=float), arm_table: wp.array2d(dtype=float), arm_object_total: wp.array(dtype=float),
    object_table_w: wp.array(dtype=wp.vec3), object_table_n: wp.array(dtype=float), forces: wp.array2d(dtype=float),
    contacts: wp.array2d(dtype=wp.bool), contact_count: wp.array(dtype=wp.int32), direction_sums: wp.array2d(dtype=float),
    direction_valid: wp.array(dtype=wp.bool), matched: wp.array2d(dtype=float), wrong: wp.array2d(dtype=float),
    side_realized: wp.array2d(dtype=wp.bool), pad_contacts: wp.array2d(dtype=wp.bool), pad_pair: wp.array(dtype=wp.bool),
    finger_support: wp.array2d(dtype=wp.bool), contact_fault: wp.array2d(dtype=wp.bool),
):
    """Zero every per-environment output of the selected environments (``mode`` 0: thread k is environment ``ids[k]``;
    1: environment k; 2: environment k where ``mask[k]``)."""
    k = wp.tid()
    env = int(k)
    if mode == 0:
        env = int(ids[k])
    elif mode == 2 and not mask[k]:
        return
    contact_fault[env, 0] = False
    contact_fault[env, 1] = False
    for r in range(hand_force.shape[1]):
        hand_force[env, r, 0] = 0.0
        hand_force[env, r, 1] = 0.0
    for r in range(arm_table.shape[1]):
        arm_table[env, r] = 0.0
    arm_object_total[env] = 0.0
    object_table_w[env] = wp.vec3(0.0, 0.0, 0.0)
    object_table_n[env] = 0.0
    for finger in range(5):
        forces[env, finger] = 0.0
        contacts[env, finger] = False
        direction_sums[env, finger] = 0.0
        matched[env, finger] = 0.0
        wrong[env, finger] = 0.0
        side_realized[env, finger] = False
        pad_contacts[env, finger] = False
        finger_support[env, finger] = False
    contact_count[env] = 0
    direction_valid[env] = False
    pad_pair[env] = False


@dataclass
class NewtonContactSource:
    """Where a tick's contact rows come from: ``contacts`` (newton.Contacts), the solver's ``contact_f`` observable of
    the same rows, its per-world capacity-overflow bitmask ``overflow`` (``(worlds + 1,)`` int32, the last entry for the
    shared buffers) and the bodies' ``body_q`` (the state the next step starts from), read through getters of the
    backend's current arrays. The layout and
    the model binding are built once: no training or producer path resets the simulation after startup (checked 12-18:
    the AOT env, its runner and the offline producers; a full reset would need a new ContactSensing)."""

    contacts: object
    contact_f: object
    overflow: object
    body_q: object

    @classmethod
    def from_newton_manager(cls, manager) -> NewtonContactSource:
        """The Isaac Lab Newton backend's arrays (``env.sim.backend_manager``); needs ``request_contact_forces``. The
        contact rows are the observables' own buffer (the rows ``contact_f`` was produced for)."""
        def observables():
            outputs = manager.get_solver_observables()
            if outputs is None or outputs.contact_f is None or outputs.overflow is None:
                raise RuntimeError("Contact sensing needs the CONTACT_F and OVERFLOW solver observables: add the "
                                   "request_contact_forces prestartup event.")
            return outputs

        return cls(contacts=lambda: observables().contacts, contact_f=lambda: observables().contact_f,
                   overflow=lambda: observables().overflow, body_q=lambda: manager.backend.state_0.body_q)


def contact_sensing_for_env(env, hand_names: Sequence[str], arm_rows: Sequence[ContactRow] = (), *,
                            force_threshold_n: float, arm_detection_force_n: float = 0.0) -> ContactSensing:
    """The contact sensing of an Isaac Lab Newton environment (after its first simulation reset): ``hand_names`` the
    hand rows' names (the 23 hard bodies' in SHARPA_HARD_HAND_BODY_NAMES order, then the five pads'), ``arm_rows`` a
    stage's extra robot rows. The shapes come from the pair-friction solver's shape table (P1's classification)."""
    from manipulation.robots.sharpa_common import SHARPA_DISTAL_PHALANX_BODY_NAMES, SHARPA_HARD_HAND_BODY_NAMES

    hard = len(SHARPA_HARD_HAND_BODY_NAMES)
    if len(hand_names) != hard + len(FINGERS):
        raise ValueError(f"Expected {hard} hard-body and {len(FINGERS)} pad row names, got {len(hand_names)}.")
    manager = env.sim.backend_manager
    backend = manager.backend
    rows = hand_contact_rows(tuple(hand_names[:hard]), SHARPA_HARD_HAND_BODY_NAMES, tuple(hand_names[hard:]),
                             SHARPA_DISTAL_PHALANX_BODY_NAMES)
    layout = build_contact_layout(backend.model, backend.solver.shape_table, rows, tuple(arm_rows))
    # The step collides once, before its substeps (a mid-step re-collide would write rows from a later pose).
    if 0 < backend.cfg.collision_decimation < backend.num_substeps:
        raise ValueError("Contact sensing snapshots the collision pose once per step: it needs collision_decimation 0 "
                         f"or >= num_substeps, got {backend.cfg.collision_decimation} / {backend.num_substeps}.")
    sensing = ContactSensing(layout, NewtonContactSource.from_newton_manager(manager), env.device,
                             force_threshold_n=force_threshold_n, arm_detection_force_n=arm_detection_force_n)
    sensing.bind_model(backend.model)
    manager.register_pre_actuator_callback(sensing.snapshot_collision_pose, owner=env)
    return sensing


def request_contact_forces(env, env_ids) -> None:
    """Prestartup event: request MJWarp's per-row contact forces (``contact_f``) and its per-world capacity-overflow
    bitmask (``overflow``) before the first simulation reset, in one request (an owner's request replaces its last).
    The environment owns the request (it ends with the environment)."""
    from newton.solvers import SolverBase, SolverMuJoCo

    env.sim.backend_manager.request_solver_observables(SolverBase.ObservableKind.CONTACT_F,
                                                       SolverMuJoCo.ObservableKind.OVERFLOW, owner=env)


class _TorchView:
    """A zero-copy torch view of a Warp array, re-made only when the array's address changes."""

    def __init__(self) -> None:
        self._ptr = None
        self._tensor = None

    def __call__(self, array) -> torch.Tensor:
        if array.ptr != self._ptr:
            self._tensor = wp.to_torch(array, requires_grad=False)
            self._ptr = array.ptr
        return self._tensor


class ContactSensing:
    """The task's contact quantities of the latest physics step (module docstring). ``sample`` once per physics tick,
    after the step; the outputs are reusable tensors."""

    def __init__(self, layout: ContactLayout, source: NewtonContactSource, device, *, force_threshold_n: float = 0.1,
                 arm_detection_force_n: float = 0.0, boundary_tolerance_m: float = PALMAR_BOUNDARY_TOLERANCE_M) -> None:
        if not math.isfinite(force_threshold_n) or force_threshold_n <= 0.0:
            raise ValueError("The finger force threshold must be finite and positive.")
        self.layout = layout
        self.source = source
        self.device = torch.device(device)
        self.num_envs = n = layout.num_envs
        self.force_threshold_n = float(force_threshold_n)
        self.arm_detection_force_n = float(arm_detection_force_n)
        self.boundary_tolerance_m = float(boundary_tolerance_m)
        h, a = layout.hand_rows, layout.arm_rows
        dev = self.device
        tensor = lambda array, dtype=torch.int32: torch.as_tensor(array, dtype=dtype, device=dev).contiguous()  # noqa: E731
        self._shape_row = tensor(layout.shape_row)
        self._shape_env = tensor(layout.shape_env)
        self._shape_partner = tensor(layout.shape_partner)
        self._shape_finger = tensor(layout.shape_finger)
        self._shape_pad = tensor(layout.shape_pad)
        self._shape_face = tensor(layout.shape_face)
        self._row_finger = tensor(layout.row_finger)
        self._object_body = tensor(layout.object_body)
        self._triangles = tensor(layout.triangles, torch.float32)
        self._face_normals = tensor(layout.normals, torch.float32)
        self._face_regions = tensor(layout.regions)
        # Accumulators of the scatter (cleared by the finalize).
        self._row_force = torch.zeros((n, h + a, 2, 3), device=dev)
        self._object_table = torch.zeros((n, 3), device=dev)
        self._finger_sums = torch.zeros((5, n, 5), device=dev)   # load, pad load, direction, matched, wrong
        self._health = torch.zeros(len(HEALTH_COLUMNS), dtype=torch.int32, device=dev)
        self._fault = torch.zeros((n, 2), dtype=torch.int32, device=dev)      # (env, partner) invalid data
        self._support = torch.zeros((n, 5), dtype=torch.int32, device=dev)    # (env, finger) positive point load
        # The poses the latest step collided with (snapshot_collision_pose, between its collision and its integration).
        self._collision_q = wp.to_torch(source.body_q(), requires_grad=False).clone()
        self._collision_q_warp = wp.from_torch(self._collision_q, dtype=wp.transform)
        # Outputs.
        self.hand_force_n = torch.zeros((n, h, 2), device=dev)
        self.arm_table_n = torch.zeros((n, a), device=dev)
        self.arm_object_total_n = torch.zeros(n, device=dev)
        self.arm_totals = torch.zeros(2, dtype=torch.float64, device=dev)
        self.object_table_force_w = torch.zeros((n, 3), device=dev)
        self.object_table_force_n = torch.zeros(n, device=dev)
        self.forces_n = torch.zeros((n, 5), device=dev)
        self.contacts = torch.zeros((n, 5), dtype=torch.bool, device=dev)
        self.contact_count = torch.zeros(n, dtype=torch.int32, device=dev)
        self.direction_sums_n = torch.zeros((n, 5), device=dev)
        self.direction_valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.matched_forces_n = torch.zeros((n, 5), device=dev)
        self.wrong_side_forces_n = torch.zeros((n, 5), device=dev)
        self.side_realized = torch.zeros((n, 5), dtype=torch.bool, device=dev)
        self.pad_contacts = torch.zeros((n, 5), dtype=torch.bool, device=dev)
        self.pad_pair = torch.zeros(n, dtype=torch.bool, device=dev)
        self.finger_support = torch.zeros((n, 5), dtype=torch.bool, device=dev)
        self.contact_fault = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        self._safety_force_n = torch.zeros((n, h, 2), device=dev)
        self._inf = torch.tensor(math.inf, device=dev)
        # The reference rows of the direction / side reductions (bind_reference_directions / _sides); unbound: none.
        self.reference_slots = torch.zeros(n, dtype=torch.int32, device=dev)
        self._reference_normals = torch.zeros((1, 1, 3), device=dev)
        self._reference_fingers = torch.full((1, 1), -1, dtype=torch.int32, device=dev)
        self._reference_points = torch.zeros((1, 1, 3), device=dev)
        self._directions_bound = 0
        self._sides_bound = 0
        self._side_offset_m = 0.0
        self._side_cos = 1.0
        self.ticks = 0
        # Other device counters read with this health in the update's one copy (core/newton/solver_health.SolverHealth:
        # ``counters``, ``metrics(values)``, ``clear()``).
        self.health_sources: list = []
        self._views = {name: _TorchView() for name in (
            "count", "shape0", "shape1", "point0", "point1", "offset0", "offset1", "normal", "contact_f", "overflow")}
        self._scatter = CachedLaunch(_scatter_contacts, dev)
        self._finalize = CachedLaunch(_finalize_contacts, dev)
        self._reset = CachedLaunch(_reset_outputs, dev)
        self._no_ids = torch.zeros(1, dtype=torch.int64, device=dev)
        self._no_mask = torch.zeros(1, dtype=torch.bool, device=dev)

    @property
    def directions_bound(self) -> bool:
        return bool(self._directions_bound)

    def bind_reference_directions(self, normals: torch.Tensor, fingers: torch.Tensor) -> None:
        """Enable the direction reduction: ``normals`` (targets, rows, 3) the reference rows' outward object normals,
        ``fingers`` (targets, rows) their finger (-1: not a validated row). The caller keeps ``reference_slots`` (each
        env's target row) current. One host check at binding."""
        if normals.ndim != 3 or normals.shape[-1] != 3 or tuple(fingers.shape) != tuple(normals.shape[:2]):
            raise ValueError("Reference directions need (targets, rows, 3) normals and (targets, rows) fingers.")
        valid = fingers >= 0
        length = torch.linalg.vector_norm(normals, dim=-1)
        if bool((valid & (~torch.isfinite(length) | (length < 0.5))).any()):
            raise ValueError("A validated reference row has no unit outward normal.")
        unit = torch.where(valid[..., None], normals / length.clamp_min(1.0e-12)[..., None], torch.zeros_like(normals))
        self._reference_normals = unit.to(device=self.device, dtype=torch.float32).contiguous()
        self._reference_fingers = torch.where(valid, fingers, torch.full_like(fingers, -1)).to(
            device=self.device, dtype=torch.int32).contiguous()
        self._directions_bound = 1

    def bind_reference_sides(self, points: torch.Tensor, *, offset_m: float, cone_rad: float) -> None:
        """Enable the side test on the bound direction rows: ``points`` (targets, rows, 3) the rows' object points
        (object frame); an accepted contact of a reference finger is on the wrong side when it lies more than
        ``offset_m`` behind the face of the finger's row nearest in position AND its normal is more than ``cone_rad``
        from every row normal of the finger (reference_direction.py)."""
        if not self._directions_bound:
            raise RuntimeError("The reference sides need the bound reference directions.")
        if tuple(points.shape) != tuple(self._reference_normals.shape):
            raise ValueError("Reference sides need (targets, rows, 3) points matching the bound reference normals.")
        if not bool(torch.isfinite(points).all()):
            raise ValueError("Reference points must be finite.")
        if not math.isfinite(offset_m) or offset_m < 0.0 or not math.isfinite(cone_rad) or not 0.0 < cone_rad < math.pi:
            raise ValueError("The side offset must be nonnegative and the cone angle in (0, pi).")
        self._reference_points = points.to(device=self.device, dtype=torch.float32).contiguous()
        self._side_offset_m, self._side_cos = float(offset_m), math.cos(cone_rad)
        self._sides_bound = 1

    def snapshot_collision_pose(self) -> None:
        """Copy the bodies' poses into the collision-pose buffer, right after the collision pipeline wrote the step's
        contact rows and before the solver integrates (Isaac Lab's pre-actuator hook, recorded in the captured step;
        contact_sensing_for_env registers it): the scatter rotates the rows' normals into the body frames with these
        poses. One copy between fixed buffers (graph-safe)."""
        wp.copy(self._collision_q_warp, self.source.body_q())

    def sample(self) -> None:
        """The latest physics step's quantities: two launches (scatter, finalize), no host synchronisation. Called once
        per physics tick, between the steps."""
        source, views = self.source, self._views
        contacts = source.contacts()
        model_shape_body = self._model_arrays()
        sums = self._finger_sums
        self._scatter(contacts.rigid_contact_max, (
            views["count"](contacts.rigid_contact_count), views["shape0"](contacts.rigid_contact_shape0),
            views["shape1"](contacts.rigid_contact_shape1), views["point0"](contacts.rigid_contact_point0),
            views["point1"](contacts.rigid_contact_point1), views["offset0"](contacts.rigid_contact_offset0),
            views["offset1"](contacts.rigid_contact_offset1), views["normal"](contacts.rigid_contact_normal),
            views["contact_f"](source.contact_f()), model_shape_body, self._shape_env, self._collision_q,
            self._shape_row, self._shape_partner, self._shape_finger, self._shape_pad, self._shape_face,
            self._row_finger, self._triangles, self._face_normals, self._face_regions, self.boundary_tolerance_m,
            self.reference_slots, self._reference_normals, self._reference_fingers, self._reference_points,
            self._directions_bound, self._sides_bound, self._side_offset_m, self._side_cos,
            self._row_force, self._object_table, sums[0], sums[1], sums[2], sums[3], sums[4], self._fault,
            self._support, self._health))
        self._finalize(self.num_envs, (
            self._row_force, self._object_table, sums[0], sums[1], sums[2], sums[3], sums[4], self._fault,
            self._support, views["overflow"](source.overflow()), self.layout.hand_rows, self.force_threshold_n,
            self.arm_detection_force_n, self._object_body, self._collision_q, self._directions_bound, self._health,
            self.hand_force_n, self.arm_table_n, self.arm_object_total_n, self.arm_totals, self.object_table_force_w,
            self.object_table_force_n, self.forces_n, self.contacts, self.contact_count, self.direction_sums_n,
            self.direction_valid, self.matched_forces_n, self.wrong_side_forces_n, self.side_realized, self.pad_contacts,
            self.pad_pair, self.finger_support, self.contact_fault))
        self.ticks += 1

    def safety_forces_n(self) -> torch.Tensor:
        """(N, H, 2) the hand rows' forces for the safety readers (the task safety, the object safety, the table cost):
        a faulted partner's rows read +inf, so unknown data never passes as no contact (the readers latch a non-finite
        force as a fault, as on PhysX). The observations read the finite ``hand_force_n``. One launch."""
        return torch.where(self.contact_fault[:, None, :], self._inf, self.hand_force_n, out=self._safety_force_n)

    def _model_arrays(self):
        if not hasattr(self, "_model_shape_body"):
            raise RuntimeError("bind_model() must run before sampling.")
        return self._model_shape_body

    def bind_model(self, model) -> None:
        """The model's per-shape body (fixed for a finalized model; the environments come from the layout)."""
        self._model_shape_body = wp.to_torch(model.shape_body, requires_grad=False)

    def reset(self, env_ids=None) -> None:
        """Zero the outputs of reset environments (as the PhysX sensors read zero until the next step): one launch.
        ``env_ids``: None or ``slice(None)`` for all, a boolean mask over the
        environments, or integer ids."""
        if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)):
            self._reset(self.num_envs, (self._no_ids, self._no_mask, 1, *self._reset_outputs()))
            return
        ids = torch.as_tensor(env_ids, device=self.device)
        if ids.dtype == torch.bool:
            if ids.numel() != self.num_envs:
                raise ValueError(f"A reset mask needs {self.num_envs} entries, got {ids.numel()}.")
            self._reset(self.num_envs, (self._no_ids, ids.reshape(-1).contiguous(), 2, *self._reset_outputs()))
            return
        if ids.dtype.is_floating_point or ids.dtype.is_complex:
            raise TypeError(f"Reset ids must be integers or a boolean mask, got {ids.dtype}.")
        ids = ids.to(torch.int64).reshape(-1).contiguous()
        self._reset(int(ids.numel()), (ids, self._no_mask, 0, *self._reset_outputs()))

    def _reset_outputs(self) -> tuple:
        return (self.hand_force_n, self.arm_table_n, self.arm_object_total_n, self.object_table_force_w,
                self.object_table_force_n, self.forces_n, self.contacts, self.contact_count, self.direction_sums_n,
                self.direction_valid, self.matched_forces_n, self.wrong_side_forces_n, self.side_realized,
                self.pad_contacts, self.pad_pair, self.finger_support, self.contact_fault)

    def clear(self) -> None:
        self._health.zero_()
        self.ticks = 0

    def drain(self) -> dict[str, list[float]]:
        """The update's health counters (one device-to-host copy, the ``health_sources``' counters with them): per column
        [count, samples] - the environment ticks for the overflow and non-convergence rates, the sampled ticks for the
        row counts -, then each source's ``metrics``."""
        values = torch.cat([self._health, *(source.counters for source in self.health_sources)]).cpu().tolist()
        ticks = float(self.ticks)
        self.clear()
        own = len(HEALTH_COLUMNS)
        samples = [ticks * self.num_envs if column < _ENV_TICK_COLUMNS else ticks for column in range(own)]
        metrics = {f"Metrics/contact_sensing/{name}": [float(value), count]
                   for name, value, count in zip(HEALTH_COLUMNS, values[:own], samples, strict=True)}
        for source in self.health_sources:
            width = len(source.counters)
            metrics.update(source.metrics(values[own:own + width]))
            source.clear()
            own += width
        return metrics


__all__ = ["ContactLayout", "ContactRow", "ContactSensing", "HEALTH_COLUMNS", "NewtonContactSource", "OBJECT", "TABLE",
           "build_contact_layout", "contact_sensing_for_env", "hand_contact_rows", "request_contact_forces"]
