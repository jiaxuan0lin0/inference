"""Surface classes and contact materials of the FR3 + Sharpa hi-fi hand scene on Newton.

Every colliding shape gets a :class:`SurfaceClass`. The hand's classes follow the official Sharpa MJCF material of
each collider: the five elastomer pads (``*_elastomer_*``, friction 0.8 in the MJCF), the gray skin (0.6) and the
metal parts (0.1). The asset carries these values as its imported ``shape_material_mu``, which
:func:`classify_shapes` reads once, before anything rewrites it. The distal-phalanx (DP) shell hulls also record
their finger, so that the pair-friction kernel (:mod:`.pair_friction`) can give the shell area under the pad the
pad's friction.

Friction itself is not set here: the pair-friction kernel writes every contact's sliding and torsional friction from
the pair table. This module sets the contact compliance, the friction dimensions and the contact gap:

- pads: Newton force-space stiffness and damping (``mujoco:solref_mode = 0``, ``ke`` [N/m], ``kd`` [N s/m]) after the
  Sharpa W01 manual (30 N within 5.15 mm), applied per contact patch by :mod:`.pad_compliance`;
- every other surface (shell, skin, metal, arm, object, table): MuJoCo's native time-constant contact
  (``mujoco:solref_mode = 1``, ``solref = (timeconst, dampratio)``, ``solimp``), which scales with the bodies' mass;
  the default time constant is MuJoCo's stability floor ``2 dt`` at 240 Hz;
- all classified shapes: sliding + torsional friction (condim 4), contact gap 2 mm, no margin; hand and arm take
  priority 1 over objects and the table, so a hand contact uses the hand's compliance.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton

from .solver_cfg import PHYSICS_DT

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


class SurfaceClass(enum.IntEnum):
    """Surface class of a colliding shape (index into the pair-friction table)."""

    PAD = 0
    SKIN = 1
    METAL = 2
    ARM = 3
    OBJECT = 4
    TABLE = 5


NUM_SURFACE_CLASSES = len(SurfaceClass)
UNCLASSIFIED = -1
"""Class of shapes the scene does not list; the pair-friction kernel leaves their contacts unchanged."""

DEFAULT_GAP = 0.002
"""Contact gap [m]: Newton generates speculative contacts within it (the importer's 0.1 m default is far too wide)."""

DEFAULT_MARGIN = 0.0

_SOLREF_MODE_FORCE_SPACE = 0
_SOLREF_MODE_RAW = 1


@dataclass
class ShapePatterns:
    """Substrings of a shape's body label that assign its class (static shapes: of the shape label, table only).

    Precedence: hand over object over table over arm. The defaults match the Isaac Lab scene (``/Robot``,
    ``/Object``, ``/Table``) and the Sharpa body names (``right_*``); plain-Newton scripts pass their own labels.
    """

    hand: str = "right_"
    object: str = "/Object"
    table: str = "/Table"
    arm: str = "/Robot"


@dataclass
class ContactMaterialCfg:
    """Contact compliance, friction dimensions and gaps (friction coefficients: :class:`PairFrictionCfg`)."""

    pad_ke: float = 5800.0
    """Pad contact stiffness of one contact patch [N/m]: the Sharpa W01 manual point, 30 N within 5.15 mm (user,
    2026-12-18). Split over the patch's points by :mod:`.pad_compliance`."""

    pad_kd: float = 44.72
    """Pad contact damping of one contact patch [N s/m] in Newton's force-space meaning (the damping of a single contact,
    corrected for the impedance's added inertia: MuJoCo damping ``kd * invweight * sqrt((1 - dmax) * 1)``), fixed over
    the pad stiffness randomization (x0.5-2). 44.72 = 200 * sqrt(1 - 0.95) is the value the 240 Hz press sweep chose
    (steady at ke 2900-11600 and 15-100 g; half of it left ke 11600 oscillating on 100 g) under the earlier
    ``kd * invweight * (1 - dmax)`` form, for the pad's dmax 0.95 (the official MJCF solimp of the elastomer)."""

    rigid_solref: tuple[float, float] = (2.0 * PHYSICS_DT, 1.0)
    """MuJoCo time constant [s] and damping ratio of every non-pad surface: tau = 2 dt (MuJoCo's refsafe floor, 1/120 s
    at 240 Hz), critically damped. Penetration scales with tau^2, so a different physics rate changes the contact
    stiffness and needs a new calibration."""

    rigid_solimp: tuple[float, float, float, float, float] = (0.99, 0.999, 0.001, 0.5, 2.0)
    """MuJoCo ``solimp`` of every non-pad surface: impedance 0.99 -> 0.999 within 1 mm (set B, user 2026-12-18;
    at most 0.55 mm penetration at 50 N in the press test, +4.6 % physics step against 0.95 -> 0.99)."""

    gap: float = DEFAULT_GAP
    margin: float = DEFAULT_MARGIN
    hand_priority: int = 1
    """MuJoCo contact priority of hand and arm shapes over objects and the table (0)."""

    patterns: ShapePatterns = field(default_factory=ShapePatterns)


@dataclass
class ShapeClassTable:
    """Per-shape surface class and the per-finger shape-id map of a finalized model.

    This is the one source of the hand's pad and DP-shell shape ids: task code (contact readers, rewards, probes)
    reads :attr:`pad_ids` / :attr:`shell_ids` instead of matching labels itself. The ids are global Newton shape
    indices (``model.shape_*`` rows). The pad meshes sit on their DP bodies with an identity local transform, so pad
    geometry is already in DP-body coordinates.
    """

    shape_class: np.ndarray
    """``int32 (shape_count,)``: :class:`SurfaceClass` value, or :data:`UNCLASSIFIED`."""

    cover_finger: np.ndarray
    """``int32 (shape_count,)``: finger index (``FINGERS``) of DP shell hulls (not the pads), else -1."""

    pad_ids: np.ndarray
    """``int32 (world_count, 5)``: pad shape of each finger (``FINGERS`` order) in each world."""

    shell_ids: np.ndarray
    """``int32 (world_count, 5, S)``: DP shell hulls of each finger in each world, padded with -1 (``S`` = most hulls
    on one DP; the official hi-fi hand has one per DP)."""

    def device_arrays(self, device) -> tuple[wp.array, wp.array]:
        return (wp.array(self.shape_class, dtype=wp.int32, device=device),
                wp.array(self.cover_finger, dtype=wp.int32, device=device))


def _finger_map(world: np.ndarray, finger: np.ndarray, mask: np.ndarray, num_worlds: int) -> np.ndarray:
    """``int32 (num_worlds, 5, S)`` shape ids grouped by (world, finger) in id order, padded with -1."""
    ids = np.flatnonzero(mask)
    key = world[ids] * len(FINGERS) + finger[ids]
    counts = np.bincount(key, minlength=num_worlds * len(FINGERS))
    order = np.argsort(key, kind="stable")  # ids are ascending, so ties keep id order
    rank = np.arange(len(ids)) - (np.cumsum(counts) - counts)[key[order]]
    out = np.full((num_worlds * len(FINGERS), max(int(counts.max(initial=0)), 1)), -1, dtype=np.int32)
    out[key[order], rank] = ids[order]
    return out.reshape(num_worlds, len(FINGERS), -1)


def classify_shapes(model: newton.Model, patterns: ShapePatterns | None = None, pad_mu: float = 0.7,
                    skin_mu: float = 0.35) -> ShapeClassTable:
    """Classify every shape of ``model`` with array operations over all worlds (no per-shape Python loop).

    Hand shapes (body label contains :attr:`ShapePatterns.hand`) are classified by their imported official material
    friction: pad (0.8, above ``pad_mu``), skin (0.6, above ``skin_mu``), metal (0.1). Hand shapes on a DP body
    (other than the pad) record their finger. Call this before anything rewrites ``shape_material_mu``.

    Raises:
        ValueError: If a world does not hold exactly one pad per finger.
    """
    patterns = patterns or ShapePatterns()
    body = model.shape_body.numpy()
    mu = model.shape_material_mu.numpy()
    world = model.shape_world.numpy()
    colliding = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
    body_labels = np.asarray(model.body_label, dtype=np.bytes_)
    has_body = body >= 0
    label = np.where(has_body, body_labels[np.maximum(body, 0)], b"")

    def has(token: str) -> np.ndarray:
        return np.char.find(label, token.encode()) >= 0

    # Visual hand meshes carry the default friction, not the official material: only colliders are classified.
    hand = has_body & has(patterns.hand) & colliding
    shape_class = np.full(model.shape_count, UNCLASSIFIED, dtype=np.int32)
    shape_class[has_body & has(patterns.arm)] = SurfaceClass.ARM
    shape_class[has_body & has(patterns.table)] = SurfaceClass.TABLE
    shape_class[has_body & has(patterns.object)] = SurfaceClass.OBJECT
    shape_class[hand] = np.where(mu[hand] > pad_mu, SurfaceClass.PAD,
                                 np.where(mu[hand] > skin_mu, SurfaceClass.SKIN, SurfaceClass.METAL))
    static = ~has_body
    if static.any():
        static_ids = np.flatnonzero(static)
        static_labels = np.asarray([model.shape_label[i] for i in static_ids], dtype=np.bytes_)  # a few static shapes
        shape_class[static_ids[np.char.find(static_labels, patterns.table.encode()) >= 0]] = SurfaceClass.TABLE

    finger = np.full(model.shape_count, -1, dtype=np.int32)
    for index, name in enumerate(FINGERS):  # the five fingers, vectorized over all shapes
        finger[hand & np.char.endswith(label, f"right_{name}_DP".encode())] = index
    pad = shape_class == SurfaceClass.PAD
    if (pad & (finger < 0)).any():
        raise ValueError("a pad shape is not on a DP body")
    cover = np.where(~pad & (finger >= 0), finger, -1).astype(np.int32)

    # A single-world model built without add_world keeps its shapes global (world -1): they form world 0.
    num_worlds = max(model.world_count, 1)
    world = np.maximum(world, 0)
    pads_per_finger = np.bincount(world[pad] * len(FINGERS) + finger[pad], minlength=num_worlds * len(FINGERS))
    if pad.any() and (pads_per_finger != 1).any():
        raise ValueError(f"expected one pad per finger in every world, got counts {np.unique(pads_per_finger)}")
    pad_ids = _finger_map(world, finger, pad, num_worlds)[:, :, 0]
    shell_ids = _finger_map(world, cover, cover >= 0, num_worlds)
    return ShapeClassTable(shape_class, cover, pad_ids, shell_ids)


def apply_contact_materials(model: newton.Model, table: ShapeClassTable, cfg: ContactMaterialCfg) -> None:
    """Write compliance, friction dimensions, priority and gaps of the classified shapes into ``model``.

    Must run before the solver and the collision pipeline are constructed (MuJoCo Warp reads the geom parameters at
    construction). Friction coefficients are left to the pair-friction kernel.
    """
    cls = table.shape_class
    known = cls != UNCLASSIFIED
    pad = cls == SurfaceClass.PAD
    rigid = known & ~pad
    hand_or_arm = np.isin(cls, [SurfaceClass.PAD, SurfaceClass.SKIN, SurfaceClass.METAL, SurfaceClass.ARM])

    def update(array: wp.array, mask: np.ndarray, value) -> None:
        values = array.numpy()
        values[mask] = value
        array.assign(values)

    mj = model.mujoco
    update(model.shape_material_ke, pad, cfg.pad_ke)
    update(model.shape_material_kd, pad, cfg.pad_kd)
    update(mj.solref_mode, pad, _SOLREF_MODE_FORCE_SPACE)
    update(mj.solref_mode, rigid, _SOLREF_MODE_RAW)
    update(mj.solref, rigid, np.asarray(cfg.rigid_solref, dtype=np.float32))
    update(mj.geom_solimp, rigid, np.asarray(cfg.rigid_solimp, dtype=np.float32))
    update(mj.geom_priority, hand_or_arm, cfg.hand_priority)
    update(mj.geom_priority, known & ~hand_or_arm, 0)
    update(model.shape_material_friction_mode, known, int(newton.ShapeFrictionMode.SLIDING_TORSIONAL))
    update(model.shape_material_mu_rolling, known, 0.0)
    update(model.shape_gap, known, cfg.gap)
    update(model.shape_margin, known, cfg.margin)


def apply_rigid_material(builder: newton.ModelBuilder, cfg: ContactMaterialCfg) -> None:
    """Author the rigid-surface contact material (raw ``solref``, ``solimp``, priority 0, gap, margin) on every shape of
    ``builder``, e.g. on each variant builder before ``ModelBuilder.add_body_variants``.

    A variant selection copies the variant's own materials, gap / margin and MuJoCo shape attributes into the body's
    rows, so the object material must sit on the variants themselves; :func:`apply_contact_materials` only writes the
    finalized model's current rows. Isaac Lab scenes author the same values on the USD instead
    (:func:`~.isaaclab_solver.object_collision_props`).
    """
    solref_mode = builder.custom_attributes["mujoco:solref_mode"]
    solref = builder.custom_attributes["mujoco:solref"]
    solimp = builder.custom_attributes["mujoco:geom_solimp"]
    priority = builder.custom_attributes["mujoco:geom_priority"]
    for attr in (solref_mode, solref, solimp, priority):
        if attr.values is None:
            attr.values = {}
    value_solref = solref.dtype(*cfg.rigid_solref)
    value_solimp = solimp.dtype(*cfg.rigid_solimp)
    for s in range(len(builder.shape_type)):
        solref_mode.values[s] = _SOLREF_MODE_RAW
        solref.values[s] = value_solref
        solimp.values[s] = value_solimp
        priority.values[s] = 0
        builder.shape_gap[s] = cfg.gap
        builder.shape_margin[s] = cfg.margin
