"""Pair friction: every contact's sliding and torsional friction from the classes of both surfaces.

Friction belongs to the pair of surfaces, not to one shape: MuJoCo's per-geom combination (priority, else the
larger coefficient) would give the pad the same friction against an object and against the table. Newton converts
its contacts to MuJoCo Warp (:meth:`SolverMuJoCo._convert_contacts_to_mjwarp`); right after that conversion one
batched Warp kernel overwrites, for every converted contact, the sliding and torsional coefficients:

1. Both shapes are classified (:class:`~.contact_materials.SurfaceClass`). A contact on a distal-phalanx shell hull
   whose hand-side point lies on the shell's front surface under the pad counts as a pad contact: PhysX allowed one
   material per convex shape, so the shell was cut into prisms; here a fixed per-finger coverage map in the DP body
   frame decides it per contact.
2. ``mu = pair_mu[a, b] * (m_a f_a + m_b f_b) / (m_a + m_b)`` with each class's material value ``m`` and
   per-world randomization factor ``f = class_factors[world, class]``; sliding = ``mu``, torsional = ``mu * r_t``
   with the torsional patch radius ``r_t`` of the pair (:attr:`PairFrictionCfg.torsion_radius`, default 0: no
   torsion, MuJoCo's floor; or a per-pair value from :attr:`PairFrictionCfg.torsion_pairs`, by default object-table
   1 mm, user 12-18); rolling stays as converted.
3. Pad contacts (:class:`PadTorsionCfg`, the default; user 12-18: torsion on the pads, the skin, metal, palm, arm and
   object-object pairs none, the object-table pair 1 mm): a pad contact's ``r_t`` follows the pad compression,
   ``r_t = clamp(gain_f delta^exponent, r_min, r_max)``, fit to the hydroelastic patch of the pad. ``delta`` is the
   deepest penetration of the contact's pad patch, the depth the pad compliance (:mod:`.pad_compliance`) turns into
   the patch force ``ke * delta``; a DP-shell contact under the pad (classed as pad by the coverage map) reads its
   finger's pad patch against the same counterpart class.

The kernel writes absolute values, so a repeated conversion (MuJoCo Warp's fast path reuses the friction of the
last full pass) cannot compound. It is captured with the physics step in a CUDA graph: fixed launch size, device
arrays only, no host synchronization. Domain randomization writes :attr:`PairFriction.class_factors` in place.

The combine rule keeps the PhysX line's randomization semantics: where the table entry is the average of the two
materials (every default pair), it equals the average of the randomized materials, ``0.5 (m_a f_a + m_b f_b)``,
so each surface's own friction varies by its factor; a custom entry is scaled by the material-weighted mean factor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp
from scipy.spatial import ConvexHull

import newton
from newton.solvers import SolverMuJoCo

from .contact_materials import (
    FINGERS,
    NUM_SURFACE_CLASSES,
    ContactMaterialCfg,
    ShapeClassTable,
    SurfaceClass,
    apply_contact_materials,
    classify_shapes,
)
from .model_update_graph import GraphedModelUpdates
from .pad_compliance import PadPatchCompliance

vec5 = wp.types.vector(length=5, dtype=wp.float32)

_NOT_COVERED = 1.0e30
_PAD = wp.constant(int(SurfaceClass.PAD))
_NUM_FINGERS = wp.constant(len(FINGERS))
_NM = wp.constant(1.0e-9)  # the pad patches pool depths as integer nanometres
_MIN_MU = wp.constant(1.0e-5)


@dataclass
class PadTorsionCfg:
    """The torsional radius of pad contacts from the pad compression (module docstring, item 3),
    ``r_t = clamp(gain_f * delta ** exponent, r_min, r_max)``, ``delta`` the pad patch's depth (``F = ke delta``).

    Defaults: fit to the gross-slip arm of the hydroelastic pressure law ``p = kh depth`` integrated over the official
    pad surface (flat, R 15 mm and R 5 mm counterparts averaged) at ``kh = 1e8 Pa/m``, the pad stiffness that matches
    ke 5800 N/m; within 4.5 % over 1-30 N (``logs/analysis/pad_torsion_radius_20261218``). As the rule reads
    ``delta = F / ke``, the pad-stiffness randomization ke x s acts as kh x s."""

    gain: tuple[float, float, float, float, float] = (0.0170, 0.0147, 0.0143, 0.0143, 0.0149)
    """Per finger (``FINGERS`` order) [m^(1 - exponent)]."""

    exponent: float = 0.258
    """Power of the patch depth [m]."""

    r_min: float = 0.00132
    """Smallest torsional radius [m] (light touch)."""

    r_max: float = 0.00465
    """Largest torsional radius [m] (the arm near the shell takeover)."""

    def gains(self) -> np.ndarray:
        """``float32 (5,)`` per-finger gains."""
        return np.asarray(self.gain, dtype=np.float32)


@dataclass
class PairFrictionCfg:
    """Friction coefficient of every surface pair.

    Defaults: each class's material value combined by the average rule, as the PhysX line's effective values (pad
    0.8, skin 0.6, metal 0.1, object 0.5, table 0.2 (smooth wood); the arm keeps PhysX's default material 0.5), with
    object-table 0.35 (user, 2026-12-18). Resulting hand pairs: pad-object 0.65, skin-object 0.55, metal-object 0.30,
    pad-table 0.5, skin-table 0.4, metal-table 0.15. The values are configurable until the user confirms them.
    """

    class_mu: dict[SurfaceClass, float] = field(default_factory=lambda: {
        SurfaceClass.PAD: 0.8, SurfaceClass.SKIN: 0.6, SurfaceClass.METAL: 0.1, SurfaceClass.ARM: 0.5,
        SurfaceClass.OBJECT: 0.5, SurfaceClass.TABLE: 0.2,
    })
    overrides: tuple[tuple[SurfaceClass, SurfaceClass, float], ...] = ((SurfaceClass.OBJECT, SurfaceClass.TABLE, 0.35),)
    """Pair entries ``(class_a, class_b, mu)`` replacing the average rule (symmetric). Entries, not a dict keyed by
    pairs: the task configuration must stay Hydra-serialisable (OmegaConf keys are scalars)."""

    torsion_radius: float = 0.0
    """Torsional patch radius [m] of every classified pair: torsional coefficient = sliding coefficient x radius (0: no
    torsion, MuJoCo's floor 1e-5; user 12-18: the pads get theirs from ``pad_torsion``, object-table from
    ``torsion_pairs``)."""

    torsion_pairs: tuple[tuple[SurfaceClass, SurfaceClass, float], ...] = ((SurfaceClass.OBJECT, SurfaceClass.TABLE,
                                                                            0.001),)
    """Pair entries ``(class_a, class_b, radius)`` [m] in place of :attr:`torsion_radius` (symmetric; 0: no torsion,
    MuJoCo's floor 1e-5): object-table 1 mm (user 12-18). Entries, as :attr:`overrides`, for Hydra."""

    pad_torsion: PadTorsionCfg = field(default_factory=PadTorsionCfg)
    """Pad contacts' torsional radius from the pad compression (module docstring, item 3)."""

    cover_tolerance: float = 0.001
    """A shell point within this distance below the shell's front surface (along the pad axis) is under the pad [m]."""

    cover_resolution: int = 64
    """Cells per side of each finger's coverage map."""

    def material_values(self) -> np.ndarray:
        """``float32 (NUM_SURFACE_CLASSES,)`` material value of each class (weights of the randomization factors)."""
        return np.array([self.class_mu[SurfaceClass(i)] for i in range(NUM_SURFACE_CLASSES)], dtype=np.float32)

    def table(self) -> np.ndarray:
        """``float32 (NUM_SURFACE_CLASSES, NUM_SURFACE_CLASSES)`` symmetric pair table."""
        values = self.material_values()
        table = 0.5 * (values[:, None] + values[None, :])
        for a, b, mu in self.overrides:
            a, b = SurfaceClass(a), SurfaceClass(b)
            table[a, b] = table[b, a] = mu
        return table.astype(np.float32)

    def torsion_table(self) -> np.ndarray:
        """``float32 (NUM_SURFACE_CLASSES, NUM_SURFACE_CLASSES)`` symmetric torsional radius [m] of every pair."""
        table = np.full((NUM_SURFACE_CLASSES, NUM_SURFACE_CLASSES), self.torsion_radius, dtype=np.float32)
        for a, b, radius in self.torsion_pairs:
            a, b = SurfaceClass(a), SurfaceClass(b)
            table[a, b] = table[b, a] = radius
        return table


@dataclass
class CoverageMaps:
    """Per-finger maps in the DP body frame: a point under the pad has height >= floor at its cell."""

    frame: np.ndarray
    """``float32 (5, 3, 3)``: rows u, v, a (pad axis, outward) of each finger in its DP body frame."""

    origin: np.ndarray
    """``float32 (5, 3)``: map origin in the DP body frame [m]."""

    lower: np.ndarray
    """``float32 (5, 2)``: (u, v) of the first cell's corner [m]."""

    cell: np.ndarray
    """``float32 (5,)``: cell size [m]."""

    floor: np.ndarray
    """``float32 (5, R, R)``: shell front height minus the tolerance under the pad; ``1e30`` where no pad."""


def _shape_vertices(model: newton.Model, shape: int) -> np.ndarray:
    """Vertices of a mesh / convex shape in its body frame [m]."""
    source = model.shape_source[shape]
    scale = model.shape_scale.numpy()[shape]
    xform = model.shape_transform.numpy()[shape]
    points = np.asarray(source.vertices, dtype=np.float64) * scale
    return _transform_points(xform, points)


def _transform_points(xform: np.ndarray, points: np.ndarray) -> np.ndarray:
    p, q = xform[:3], xform[3:]  # warp transform: position, quaternion (x, y, z, w)
    x, y, z, w = q
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return points @ rot.T + p


def build_coverage_maps(model: newton.Model, table: ShapeClassTable, cfg: PairFrictionCfg) -> CoverageMaps:
    """Coverage maps from the rest geometry of the pads and DP shell hulls (startup, once per model).

    The pad axis is the pad hull's thinnest principal direction, oriented away from the shell. A map cell is covered
    when its centre lies inside the pad's silhouette along that axis; its floor is the highest exit, along the axis,
    of the cell's ray through the shell hulls (the shell's front surface), minus the tolerance.
    """
    res = cfg.cover_resolution
    count = len(FINGERS)
    frame = np.zeros((count, 3, 3), np.float32)
    origin = np.zeros((count, 3), np.float32)
    lower = np.zeros((count, 2), np.float32)
    cell = np.ones(count, np.float32)
    floor = np.full((count, res, res), _NOT_COVERED, np.float32)
    for f in range(count):  # five fingers, geometry of world 0 (startup)
        pad_id, shells = int(table.pad_ids[0, f]), table.shell_ids[0, f]
        shells = shells[shells >= 0]
        if pad_id < 0 or len(shells) == 0:
            continue
        pad = _shape_vertices(model, pad_id)
        shell_hulls = [ConvexHull(_shape_vertices(model, int(s))) for s in shells]
        shell_centroid = np.concatenate([h.points for h in shell_hulls]).mean(0)
        centre = pad.mean(0)
        _, vectors = np.linalg.eigh(np.cov((pad - centre).T))
        axis = vectors[:, 0]
        if np.dot(axis, centre - shell_centroid) < 0:
            axis = -axis
        helper = np.eye(3)[np.argmin(np.abs(axis))]
        u = np.cross(axis, helper)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        basis = np.stack([u, v, axis])
        uv = (pad - centre) @ basis[:2].T
        lo = uv.min(0) - 0.0005
        size = float((uv.max(0) + 0.0005 - lo).max()) / res
        grid = lo + (np.stack(np.meshgrid(np.arange(res), np.arange(res), indexing="ij"), -1) + 0.5) * size
        grid = grid.reshape(-1, 2)
        silhouette = ConvexHull(uv).equations  # (k, 3): n . x + d <= 0 inside
        inside = (grid @ silhouette[:, :2].T + silhouette[:, 2] <= 1e-9).all(1)
        ray_origin = centre + grid @ basis[:2]  # (cells, 3), height 0 at the pad centre
        front = np.full(len(grid), -np.inf)
        for hull in shell_hulls:  # DP shell hulls of one finger (a handful)
            normal, offset = hull.equations[:, :3], hull.equations[:, 3]
            along = normal @ axis
            rhs = -(ray_origin @ normal.T + offset)  # (cells, faces): along * h <= rhs
            with np.errstate(divide="ignore", invalid="ignore"):
                bound = rhs / along
            upper = np.where(along > 1e-12, bound, np.inf).min(1)
            lower_h = np.where(along < -1e-12, bound, -np.inf).max(1)
            hit = (upper >= lower_h) & np.isfinite(upper)
            front = np.where(hit, np.maximum(front, upper), front)
        covered = inside & np.isfinite(front)
        floor[f] = np.where(covered, front - cfg.cover_tolerance, _NOT_COVERED).reshape(res, res)
        frame[f], origin[f], lower[f], cell[f] = basis, centre, lo, size
    return CoverageMaps(frame, origin, lower, cell, floor)


@wp.func
def _surface_class(
    shape: int,
    point: wp.vec3,
    shape_class: wp.array(dtype=wp.int32),
    cover_finger: wp.array(dtype=wp.int32),
    cover_frame: wp.array(dtype=wp.mat33),
    cover_origin: wp.array(dtype=wp.vec3),
    cover_lower: wp.array(dtype=wp.vec2),
    cover_cell: wp.array(dtype=wp.float32),
    cover_floor: wp.array3d(dtype=wp.float32),
):
    c = shape_class[shape]
    finger = cover_finger[shape]
    if finger >= 0:
        frame = cover_frame[finger]
        w = point - cover_origin[finger]
        u = wp.dot(frame[0], w)
        v = wp.dot(frame[1], w)
        h = wp.dot(frame[2], w)
        lower = cover_lower[finger]
        i = int(wp.floor((u - lower[0]) / cover_cell[finger]))
        j = int(wp.floor((v - lower[1]) / cover_cell[finger]))
        res = cover_floor.shape[1]
        if i >= 0 and i < res and j >= 0 and j < res:
            if h >= cover_floor[finger, i, j]:
                c = _PAD
    return c


@wp.func
def _pad_slot(shape: int, pad_slot: wp.array(dtype=wp.int32), cover_finger: wp.array(dtype=wp.int32),
              shape_world: wp.array(dtype=wp.int32)):
    """Pad slot ``world * 5 + finger`` of a pad shape, or of the pad over a DP shell hull; -1 otherwise."""
    slot = pad_slot[shape]
    if slot < 0:
        finger = cover_finger[shape]
        if finger >= 0:
            slot = wp.max(shape_world[shape], 0) * _NUM_FINGERS + finger
    return slot


@wp.kernel(enable_backward=False)
def pair_friction_kernel(
    rigid_contact_count: wp.array(dtype=wp.int32),
    rigid_contact_shape0: wp.array(dtype=wp.int32),
    rigid_contact_shape1: wp.array(dtype=wp.int32),
    rigid_contact_point0: wp.array(dtype=wp.vec3),
    rigid_contact_point1: wp.array(dtype=wp.vec3),
    tid_to_cid: wp.array(dtype=wp.int32),
    nacon: wp.array(dtype=wp.int32),
    shape_class: wp.array(dtype=wp.int32),
    cover_finger: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    cover_frame: wp.array(dtype=wp.mat33),
    cover_origin: wp.array(dtype=wp.vec3),
    cover_lower: wp.array(dtype=wp.vec2),
    cover_cell: wp.array(dtype=wp.float32),
    cover_floor: wp.array3d(dtype=wp.float32),
    pair_mu: wp.array2d(dtype=wp.float32),
    class_material: wp.array(dtype=wp.float32),
    class_factors: wp.array2d(dtype=wp.float32),
    torsion_table: wp.array2d(dtype=wp.float32),
    pad_torsion: bool,
    pad_slot: wp.array(dtype=wp.int32),
    shape_key: wp.array(dtype=wp.int32),
    num_keys: int,
    patch_depth: wp.array2d(dtype=wp.int64),
    torsion_gain: wp.array(dtype=wp.float32),
    torsion_exponent: float,
    torsion_min: float,
    torsion_max: float,
    contact_friction: wp.array(dtype=vec5),
):
    tid = wp.tid()
    if tid >= rigid_contact_count[0]:
        return
    cid = tid_to_cid[tid]
    if cid < 0 or cid >= nacon[0] or cid >= contact_friction.shape[0]:
        return
    shape_a = rigid_contact_shape0[tid]
    shape_b = rigid_contact_shape1[tid]
    if shape_a < 0 or shape_b < 0:
        return
    class_a = _surface_class(shape_a, rigid_contact_point0[tid], shape_class, cover_finger, cover_frame, cover_origin,
                             cover_lower, cover_cell, cover_floor)
    class_b = _surface_class(shape_b, rigid_contact_point1[tid], shape_class, cover_finger, cover_frame, cover_origin,
                             cover_lower, cover_cell, cover_floor)
    if class_a < 0 or class_b < 0:
        return
    mu = pair_mu[class_a, class_b]
    world = shape_world[shape_a]
    if world < 0:
        world = shape_world[shape_b]
    if world >= 0 and world < class_factors.shape[0]:
        m_a = class_material[class_a]
        m_b = class_material[class_b]
        mu = mu * (m_a * class_factors[world, class_a] + m_b * class_factors[world, class_b]) / (m_a + m_b)
    radius = torsion_table[class_a, class_b]
    if pad_torsion and (class_a == _PAD or class_b == _PAD):
        pad_shape = shape_a
        other = shape_b
        if class_a != _PAD:
            pad_shape = shape_b
            other = shape_a
        slot = _pad_slot(pad_shape, pad_slot, cover_finger, shape_world)
        if slot >= 0:
            depth = float(patch_depth[slot * num_keys + shape_key[other], 1]) * _NM
            radius = wp.clamp(torsion_gain[slot % _NUM_FINGERS] * wp.pow(depth, torsion_exponent), torsion_min,
                              torsion_max)
    friction = contact_friction[cid]
    friction[0] = mu
    friction[1] = mu
    friction[2] = wp.max(mu * radius, _MIN_MU)  # MuJoCo's floor on every friction coefficient (mjMINMU)
    contact_friction[cid] = friction


class PairFriction:
    """Device-side state of the pair-friction kernel for one model.

    Args:
        model: The finalized model.
        table: Its shape classes (:func:`~.contact_materials.classify_shapes`).
        cfg: Pair values, torsional radius and coverage-map settings.
    """

    def __init__(self, model: newton.Model, table: ShapeClassTable, cfg: PairFrictionCfg | None = None):
        self.cfg = cfg or PairFrictionCfg()
        self.table = table
        self.maps = build_coverage_maps(model, table, self.cfg)
        device = model.device
        self.shape_class, self.cover_finger = table.device_arrays(device)
        self.shape_world = model.shape_world
        self.pair_mu = wp.array(self.cfg.table(), dtype=wp.float32, device=device)
        self.torsion_table = wp.array(self.cfg.torsion_table(), dtype=wp.float32, device=device)
        self.class_material = wp.array(self.cfg.material_values(), dtype=wp.float32, device=device)
        self.class_factors = wp.ones((max(model.world_count, 1), NUM_SURFACE_CLASSES), dtype=wp.float32, device=device)
        """``(num_worlds, NUM_SURFACE_CLASSES)`` friction randomization factors, indexed ``[world, SurfaceClass]``,
        initialised to 1. Owned here (fixed address under the CUDA graph); write in place through
        ``wp.to_torch(class_factors)``."""
        self.cover_frame = wp.array(self.maps.frame, dtype=wp.mat33, device=device)
        self.cover_origin = wp.array(self.maps.origin, dtype=wp.vec3, device=device)
        self.cover_lower = wp.array(self.maps.lower, dtype=wp.vec2, device=device)
        self.cover_cell = wp.array(self.maps.cell, dtype=wp.float32, device=device)
        self.cover_floor = wp.array(self.maps.floor, dtype=wp.float32, device=device)
        self.torsion_gain = wp.array(self.cfg.pad_torsion.gains(), dtype=wp.float32, device=device)
        self._no_slot = wp.full(1, -1, dtype=wp.int32, device=device)  # placeholders without pad patches
        self._no_depth = wp.zeros((1, 2), dtype=wp.int64, device=device)

    def launch(self, contacts: newton.Contacts, tid_to_cid: wp.array, nacon: wp.array, contact_friction: wp.array,
               launch_dim: int, pad_patches: PadPatchCompliance | None = None) -> None:
        """One kernel over the Newton contact slots (graph-capturable; ``launch_dim`` is a host constant).

        ``pad_patches``: the pad compliance whose patch depths of this step are already pooled
        (:meth:`PadPatchCompliance.launch_depth`), read by :attr:`PairFrictionCfg.pad_torsion`; None in a model without
        the hand's pads (the pair table's radius everywhere)."""
        torsion = self.cfg.pad_torsion
        on = pad_patches is not None
        wp.launch(
            pair_friction_kernel,
            dim=launch_dim,
            inputs=[
                contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                contacts.rigid_contact_point0, contacts.rigid_contact_point1, tid_to_cid, nacon,
                self.shape_class, self.cover_finger, self.shape_world, self.cover_frame, self.cover_origin,
                self.cover_lower, self.cover_cell, self.cover_floor, self.pair_mu, self.class_material, self.class_factors,
                self.torsion_table, on,
                pad_patches.pad_slot if on else self._no_slot, pad_patches.shape_key if on else self._no_slot,
                pad_patches.num_keys if on else 1, pad_patches.patch_depth if on else self._no_depth,
                self.torsion_gain, float(torsion.exponent), float(torsion.r_min), float(torsion.r_max),
                contact_friction,
            ],
            device=contacts.rigid_contact_count.device,
        )


class PairFrictionSolverMuJoCo(GraphedModelUpdates, SolverMuJoCo):
    """``SolverMuJoCo`` with the scene's contact materials: it classifies the model's shapes, writes their compliance,
    gaps and priorities, and after every Newton -> MuJoCo Warp contact conversion runs the pair-friction kernel and
    the per-patch pad compliance (:mod:`.pad_compliance`).

    Args:
        model: The finalized model (its shape materials are written before MuJoCo Warp is built).
        materials: Compliance, gaps and priorities (:class:`~.contact_materials.ContactMaterialCfg`).
        friction: Pair values (:class:`PairFrictionCfg`).
        **kwargs: ``SolverMuJoCo`` arguments, e.g. :func:`~.solver_cfg.mjwarp_solver_kwargs`.
    """

    def __init__(self, model: newton.Model, *, materials: ContactMaterialCfg | None = None,
                 friction: PairFrictionCfg | None = None, **kwargs):
        materials = materials or ContactMaterialCfg()
        table = classify_shapes(model, materials.patterns)
        apply_contact_materials(model, table, materials)
        self.shape_table = table
        """Shape classes and the per-finger pad / DP-shell shape ids (:class:`~.contact_materials.ShapeClassTable`)."""
        self.pair_friction = PairFriction(model, table, friction)
        self.pad_compliance = PadPatchCompliance.from_table(model, table) if (table.pad_ids >= 0).any() else None
        """Per-world pad stiffness / damping (:attr:`PadPatchCompliance.pad_ke`, :attr:`PadPatchCompliance.pad_kd`); None
        in a model without the hand (e.g. object + table only)."""
        super().__init__(model, **kwargs)

    def _convert_contacts_to_mjwarp(self, model, state_in, contacts):
        super()._convert_contacts_to_mjwarp(model, state_in, contacts)
        launch_dim = min(contacts.rigid_contact_max, self._contact_tid_to_cid.shape[0])
        pads = self.pad_compliance
        # Patch depths first (the pad torsion reads them), then friction, then the pad solref (it reads the friction).
        if pads is not None:
            pads.launch_depth(contacts, self._contact_tid_to_cid, self.mjw_data, launch_dim)
        self.pair_friction.launch(contacts, self._contact_tid_to_cid, self.mjw_data.nacon,
                                  self.mjw_data.contact.friction, launch_dim, pads)
        if pads is not None:
            opt, mj = self.mjw_model.opt, self._mujoco
            refsafe = opt.integrator != mj.mjtIntegrator.mjINT_DISCRETE and not opt.disableflags & mj.mjtDisableBit.mjDSBL_REFSAFE
            pads.launch_solref(contacts, self._contact_tid_to_cid, self.mjw_model, self.mjw_data,
                               opt.cone == mj.mjtCone.mjCONE_ELLIPTIC, refsafe, launch_dim)
