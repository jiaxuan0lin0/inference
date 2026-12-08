from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
from isaaclab.utils.configclass import configclass

from manipulation.tasks.functional_grasping.core.scene.object_cloud import (
    OBJECT_CLOUD_POINT_COUNT,
)

"""TargetSet objects: scene spawn configuration and per-environment runtime tables.

The scene spawns one USD per object under the single ``{ENV_REGEX_NS}/Object`` prim path and
Isaac Lab's heterogeneous cloner assigns each environment one of them for the whole run. Each USD is its (object,
scale) pair's physical-size asset with the printed solid's mass, centre of mass and inertia authored
(core/scene/object_mass_properties.py), spawned at scale 1. :func:`object_catalog` reads the assignment from the clone
plan once, checks every environment's PhysX mass properties against its object's authored ones and holds the
per-object rest poses, volumes, mass properties and geometry that resets, observations, the tracker and the mass event
(object_density.py) share.
"""


if TYPE_CHECKING:
    from manipulation.tasks.functional_grasping.core.targets.target_set import (
        TargetObject,
    )


# Each environment's spawned PhysX mass properties against its object's authored ones (float32 storage in PhysX:
# relative errors ~1e-7): mass relative, centre of mass [m], inertia relative to the object's largest element.
OBJECT_MASS_RELATIVE_TOLERANCE = 1.0e-5
OBJECT_COM_TOLERANCE_M = 1.0e-6
OBJECT_INERTIA_RELATIVE_TOLERANCE = 1.0e-4


CATALOG_ATTRIBUTE = "_object_catalog"


@configclass
class DatasetObjectCfg:
    """One TargetSet object, copied into the environment configuration."""

    object_key: str = ""
    # The physical-size USD with the authored mass properties, spawned at scale 1.
    usd_path: str = ""
    usd_sha256: str = ""
    # The dataset scale of the unit geometry and labels (the geometry tables are at it; not a spawn scale).
    scale: float = 1.0
    spawn_clearance_m: float = 0.0
    # Watertight visual volume at the object's scale [m^3]; the run's density is mass / volume (object_density.py).
    volume_m3: float = 0.0
    # The USD's authored mass [kg], centre of mass in the object frame [m] and inertia about it, row-major [kg m^2].
    mass_kg: float = 0.0
    center_of_mass_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inertia_kg_m2: tuple[float, ...] = (0.0,) * 9
    geometry_path: str = ""
    geometry_sha256: str = ""


def dataset_object_cfgs(objects: Sequence[TargetObject]) -> tuple[DatasetObjectCfg, ...]:
    return tuple(
        DatasetObjectCfg(
            object_key=entry.object_key,
            usd_path=str(entry.usd_path),
            usd_sha256=entry.usd_sha256,
            scale=float(entry.scale),
            spawn_clearance_m=float(entry.spawn_clearance_m),
            volume_m3=float(entry.volume_m3),
            mass_kg=float(entry.mass_kg),
            center_of_mass_m=tuple(float(v) for v in entry.center_of_mass_m),
            inertia_kg_m2=tuple(float(v) for row in entry.inertia_kg_m2 for v in row),
            geometry_path=str(entry.geometry_path),
            geometry_sha256=entry.geometry_sha256,
        )
        for entry in objects
    )


def dataset_object_spawn_cfg(specs: Sequence[DatasetObjectCfg], rigid_props):
    """One USD per object, spawned at scale 1 (each USD is its pair's physical-size asset), sharing the task's
    rigid-body properties.

    The spawned mass properties are the USD's authored ones; the startup mass event (object_density.py) sets each
    environment's mass and scales its inertia. Each object's physics material becomes one scene-global copy keyed by
    its object key (shared_materials.py), not one PhysX material per environment.
    """

    import isaaclab.sim as sim_utils

    from manipulation.tasks.functional_grasping.core.scene.materials import (
        SharedMaterialUsdFileCfg,
    )

    return sim_utils.MultiAssetSpawnerCfg(
        assets_cfg=[SharedMaterialUsdFileCfg(usd_path=spec.usd_path, material_key=spec.object_key) for spec in specs],
        rigid_props=rigid_props,
    )


def object_catalog_contract(specs: Sequence[DatasetObjectCfg]) -> list[dict]:
    """Checkpoint description of the objects; a resume or playback must see exactly the same physical objects. The rest
    poses are the targets' (the shared contract's targets content digests)."""

    return [
        {
            "object_key": spec.object_key,
            "usd_sha256": spec.usd_sha256,
            "scale": float(spec.scale),
            "spawn_clearance_m": float(spec.spawn_clearance_m),
            "geometry_sha256": spec.geometry_sha256,
            "volume_m3": float(spec.volume_m3),
            "mass_kg": float(spec.mass_kg),
            "center_of_mass_m": [float(v) for v in spec.center_of_mass_m],
            "inertia_kg_m2": [float(v) for v in spec.inertia_kg_m2],
        }
        for spec in specs
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def up_axis_object(quaternion_xyzw: torch.Tensor) -> torch.Tensor:
    """World +Z expressed in the object frame of an object at the unit orientation ``quaternion_xyzw`` (..., 4) (the
    third row of its rotation matrix): the axis an object yaw turns about."""

    x, y, z, w = quaternion_xyzw.unbind(-1)
    return torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)


class ObjectCatalog:
    """Per-object tables and the fixed per-environment object index of a dataset-object scene."""

    def __init__(
        self,
        specs: Sequence[DatasetObjectCfg],
        env_object_index: torch.Tensor,
        *,
        device: str | torch.device,
        dtype: torch.dtype = torch.float32,
        verify_files: bool = True,
        global_slots: Sequence[int] | None = None,
        configured_specs: Sequence[DatasetObjectCfg] | None = None,
    ) -> None:
        """``global_slots``: each object's slot in the configured catalog ``configured_specs``
        (cfg.actions.task_state.object_catalog; default: ``specs`` themselves in their order - the whole configured
        catalog). A rank-local stage's catalog holds the rank's spawned objects only (scene_catalog), every per-object
        index of the run counting those."""
        if not specs:
            raise ValueError("A dataset-object catalog needs at least one object.")
        self.specs = tuple(specs)
        self.keys = tuple(spec.object_key for spec in specs)
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("Dataset object keys must be unique.")
        self.count = len(specs)
        self.global_slots = tuple(range(self.count)) if global_slots is None else tuple(int(k) for k in global_slots)
        self.configured_specs = self.specs if configured_specs is None else tuple(configured_specs)
        if (len(self.global_slots) != self.count or len(set(self.global_slots)) != self.count
                or any(not 0 <= k < len(self.configured_specs) or self.configured_specs[k] != spec
                       for k, spec in zip(self.global_slots, self.specs))):
            raise ValueError("global_slots must name each object's distinct slot in the configured catalog.")
        index = torch.as_tensor(env_object_index, dtype=torch.long, device=device)
        if index.ndim != 1 or (index.numel() and (index.min() < 0 or index.max() >= self.count)):
            raise ValueError("env_object_index must be a 1-D tensor of valid object indices.")
        self.env_object_index = index
        # Every environment's object as its configured catalog slot (the policy's object-index input, the same on every
        # rank whatever its catalog holds).
        self.global_env_object_index = torch.tensor(self.global_slots, dtype=torch.long, device=device)[index]
        self.active_slots = tuple(int(k) for k in index.unique(sorted=True).cpu().tolist())
        self.env_ids_by_object = tuple(
            torch.nonzero(index == k, as_tuple=False).flatten() for k in range(self.count)
        )
        hulls, surfaces = [], []
        for spec in specs:
            geometry_path = Path(spec.geometry_path)
            if verify_files:
                for path, digest, name in (
                    (geometry_path, spec.geometry_sha256, "geometry"),
                    (Path(spec.usd_path), spec.usd_sha256, "USD"),
                ):
                    if _sha256(path) != digest:
                        raise ValueError(f"{name} file of object {spec.object_key!r} changed: {path}.")
            with np.load(geometry_path) as geometry:
                hull = np.asarray(geometry["hull_points_m"], dtype=np.float64)
                surface = np.asarray(geometry["surface_points_m"], dtype=np.float64)
            if hull.ndim != 2 or hull.shape[1] != 3 or len(hull) < 4 or not np.isfinite(hull).all():
                raise ValueError(f"Object {spec.object_key!r} has invalid hull_points_m.")
            if surface.shape != (OBJECT_CLOUD_POINT_COUNT, 3) or not np.isfinite(surface).all():
                raise ValueError(
                    f"Object {spec.object_key!r} needs {OBJECT_CLOUD_POINT_COUNT} finite surface points."
                )
            hulls.append(torch.tensor(hull, dtype=dtype, device=device))
            surfaces.append(torch.tensor(surface, dtype=dtype, device=device))
        self._set_hulls(hulls)
        self.surface_points_m = torch.stack(surfaces)
        self.spawn_clearance_m = torch.tensor([spec.spawn_clearance_m for spec in specs], dtype=dtype, device=device)
        self.volume_m3 = torch.tensor([spec.volume_m3 for spec in specs], dtype=dtype, device=device)
        # The USDs' authored mass properties: (K,) [kg], (K, 3) [m] in the object frame, (K, 3, 3) [kg m^2] about the
        # centre of mass.
        self.mass_kg = torch.tensor([spec.mass_kg for spec in specs], dtype=dtype, device=device)
        self.center_of_mass_m = torch.tensor([spec.center_of_mass_m for spec in specs], dtype=dtype, device=device)
        self.inertia_kg_m2 = torch.tensor([spec.inertia_kg_m2 for spec in specs], dtype=dtype,
                                          device=device).reshape(-1, 3, 3)

    def per_env(self, values: torch.Tensor) -> torch.Tensor:
        """Gather a per-object table (K, ...) into a per-environment one (N, ...)."""

        return values.index_select(0, self.env_object_index)

    def _set_hulls(self, hulls) -> None:
        self.hull_sizes = tuple(len(hull) for hull in hulls)
        self._hull_sizes_device = torch.tensor(self.hull_sizes, device=hulls[0].device, dtype=torch.int32)
        self._fixed_orientation_cache = None
        width = max(self.hull_sizes)
        self.hull_points_m = hulls[0].new_zeros(len(hulls), width, 3)
        self.hull_valid = torch.zeros(len(hulls), width, dtype=torch.bool, device=hulls[0].device)
        for slot, hull in enumerate(hulls):
            self.hull_points_m[slot, :len(hull)] = hull
            self.hull_valid[slot, :len(hull)] = True
        self._max_extent_m = None
        self._hull_tables_cache = None

    def hull_points(self, slot: int) -> torch.Tensor:
        """An object's valid vertices, preserving the source order and cdist arithmetic."""
        return self.hull_points_m[slot, :self.hull_sizes[slot]]

    def cache_fixed_orientation(self) -> None:
        """Cache kinematic-object support values, invalidated on any orientation change (including resets)."""
        if self.hull_points_m.is_cuda and self.hull_points_m.dtype == torch.float32:
            n = self.env_object_index.numel()
            self._fixed_orientation_cache = (
                self.hull_points_m.new_full((n, 4), math.nan), self.hull_points_m.new_zeros(n))

    def lowest_point_offset(self, quaternion_xyzw: torch.Tensor) -> torch.Tensor:
        """Height of each environment's lowest collider point relative to its object origin, (N,).

        The object's convex-hull vertices are rotated by the live orientation; the minimum world Z offset equals
        the support function of the union of its convex collision pieces in direction -Z.
        """

        if quaternion_xyzw.shape != (self.env_object_index.numel(), 4):
            raise ValueError("quaternion_xyzw must have shape (num_envs, 4).")
        if quaternion_xyzw.is_cuda and quaternion_xyzw.dtype == self.hull_points_m.dtype == torch.float32:
            from .hull_support import object_minimum
            return object_minimum(quaternion_xyzw, self.env_object_index, self.hull_points_m,
                                  self._hull_sizes_device, self._fixed_orientation_cache)
        q = quaternion_xyzw / torch.linalg.vector_norm(quaternion_xyzw, dim=-1, keepdim=True).clamp_min(1.0e-12)
        x, y, z, w = q.unbind(-1)
        # World-Z row of the rotation matrix (xyzw convention).
        rz = torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)
        # Every environment against every object's vertices, then the minimum over its own object's: the same products
        # as one matrix product per object, in one product and one masked minimum per physics tick.
        points, excluded = self._hull_tables()
        return (rz @ points.T).masked_fill_(excluded, math.inf).amin(dim=-1)


    def hull_z_range_of(self, objects: torch.Tensor, quaternion_xyzw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lowest and highest hull points' heights relative to the origin of objects ``objects`` (n,) at orientations
        (n, 4): resting on the table, the object's origin is ``-lowest`` and its top ``highest - lowest`` above it.

        The reset's version of :meth:`lowest_point_offset` for a subset of environments: one product per object that
        occurs in ``objects`` (one host synchronization to list them), in ascending object order. A row takes the
        values of its own object's product only, so an object without rows changes nothing: at 100 objects (one GPU)
        or 12-13 of 100 per rank, the absent objects' products were the bulk of this function's launches.
        """

        q = quaternion_xyzw / torch.linalg.vector_norm(quaternion_xyzw, dim=-1, keepdim=True).clamp_min(1.0e-12)
        x, y, z, w = q.unbind(-1)
        rz = torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)
        lowest, highest = torch.full_like(x, math.inf), torch.full_like(x, -math.inf)
        count = len(self.hull_sizes)
        for index in (k for k in torch.unique(objects).tolist() if 0 <= k < count):
            hull = self.hull_points(index)
            offsets = rz @ hull.to(rz.dtype).T
            lowest = torch.where(objects == index, offsets.amin(dim=-1), lowest)
            highest = torch.where(objects == index, offsets.amax(dim=-1), highest)
        return lowest, highest


    def _hull_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Every object's hull vertices in one (V, 3) table and, per environment, the columns of the other objects
        (N, V); built once (the environment-to-object index is fixed for the run)."""
        tables = getattr(self, "_hull_tables_cache", None)
        if tables is None:
            active = getattr(self, "active_slots", tuple(range(len(self.hull_sizes))))
            hulls = tuple(self.hull_points(index) for index in active)
            points = torch.cat(hulls)
            owner = torch.cat([torch.full((len(hull),), k, dtype=torch.long, device=points.device)
                               for k, hull in zip(active, hulls)])
            excluded = owner.unsqueeze(0) != self.env_object_index.to(points.device).unsqueeze(1)
            tables = self._hull_tables_cache = (points, excluded)
        return tables


    def max_extent_m(self) -> torch.Tensor:
        """Cache original per-object cdist results; padding must not change its algorithm branch."""
        if self._max_extent_m is None:
            self._max_extent_m = torch.stack([torch.cdist(self.hull_points(k), self.hull_points(k)).max()
                                              for k in range(len(self.hull_sizes))])
        return self._max_extent_m


def env_object_indices_from_clone_plan(env, asset_name: str = "object") -> torch.Tensor:
    """Each environment's spawn variant of ``asset_name``, read from the scene's heterogeneous clone plan; with a single
    variant every environment holds it (IsaacLab clones such a scene homogeneously: its plan holds only the
    environment root, no row for the asset)."""

    scene = env.scene
    asset = scene[asset_name]
    if len(getattr(getattr(asset.cfg, "spawn", None), "assets_cfg", ()) or ()) == 1:
        return torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    clone_plan = getattr(scene, "clone_plan", None)
    if clone_plan is None:
        raise RuntimeError("A dataset-object scene needs the scene's heterogeneous clone plan.")
    destination = asset.cfg.prim_path.replace(scene.env_regex_ns, scene.env_fmt)
    rows = [row for row, value in enumerate(clone_plan.destinations) if value == destination]
    mask = clone_plan.clone_mask[rows].to(device=env.device, dtype=torch.long)
    if mask.ndim != 2 or mask.shape[1] != env.num_envs or not torch.all(mask.sum(dim=0) == 1).item():
        raise RuntimeError("Every environment must hold exactly one object variant.")
    return torch.argmax(mask, dim=0)


def spawned_mass_property_errors(catalog: ObjectCatalog, mass: torch.Tensor, center_of_mass: torch.Tensor,
                                 inertia: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per environment (N,): the relative mass error, the centre-of-mass distance [m] and the largest inertia element
    error relative to the object's largest element, of the spawned PhysX values ``mass`` (N,) [kg],
    ``center_of_mass`` (N, 3) [m] in the body frame and ``inertia`` (N, 3, 3) [kg m^2] about it against each
    environment's object's authored values."""

    expected_mass = catalog.per_env(catalog.mass_kg).to(mass)
    expected_center = catalog.per_env(catalog.center_of_mass_m).to(center_of_mass)
    expected_inertia = catalog.per_env(catalog.inertia_kg_m2).to(inertia).flatten(1)
    return {"mass": (mass - expected_mass).abs() / expected_mass,
            "center_of_mass": torch.linalg.vector_norm(center_of_mass - expected_center, dim=-1),
            "inertia": (inertia.flatten(1) - expected_inertia).abs().amax(-1) / expected_inertia.abs().amax(-1)}


def scene_catalog(cfg, variant_index: torch.Tensor, *, device, variants: int | None = None,
                  verify_files: bool = True) -> ObjectCatalog:
    """The scene's catalog from its configuration and every environment's spawned variant ``variant_index`` (the clone
    plan's index into cfg.object_spawn_slots; ``variants``: the spawner's variant count, checked against the slots).

    A rank-local stage (cfg.RANK_LOCAL_TARGETS): ONE compact index over the rank's spawned objects - every slot of its
    shard, also one no environment holds - which the environment indices, the reset's target membership, the sampler's
    normalization and the CSR tables all count; ``global_slots`` maps them to the configured catalog's slots (the
    contracts and the policy's object-index input stay global). Any other stage: the whole configured catalog (its
    targets are every rank's), the environments indexed by their spawned slots' configured indices."""
    specs = tuple(cfg.actions.task_state.object_catalog or ())
    slots = tuple(getattr(cfg, "object_spawn_slots", ()) or range(len(specs)))
    if ((variants is not None and variants != len(slots)) or len(set(slots)) != len(slots)
            or any(not 0 <= k < len(specs) for k in slots)):
        raise RuntimeError(f"The object spawner has {variants} variants for catalog slots {slots}.")
    variant_index = torch.as_tensor(variant_index, dtype=torch.long, device=device)
    if getattr(cfg, "RANK_LOCAL_TARGETS", False):
        return ObjectCatalog(tuple(specs[k] for k in slots), variant_index, device=device, verify_files=verify_files,
                             global_slots=slots, configured_specs=specs)
    return ObjectCatalog(specs, torch.tensor(slots, device=device, dtype=torch.long)[variant_index], device=device,
                         verify_files=verify_files)


def object_catalog(env) -> ObjectCatalog | None:
    """The scene's dataset-object catalog (scene_catalog), or ``None`` for the single-DexCube task. Built once per
    environment."""

    cached = getattr(env, CATALOG_ATTRIBUTE)
    if cached is not None:
        return cached if cached is not False else None
    specs = tuple(env.cfg.actions.task_state.object_catalog or ())
    if not specs:
        setattr(env, CATALOG_ATTRIBUTE, False)
        return None
    asset = env.scene["object"]
    spawn = getattr(asset.cfg, "spawn", None)
    variants = len(getattr(spawn, "assets_cfg", ()) or ())
    catalog = scene_catalog(env.cfg, env_object_indices_from_clone_plan(env), device=env.device, variants=variants)
    # The assignment and the USDs against PhysX: every environment's spawned mass, centre of mass and inertia are its
    # object's authored ones (read before the startup mass draw sets the masses, object_density.py) - a swapped clone
    # assignment, a scaled body or a principal-frame mix-up fails here.
    data = asset.data

    def spawned(value):
        return (value.torch if hasattr(value, "torch") else torch.as_tensor(value)).to(env.device)

    errors = spawned_mass_property_errors(catalog, spawned(data.body_mass)[:, 0],
                                          spawned(data.body_com_pose_b)[:, 0, :3],
                                          spawned(data.body_inertia)[:, 0].reshape(-1, 3, 3))
    limits = {"mass": OBJECT_MASS_RELATIVE_TOLERANCE, "center_of_mass": OBJECT_COM_TOLERANCE_M,
              "inertia": OBJECT_INERTIA_RELATIVE_TOLERANCE}
    stacked = torch.stack(tuple(errors[name] for name in limits))
    worst, worst_env = (values.tolist() for values in stacked.max(dim=1))
    for (name, limit), value, env_id in zip(limits.items(), worst, worst_env):
        if not math.isfinite(value) or value > limit:
            key = catalog.keys[int(catalog.env_object_index[env_id])]
            raise RuntimeError(f"Environment {env_id}'s spawned PhysX {name} differs from its object {key!r}'s "
                               f"authored one ({value:.3g} > {limit:g}).")
    counts = ", ".join(f"{catalog.keys[k]} {catalog.env_ids_by_object[k].numel()}" for k in catalog.active_slots)
    print(f"[INFO] Dataset objects per environment: {counts}; spawned mass properties are the authored ones (mass "
          f"{worst[0]:.1e}, centre of mass {worst[1]:.1e} m, inertia {worst[2]:.1e}).")
    setattr(env, CATALOG_ATTRIBUTE, catalog)
    return catalog


__all__ = ['DatasetObjectCfg', 'ObjectCatalog', 'dataset_object_cfgs', 'dataset_object_spawn_cfg', 'env_object_indices_from_clone_plan', 'object_catalog', 'scene_catalog', 'up_axis_object', 'object_catalog_contract', 'spawned_mass_property_errors']

