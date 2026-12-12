from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.managers.manager_base import ManagerTermBase

from . import physics_draws
from .object_mass_properties import OBJECT_MASS_MAX_KG, PRINT_DENSITY_KG_M3

"""Object mass drawn per environment in its object's mass range; its density is mass / volume.

Each object's USD authors the printed solid's mass properties (core/scene/object_mass_properties.py; the TargetSet
records the same values): the nominal mass min(450 kg/m^3 x V, 0.5 kg), the solid's centre of mass and its inertia.
A TargetSet also records each object's volume (``volume_m3``: the watertight visual volume at the object's scale, open
cavities excluded and sealed interiors solid). Training draws one mass per environment at startup, log-uniformly in
its object's range [m_lo, m_hi] (object_mass_ranges; user 11-20, "这些物体的质量上限不要超过500g应该是一个比较正常的范围 ...
可能有的他是中空的但是建模没建模好导致质量上去了"):

* m_hi = min(2700 kg/m^3 x V, ``TRAINING_OBJECT_MASS_MAX_KG`` = 0.5 kg): no denser than light metals (user 11-10:
  3D-printed parts, plastics and light metals, 300-2700 kg/m^3) and no heavier than the props are;
* m_lo = min(300 kg/m^3 x V, m_hi / ``TRAINING_OBJECT_MASS_RANGE_MIN_RATIO`` = 3): every object keeps at least a 3x mass
  range, so a large mesh modelled solid that is hollow in reality reaches effective densities below 300 kg/m^3.

On newton_pilot100x10 (median volume 462 cm^3, at most 1512 cm^3) 97 of 100 objects would exceed 0.5 kg at 2700 kg/m^3
and 61 at solid PLA's 1240 kg/m^3, none at 300. The inertia is the authored inertia per unit mass times the drawn mass,
so the centre of mass (untouched), the principal axes and the radii of gyration stay the printed solid's. The critic
reads log(density / 900 kg/m^3) (core/scene/physics_context.py); the actor never does. A continuation-pool restore
writes the stored episode's mass - its density and inertia with it - into the restoring environment
(core/scene/physics_draws.py) for the restored episode only (its next native episode gets its own back,
physics_draws.revert). Playback sets the authored (nominal) mass
properties (``restore_nominal_density``); the nominal mass always lies in its object's training range (m_lo <= 300 V <
450 V and m_lo <= 0.5 / 3 kg; 450 V <= 2700 V).
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


TRAINING_DENSITY_RANGE_KG_M3 = (300.0, 2700.0)
# The heaviest object (user 11-20): the realistic upper mass of the 3D-printed props, the authored masses' cap too. It
# is below what the FR3's 3.0 kg rated payload leaves after the hand and its bracket (~1.65 kg), so the payload does not
# bind.
TRAINING_OBJECT_MASS_MAX_KG = OBJECT_MASS_MAX_KG
# Every object's mass range spans at least this factor (m_lo <= m_hi / 3).
TRAINING_OBJECT_MASS_RANGE_MIN_RATIO = 3.0
# The critic input's centre: the geometric mean of the density range (log density ratio in [-1.10, 1.10] at its ends).
DENSITY_CONTEXT_REFERENCE_KG_M3 = 900.0


def object_mass_ranges(volume_m3: torch.Tensor, density_range_kg_m3, max_object_mass_kg: float,
                       min_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(m_lo, m_hi), each (K,) float32 [kg], of the objects of volumes ``volume_m3`` (K,): m_hi = min(rho_high V, m_max),
    m_lo = min(rho_low V, m_hi / ``min_ratio``)."""
    low, high = (float(value) for value in density_range_kg_m3)
    volume = volume_m3.to(torch.float32)
    mass_high = torch.clamp(high * volume, max=float(max_object_mass_kg))
    return torch.minimum(low * volume, mass_high / float(min_ratio)), mass_high


class ObjectDensityRandomization(ManagerTermBase):
    """Startup event: each environment's object mass (``mass`` (N,) [kg]), log-uniform in its object's range
    (object_mass_ranges), and its density ``density`` = mass / volume (N,) [kg/m^3]; inertia = the authored inertia per
    unit mass x mass."""

    def __init__(self, cfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        low, high = (float(v) for v in cfg.params["density_range_kg_m3"])
        if not 0.0 < low <= high or not math.isfinite(high):
            raise ValueError(f"The density range needs 0 < low <= high; got {(low, high)}.")
        self.range = (low, high)
        self.max_object_mass_kg = float(cfg.params["max_object_mass_kg"])
        self.min_ratio = float(cfg.params["mass_range_min_ratio"])
        if not (self.max_object_mass_kg > 0.0 and self.min_ratio >= 1.0):
            raise ValueError("The mass range needs a positive largest mass and a range ratio of at least 1.")
        self.mass = torch.full((env.num_envs,), float("nan"), device=env.device)
        self.density = torch.full((env.num_envs,), float("nan"), device=env.device)
        self.drawn = False
        # Every environment's authored (nominal) mass, its inertia per unit mass (N, 1, 9) and its object volume, from
        # the catalog at the draw.
        self._authored = None
        env._object_density = self
        # A continuation-pool restore carries the episode's mass (core/scene/physics_draws.py); the density follows it.
        self.draw_key = "object_mass"
        self.draw_fields = {"mass": self.mass}
        self._env_ref = env
        physics_draws.register(env, self)

    def _authored_tables(self, env: ManagerBasedEnv):
        """(N,) authored masses, (N, 1, 9) authored inertias per unit mass and (N,) volumes of every environment's
        object."""
        if self._authored is None:
            from .object_catalog import object_catalog

            catalog = object_catalog(env)
            if catalog is None:
                raise RuntimeError("Mass randomization needs dataset objects with recorded volumes.")
            per_mass = catalog.inertia_kg_m2.reshape(-1, 9) / catalog.mass_kg[:, None]
            self._authored = tuple(catalog.per_env(value).to(device=env.device, dtype=self.mass.dtype)
                                   for value in (catalog.mass_kg, per_mass[:, None, :], catalog.volume_m3))
        return self._authored

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, density_range_kg_m3, max_object_mass_kg,
                 mass_range_min_ratio) -> None:
        from .object_catalog import object_catalog

        _, _, volume = self._authored_tables(env)
        catalog = object_catalog(env)
        obj = env.scene["object"]
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device).long()
        lowest, highest = (catalog.per_env(bound.to(env.device))[ids] for bound in object_mass_ranges(
            catalog.volume_m3, self.range, self.max_object_mass_kg, self.min_ratio))
        draw = torch.rand(len(ids), device=env.device, dtype=torch.float64)
        log_low = torch.log(lowest.double())
        drawn = torch.exp(log_low + (torch.log(highest.double()) - log_low) * draw).to(self.mass.dtype)
        # Log-uniform in [m_lo, m_hi]; the clamp keeps the float32 rounding inside the range.
        mass = torch.minimum(torch.maximum(drawn, lowest), highest)
        self.mass[ids] = mass
        self.density[ids] = mass / volume[ids]
        mass, inertia = self._mass_inertia(ids, mass)
        body_ids = torch.zeros(1, dtype=torch.int32, device=env.device)
        env_index = ids.to(torch.int32)
        obj.set_masses_index(masses=mass.contiguous(), body_ids=body_ids, env_ids=env_index)
        obj.set_inertias_index(inertias=inertia.contiguous(), body_ids=body_ids, env_ids=env_index)
        # The host copies a restore writes from (PhysX takes masses and inertias on the CPU).
        self._host_mass = obj.data.body_mass.torch.cpu()
        self._host_inertia = obj.data.body_inertia.torch.cpu()
        self.drawn = True

    def _mass_inertia(self, ids: torch.Tensor, mass: torch.Tensor):
        """(len(ids), 1) masses and (len(ids), 1, 9) inertias = the authored inertia per unit mass x mass of the
        environments ``ids``."""
        _, per_mass, _ = self._authored
        mass = mass.unsqueeze(-1)
        return mass, per_mass[ids] * mass.unsqueeze(-1)

    def restore_device(self, ids: torch.Tensor) -> torch.Tensor:
        """The restored environments' density, mass and inertia from their mass (the record is set) into the object's
        device data (the task state's weights read it); the (len(ids), 10) values for the PhysX write."""
        self.density[ids] = self.mass[ids] / self._authored[2][ids]
        mass, inertia = self._mass_inertia(ids, self.mass[ids])
        data = self._env_ref.scene["object"].data
        data.body_mass.torch[ids, :1] = mass
        data.body_inertia.torch[ids, :1] = inertia
        return torch.cat((mass, inertia.reshape(len(ids), 9)), -1)

    def restore_host(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        import warp as wp

        self._host_mass[ids, :1] = values[:, :1]
        self._host_inertia[ids, :1] = values[:, 1:].reshape(len(ids), 1, 9)
        view = self._env_ref.scene["object"].root_view
        index = wp.from_torch(ids.to(torch.int32), dtype=wp.int32)
        view.set_masses(wp.from_torch(self._host_mass, dtype=wp.float32), indices=index)
        view.set_inertias(wp.from_torch(self._host_inertia.reshape(-1), dtype=wp.float32), indices=index)

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Every environment's nominal object mass properties (playback): the authored mass and inertia (the USD's);
        ``mass`` and ``density`` become theirs."""
        if not self.drawn:
            return
        authored_mass, _, volume = self._authored
        ids = torch.arange(env.num_envs, device=env.device)
        mass, inertia = self._mass_inertia(ids, authored_mass)
        obj = env.scene["object"]
        body_ids = torch.zeros(1, dtype=torch.int32, device=env.device)
        env_index = ids.to(torch.int32)
        obj.set_masses_index(masses=mass.contiguous(), body_ids=body_ids, env_ids=env_index)
        obj.set_inertias_index(inertias=inertia.contiguous(), body_ids=body_ids, env_ids=env_index)
        self._host_mass = obj.data.body_mass.torch.cpu()
        self._host_inertia = obj.data.body_inertia.torch.cpu()
        self.mass.copy_(mass[:, 0])
        self.density.copy_(mass[:, 0] / volume)


def restore_nominal_density(env: ManagerBasedEnv) -> None:
    """Playback: the authored (nominal) object mass properties, whatever the training run drew."""
    term = getattr(env, "_object_density", None)
    if term is not None:
        term.restore_nominal(env)


def object_density(env: ManagerBasedEnv) -> torch.Tensor | None:
    """(N,) each environment's object density (mass / volume) [kg/m^3], or None without the randomization (a frozen
    single-object scene keeps its USD mass)."""
    term = getattr(env, "_object_density", None)
    return None if term is None else term.density


def object_density_contract(env_cfg) -> dict | None:
    """The checkpoint's record of the object mass model."""
    event = getattr(getattr(env_cfg, "events", None), "object_density", None)
    if event is None:
        return None
    low, high = (float(v) for v in event.params["density_range_kg_m3"])
    return {"density_range_kg_m3": [low, high], "max_object_mass_kg": float(event.params["max_object_mass_kg"]),
            "mass_range_min_ratio": float(event.params["mass_range_min_ratio"]),
            "mass_range": "per_object_m_hi_min_of_density_high_x_volume_and_max_object_mass_"
                          "m_lo_min_of_density_low_x_volume_and_m_hi_over_min_ratio",
            "distribution": "log_uniform_mass_in_the_objects_range", "schedule": "per_environment_at_startup",
            "continuation_restore": "the_stored_episodes_mass_for_the_restored_episode_then_the_environments_own",
            "density": "mass_over_target_set_volume_m3",
            "authored": {"solid": "unit_scale_watertight_visual_mesh_uniform_solid",
                         "mass": "min_of_print_density_x_volume_x_scale_cubed_and_max_mass",
                         "print_density_kg_m3": PRINT_DENSITY_KG_M3, "max_mass_kg": OBJECT_MASS_MAX_KG,
                         "center_of_mass": "scale_x_unit_solid_centre",
                         "inertia": "mass_x_scale_squared_x_unit_solid_inertia_per_volume",
                         "usd": "mass_center_of_mass_diagonal_inertia_principal_axes_at_spawn_scale_1",
                         "values": "target_set_objects_checked_against_physx_per_environment"},
            "inertia": "authored_inertia_per_unit_mass_x_mass", "center_of_mass": "authored",
            "critic_context": "log_density_over_900_kg_m3", "playback": "the_authored_mass_properties"}


def object_density_event(density_range_kg_m3=TRAINING_DENSITY_RANGE_KG_M3,
                         max_object_mass_kg=TRAINING_OBJECT_MASS_MAX_KG,
                         mass_range_min_ratio=TRAINING_OBJECT_MASS_RANGE_MIN_RATIO):
    """The startup event term configuration."""
    from isaaclab.managers import EventTermCfg

    return EventTermCfg(func=ObjectDensityRandomization, mode="startup",
                        params={"density_range_kg_m3": tuple(float(v) for v in density_range_kg_m3),
                                "max_object_mass_kg": float(max_object_mass_kg),
                                "mass_range_min_ratio": float(mass_range_min_ratio)})


__all__ = ["DENSITY_CONTEXT_REFERENCE_KG_M3", "ObjectDensityRandomization", "TRAINING_DENSITY_RANGE_KG_M3",
           "TRAINING_OBJECT_MASS_MAX_KG", "TRAINING_OBJECT_MASS_RANGE_MIN_RATIO", "object_density",
           "object_density_contract", "object_density_event", "object_mass_ranges", "restore_nominal_density"]
