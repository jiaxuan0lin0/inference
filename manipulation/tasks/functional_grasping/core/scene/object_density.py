from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.managers.manager_base import ManagerTermBase

from . import physics_draws
from .object_mass_properties import OBJECT_MASS_MAX_KG, PRINT_DENSITY_KG_M3

"""Object mass drawn per environment in its object's mass range; its density is mass / volume.

A prop-mass target set (core/targets/defaults.PROP_MASS_DIGESTS) uses the USD's prop mass as the no-DR reference, with a
log-uniform draw over [0.5 * reference, min(2 * reference, 0.5 kg)]. Other sets keep their historical volume rule.
Each historical object's USD authors the printed solid's mass properties (core/scene/object_mass_properties.py; the TargetSet
records the same values): the nominal mass min(450 kg/m^3 x V, 0.5 kg), the solid's centre of mass and its inertia.
A TargetSet also records each object's volume (``volume_m3``: the watertight visual volume at the object's scale, open
cavities excluded and sealed interiors solid). Training draws one mass place ``u ~ U[0, 1)`` per environment at startup
and gives the environment's current object the mass ``m_lo + (m_hi - m_lo) u``, uniform in that object's range
[m_lo, m_hi] (object_mass_ranges; user 11-20, "这些物体的质量上限不要超过500g应该是一个比较正常的范围 ...
可能有的他是中空的但是建模没建模好导致质量上去了"). The place stays the environment's for the run; a reset whose object swap
gives the environment another object recomputes the mass for it (``refresh``), so each object's masses stay uniform in
its own range:

* m_hi = min(2700 kg/m^3 x V, ``TRAINING_OBJECT_MASS_MAX_KG`` = 0.5 kg): no denser than light metals (user 11-10:
  3D-printed parts, plastics and light metals, 300-2700 kg/m^3) and no heavier than the props are;
* m_lo = min(300 kg/m^3 x V, m_hi / ``TRAINING_OBJECT_MASS_RANGE_MIN_RATIO`` = 3): every object keeps at least a 3x mass
  range, so a large mesh modelled solid that is hollow in reality reaches effective densities below 300 kg/m^3.

On newton_pilot100x10 (median volume 462 cm^3, at most 1512 cm^3) 97 of 100 objects would exceed 0.5 kg at 2700 kg/m^3
and 61 at solid PLA's 1240 kg/m^3, none at 300. The inertia is the authored inertia per unit mass times the drawn mass,
so the centre of mass (untouched), the principal axes and the radii of gyration stay the printed solid's. The critic
reads log(density / 900 kg/m^3) (core/scene/physics_context.py); the actor never does. A continuation-pool restore
writes the stored episode's mass - its density and inertia with it - into the restoring environment
(core/scene/physics_draws.py) for the restored episode only: the mass record is a per-episode draw
(``draw_per_episode``), which every native reset rewrites from the environment's own place and its current object
(``refresh``, before the start draw reads it). Playback sets the authored (nominal) mass
properties (``restore_nominal_density``); the nominal mass always lies in its object's training range (m_lo <= 300 V <
450 V and m_lo <= 0.5 / 3 kg; 450 V <= 2700 V).

Newton: the masses and inertias go into the model's ``body_mass`` / ``body_inertia`` (with their inverses) through
Isaac Lab's device-side setters, which flag ``BODY_INERTIAL_PROPERTIES``; MuJoCo Warp then re-derives the body masses,
the principal inertia and its constants (``set_const``: subtree masses, inverse weights that scale the contact
regularization) before the next physics step, replayed from its own graph (manipulation/physics/newton/
model_update_graph.py). The authored masses, inertias per unit mass, volumes and mass ranges are per-object tables read
through the catalog's live object index, so a reset's object swap (core/mdp/reset.py) needs only ``refresh``.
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


def prop_mass_ranges(mass_kg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The prop-mass bounds in kg, from the authored props.base_g for each catalog row."""
    return 0.5 * mass_kg, torch.clamp(2.0 * mass_kg, max=OBJECT_MASS_MAX_KG)


# The object mass contract's distributions (object_density_contract "distribution"). A mass's place is its quantile
# u in [0, 1] in its object's range [m_lo, m_hi] - the startup draw's ``place`` - under the distribution: one mapping
# each way, mass_at_place / place_of_mass, for the draw, the start bins (core/mdp/start_bins.py, arm_reset) and the
# producers.
UNIFORM_MASS = "uniform_mass_in_the_objects_range"
LOG_UNIFORM_MASS = "log_uniform_mass_in_the_objects_range"
MASS_PLACE_RULES = {UNIFORM_MASS: "(m - m_lo) / (m_hi - m_lo) in the object's own range",
                    LOG_UNIFORM_MASS: "ln(m / m_lo) / ln(m_hi / m_lo) in the object's own range"}
# The contract entries that fix each distribution's ranges (the record an arm start table keeps of its mass model).
MASS_MODEL_KEYS = {UNIFORM_MASS: ("density_range_kg_m3", "max_object_mass_kg", "mass_range_min_ratio", "distribution"),
                   LOG_UNIFORM_MASS: ("mass_range", "multipliers", "max_object_mass_kg", "distribution")}


def _log_uniform(distribution: str) -> bool:
    if distribution not in MASS_PLACE_RULES:
        raise ValueError(f"Unknown object mass distribution {distribution!r}; known: {sorted(MASS_PLACE_RULES)}.")
    return distribution == LOG_UNIFORM_MASS


def mass_at_place(place: torch.Tensor, low: torch.Tensor, high: torch.Tensor, distribution: str) -> torch.Tensor:
    """The mass of place ``place`` in the range [``low``, ``high``] under ``distribution`` (tensors of one dtype,
    broadcast; float64 for the draw): low + (high - low) u, or low (high / low)^u log-uniformly."""
    return low * torch.pow(high / low, place) if _log_uniform(distribution) else low + (high - low) * place


def place_of_mass(mass: torch.Tensor, low: torch.Tensor, high: torch.Tensor, distribution: str) -> torch.Tensor:
    """The place of ``mass`` in [``low``, ``high``] under ``distribution``, the inverse of mass_at_place, in float64
    from the given values (the float32 ranges the draw used: a drawn mass, rounded to float32 and clamped into its
    range, comes back to its place within ~1e-7), clamped to [0, 1]."""
    mass, low, high = mass.to(torch.float64), low.to(torch.float64), high.to(torch.float64)
    place = (torch.log(mass / low) / torch.log(high / low) if _log_uniform(distribution)
             else (mass - low) / (high - low))
    return place.clamp(0.0, 1.0)


def mass_model_record(contract: dict) -> dict:
    """The entries of the mass contract ``contract`` (object_density_contract) that fix its ranges and distribution
    (MASS_MODEL_KEYS): the record an arm start table keeps of the mass model it was filtered under."""
    distribution = contract["distribution"]
    _log_uniform(distribution)
    return {key: contract[key] for key in MASS_MODEL_KEYS[distribution]}


def contract_mass_ranges(contract: dict, mass_kg: torch.Tensor, volume_m3: torch.Tensor):
    """(m_lo, m_hi) per object under the mass contract ``contract``, of objects of authored masses ``mass_kg`` and
    volumes ``volume_m3`` (K,): the prop rule (prop_mass_ranges) or the volume rule (object_mass_ranges), as
    ObjectDensityRandomization builds them - for the producers, which hold no randomization term."""
    if _log_uniform(contract["distribution"]):
        return prop_mass_ranges(mass_kg)
    return object_mass_ranges(volume_m3, contract["density_range_kg_m3"], contract["max_object_mass_kg"],
                              contract["mass_range_min_ratio"])


def target_set_mass_contract(target_set_digest: str) -> dict:
    """The mass contract (object_density_contract) the training runs on a target set under the default randomization
    (object_density_event's parameters): a prop-mass set's own rule, any other set's volume rule (the
    rule of core/env_cfg._configure_set_inputs) - for the producers that filter and record under it."""
    from types import SimpleNamespace

    from ..targets.defaults import PROP_MASS_DIGESTS

    params = {"density_range_kg_m3": TRAINING_DENSITY_RANGE_KG_M3, "max_object_mass_kg": TRAINING_OBJECT_MASS_MAX_KG,
              "mass_range_min_ratio": TRAINING_OBJECT_MASS_RANGE_MIN_RATIO}
    if target_set_digest in PROP_MASS_DIGESTS:
        params["use_props_mass"] = True
    event = SimpleNamespace(params=params)
    return object_density_contract(SimpleNamespace(events=SimpleNamespace(object_density=event)))


class ObjectDensityRandomization(ManagerTermBase):
    """Startup event: each environment's mass place ``place`` (N,) float64, U[0, 1); its object's mass ``mass`` (N,)
    [kg] = the place in the object's range (object_mass_ranges) and its density ``density`` = mass / volume (N,)
    [kg/m^3]; inertia = the authored inertia per unit mass x mass. ``refresh`` recomputes the mass of environments
    whose object may have changed (the reset's object swap)."""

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
        # The prop-mass sets (core/env_cfg._configure_set_inputs): the authored prop mass m sets the range
        # [m / 2, min(2 m, 0.5 kg)] (prop_mass_ranges), drawn log-uniformly; other sets the volume rule, uniformly.
        self.props_mass = bool(cfg.params.get("use_props_mass", False))
        self.distribution = LOG_UNIFORM_MASS if self.props_mass else UNIFORM_MASS
        self.place = torch.full((env.num_envs,), float("nan"), dtype=torch.float64, device=env.device)
        self.mass = torch.full((env.num_envs,), float("nan"), device=env.device)
        self.density = torch.full((env.num_envs,), float("nan"), device=env.device)
        self.drawn = False
        self.nominal = False
        """Playback (restore_nominal): every refresh gives the authored mass instead of the place's."""
        # Per catalog object (K,): the authored (nominal) mass, the inertia per unit mass (K, 1, 9), the volume and the
        # mass range [m_lo, m_hi] - read through the catalog's live object index.
        self._tables = None
        env._object_density = self
        # A continuation-pool restore carries the episode's mass (core/scene/physics_draws.py); the density follows it.
        # The record is rewritten at every native reset (refresh), so it is a per-episode draw: the pool keeps no
        # startup copy of it and its revert leaves it.
        self.draw_key = "object_mass"
        self.draw_fields = {"mass": self.mass}
        self.draw_per_episode = True
        self._env_ref = env
        # The object is the one body of its rigid object (device ids, built once: no upload per write).
        self._body_ids = torch.zeros(1, dtype=torch.int32, device=env.device)
        physics_draws.register(env, self)

    def _object_tables(self, env: ManagerBasedEnv):
        """Per catalog object: (K,) authored masses, (K, 1, 9) authored inertias per unit mass, (K,) volumes, (K,)
        m_lo and (K,) m_hi [kg]."""
        if self._tables is None:
            from .object_catalog import object_catalog

            catalog = object_catalog(env)
            if catalog is None:
                raise RuntimeError("Mass randomization needs dataset objects with recorded volumes.")
            per_mass = catalog.inertia_kg_m2.reshape(-1, 9) / catalog.mass_kg[:, None]
            lowest, highest = (prop_mass_ranges(catalog.mass_kg) if self.props_mass else object_mass_ranges(
                catalog.volume_m3, self.range, self.max_object_mass_kg, self.min_ratio))
            self._catalog = catalog
            self._tables = tuple(value.to(device=env.device, dtype=self.mass.dtype) for value in (
                catalog.mass_kg, per_mass[:, None, :], catalog.volume_m3, lowest, highest))
        return self._tables

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, density_range_kg_m3, max_object_mass_kg,
                 mass_range_min_ratio, use_props_mass=False) -> None:
        self._object_tables(env)
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device).long()
        self.place[ids] = torch.rand(len(ids), device=env.device, dtype=torch.float64)
        self.drawn = True
        self.refresh(ids)

    def refresh(self, ids: torch.Tensor) -> None:
        """The environments ``ids`` (device int64): their mass for their current object - the place in its range
        (uniform in [m_lo, m_hi], user 12-15; prop-mass sets: log-uniform, m_lo (m_hi / m_lo)^u, main 12-19; the clamp
        keeps the float32 rounding inside the range), under playback the authored mass - written into the record and the
        Newton model (``write``). Device work, no host access."""
        authored, _, _, lowest_kg, highest_kg = self._tables
        objects = self._catalog.env_object_index[ids]
        if self.nominal:
            self.mass[ids] = authored[objects]
        else:
            lowest, highest = lowest_kg[objects], highest_kg[objects]
            low, high, place = lowest.double(), highest.double(), self.place[ids]
            drawn = mass_at_place(place, low, high, self.distribution)
            self.mass[ids] = torch.minimum(torch.maximum(drawn.to(self.mass.dtype), lowest), highest)
        self.write(ids)

    def place_of(self, mass: torch.Tensor, objects: torch.Tensor) -> torch.Tensor:
        """(n,) float64 the places of the masses ``mass`` (n,) [kg] of the catalog objects ``objects`` (n,) in their
        ranges: the inverse of ``refresh``'s draw (place_of_mass) on the same float32 ranges, in [0, 1]. Device work."""
        _, _, _, lowest_kg, highest_kg = self._object_tables(self._env_ref)
        return place_of_mass(mass, lowest_kg[objects], highest_kg[objects], self.distribution)

    def _mass_inertia(self, ids: torch.Tensor, mass: torch.Tensor):
        """(len(ids), 1) masses and (len(ids), 1, 9) inertias = the authored inertia per unit mass of the environments'
        current objects x mass."""
        per_mass = self._tables[1][self._catalog.env_object_index[ids]]
        mass = mass.unsqueeze(-1)
        return mass, per_mass * mass.unsqueeze(-1)

    def write(self, ids: torch.Tensor) -> None:
        """The environments ``ids`` (device): their density, and their mass and inertia from their mass record into the
        Newton model (Isaac Lab's device-side setters; the object's data views the same model arrays)."""
        self.density[ids] = self.mass[ids] / self._tables[2][self._catalog.env_object_index[ids]]
        mass, inertia = self._mass_inertia(ids, self.mass[ids])
        obj, env_index = self._env_ref.scene["object"], ids.to(torch.int32)
        obj.set_masses_index(masses=mass.contiguous(), body_ids=self._body_ids, env_ids=env_index)
        obj.set_inertias_index(inertias=inertia.contiguous(), body_ids=self._body_ids, env_ids=env_index)

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Every environment's nominal object mass properties (playback): the authored mass and inertia (the USD's), at
        this and every later refresh; ``mass`` and ``density`` become theirs."""
        if not self.drawn:
            return
        self.nominal = True
        self.refresh(torch.arange(env.num_envs, device=env.device))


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
    contract = {"density_range_kg_m3": [low, high], "max_object_mass_kg": float(event.params["max_object_mass_kg"]),
            "mass_range_min_ratio": float(event.params["mass_range_min_ratio"]),
            "mass_range": "per_object_m_hi_min_of_density_high_x_volume_and_max_object_mass_"
                          "m_lo_min_of_density_low_x_volume_and_m_hi_over_min_ratio",
            "distribution": UNIFORM_MASS,
            "schedule": "mass_place_per_environment_at_startup_mass_of_the_current_object_at_every_native_reset",
            "continuation_restore": "the_stored_episodes_mass_for_the_restored_episode_then_the_environments_own",
            "density": "mass_over_target_set_volume_m3",
            "authored": {"solid": "unit_scale_watertight_visual_mesh_uniform_solid",
                         "mass": "min_of_print_density_x_volume_x_scale_cubed_and_max_mass",
                         "print_density_kg_m3": PRINT_DENSITY_KG_M3, "max_mass_kg": OBJECT_MASS_MAX_KG,
                         "center_of_mass": "scale_x_unit_solid_centre",
                         "inertia": "mass_x_scale_squared_x_unit_solid_inertia_per_volume",
                         "usd": "mass_center_of_mass_diagonal_inertia_principal_axes_at_spawn_scale_1",
                         "values": "target_set_objects_checked_against_the_newton_model_per_environment"},
            "inertia": "authored_inertia_per_unit_mass_x_mass", "center_of_mass": "authored",
            "critic_context": "log_density_over_900_kg_m3", "playback": "the_authored_mass_properties"}
    if event.params.get("use_props_mass"):
        del contract["density_range_kg_m3"], contract["mass_range_min_ratio"], contract["authored"]["print_density_kg_m3"]
        contract.update(mass_range="props_base", multipliers=[0.5, 2.0],
                        max_object_mass_kg=OBJECT_MASS_MAX_KG, distribution=LOG_UNIFORM_MASS)
        contract["authored"]["mass"] = "props.base_g/1000"
    return contract


def object_density_event(density_range_kg_m3=TRAINING_DENSITY_RANGE_KG_M3,
                         max_object_mass_kg=TRAINING_OBJECT_MASS_MAX_KG,
                         mass_range_min_ratio=TRAINING_OBJECT_MASS_RANGE_MIN_RATIO):
    """The startup event term configuration."""
    from isaaclab.managers import EventTermCfg

    return EventTermCfg(func=ObjectDensityRandomization, mode="startup",
                        params={"density_range_kg_m3": tuple(float(v) for v in density_range_kg_m3),
                                "max_object_mass_kg": float(max_object_mass_kg),
                                "mass_range_min_ratio": float(mass_range_min_ratio)})


__all__ = ["DENSITY_CONTEXT_REFERENCE_KG_M3", "LOG_UNIFORM_MASS", "MASS_MODEL_KEYS", "MASS_PLACE_RULES",
           "ObjectDensityRandomization", "TRAINING_DENSITY_RANGE_KG_M3", "UNIFORM_MASS", "contract_mass_ranges",
           "mass_at_place", "mass_model_record", "place_of_mass", "target_set_mass_contract",
           "TRAINING_OBJECT_MASS_MAX_KG", "TRAINING_OBJECT_MASS_RANGE_MIN_RATIO", "object_density",
           "object_density_contract", "object_density_event", "object_mass_ranges", "restore_nominal_density"]
