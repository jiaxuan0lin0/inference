"""Physics domain randomization of an episode with EXACTLY the training distributions: ``draw_physics(spec)`` ->
``PhysicsDraw`` from ``spec.physics_seed``; ``apply_physics`` writes a draw into a lane's MuJoCo model (the engine's
reset calls it). DR off (``enabled=False``) gives the nominal values.

The training line's physics draws (AdjustOnTableEventsCfg, stages/adjustontable/reset.py; the robot-side sensing and
command draws are builder B's ``draw_sensing``):

==================  ==================================================================  ===========================
term                distribution (training code)                                         applied here to
==================  ==================================================================  ===========================
object mass         log-uniform in [m_lo, m_hi], m_hi = min(2700 V, 0.5 kg),             body_mass, body_inertia
                    m_lo = min(300 V, m_hi / 3); inertia = authored per unit mass x m,   (COM unchanged)
                    COM authored (core/scene/object_density.py: object_mass_ranges,
                    ObjectDensityRandomization.__call__)
friction            per surface hand_pad / hand_shell / object / table one of 64        pair_friction: PhysX combine
                    log-spaced factors in x0.6-2 / x0.6-2 / x0.5-2 / x0.5-2, uniform     of the scaled coefficients
                    over the levels; scales static and dynamic friction; the FR3 links
                    and bracket keep their materials (core/scene/friction.py)
plant gains         arm drive K, D, hand Kp, Kd: x U[0.8, 1.2] per joint, independent    the arm drive actuators
                    (core/scene/pd_gains.py; the arm's: PhysX's implicit drive); the    (scene.set_drive_gains),
                    controller side stays nominal                                        the hand: the robot side
arm joint friction  Coulomb, static = dynamic, J1-J4 U(0, 1.2) N m, J5-J7 U(0, 0.8) N m  dof_frictionloss (arm dofs)
                    (core/scene/arm_friction.py)
table height        dh ~ U(-0.01, 0.01) m per episode: the fixed base moves by -dh        body_pos of fr3_link0
                    (core/mdp/arm_reset.py ARM_TABLE_HEIGHT_DR_M, _draw_table_height_shift)
==================  ==================================================================  ===========================

Training draws mass, friction, gains and arm friction once per environment at startup (kept for the run) and dh per
episode; here every term is drawn per episode (the same marginal distribution per episode). Each term draws from its own
child stream of ``SeedSequence(physics_seed)``, so switching a term off never changes another term's draw. The protocol
must solve the episode's start arm joints at this dh (the training reset solves its IK at the shifted base):
``draw_physics(spec).table_height_m``.

The mass DR above is a training device. An episode whose spec carries its own test-time mass (``object_mass_range``: R1's
realistic masses, evalbench/protocol/r1.py) draws ``object_mass_kg x log-uniform[low, high]`` from the same mass stream,
clipped at the training cap (0.5 kg), instead (inertia per unit mass and COM authored, as for the training draw); the
other terms stay the training ones.

``PhysicsDraw`` fields as filled here: ``object_mass_kg`` / ``object_density_kg_m3`` (mass / the object's volume);
``friction`` {hand_pad, hand_shell, object, table, arm (1)}; ``arm_gain_scale`` (2, 7) [stiffness; damping];
``hand_gain_scale`` (2, 22) [Kp; Kd]; ``table_height_m`` = dh (the table top's height above its nominal relative to the
FR3 base); ``extra``: ``arm_friction_nm`` (7,), ``enabled``, ``physics_seed``, ``object_nominal_mass_kg``.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from evalbench.core.types import PhysicsDraw

FRICTION_SURFACES = ("hand_pad", "hand_shell", "object", "table")
_TERMS = ("mass", "friction", "gains", "arm_friction", "table_height")


def training_distributions() -> dict:
    """The training constants, read from the repository's DR modules (cited in the module docstring)."""
    from manipulation.tasks.functional_grasping.core.mdp.arm_reset import ARM_TABLE_HEIGHT_DR_M
    from manipulation.tasks.functional_grasping.core.scene.arm_friction import TRAINING_ARM_FRICTION_RANGES_NM
    from manipulation.tasks.functional_grasping.core.scene.friction import (
        FRICTION_LEVELS, SURFACES, TRAINING_FRICTION_RANGES, friction_levels)
    from manipulation.tasks.functional_grasping.core.scene.object_density import (
        TRAINING_DENSITY_RANGE_KG_M3, TRAINING_OBJECT_MASS_MAX_KG, TRAINING_OBJECT_MASS_RANGE_MIN_RATIO)
    from manipulation.tasks.functional_grasping.core.scene.pd_gains import TRAINING_GAIN_SCALE_RANGE

    if tuple(SURFACES) != FRICTION_SURFACES:
        raise ValueError(f"The training friction surfaces changed: {SURFACES}.")
    return dict(
        density_range=tuple(float(v) for v in TRAINING_DENSITY_RANGE_KG_M3),
        max_mass_kg=float(TRAINING_OBJECT_MASS_MAX_KG), min_ratio=float(TRAINING_OBJECT_MASS_RANGE_MIN_RATIO),
        friction_levels={name: friction_levels(*TRAINING_FRICTION_RANGES[name], FRICTION_LEVELS).double().numpy()
                         for name in SURFACES},
        gain_range=tuple(float(v) for v in TRAINING_GAIN_SCALE_RANGE),
        arm_friction_ranges=np.asarray(TRAINING_ARM_FRICTION_RANGES_NM, dtype=np.float64),
        table_height_dr_m=float(ARM_TABLE_HEIGHT_DR_M))


def object_mass_range(volume_m3: float, dist: dict) -> tuple[float, float]:
    """(m_lo, m_hi) [kg] of an object of volume ``volume_m3`` (object_density.object_mass_ranges, float32 there)."""
    import torch

    from manipulation.tasks.functional_grasping.core.scene.object_density import object_mass_ranges

    low, high = object_mass_ranges(torch.tensor([volume_m3], dtype=torch.float64), dist["density_range"],
                                   dist["max_mass_kg"], dist["min_ratio"])
    return float(low[0]), float(high[0])


def draw_physics(spec, assets, *, enabled: bool = True, terms: tuple[str, ...] = _TERMS) -> PhysicsDraw:
    """The episode's physics (module docstring). ``assets``: evalbench.assets.static.SceneAssets (the object's nominal
    mass and volume). ``terms``: the subset drawn (the others nominal). The mass model is the manifest's
    (engine.episode_mass_model): the heavy challenge keeps the uncapped nominal mass (no mass draw: the training range
    is capped at 0.5 kg)."""
    from evalbench.engine.engine import episode_mass_model, object_key

    mass_model = episode_mass_model(spec)
    test_mass = None if spec.object_mass_range is None else (float(spec.object_mass_kg), *spec.object_mass_range)
    draw = draw_for_object(object_key(spec, assets, extra=mass_model != "capped"), int(spec.physics_seed), assets,
                           enabled=enabled, terms=terms, mass_model=mass_model, test_mass=test_mass)
    # The frozen manifest owns the table-height shift: its hover start IK was solved at spec.table_height_shift_m
    # (evalbench/protocol/splits.py, the training's ARM_TABLE_HEIGHT_DR_M range). With the term off the table stays
    # nominal (the start then sits up to 1 cm off its solved height, inside the hover band).
    if enabled and "table_height" in terms:
        draw.table_height_m = float(spec.table_height_shift_m)
    return draw


def draw_for_object(key: str, physics_seed: int, assets, *, enabled: bool = True, terms: tuple[str, ...] = _TERMS,
                    mass_model: str = "capped", test_mass: tuple[float, float, float] | None = None) -> PhysicsDraw:
    """``draw_physics`` by engine object key and seed (gates and replays without an EpisodeSpec). ``test_mass``:
    (nominal kg, low, high) of an episode's own test-time mass draw (module docstring) in place of the training one."""
    unknown = set(terms) - set(_TERMS)
    if unknown:
        raise ValueError(f"Unknown physics DR terms {sorted(unknown)}; known {_TERMS}.")
    dist = training_distributions()
    obj = assets.object_asset(key, mass_model=mass_model)
    volume = object_volume(key, assets)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(int(physics_seed)).spawn(len(_TERMS))]
    rng = dict(zip(_TERMS, streams))
    on = {t: enabled and t in terms for t in _TERMS}
    mass = obj.mass if test_mass is None else float(test_mass[0])
    u = rng["mass"].random()
    if on["mass"] and test_mass is not None:
        nominal, low, high = (float(v) for v in test_mass)
        mass = min(nominal * math.exp(math.log(low) + (math.log(high) - math.log(low)) * u), dist["max_mass_kg"])
    elif on["mass"] and mass_model == "capped":
        low, high = object_mass_range(volume, dist)
        mass = float(min(max(math.exp(math.log(low) + (math.log(high) - math.log(low)) * u), low), high))
    friction = {name: 1.0 for name in FRICTION_SURFACES}
    picks = {name: int(rng["friction"].integers(len(dist["friction_levels"][name]))) for name in FRICTION_SURFACES}
    if on["friction"]:
        friction = {name: float(dist["friction_levels"][name][picks[name]]) for name in FRICTION_SURFACES}
    friction["arm"] = 1.0
    lo, hi = dist["gain_range"]
    arm_gains = lo + (hi - lo) * rng["gains"].random((2, 7))
    hand_gains = lo + (hi - lo) * rng["gains"].random((2, 22))
    if not on["gains"]:
        arm_gains, hand_gains = np.ones((2, 7)), np.ones((2, 22))
    ranges = dist["arm_friction_ranges"]
    arm_friction = ranges[:, 0] + (ranges[:, 1] - ranges[:, 0]) * rng["arm_friction"].random(7)
    if not on["arm_friction"]:
        arm_friction = np.zeros(7)
    dh = (2.0 * rng["table_height"].random() - 1.0) * dist["table_height_dr_m"]
    if not on["table_height"]:
        dh = 0.0
    return PhysicsDraw(object_density_kg_m3=mass / volume if volume else float("nan"), object_mass_kg=mass,
                       friction=friction, arm_gain_scale=arm_gains, hand_gain_scale=hand_gains,
                       table_height_m=float(dh), delays={},
                       extra=dict(arm_friction_nm=arm_friction, enabled=bool(enabled), physics_seed=int(physics_seed),
                                  object_nominal_mass_kg=obj.mass if test_mass is None else float(test_mass[0]),
                                  terms=tuple(t for t in _TERMS if on[t])))


def nominal_physics(spec, assets) -> PhysicsDraw:
    return draw_physics(spec, assets, enabled=False)


def object_volume(key: str, assets) -> float:
    """The object's watertight visual volume at its scale [m^3]: the TargetSet's (training objects) or the v3_mass
    density model's (450 kg/m^3 x V = the uncapped solid mass)."""
    if key in assets.training_object_keys:
        return float(assets.catalog_spec(key)["volume_m3"])
    from manipulation.tasks.functional_grasping.core.scene.object_mass_properties import PRINT_DENSITY_KG_M3

    return float(assets.extra_objects[key]["mass"]["uncapped"]["mass_kg"]) / PRINT_DENSITY_KG_M3


def apply_physics(lane, draw: PhysicsDraw, assets) -> None:
    """Write ``draw`` into ``lane`` (engine.Lane): the pairs' friction (each surface's coefficient x its factor, PhysX
    combine), the object's mass and inertia (inertia per unit mass kept), the arm drive's gains (nominal x the
    draw's scales), the arm joints' friction loss, the FR3 base lowered by dh; then mj_setConst (the lane's data is
    scratch: the reset sets the state afterwards)."""
    from evalbench.engine.scene import SURFACES, drive_law, pair_friction, set_drive_gains

    m, ix = lane.model, lane.index
    factors = np.ones(len(SURFACES))
    for name, value in draw.friction.items():
        factors[SURFACES.index(name)] = float(value)
    mu = pair_friction(ix.pair_mu, ix.pair_combine, factors[ix.pair_surface[:, 0]], factors[ix.pair_surface[:, 1]])
    m.pair_friction[:, 0] = mu
    m.pair_friction[:, 1] = mu
    ratio = float(draw.object_mass_kg) / ix.object_mass
    m.body_mass[ix.object_body] = ix.object_mass * ratio
    m.body_inertia[ix.object_body] = ix.object_inertia * ratio
    scale = np.asarray(draw.arm_gain_scale, np.float64).reshape(2, 7)
    lane.drive_stiffness = np.asarray(assets.arm_action["drive_stiffness"], np.float64) * scale[0]
    lane.drive_damping = np.asarray(assets.arm_action["drive_damping"], np.float64) * scale[1]
    set_drive_gains(m, ix, lane.drive_stiffness, lane.drive_damping, drive_law(assets)[1])
    arm_dofs = ix.dadr[:7]
    m.dof_frictionloss[arm_dofs] = lane.nominal_frictionloss[arm_dofs] + np.asarray(draw.extra["arm_friction_nm"])
    m.body_pos[ix.root_body] = ix.root_pos - np.array([0.0, 0.0, float(draw.table_height_m)])
    mujoco.mj_setConst(m, lane.data)


__all__ = ["FRICTION_SURFACES", "apply_physics", "draw_for_object", "draw_physics", "nominal_physics", "object_mass_range",
           "object_volume", "training_distributions"]
