from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.managers.manager_base import ManagerTermBase

from manipulation.physics.newton.contact_materials import NUM_SURFACE_CLASSES, SurfaceClass

from . import physics_draws

"""Friction randomization: one factor per environment for each of four surfaces, drawn at startup.

* ``hand_pad`` - the five fingertip elastomer pads and the distal-phalanx shell area the pad covers (the pair-friction
  kernel classifies such a contact as a pad contact, manipulation/physics/newton/pair_friction.py);
* ``hand_shell`` - every other hand collider (Sharpa's metal and gray-skin hulls of the palm and fingers);
* ``object`` - the object's colliders;
* ``table`` - the table top.

The FR3-mounted hand's arm links and bracket keep factor 1 (no hand surface).

Newton: the friction of every classified contact is written per contact, after each Newton -> MuJoCo Warp contact
conversion, by the pair-friction kernel (``PairFriction``, owned by the scene's solver, ``PairFrictionSolverMuJoCo``):
mu = table[a, b] x (m_a f_a + m_b f_b) / (m_a + m_b), with the classes' material values m and this term's factors f
(torsion takes the same factor). The kernel reads the factors from ``PairFriction.class_factors`` ((num_envs,
NUM_SURFACE_CLASSES), indexed [environment, SurfaceClass], allocated by the solver at a fixed address the physics graph
captured): this term writes its rows in place (``write``) - PAD <- hand_pad, SKIN and METAL <- hand_shell, ARM <- 1,
OBJECT <- object, TABLE <- table - and never touches the shapes' ``shape_material_mu`` (the kernel overwrites every
classified contact's friction). The factors are continuous and uniform in their ranges: the PhysX line's 64 levels and
material budget existed only for PhysX's 64000-material limit. The critic reads the four log factors
(core/scene/physics_context.py); the actor never does. A continuation-pool restore writes the stored episode's factors
into the restoring environment (core/scene/physics_draws.py) for the restored episode only: the environment's next
native episode gets its own draw back (physics_draws.revert). Playback sets every factor to 1
(``restore_nominal_friction``).
"""


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


SURFACES = ("hand_pad", "hand_shell", "object", "table")
# User 12-15: every surface x0.5-2, drawn uniformly (Sharpa's sharpa-rl-lab and WM-Craftnet draw U(0.5, 2) too).
TRAINING_FRICTION_RANGES = {"hand_pad": (0.5, 2.0), "hand_shell": (0.5, 2.0), "object": (0.5, 2.0), "table": (0.5, 2.0)}
# The surface (SURFACES column) that sets each contact class's factor; None: factor 1.
CLASS_SURFACE = {SurfaceClass.PAD: "hand_pad", SurfaceClass.SKIN: "hand_shell", SurfaceClass.METAL: "hand_shell",
                 SurfaceClass.ARM: None, SurfaceClass.OBJECT: "object", SurfaceClass.TABLE: "table"}


def pair_friction_factors(env: ManagerBasedEnv) -> torch.Tensor:
    """(num_envs, NUM_SURFACE_CLASSES) torch view of the scene solver's pair-friction factors (written in place)."""
    import warp as wp

    solver = env.sim.backend_manager.backend.solver
    pair_friction = getattr(solver, "pair_friction", None)
    if pair_friction is None:
        raise RuntimeError("Friction randomization needs the pair-friction solver (PairFrictionMJWarpSolverCfg).")
    factors = wp.to_torch(pair_friction.class_factors)
    if factors.shape != (env.num_envs, NUM_SURFACE_CLASSES):
        raise ValueError(f"The pair-friction factors are {tuple(factors.shape)}; expected "
                         f"{(env.num_envs, NUM_SURFACE_CLASSES)}.")
    return factors


class FrictionRandomization(ManagerTermBase):
    """Startup event: the four friction factors per environment (``factors``, (N, 4) in ``SURFACES`` order; 1 without
    the event), written into the pair-friction kernel's per-class factors."""

    def __init__(self, cfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        ranges = cfg.params["ranges"]
        if set(ranges) != set(SURFACES):
            raise ValueError(f"Friction ranges need exactly {SURFACES}; got {sorted(ranges)}.")
        bounds = [tuple(float(v) for v in ranges[name]) for name in SURFACES]
        for name, (low, high) in zip(SURFACES, bounds):
            if not 0.0 < low <= high or not math.isfinite(high):
                raise ValueError(f"The {name} friction range needs 0 < low <= high; got {(low, high)}.")
        self._low, self._high = torch.tensor(bounds, dtype=torch.float32, device=env.device).unbind(-1)
        self.factors = torch.ones(env.num_envs, len(SURFACES), device=env.device)
        # Column of [factors, 1] per SurfaceClass (the last column: factor 1).
        self._class_columns = torch.tensor(
            [len(SURFACES) if CLASS_SURFACE[c] is None else SURFACES.index(CLASS_SURFACE[c]) for c in SurfaceClass],
            dtype=torch.long, device=env.device)
        self._class_factors = None
        self.drawn = False
        env._friction_randomization = self
        # A continuation-pool restore carries the episode's factors (core/scene/physics_draws.py).
        self.draw_key = "friction"
        self.draw_fields = {"factors": self.factors}
        self._env_ref = env
        physics_draws.register(env, self)

    def write(self, ids: torch.Tensor) -> None:
        """The environments ``ids`` (device): their factors into the pair-friction kernel's per-class factors."""
        if self._class_factors is None:
            self._class_factors = pair_friction_factors(self._env_ref)
        rows = self.factors[ids]
        extended = torch.cat((rows, torch.ones_like(rows[:, :1])), dim=-1)
        self._class_factors[ids] = extended.index_select(1, self._class_columns)

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, ranges) -> None:
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device).long()
        draw = torch.rand(len(ids), len(SURFACES), device=env.device)
        self.factors[ids] = self._low + (self._high - self._low) * draw
        self.write(ids)
        self.drawn = True

    def restore_nominal(self, env: ManagerBasedEnv) -> None:
        """Every environment's unit factors (playback): the pair table's values."""
        self.factors.fill_(1.0)
        self.write(torch.arange(env.num_envs, device=env.device))


def restore_nominal_friction(env: ManagerBasedEnv) -> None:
    """Playback: the pair table's friction, whatever the training run drew."""
    term = getattr(env, "_friction_randomization", None)
    if term is not None:
        term.restore_nominal(env)


def friction_factors(env: ManagerBasedEnv) -> torch.Tensor:
    """(N, 4) each environment's friction factors in ``SURFACES`` order: the startup draw, or ones without one."""
    term = getattr(env, "_friction_randomization", None)
    if term is None:
        return torch.ones(env.num_envs, len(SURFACES), device=env.device)
    return term.factors


def friction_event(ranges=None):
    from isaaclab.managers import EventTermCfg

    ranges = TRAINING_FRICTION_RANGES if ranges is None else ranges
    return EventTermCfg(func=FrictionRandomization, mode="startup",
                        params={"ranges": {name: tuple(float(v) for v in ranges[name]) for name in SURFACES}})


def newton_contact_physics(env_cfg) -> dict:
    """The resolved contact physics the friction factors scale: the solver class, the Newton / MuJoCo Warp / Warp versions,
    P1's contact materials (pad compliance, rigid solref / solimp, gap, margin, priority), pair friction (class
    values, pair overrides, torsion radius, pad coverage) and the noslip post-pass (iterations, tolerance)."""
    import dataclasses
    import json
    from importlib.metadata import version

    solver = env_cfg.sim.physics.solver_cfg
    pair, materials = solver.pair_friction, dataclasses.asdict(solver.contact_materials)
    return json.loads(json.dumps({
        "solver": type(solver).__name__,
        "versions": {name: version(name) for name in ("newton", "mujoco-warp", "warp-lang")},
        "materials": materials,
        "pair_friction": {"class_mu": {c.name.lower(): float(v) for c, v in pair.class_mu.items()},
                          "overrides": {f"{SurfaceClass(a).name.lower()}-{SurfaceClass(b).name.lower()}": float(v)
                                        for a, b, v in pair.overrides},
                          "torsion_radius_m": float(pair.torsion_radius),
                          "torsion_pairs_m": {f"{SurfaceClass(a).name.lower()}-{SurfaceClass(b).name.lower()}": float(r)
                                              for a, b, r in pair.torsion_pairs},
                          "pad_torsion": {
                              "rule": "clamp_gain_finger_x_pad_patch_depth_pow_exponent",
                              "gain": [float(g) for g in pair.pad_torsion.gain],
                              "exponent": float(pair.pad_torsion.exponent),
                              "r_min_m": float(pair.pad_torsion.r_min), "r_max_m": float(pair.pad_torsion.r_max)},
                          "cover_tolerance_m": float(pair.cover_tolerance),
                          "cover_resolution": int(pair.cover_resolution)},
        "noslip": {"iterations": int(solver.noslip_iterations), "tolerance": float(solver.noslip_tolerance)},
    }))


def friction_contract(env_cfg) -> dict | None:
    event = getattr(getattr(env_cfg, "events", None), "friction", None)
    if event is None:
        return None
    return {"surfaces": list(SURFACES), "ranges": {name: [float(v) for v in event.params["ranges"][name]] for name in SURFACES},
            "distribution": "uniform_continuous", "schedule": "per_environment_at_startup",
            "continuation_restore": "the_stored_episodes_factors_for_the_restored_episode_then_the_environments_own",
            "applies_to": "sliding_and_torsional_friction_of_every_classified_contact",
            "writer": "newton_pair_friction_kernel_class_factors",
            "classes": {c.name.lower(): CLASS_SURFACE[c] for c in SurfaceClass},
            "combine": "pair_table_x_material_weighted_mean_of_the_two_class_factors",
            "covered_distal_shell": "hand_pad", "playback": "unit_factors",
            "contact_physics": newton_contact_physics(env_cfg)}


__all__ = ["CLASS_SURFACE", "FrictionRandomization", "SURFACES", "TRAINING_FRICTION_RANGES", "friction_contract",
           "friction_event", "friction_factors", "pair_friction_factors", "restore_nominal_friction"]
