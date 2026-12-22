"""Isaac Lab adapter of the pair-friction solver (:class:`~.pair_friction.PairFrictionSolverMuJoCo`).

Use :class:`PairFrictionMJWarpSolverCfg` as ``NewtonCfg.solver_cfg`` (e.g. ``newton_cfg(n, solver_cfg=
PairFrictionMJWarpSolverCfg())``). The native solver, ``NewtonSolver.native``, carries ``shape_table`` (pad / DP-shell
shape ids), ``pair_friction.class_factors`` (friction randomization) and ``pad_compliance.pad_ke`` / ``pad_kd`` (pad
stiffness randomization); randomization writes these arrays in place.
"""

from __future__ import annotations

from dataclasses import field

import warp as wp
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg
from isaaclab_newton.physics.mjwarp_solver import MJWarpSolver
from isaaclab_newton.physics.newton_solver import solver_kwargs

from .contact_materials import ContactMaterialCfg
from .pair_friction import PairFrictionCfg, PairFrictionSolverMuJoCo


class PairFrictionMJWarpSolver(MJWarpSolver):
    """MuJoCo Warp with the scene's contact materials and the pair-friction kernel."""

    cfg: PairFrictionMJWarpSolverCfg
    solver_class = PairFrictionSolverMuJoCo

    def build(self, model, mode: wp.DeterministicMode, env_template: str | None) -> PairFrictionSolverMuJoCo:
        kwargs = solver_kwargs(self.solver_class, self.cfg, mode)
        if mode != wp.DeterministicMode.NOT_GUARANTEED:
            kwargs["disable_sensors"] = True
        return self.solver_class(model, materials=self.cfg.contact_materials, friction=self.cfg.pair_friction,
                                 **kwargs)

    def create_collision_pipeline(self, **kwargs):
        """The pipeline with the explicit static-kinematic choice and, given, the measured candidate-pair capacity
        (Isaac Lab's collision cfg exposes neither)."""
        kwargs["include_static_kinematic_pairs"] = self.cfg.include_static_kinematic_pairs
        if self.cfg.shape_pairs_per_world is not None:
            kwargs["shape_pairs_max"] = self.cfg.shape_pairs_per_world * self.native.model.world_count
        return super().create_collision_pipeline(**kwargs)


@configclass
class PairFrictionMJWarpSolverCfg(MJWarpSolverCfg):
    """``MJWarpSolverCfg`` with the contact materials and pair friction of the FR3 + Sharpa scene."""

    class_type: type | str = PairFrictionMJWarpSolver

    contact_materials: ContactMaterialCfg = field(default_factory=ContactMaterialCfg)
    pair_friction: PairFrictionCfg = field(default_factory=PairFrictionCfg)

    noslip_iterations: int = 0
    """MuJoCo noslip post-pass iterations: off (the user, 12-18, for realism). The official Sharpa MJCF's joint
    frictionloss was authored without noslip; MuJoCo Warp's dual noslip also re-solves the frictionloss rows without
    regularization, turning them into exact Coulomb stiction: with 3 iterations the free hand's joints showed a dead zone
    of frictionloss / Kp, 3-19 mrad (hold error median 0.5 -> 7.2 mrad, 4-18 of 22 joints not following steps of
    5-20 mrad; logs/analysis/newton_migration_20261218/p2/joint_tracking.py, results/jt_ns{0,3}.json)."""

    noslip_tolerance: float = 1e-6
    """MuJoCo noslip tolerance for early termination."""

    shape_pairs_per_world: int | None = None
    """Broad-phase candidate-pair capacity per world: the collision pipeline's ``shape_pairs_max`` is this times the
    worlds (None: Newton's worst-case bound, every pair of a world's collidable shapes, the object variant slots sized
    by the largest object). Pairs beyond it are dropped; the task's solver health counts the substeps over it."""

    include_static_kinematic_pairs: bool = False
    """Contacts between static and kinematic shapes (none of them can move); explicit because Newton's default changes."""


def object_collision_props(materials: ContactMaterialCfg | None = None) -> list:
    """Collision fragments for an object spawner's ``collision_props`` (e.g. ``MultiUsdFileCfg(static=False,
    collision_props=object_collision_props(cfg.contact_materials))``): every collider of every variant gets the rigid
    material on the USD (``mjc:solref`` -> raw mode, ``mjc:solimp``, ``mjc:priority`` 0, ``newton:contactMargin`` /
    ``newton:contactGap``).

    Newton imports each variant source from these prims and a variant selection copies its source's materials into the
    body's rows, so the object keeps the rigid material through every swap with no write on the reset path.
    """
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg, NewtonCollisionCfg

    m = materials or ContactMaterialCfg()
    return [
        MujocoCollisionCfg(solref=tuple(m.rigid_solref), solimp=tuple(m.rigid_solimp), priority=0),
        NewtonCollisionCfg(contact_margin=m.margin, contact_gap=m.gap),
    ]
