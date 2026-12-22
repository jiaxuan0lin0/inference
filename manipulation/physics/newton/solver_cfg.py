"""MuJoCo Warp solver and collision pipeline settings of the FR3 + Sharpa scene on Newton.

One source for the plain-Newton producers (settled bank, squeeze re-measure, calibration) and the Isaac Lab tasks:
:func:`mjwarp_solver_kwargs` and :func:`collision_pipeline_kwargs` feed ``newton.solvers.SolverMuJoCo`` and
``newton.CollisionPipeline``; :func:`newton_cfg` builds the Isaac Lab ``NewtonCfg`` from the same values.

The contact model is Newton's collision pipeline with MuJoCo Warp as the constraint solver
(``use_mujoco_contacts=False``): point contacts between convex hulls (the training model, decision D4), or
hydroelastic pads (``contact_model="hydro"``, the calibration reference only).
"""

from __future__ import annotations

from typing import Literal

PHYSICS_HZ = 240
"""Physics rate of the task [Hz]."""

PHYSICS_DT = 1.0 / PHYSICS_HZ

ContactModel = Literal["point", "hydro"]

# Per-world contact and constraint-row capacities (measured with the FR3 + hand + object grasp scenes: point contacts
# use up to 71 contacts / 162 rows per world, hydroelastic pads up to 169 / 563). nconmax sizes the pooled contact
# buffers only (nconmax x worlds; one world may hold more). The point model's njmax: the AdjustOnTable training under a
# trained policy demands up to 1056 rows per world (P2, 12-20, p2/results/nefc_probe.log: ~250 object-table contacts of a
# many-hull object pressed onto the table, condim 4) - 2048, about twice the peak (~2.7 GB more at 8192 worlds).
_CAPACITY = {"point": (192, 2048), "hydro": (384, 1024)}

SHAPE_PAIRS_PER_WORLD = 736
"""Broad-phase candidate-pair capacity per world of the AdjustOnTable scene (``PairFrictionMJWarpSolverCfg
.shape_pairs_per_world``; the pooled buffer is this times the worlds): 4x the measured peak, 1,495,045 pairs over 8192
worlds of all training objects (183 per world; random arm actions, half the hands closing; P2, 12-18,
p2/results/pairs_probe_8192_all.json), since a trained policy keeps the hand closer to the object than random actions.
Newton's default is every pair of a world's collidable shapes, 26,565 per world. An overflow stops the run
(core/newton/solver_health.POOL_OVERFLOW_COUNTERS)."""

HYDRO_TRIANGLE_PAIRS_PER_WORLD = 8000
"""Triangle-pair budget per world of the hydroelastic reference (measured use 2360)."""


def mjwarp_solver_kwargs(contact_model: ContactModel = "point") -> dict:
    """Keyword arguments of ``SolverMuJoCo`` for this scene.

    Elliptic cones keep the normal response of low-friction contacts exact (Newton's force-space mapping scales
    pyramidal normal gains by mu^2); ``impratio`` 10 weights friction over the normal for grip stability, as MuJoCo
    recommends for manipulation; ``implicitfast`` treats joint damping and actuator gains implicitly.
    """
    nconmax, njmax = _CAPACITY[contact_model]
    return {
        "use_mujoco_contacts": False,
        "solver": "newton",
        "integrator": "implicitfast",
        "cone": "elliptic",
        "impratio": 10.0,
        "iterations": 50,
        "ls_iterations": 50,
        "nconmax": nconmax,
        "njmax": njmax,
        # Off, explicitly (the user, 12-18): noslip turns the official MJCF joint frictionloss into exact stiction, a
        # 3-19 mrad dead zone of the hand's joints (isaaclab_solver.PairFrictionMJWarpSolverCfg.noslip_iterations).
        "noslip_iterations": 0,
    }


def collision_pipeline_kwargs(num_worlds: int, contact_model: ContactModel = "point") -> dict:
    """Keyword arguments of ``newton.CollisionPipeline`` (totals over ``num_worlds``)."""
    nconmax, _ = _CAPACITY[contact_model]
    kwargs = {"broad_phase": "sap", "rigid_contact_max": nconmax * num_worlds}
    if contact_model == "hydro":
        from newton.geometry import HydroelasticSDF

        kwargs["max_triangle_pairs"] = HYDRO_TRIANGLE_PAIRS_PER_WORLD * num_worlds
        kwargs["sdf_hydroelastic_config"] = HydroelasticSDF.Config(
            reduce_contacts=True, generate_damping=True, buffer_fraction=0.05, buffer_mult_broad=16
        )
    return kwargs


def newton_cfg(
    num_worlds: int,
    contact_model: ContactModel = "point",
    *,
    deterministic_mode: str = "not_guaranteed",
    use_cuda_graph: bool = True,
    solver_cfg=None,
):
    """Isaac Lab ``NewtonCfg`` with the same settings.

    Args:
        num_worlds: Environments of the scene (sizes the hydroelastic triangle budget).
        contact_model: ``"point"`` (training) or ``"hydro"`` (calibration reference).
        deterministic_mode: ``"run_to_run"`` for tests and graph-vs-eager checks; training keeps
            ``"not_guaranteed"`` (run_to_run exceeds Warp's int32 scatter capacity in MJWarp's Hessian assembly
            at 8192 worlds of this scene).
        use_cuda_graph: Capture the physics step (the task code stays eager).
        solver_cfg: A solver configuration to use instead of the plain ``MJWarpSolverCfg``, e.g. the pair-friction
            solver of :mod:`manipulation.physics.newton.pair_friction`; its fields are overwritten with these values.
    """
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

    from .contact_materials import DEFAULT_GAP, DEFAULT_MARGIN

    solver = solver_cfg if solver_cfg is not None else MJWarpSolverCfg()
    for key, value in mjwarp_solver_kwargs(contact_model).items():
        setattr(solver, key, value)
    collision = collision_pipeline_kwargs(num_worlds, contact_model)
    collision_cfg = NewtonCollisionPipelineCfg(broad_phase=collision["broad_phase"])
    if contact_model == "hydro":
        from isaaclab_newton.physics import HydroelasticSDFCfg

        collision_cfg.max_triangle_pairs = collision["max_triangle_pairs"]
        collision_cfg.sdf_hydroelastic_config = HydroelasticSDFCfg(
            reduce_contacts=True, generate_damping=True, buffer_fraction=0.05, buffer_mult_broad=16
        )
    return NewtonCfg(
        solver_cfg=solver,
        collision_cfg=collision_cfg,
        default_shape_cfg=NewtonShapeCfg(margin=DEFAULT_MARGIN, gap=DEFAULT_GAP),
        use_cuda_graph=use_cuda_graph,
        deterministic_mode=deterministic_mode,
    )
